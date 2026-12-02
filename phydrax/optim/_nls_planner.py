#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from math import isfinite
from typing import Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jax import Array

from .._fingerprint import canonical_fingerprint
from .._nonlinear_precision import NonlinearPrecisionPolicy
from .._strict import StrictModule
from ..linalg import (
    AbstractLinearOperator,
    ArraySpace,
    DenseLinearOperator,
    DenseQR,
    DenseSVD,
    FGMRES,
    FunctionLinearOperator,
    GeneralizedLSMR,
    GMRES,
    LeastSquaresProblem,
    LinearSolvePolicy,
    LinearSolvePreconditioner,
    LinearSolveStatus,
    LinearSystem,
    MaterializationPolicy,
    materialize,
    prepare as prepare_linear,
    RankPolicy,
    SchurComplementLinearOperator,
    solve as solve_linear,
    TolerancePolicy,
)
from ..linalg._plans import _policy_configuration
from ..linalg.backends._native_krylov import _fgmres_raw, NestedPreconditionerApplication
from ..linalg.krylov._results import KrylovBreakdownStatus
from ._residual_graph import PreparedResidualGraph


LeastSquaresRoute: TypeAlias = Literal[
    "dense-qr",
    "dense-svd",
    "block-fgmres",
    "lsmr",
    "schur",
]


class LeastSquaresRoutePolicy(StrictModule):
    dense_dimension: int = eqx.field(static=True)
    workspace_max_bytes: int = eqx.field(static=True)
    rank_cutoff: float = eqx.field(static=True)
    iterative_tolerance: float = eqx.field(static=True)
    iterative_steps: int = eqx.field(static=True)

    dense_max_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        dense_dimension: int = 256,
        workspace_max_bytes: int = 64 * 1024 * 1024,
        rank_cutoff: float = 1e-10,
        iterative_tolerance: float = 1e-8,
        iterative_steps: int = 1000,
        dense_max_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        dimension = int(dense_dimension)
        steps = int(iterative_steps)
        values = (float(rank_cutoff), float(iterative_tolerance))
        if dimension < 1 or steps < 1:
            raise ValueError("Route dimension and iterative steps must be positive.")
        if dense_max_bytes < 1:
            raise ValueError("dense_max_bytes must be positive.")
        if any(not isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("Route tolerances must be finite and positive.")
        if workspace_max_bytes < 1:
            raise ValueError("workspace_max_bytes must be positive.")
        self.dense_dimension = dimension
        self.workspace_max_bytes = workspace_max_bytes
        self.rank_cutoff, self.iterative_tolerance = values
        self.iterative_steps = steps
        self.dense_max_bytes = dense_max_bytes


class LeastSquaresRoutePlan(StrictModule):
    linear_policy: LinearSolvePolicy
    route: LeastSquaresRoute = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)
    parameter_dimension: int = eqx.field(static=True)
    residual_dimension: int = eqx.field(static=True)
    adjacency_density: float = eqx.field(static=True)
    dense_matrix_bytes: int = eqx.field(static=True)
    schur: SchurComplementPlan | None


class SchurComplementPlan(StrictModule):
    eliminated: Array
    retained: Array
    plan_id: str = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    route: Literal["schur", "block-fgmres"] = eqx.field(static=True)
    pivot_policy: LinearSolvePolicy
    outer_policy: LinearSolvePolicy
    precision: NonlinearPrecisionPolicy
    coordinate_dtype: str = eqx.field(static=True)
    workspace_bytes: int = eqx.field(static=True)


class SchurSolveResult(StrictModule):
    """Executed partitioned solve, including unsuccessful inner applications."""

    step: Array
    status: Array
    residual_norm: Array
    pivot_solves: Array
    pivot_iterations: Array
    outer_iterations: Array
    back_substitutions: Array
    back_substitution_iterations: Array
    nested_applications: Array
    nested_iterations: Array
    nested_status: Array

    @property
    def successful(self) -> Array:
        return self.status == int(LinearSolveStatus.SUCCESS)

    @property
    def iterations(self) -> Array:
        return (
            self.pivot_iterations
            + self.outer_iterations
            + self.back_substitution_iterations
            + self.nested_iterations
        )


def _policies(
    policy: LeastSquaresRoutePolicy, /
) -> tuple[TolerancePolicy, RankPolicy, MaterializationPolicy]:
    return (
        TolerancePolicy(
            relative=policy.iterative_tolerance,
            absolute=policy.iterative_tolerance,
            max_steps=policy.iterative_steps,
        ),
        RankPolicy(relative_cutoff=policy.rank_cutoff),
        MaterializationPolicy(
            max_entries=policy.dense_dimension**2,
            max_bytes=policy.dense_max_bytes,
            max_workspace_bytes=policy.workspace_max_bytes,
        ),
    )


def plan_least_squares_route(
    graph: PreparedResidualGraph,
    /,
    *,
    policy: LeastSquaresRoutePolicy | None = None,
) -> LeastSquaresRoutePlan:
    if not isinstance(graph, PreparedResidualGraph):
        raise TypeError("graph must be PreparedResidualGraph.")
    policy_ = LeastSquaresRoutePolicy() if policy is None else policy
    if not isinstance(policy_, LeastSquaresRoutePolicy):
        raise TypeError("policy must be LeastSquaresRoutePolicy or None.")
    active_indices = [
        index
        for index, block in enumerate(graph.graph.parameter_blocks)
        if not block.constant
    ]
    if not active_indices:
        raise ValueError("Least-squares routing requires one variable parameter block.")
    parameter_dimension = sum(
        int(graph.parameter_sizes[index]) for index in active_indices
    )
    residual_dimension = int(jnp.sum(graph.residual_sizes))
    active_adjacency = graph.adjacency[:, jnp.asarray(active_indices)]
    density = float(jnp.mean(active_adjacency))
    groups = {
        graph.graph.parameter_blocks[index].elimination_group for index in active_indices
    }
    has_schur = len(groups) > 1 and parameter_dimension > policy_.dense_dimension
    schur = prepare_schur_plan(graph, policy=policy_) if has_schur else None
    tolerance, rank, materialization = _policies(policy_)
    route: LeastSquaresRoute
    dense_bytes = 0
    if schur is not None:
        route = schur.route
        linear_policy = schur.outer_policy
        if route == "schur":
            dense_bytes = (
                schur.eliminated.size**2 * jnp.dtype(graph.coordinate_dtype).itemsize
            )
    elif parameter_dimension <= policy_.dense_dimension:
        materialization.require(parameter_dimension**2, graph.coordinate_dtype)
        dense_bytes = parameter_dimension**2 * jnp.dtype(graph.coordinate_dtype).itemsize
        route = "dense-svd" if residual_dimension < parameter_dimension else "dense-qr"
        linear_policy = LinearSolvePolicy(
            DenseQR() if route == "dense-qr" else DenseSVD(),
            tolerance=tolerance,
            materialization=materialization,
            rank=RankPolicy(
                relative_cutoff=rank.relative_cutoff,
                require_full_rank=route == "dense-qr",
            ),
        )
    else:
        route = "lsmr"
        linear_policy = LinearSolvePolicy(
            GeneralizedLSMR(),
            tolerance=tolerance,
            materialization=materialization,
        )
    plan_id = canonical_fingerprint(
        {
            "kind": "least-squares-route",
            "graph": graph.graph_id,
            "route": route,
            "parameter_dimension": parameter_dimension,
            "residual_dimension": residual_dimension,
            "density": density,
            "dtype": graph.coordinate_dtype,
            "factors": tuple(
                (block.block_id, "prepared-actions")
                for block in graph.graph.residual_blocks
            ),
            "policy": _policy_configuration(linear_policy),
            "schur": None if schur is None else schur.plan_id,
        }
    )
    return LeastSquaresRoutePlan(
        linear_policy,
        route=route,
        plan_id=plan_id,
        parameter_dimension=parameter_dimension,
        residual_dimension=residual_dimension,
        adjacency_density=density,
        dense_matrix_bytes=dense_bytes,
        schur=schur,
    )


def prepare_schur_plan(
    graph: PreparedResidualGraph,
    /,
    *,
    policy: LeastSquaresRoutePolicy | None = None,
    precision: NonlinearPrecisionPolicy | None = None,
) -> SchurComplementPlan:
    if not isinstance(graph, PreparedResidualGraph):
        raise TypeError("graph must be PreparedResidualGraph.")
    policy_ = LeastSquaresRoutePolicy() if policy is None else policy
    precision_ = NonlinearPrecisionPolicy() if precision is None else precision
    offsets = []
    offset = 0
    for index, size in enumerate(graph.parameter_sizes.tolist()):
        if graph.graph.parameter_blocks[index].constant:
            offsets.append(None)
            continue
        offsets.append(jnp.arange(offset, offset + int(size), dtype=jnp.int32))
        offset += int(size)
    groups = tuple(block.elimination_group for block in graph.graph.parameter_blocks)
    minimum_group = min(
        group
        for index, group in enumerate(groups)
        if not graph.graph.parameter_blocks[index].constant
    )
    eliminated_values: list[Array] = []
    retained_values: list[Array] = []
    for block_offsets, group in zip(offsets, groups, strict=True):
        if block_offsets is None:
            continue
        if group == minimum_group:
            eliminated_values.append(block_offsets)
        else:
            retained_values.append(block_offsets)
    if not eliminated_values or not retained_values:
        raise ValueError(
            "Schur planning requires nonempty eliminated and retained groups."
        )
    eliminated = jnp.concatenate(eliminated_values)
    retained = jnp.concatenate(retained_values)
    tolerance, rank, materialization = _policies(policy_)
    dtype = jnp.dtype(precision_.accumulation_dtype or graph.coordinate_dtype)
    entries = eliminated.size**2
    direct = (
        eliminated.size <= policy_.dense_dimension
        and entries * dtype.itemsize <= policy_.dense_max_bytes
    )
    route: Literal["schur", "block-fgmres"] = "schur" if direct else "block-fgmres"
    pivot = precision_.bind_linear(
        LinearSolvePolicy(
            DenseQR() if direct else GeneralizedLSMR(),
            tolerance=tolerance,
            rank=RankPolicy(relative_cutoff=rank.relative_cutoff, require_full_rank=True)
            if direct
            else RankPolicy(),
            materialization=materialization,
        )
    )
    n = retained.size if direct else offset
    restart = min(20, n, policy_.iterative_steps)
    outer = precision_.bind_linear(
        LinearSolvePolicy(
            GMRES(restart=restart) if direct else FGMRES(restart=restart),
            tolerance=tolerance,
            materialization=materialization,
        )
    )
    # Stored Krylov bases, Hessenberg, rotation data, pivot factor, and live action vectors.
    scratch = dtype.itemsize * (
        (2 * restart + 14) * n
        + (restart + 1) * (restart + 4)
        + 12 * offset
        + (4 * entries if direct else 12 * eliminated.size)
    )
    materialization.require_workspace(scratch)
    plan_id = canonical_fingerprint(
        {
            "kind": "schur-complement",
            "graph": graph.graph_id,
            "eliminated": eliminated.tolist(),
            "retained": retained.tolist(),
            "route": route,
            "coordinate_dtype": dtype.name,
            "precision": precision_.policy_id,
            "pivot": _policy_configuration(pivot),
            "outer": _policy_configuration(outer),
        }
    )
    return SchurComplementPlan(
        eliminated,
        retained,
        plan_id=plan_id,
        dimension=offset,
        route=route,
        pivot_policy=pivot,
        outer_policy=outer,
        precision=precision_,
        coordinate_dtype=dtype.name,
        workspace_bytes=scratch,
    )


def solve_schur_system(
    normal_matrix: AbstractLinearOperator,
    gradient: Array,
    plan: SchurComplementPlan,
    /,
) -> SchurSolveResult:
    precision_ = plan.precision
    if not isinstance(normal_matrix, AbstractLinearOperator):
        raise TypeError("normal_matrix must be an AbstractLinearOperator.")
    if (
        normal_matrix.source.size != plan.dimension
        or normal_matrix.target.size != plan.dimension
    ):
        raise ValueError("normal_matrix shape does not match Schur plan.")
    vector = precision_.accumulation(gradient)
    if vector.shape != (plan.dimension,):
        raise ValueError("gradient shape does not match Schur plan.")
    eliminated, retained = plan.eliminated, plan.retained
    dtype = vector.dtype
    if dtype.name != plan.coordinate_dtype:
        raise ValueError(
            "Schur right-hand-side precision does not match the prepared plan."
        )

    def restriction(rows: Array, columns: Array) -> FunctionLinearOperator:
        def action(value: Array) -> Array:
            full = (
                jnp.zeros((plan.dimension,), dtype=dtype)
                .at[columns]
                .set(value, unique_indices=True)
            )
            output = normal_matrix.mv(normal_matrix.source.unflatten(full))
            return normal_matrix.target.flatten(output)[rows].astype(dtype)

        def transpose(value: Array) -> Array:
            full = (
                jnp.zeros((plan.dimension,), dtype=dtype)
                .at[rows]
                .set(value, unique_indices=True)
            )
            output = normal_matrix.transpose_mv(normal_matrix.target.unflatten(full))
            return normal_matrix.source.flatten(output)[columns].astype(dtype)

        return FunctionLinearOperator(
            action,
            source=ArraySpace((columns.size,), dtype=dtype),
            target=ArraySpace((rows.size,), dtype=dtype),
            transpose_action=transpose,
        )

    a = restriction(eliminated, eliminated)
    zero = jnp.zeros((), dtype=jnp.int32)
    tol = plan.outer_policy.tolerance
    if plan.route == "block-fgmres":
        pivot = prepare_linear(LeastSquaresProblem(a), plan.pivot_policy)
        outer = plan.outer_policy.method
        steps = tol.max_steps
        if not isinstance(outer, FGMRES) or steps is None:
            raise ValueError(
                "Iterative pivot requires a bounded full-system FGMRES plan."
            )

        def precondition(
            value: Array, iteration: Array
        ) -> NestedPreconditionerApplication:
            del iteration
            inner = solve_linear(pivot, value[eliminated])
            return NestedPreconditionerApplication(
                value.at[eliminated].set(inner.value),
                inner.diagnostics.iterations,
                inner.status,
            )

        def full(value: Array) -> Array:
            return normal_matrix.target.flatten(
                normal_matrix.mv(normal_matrix.source.unflatten(value))
            ).astype(dtype)

        solution, aux, _ = _fgmres_raw(
            full,
            -vector,
            jnp.zeros_like(vector),
            jnp.vdot,
            precondition,
            steps,
            outer.restart,
            outer.stagnation_iterations,
            jnp.asarray(tol.relative, vector.real.dtype),
            jnp.asarray(tol.absolute, vector.real.dtype),
            orthogonalization=outer.orthogonalization,
            basis_dtype=None
            if plan.outer_policy.precision is None
            else plan.outer_policy.precision.krylov_dtype,
        )
        iterations, residual, _, _, breakdown, _, nested_iterations, nested_status = aux
        threshold = tol.absolute + tol.relative * jnp.linalg.norm(vector)
        status = jnp.select(
            [
                nested_status != 0,
                ~jnp.isfinite(residual),
                residual <= threshold,
                breakdown == int(KrylovBreakdownStatus.STAGNATION),
                breakdown == int(KrylovBreakdownStatus.NEAR_BREAKDOWN),
                iterations >= steps,
            ],
            [
                nested_status,
                int(LinearSolveStatus.NONFINITE_OUTPUT),
                int(LinearSolveStatus.SUCCESS),
                int(LinearSolveStatus.STAGNATION),
                int(LinearSolveStatus.BREAKDOWN),
                int(LinearSolveStatus.MAXIMUM_STEPS_REACHED),
            ],
            default=int(LinearSolveStatus.RESIDUAL_TOO_LARGE),
        ).astype(jnp.int32)
        return SchurSolveResult(
            precision_.direction(solution),
            status,
            residual,
            zero,
            zero,
            iterations,
            zero,
            zero,
            iterations,
            nested_iterations,
            nested_status,
        )

    inverse = LinearSolvePreconditioner(
        DenseLinearOperator(materialize(a, plan.pivot_policy.materialization)),
        plan.pivot_policy,
    )
    projected = solve_linear(inverse.prepared, vector[eliminated])
    b, lower, c = (
        restriction(eliminated, retained),
        restriction(retained, eliminated),
        restriction(retained, retained),
    )
    reduced = SchurComplementLinearOperator(c, lower, inverse, b)
    reduced_rhs = lower.mv(projected.value) - vector[retained]
    retained_solve = solve_linear(
        LinearSystem(reduced), reduced_rhs, policy=plan.outer_policy
    )
    back = solve_linear(
        inverse.prepared, -(vector[eliminated] + b.mv(retained_solve.value))
    )
    result = (
        jnp.zeros_like(vector)
        .at[eliminated]
        .set(back.value)
        .at[retained]
        .set(retained_solve.value)
    )
    residual = jnp.linalg.norm(
        normal_matrix.target.flatten(
            normal_matrix.mv(normal_matrix.source.unflatten(result))
        )
        + vector
    )
    threshold = tol.absolute + tol.relative * jnp.linalg.norm(vector)
    status = jnp.select(
        [
            ~projected.successful,
            ~retained_solve.successful,
            ~back.successful,
            ~jnp.isfinite(residual),
            residual > threshold,
        ],
        [
            projected.status,
            retained_solve.status,
            back.status,
            int(LinearSolveStatus.NONFINITE_OUTPUT),
            int(LinearSolveStatus.RESIDUAL_TOO_LARGE),
        ],
        default=int(LinearSolveStatus.SUCCESS),
    ).astype(jnp.int32)
    return SchurSolveResult(
        precision_.direction(result),
        status,
        residual,
        zero + 1,
        projected.diagnostics.iterations,
        retained_solve.diagnostics.iterations,
        zero + 1,
        back.diagnostics.iterations,
        retained_solve.diagnostics.matvec_count,
        zero,
        zero,
    )


__all__ = [
    "LeastSquaresRoute",
    "LeastSquaresRoutePlan",
    "LeastSquaresRoutePolicy",
    "SchurComplementPlan",
    "SchurSolveResult",
    "plan_least_squares_route",
    "prepare_schur_plan",
    "solve_schur_system",
]
