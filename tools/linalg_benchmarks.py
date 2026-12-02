#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr

import phydrax as phx
from benchmarks._runtime import capture_environment, measure_repeated, synchronize


def _measure(
    operation: Callable[[], Any], /, *, repeats: int
) -> tuple[Any, float, float]:
    result, distribution = measure_repeated(
        operation,
        warmup=1,
        repeats=repeats,
    )
    values = 1_000.0 * jnp.asarray(distribution.samples_seconds)
    return result, float(jnp.mean(values)), float(jnp.std(values))


def run_benchmarks(
    *,
    dense_size: int,
    right_hand_sides: int,
    iterative_size: int,
    repeats: int,
    seed: int,
) -> dict[str, Any]:
    """Benchmark direct, prepared, matrix-free, and sparse-derivative solve paths."""
    properties, dense_record, dense_difference, dense_residual = _measure_dense_solve(
        dense_size, right_hand_sides, repeats, seed
    )

    def stencil(vector: Any) -> Any:
        padded = jnp.pad(vector, (1, 1))
        return 4.0 * vector - padded[:-2] - padded[2:]

    matrix_free_record, iterative_result = _measure_matrix_free_solve(
        iterative_size, repeats, stencil, properties
    )

    sparse_space = phx.linalg.ArraySpace((iterative_size,), dtype=jnp.float64)
    sparse_target = phx.linalg.ArraySpace((iterative_size - 1,), dtype=jnp.float64)

    def residual(values: Any, _: Any) -> Any:
        return (values[1:] - values[:-1]) ** 2

    point = jnp.linspace(0.0, 1.0, iterative_size)
    direction = jnp.linspace(1.0, 2.0, iterative_size)
    residual_rows = jnp.repeat(jnp.arange(iterative_size - 1), 2)
    residual_cols = jnp.stack(
        (jnp.arange(iterative_size - 1), jnp.arange(1, iterative_size)),
        axis=1,
    ).reshape((-1,))
    jacobian_pattern = phx.sparse.SparsePattern.from_coo(
        residual_rows,
        residual_cols,
        (iterative_size - 1, iterative_size),
        origin="structural",
    )

    native_jacobian, jacobian_record, jacobian_maximum_difference = (
        _measure_sparse_jacobian(
            residual,
            sparse_space,
            sparse_target,
            point,
            direction,
            jacobian_pattern,
            repeats,
        )
    )

    def energy(values: Any, _: Any) -> Any:
        return jnp.sum((values[1:] - values[:-1]) ** 2) + jnp.sum(values**2)

    native_hessian, hessian_record, hessian_maximum_difference = _measure_sparse_hessian(
        energy, sparse_space, point, direction, properties, iterative_size, repeats
    )
    (
        sparse_solve_record,
        block_record,
        sparse_solve_result,
        block_result,
        sparse_solve_residual,
        block_residual,
        block_difference,
    ) = _measure_sparse_hessian_solves(
        native_hessian, point, sparse_space, iterative_size, repeats
    )
    assembly_record, assembly_difference = _measure_sparse_assembly(
        native_jacobian, point, direction, iterative_size, repeats
    )
    kronecker_record, structured_result, kronecker_difference, kronecker_residual = (
        _measure_kronecker_sum(iterative_size, repeats, properties)
    )
    sparse_maximum_difference = jnp.maximum(
        jacobian_maximum_difference,
        hessian_maximum_difference,
    )
    sparse_result = {
        "jacobian": jacobian_record(),
        "hessian": hessian_record(),
        "solve": sparse_solve_record(),
    }
    block_result_summary = block_record()
    assembly_result = assembly_record()
    kronecker_result = kronecker_record()
    maximum_dense_difference = dense_difference()
    return {
        "configuration": {
            "dense_size": dense_size,
            "right_hand_sides": right_hand_sides,
            "iterative_size": iterative_size,
            "repeats": repeats,
            "seed": seed,
        },
        "environment": capture_environment().to_dict(),
        "dense": dense_record(maximum_dense_difference),
        "matrix_free": matrix_free_record(),
        "sparse_derivatives": sparse_result,
        "block_jacobi": block_result_summary,
        "sparse_assembly": assembly_result,
        "kronecker_sum": kronecker_result,
        "passed": bool(
            maximum_dense_difference < 1e-10
            and dense_residual < 1e-10
            and iterative_result.successful
            and sparse_maximum_difference < 1e-10
            and sparse_solve_result.successful
            and sparse_solve_residual < 1e-8
            and block_result.successful
            and block_residual < 1e-8
            and block_difference < 1e-8
            and assembly_difference < 1e-10
            and structured_result.successful
            and kronecker_difference < 1e-10
            and kronecker_residual < 1e-10
        ),
    }


type _BenchRecord = Callable[[], dict[str, Any]]


def _measure_dense_solve(
    dense_size: int,
    right_hand_sides: int,
    repeats: int,
    seed: int,
) -> tuple[
    phx.linalg.OperatorProperties,
    Callable[[jax.Array], dict[str, Any]],
    Callable[[], jax.Array],
    jax.Array,
]:
    key = jr.key(seed)
    dense_key, rhs_key = jr.split(key)
    raw = jr.normal(dense_key, (dense_size, dense_size), dtype=jnp.float64)
    matrix = raw @ raw.T + dense_size * jnp.eye(dense_size)
    rhs = jr.normal(
        rhs_key,
        (dense_size, right_hand_sides),
        dtype=jnp.float64,
    )
    properties = phx.linalg.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
            "positive_semidefinite": "construction",
        },
    )
    operator = phx.linalg.DenseLinearOperator(matrix, properties=properties)
    problem = phx.linalg.LinearSystem(operator)
    policy = phx.linalg.LinearSolvePolicy(phx.linalg.DenseCholesky())

    direct = jax.jit(jnp.linalg.solve)
    direct_value, direct_ms, direct_std = _measure(
        lambda: direct(matrix, rhs),
        repeats=repeats,
    )
    cold = jax.jit(
        lambda coefficients, targets: (
            phx.linalg.solve(
                phx.linalg.LinearSystem(
                    phx.linalg.DenseLinearOperator(
                        coefficients,
                        properties=properties,
                    )
                ),
                targets,
                policy=policy,
            ).value
        )
    )
    cold_started = time.perf_counter()
    cold_value = cold(matrix, rhs)
    synchronize(cold_value)
    cold_ms = 1e3 * (time.perf_counter() - cold_started)
    prepare_started = time.perf_counter()
    prepared = phx.linalg.prepare(problem, policy)
    synchronize(prepared)
    prepare_ms = 1e3 * (time.perf_counter() - prepare_started)
    reuse = jax.jit(lambda targets: phx.linalg.solve(prepared, targets).value)
    prepared_value, prepared_ms, prepared_std = _measure(
        lambda: reuse(rhs),
        repeats=repeats,
    )
    dense_residual = jnp.linalg.norm(matrix @ prepared_value - rhs) / jnp.linalg.norm(rhs)

    def difference() -> jax.Array:
        return jnp.max(
            jnp.abs(jnp.stack((direct_value - cold_value, direct_value - prepared_value)))
        )

    def record(maximum_dense_difference: jax.Array) -> dict[str, Any]:
        return {
            "direct_jax_mean_ms": direct_ms,
            "direct_jax_standard_deviation_ms": direct_std,
            "phydrax_cold_compile_and_execute_ms": cold_ms,
            "prepare_ms": prepare_ms,
            "prepared_reuse_mean_ms": prepared_ms,
            "prepared_reuse_standard_deviation_ms": prepared_std,
            "maximum_value_difference": float(maximum_dense_difference),
            "relative_residual": float(dense_residual),
        }

    return properties, record, difference, dense_residual


def _measure_matrix_free_solve(
    iterative_size: int,
    repeats: int,
    stencil: Callable[[jax.Array], jax.Array],
    properties: phx.linalg.OperatorProperties,
) -> tuple[_BenchRecord, phx.linalg.LinearSolveResult]:
    iterative_space = phx.linalg.ArraySpace((iterative_size,), dtype=jnp.float64)
    iterative_operator = phx.linalg.FunctionLinearOperator(
        stencil,
        source=iterative_space,
        target=iterative_space,
        transpose_action=stencil,
        properties=properties,
    )
    iterative_problem = phx.linalg.LinearSystem(iterative_operator)
    iterative_policy = phx.linalg.LinearSolvePolicy(
        phx.linalg.ConjugateGradient(),
        tolerance=phx.linalg.TolerancePolicy(
            relative=1e-9,
            absolute=1e-11,
            max_steps=100,
        ),
        preconditioning=phx.linalg.PreconditioningPolicy(
            phx.linalg.DiagonalPreconditioner(
                jnp.full((iterative_size,), 4.0),
                space=iterative_space,
            )
        ),
    )
    iterative_prepared = phx.linalg.prepare(iterative_problem, iterative_policy)
    iterative_rhs = jnp.linspace(-1.0, 1.0, iterative_size)
    iterative_solve = jax.jit(
        lambda targets: phx.linalg.solve(iterative_prepared, targets)
    )
    iterative_result, iterative_ms, iterative_std = _measure(
        lambda: iterative_solve(iterative_rhs),
        repeats=repeats,
    )

    def record() -> dict[str, Any]:
        return {
            "dimension": iterative_size,
            "mean_ms": iterative_ms,
            "standard_deviation_ms": iterative_std,
            "iterations": int(iterative_result.diagnostics.iterations),
            "matvec_count": int(iterative_result.diagnostics.matvec_count),
            "adjoint_matvec_count": int(
                iterative_result.diagnostics.adjoint_matvec_count
            ),
            "relative_residual": float(iterative_result.diagnostics.relative_residual),
            "status": int(iterative_result.status),
        }

    return record, iterative_result


def _measure_sparse_jacobian(
    residual: Callable[[jax.Array, Any], jax.Array],
    sparse_space: phx.linalg.ArraySpace,
    sparse_target: phx.linalg.ArraySpace,
    point: jax.Array,
    direction: jax.Array,
    jacobian_pattern: phx.sparse.SparsePattern,
    repeats: int,
) -> tuple[phx.sparse.SparseDerivativePlan, _BenchRecord, jax.Array]:
    dense_jacobian_evaluate = jax.jit(lambda values: jax.jacfwd(residual)(values, None))
    dense_jacobian, dense_jacobian_ms, dense_jacobian_std = _measure(
        lambda: dense_jacobian_evaluate(point),
        repeats=repeats,
    )

    compile_started = time.perf_counter()
    native_jacobian = phx.sparse.compile_sparse_jacobian(
        residual,
        point,
        source=sparse_space,
        target=sparse_target,
        structure=jacobian_pattern,
        compiler="native",
    )
    synchronize(native_jacobian)
    native_jacobian_compile_ms = 1e3 * (time.perf_counter() - compile_started)

    compile_started = time.perf_counter()
    structural_jacobian = phx.sparse.compile_sparse_jacobian(
        residual,
        point,
        source=sparse_space,
        target=sparse_target,
        compiler="auto",
    )
    synchronize(structural_jacobian)
    structural_jacobian_compile_ms = 1e3 * (time.perf_counter() - compile_started)

    native_jacobian_evaluate = jax.jit(
        lambda values: native_jacobian.coefficients(values)
    )
    native_coefficients, native_jacobian_ms, native_jacobian_std = _measure(
        lambda: native_jacobian_evaluate(point),
        repeats=repeats,
    )
    structural_jacobian_evaluate = jax.jit(
        lambda values: structural_jacobian.coefficients(values)
    )
    structural_coefficients, structural_jacobian_ms, structural_jacobian_std = _measure(
        lambda: structural_jacobian_evaluate(point),
        repeats=repeats,
    )
    native_jacobian_action = jax.jit(
        lambda values, vector: native_jacobian.operator(values).mv(vector)
    )
    native_action, native_action_ms, native_action_std = _measure(
        lambda: native_jacobian_action(point, direction),
        repeats=repeats,
    )
    structural_jacobian_action = jax.jit(
        lambda values, vector: structural_jacobian.operator(values).mv(vector)
    )
    structural_action, structural_action_ms, structural_action_std = _measure(
        lambda: structural_jacobian_action(point, direction),
        repeats=repeats,
    )
    dense_pattern_coefficients = dense_jacobian[
        jacobian_pattern.rows, jacobian_pattern.cols
    ]
    dense_action = dense_jacobian @ direction
    jacobian_maximum_difference = jnp.max(
        jnp.abs(
            jnp.concatenate(
                (
                    native_coefficients - dense_pattern_coefficients,
                    structural_coefficients - dense_pattern_coefficients,
                    native_action - dense_action,
                    structural_action - dense_action,
                )
            )
        )
    )

    def record() -> dict[str, Any]:
        return {
            "shape": list(jacobian_pattern.shape),
            "nnz": jacobian_pattern.nnz,
            "dense_jax_evaluation_mean_ms": dense_jacobian_ms,
            "dense_jax_evaluation_standard_deviation_ms": dense_jacobian_std,
            "native_compile_ms": native_jacobian_compile_ms,
            "native_num_colors": native_jacobian.num_colors,
            "native_evaluation_mean_ms": native_jacobian_ms,
            "native_evaluation_standard_deviation_ms": native_jacobian_std,
            "native_action_mean_ms": native_action_ms,
            "native_action_standard_deviation_ms": native_action_std,
            "structural_compile_ms": structural_jacobian_compile_ms,
            "structural_num_colors": structural_jacobian.num_colors,
            "structural_evaluation_mean_ms": structural_jacobian_ms,
            "structural_evaluation_standard_deviation_ms": structural_jacobian_std,
            "structural_action_mean_ms": structural_action_ms,
            "structural_action_standard_deviation_ms": structural_action_std,
            "maximum_value_difference": float(jacobian_maximum_difference),
        }

    return native_jacobian, record, jacobian_maximum_difference


def _measure_sparse_hessian(
    energy: Callable[[jax.Array, Any], jax.Array],
    sparse_space: phx.linalg.ArraySpace,
    point: jax.Array,
    direction: jax.Array,
    properties: phx.linalg.OperatorProperties,
    iterative_size: int,
    repeats: int,
) -> tuple[phx.sparse.SparseDerivativePlan, _BenchRecord, jax.Array]:
    coordinates = jnp.arange(iterative_size)
    hessian_pattern = phx.sparse.SparsePattern.from_coo(
        jnp.concatenate((coordinates, coordinates[:-1], coordinates[1:])),
        jnp.concatenate((coordinates, coordinates[1:], coordinates[:-1])),
        (iterative_size, iterative_size),
        symmetric=True,
        origin="structural",
    )
    compile_started = time.perf_counter()
    native_hessian = phx.sparse.compile_sparse_hessian(
        energy,
        point,
        space=sparse_space,
        contract=phx.sparse.SparseHessianContract("riesz"),
        structure=hessian_pattern,
        compiler="native",
        properties=properties,
    )
    synchronize(native_hessian)
    native_hessian_compile_ms = 1e3 * (time.perf_counter() - compile_started)

    compile_started = time.perf_counter()
    structural_hessian = phx.sparse.compile_sparse_hessian(
        energy,
        point,
        space=sparse_space,
        contract=phx.sparse.SparseHessianContract("riesz"),
        structure=hessian_pattern,
        compiler="auto",
        properties=properties,
    )
    synchronize(structural_hessian)
    structural_hessian_compile_ms = 1e3 * (time.perf_counter() - compile_started)

    native_hessian_evaluate = jax.jit(lambda values: native_hessian.coefficients(values))
    native_hessian_coefficients, native_hessian_ms, native_hessian_std = _measure(
        lambda: native_hessian_evaluate(point),
        repeats=repeats,
    )
    structural_hessian_evaluate = jax.jit(
        lambda values: structural_hessian.coefficients(values)
    )
    structural_hessian_coefficients, structural_hessian_ms, structural_hessian_std = (
        _measure(
            lambda: structural_hessian_evaluate(point),
            repeats=repeats,
        )
    )
    native_hessian_action = jax.jit(
        lambda values, vector: native_hessian.operator(values).mv(vector)
    )
    native_hessian_value, native_hessian_action_ms, native_hessian_action_std = _measure(
        lambda: native_hessian_action(point, direction),
        repeats=repeats,
    )
    direct_hessian_action = jax.jit(
        lambda values, vector: jax.jvp(
            jax.grad(lambda current: energy(current, None)),
            (values,),
            (vector,),
        )[1]
    )
    direct_hessian_value, direct_hessian_ms, direct_hessian_std = _measure(
        lambda: direct_hessian_action(point, direction),
        repeats=repeats,
    )
    hessian_maximum_difference = jnp.maximum(
        jnp.max(jnp.abs(native_hessian_coefficients - structural_hessian_coefficients)),
        jnp.max(jnp.abs(native_hessian_value - direct_hessian_value)),
    )

    def record() -> dict[str, Any]:
        return {
            "shape": list(hessian_pattern.shape),
            "nnz": hessian_pattern.nnz,
            "native_compile_ms": native_hessian_compile_ms,
            "native_num_colors": native_hessian.num_colors,
            "native_evaluation_mean_ms": native_hessian_ms,
            "native_evaluation_standard_deviation_ms": native_hessian_std,
            "native_action_mean_ms": native_hessian_action_ms,
            "native_action_standard_deviation_ms": native_hessian_action_std,
            "structural_compile_ms": structural_hessian_compile_ms,
            "structural_num_colors": structural_hessian.num_colors,
            "structural_evaluation_mean_ms": structural_hessian_ms,
            "structural_evaluation_standard_deviation_ms": structural_hessian_std,
            "direct_hvp_mean_ms": direct_hessian_ms,
            "direct_hvp_standard_deviation_ms": direct_hessian_std,
            "maximum_value_difference": float(hessian_maximum_difference),
        }

    return native_hessian, record, hessian_maximum_difference


def _measure_sparse_hessian_solves(
    native_hessian: phx.sparse.SparseDerivativePlan,
    point: jax.Array,
    sparse_space: phx.linalg.ArraySpace,
    iterative_size: int,
    repeats: int,
) -> tuple[
    _BenchRecord,
    _BenchRecord,
    phx.linalg.LinearSolveResult,
    phx.linalg.LinearSolveResult,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    hessian_operator = native_hessian.operator(point)
    hessian_diagonal = jnp.full((iterative_size,), 6.0).at[0].set(4.0).at[-1].set(4.0)
    sparse_policy = phx.linalg.LinearSolvePolicy(
        phx.linalg.ConjugateGradient(),
        tolerance=phx.linalg.TolerancePolicy(
            relative=1e-9,
            absolute=1e-11,
            max_steps=100,
        ),
        preconditioning=phx.linalg.PreconditioningPolicy(
            phx.linalg.DiagonalPreconditioner(
                hessian_diagonal,
                space=sparse_space,
            )
        ),
    )
    sparse_rhs = jnp.linspace(-1.0, 1.0, iterative_size)
    sparse_solve = jax.jit(
        lambda targets: phx.linalg.solve(
            phx.linalg.LinearSystem(hessian_operator),
            targets,
            policy=sparse_policy,
        )
    )
    sparse_solve_result, sparse_solve_ms, sparse_solve_std = _measure(
        lambda: sparse_solve(sparse_rhs),
        repeats=repeats,
    )
    sparse_solve_residual = jnp.linalg.norm(
        hessian_operator.mv(sparse_solve_result.value) - sparse_rhs
    ) / jnp.linalg.norm(sparse_rhs)

    block_size = next(size for size in (4, 3, 2, 1) if iterative_size % size == 0)
    block_policy = phx.linalg.LinearSolvePolicy(
        phx.linalg.PCG(),
        tolerance=phx.linalg.TolerancePolicy(
            relative=1e-9,
            absolute=1e-11,
            max_steps=100,
        ),
        differentiation=phx.linalg.DifferentiationPolicy("none"),
        preconditioning=phx.linalg.PreconditioningPolicy(
            phx.linalg.BlockJacobiPreconditionerBuilder(block_size)
        ),
    )
    block_prepare_started = time.perf_counter()
    block_prepared = phx.linalg.prepare(
        phx.linalg.LinearSystem(hessian_operator),
        block_policy,
    )
    synchronize(block_prepared)
    block_prepare_ms = 1e3 * (time.perf_counter() - block_prepare_started)
    block_solve = jax.jit(lambda targets: phx.linalg.solve(block_prepared, targets))
    block_result, block_ms, block_std = _measure(
        lambda: block_solve(sparse_rhs),
        repeats=repeats,
    )
    block_residual = jnp.linalg.norm(
        hessian_operator.mv(block_result.value) - sparse_rhs
    ) / jnp.linalg.norm(sparse_rhs)
    block_difference = jnp.max(jnp.abs(block_result.value - sparse_solve_result.value))

    def diagonal_record() -> dict[str, Any]:
        return {
            "mean_ms": sparse_solve_ms,
            "standard_deviation_ms": sparse_solve_std,
            "iterations": int(sparse_solve_result.diagnostics.iterations),
            "matvec_count": int(sparse_solve_result.diagnostics.matvec_count),
            "adjoint_matvec_count": int(
                sparse_solve_result.diagnostics.adjoint_matvec_count
            ),
            "relative_residual": float(sparse_solve_residual),
            "status": int(sparse_solve_result.status),
        }

    def block_record() -> dict[str, Any]:
        return {
            "block_size": block_size,
            "prepare_ms": block_prepare_ms,
            "mean_ms": block_ms,
            "standard_deviation_ms": block_std,
            "iterations": int(block_result.diagnostics.iterations),
            "matvec_count": int(block_result.diagnostics.matvec_count),
            "relative_residual": float(block_residual),
            "maximum_difference_from_diagonal_preconditioner": float(block_difference),
            "status": int(block_result.status),
        }

    return (
        diagonal_record,
        block_record,
        sparse_solve_result,
        block_result,
        sparse_solve_residual,
        block_residual,
        block_difference,
    )


def _measure_sparse_assembly(
    native_jacobian: phx.sparse.SparseDerivativePlan,
    point: jax.Array,
    direction: jax.Array,
    iterative_size: int,
    repeats: int,
) -> tuple[_BenchRecord, jax.Array]:
    jacobian_operator = native_jacobian.operator(point)
    normal_diagonal = phx.linalg.DiagonalLinearOperator(
        jnp.ones((iterative_size,), dtype=jnp.float64)
    )
    normal_operator = (
        phx.linalg.adjoint(jacobian_operator) @ jacobian_operator + normal_diagonal
    )
    assembly_started = time.perf_counter()
    assembly_plan = phx.linalg.plan_sparse_assembly(normal_operator)
    sparse_assembly_plan_ms = 1e3 * (time.perf_counter() - assembly_started)
    assembly_started = time.perf_counter()
    prepared_assembly = phx.linalg.prepare_sparse_assembly(
        assembly_plan,
        normal_operator,
    )
    synchronize(prepared_assembly)
    sparse_assembly_prepare_ms = 1e3 * (time.perf_counter() - assembly_started)
    changed_jacobian = native_jacobian.operator(point + 0.01)
    changed_normal = (
        phx.linalg.adjoint(changed_jacobian) @ changed_jacobian + normal_diagonal
    )
    assembly_started = time.perf_counter()
    refreshed_assembly = phx.linalg.refresh_sparse_assembly(
        prepared_assembly,
        changed_normal,
    )
    synchronize(refreshed_assembly)
    sparse_assembly_refresh_ms = 1e3 * (time.perf_counter() - assembly_started)
    assembled_action = jax.jit(lambda vector: prepared_assembly.operator.mv(vector))
    assembled_value, assembled_ms, assembled_std = _measure(
        lambda: assembled_action(direction),
        repeats=repeats,
    )
    composite_action = jax.jit(lambda vector: normal_operator.mv(vector))
    composite_value, composite_ms, composite_std = _measure(
        lambda: composite_action(direction),
        repeats=repeats,
    )
    assembly_difference = jnp.max(jnp.abs(assembled_value - composite_value))

    def record() -> dict[str, Any]:
        return {
            "shape": list(assembly_plan.shape),
            "nnz": assembly_plan.nnz,
            "plan_ms": sparse_assembly_plan_ms,
            "prepare_ms": sparse_assembly_prepare_ms,
            "refresh_ms": sparse_assembly_refresh_ms,
            "assembled_action_mean_ms": assembled_ms,
            "assembled_action_standard_deviation_ms": assembled_std,
            "composite_action_mean_ms": composite_ms,
            "composite_action_standard_deviation_ms": composite_std,
            "maximum_action_difference": float(assembly_difference),
            "output_bytes": assembly_plan.cost.output_bytes,
            "recipe_bytes": assembly_plan.cost.recipe_bytes,
        }

    return record, assembly_difference


def _measure_kronecker_sum(
    iterative_size: int,
    repeats: int,
    properties: phx.linalg.OperatorProperties,
) -> tuple[_BenchRecord, phx.linalg.LinearSolveResult, jax.Array, jax.Array]:
    factor_size = max(2, min(16, int(iterative_size**0.5)))
    factor_matrix = (
        4.0 * jnp.eye(factor_size, dtype=jnp.float64)
        - jnp.eye(factor_size, k=1, dtype=jnp.float64)
        - jnp.eye(factor_size, k=-1, dtype=jnp.float64)
    )
    factor = phx.linalg.DenseLinearOperator(
        factor_matrix,
        properties=properties,
    )
    kronecker_sum = phx.linalg.KroneckerSumLinearOperator((factor, factor))
    kronecker_rhs = jnp.linspace(
        -1.0,
        1.0,
        factor_size * factor_size,
        dtype=jnp.float64,
    ).reshape((factor_size, factor_size))
    structured_policy = phx.linalg.LinearSolvePolicy(phx.linalg.StructuredDirect())
    structured_prepare_started = time.perf_counter()
    structured_prepared = phx.linalg.prepare(
        phx.linalg.LinearSystem(kronecker_sum),
        structured_policy,
    )
    synchronize(structured_prepared)
    structured_prepare_ms = 1e3 * (time.perf_counter() - structured_prepare_started)
    structured_solve = jax.jit(
        lambda targets: phx.linalg.solve(structured_prepared, targets)
    )
    structured_result, structured_ms, structured_std = _measure(
        lambda: structured_solve(kronecker_rhs),
        repeats=repeats,
    )
    dense_kronecker = phx.linalg.materialize(
        kronecker_sum,
        phx.linalg.MaterializationPolicy(
            max_entries=factor_size**4,
            max_bytes=factor_size**4 * jnp.dtype(jnp.float64).itemsize,
        ),
    )
    dense_kronecker_solve = jax.jit(
        lambda targets: jnp.linalg.solve(
            dense_kronecker,
            targets.reshape((-1,)),
        ).reshape(targets.shape)
    )
    dense_kronecker_value, dense_kronecker_ms, dense_kronecker_std = _measure(
        lambda: dense_kronecker_solve(kronecker_rhs),
        repeats=repeats,
    )
    kronecker_difference = jnp.max(
        jnp.abs(structured_result.value - dense_kronecker_value)
    )
    kronecker_residual = jnp.linalg.norm(
        kronecker_sum.mv(structured_result.value) - kronecker_rhs
    ) / jnp.linalg.norm(kronecker_rhs)
    kronecker_action_cost = phx.linalg.estimate_operator_action_cost(kronecker_sum)

    def record() -> dict[str, Any]:
        return {
            "factor_size": factor_size,
            "dimension": factor_size * factor_size,
            "structured_prepare_ms": structured_prepare_ms,
            "structured_solve_mean_ms": structured_ms,
            "structured_solve_standard_deviation_ms": structured_std,
            "dense_jax_mean_ms": dense_kronecker_ms,
            "dense_jax_standard_deviation_ms": dense_kronecker_std,
            "maximum_value_difference": float(kronecker_difference),
            "relative_residual": float(kronecker_residual),
            "status": int(structured_result.status),
            "resident_operator_bytes": kronecker_action_cost.storage_bytes,
            "action_workspace_bytes_per_rhs": (
                kronecker_action_cost.apply_workspace_bytes_per_rhs
            ),
        }

    return record, structured_result, kronecker_difference, kronecker_residual


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark the shared Phydrax linear algebra runtime."
    )
    parser.add_argument("--dense-size", type=int, default=128)
    parser.add_argument("--right-hand-sides", type=int, default=16)
    parser.add_argument("--iterative-size", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if (
        min(
            args.dense_size,
            args.right_hand_sides,
            args.iterative_size,
            args.repeats,
        )
        <= 0
    ):
        parser.error("all benchmark sizes and repeats must be positive")
    if args.iterative_size < 2:
        parser.error("iterative-size must be at least two")
    print(
        json.dumps(
            run_benchmarks(
                dense_size=args.dense_size,
                right_hand_sides=args.right_hand_sides,
                iterative_size=args.iterative_size,
                repeats=args.repeats,
                seed=args.seed,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
