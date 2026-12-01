#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import numpy as np

import phydrax as phx
from benchmarks._runtime import capture_environment, measure_repeated, synchronize


la = phx.linalg
eig = la.eigen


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


def _prepare(operation: Callable[[], Any], /) -> tuple[Any, float]:
    started = time.perf_counter()
    result = operation()
    synchronize(result)
    return result, 1e3 * (time.perf_counter() - started)


def _properties() -> la.OperatorProperties:
    return la.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={
            "self_adjoint": "construction",
            "positive_definite": "construction",
        },
    )


def _base_problem(size: int, key: jax.Array, /) -> tuple[jax.Array, Any, jax.Array]:
    diagonal = jnp.linspace(2.5, 4.0, size, dtype=jnp.float64)
    matrix = (
        jnp.diag(diagonal)
        - 0.35 * jnp.eye(size, k=1, dtype=jnp.float64)
        - 0.35 * jnp.eye(size, k=-1, dtype=jnp.float64)
    )
    operator = la.DenseLinearOperator(
        matrix,
        properties=_properties(),
        operator_id=f"advanced-benchmark-spd-{size}",
    )
    rhs = jr.normal(key, (size,), dtype=jnp.float64)
    return matrix, operator, rhs


def _krylov_reuse_benchmark(
    matrix: jax.Array,
    operator: Any,
    rhs: jax.Array,
    /,
    *,
    repeats: int,
) -> tuple[dict[str, Any], bool]:
    size = matrix.shape[0]
    projection_policy = la.KrylovProjectionPolicy(
        "lanczos",
        max_dimension=size,
    )
    projection, preparation_ms = _prepare(
        lambda: la.prepare_krylov_projection(operator, rhs, projection_policy)
    )
    action_policy = la.MatrixFunctionPolicy(
        "lanczos",
        max_dimension=size,
        error_tolerance=1e-11,
    )
    reused_action = jax.jit(
        lambda: la.matrix_exponential_action(
            operator,
            rhs,
            0.1,
            policy=action_policy,
            decomposition=projection,
        )
    )
    fresh_action = jax.jit(
        lambda: la.matrix_exponential_action(
            operator,
            rhs,
            0.1,
            policy=action_policy,
        )
    )
    reused, reused_ms, reused_std = _measure(reused_action, repeats=repeats)
    fresh, fresh_ms, fresh_std = _measure(fresh_action, repeats=repeats)
    reference = jsp.linalg.expm(0.1 * matrix) @ rhs
    error = float(jnp.max(jnp.abs(reused.value - reference)))
    agreement = float(jnp.max(jnp.abs(reused.value - fresh.value)))
    passed = bool(reused.successful) and error < 1e-8 and agreement < 1e-10
    return {
        "dimension": size,
        "preparation_ms": preparation_ms,
        "projection_matvec_count": int(projection.decomposition.matvec_count),
        "reused_action_ms": reused_ms,
        "reused_action_std_ms": reused_std,
        "fresh_action_ms": fresh_ms,
        "fresh_action_std_ms": fresh_std,
        "speedup_excluding_preparation": fresh_ms / max(reused_ms, 1e-12),
        "maximum_absolute_error": error,
        "fresh_reused_difference": agreement,
        "status": int(reused.status),
        "passed": passed,
    }, passed


def _lanczos_resolvent_benchmark(
    matrix: jax.Array,
    operator: Any,
    initial: jax.Array,
    /,
    *,
    frequency_count: int,
    repeats: int,
) -> tuple[dict[str, Any], bool]:
    size = matrix.shape[0]
    projection_policy = la.KrylovProjectionPolicy(
        "lanczos",
        max_dimension=size,
    )
    projection, preparation_ms = _prepare(
        lambda: la.prepare_krylov_projection(operator, initial, projection_policy)
    )
    real_frequencies = jnp.linspace(1.5, 4.75, frequency_count, dtype=jnp.float64)
    shifts = real_frequencies + 0.25j
    continued_fraction_action = jax.jit(
        lambda: la.lanczos_resolvent_form(projection, shifts)
    )
    continued_fraction, continued_fraction_ms, continued_fraction_std = _measure(
        continued_fraction_action,
        repeats=repeats,
    )

    projected = projection.projected_operator.astype(jnp.complex128)
    identity = jnp.eye(size, dtype=jnp.complex128)
    first_coordinate = identity[0]
    norm_squared = jnp.vdot(initial, initial).real
    projected_dense_action = jax.jit(
        lambda: (
            norm_squared
            * jax.vmap(
                lambda shift: jnp.linalg.solve(
                    shift * identity - projected,
                    first_coordinate,
                )[0]
            )(shifts)
        )
    )
    projected_dense, projected_dense_ms, projected_dense_std = _measure(
        projected_dense_action,
        repeats=repeats,
    )
    dense_matrix = matrix.astype(jnp.complex128)
    dense_initial = initial.astype(jnp.complex128)
    full_dense_action = jax.jit(
        lambda: jax.vmap(
            lambda shift: jnp.vdot(
                dense_initial,
                jnp.linalg.solve(shift * identity - dense_matrix, dense_initial),
            )
        )(shifts)
    )
    full_dense, full_dense_ms, full_dense_std = _measure(
        full_dense_action,
        repeats=repeats,
    )

    absolute_error = float(jnp.max(jnp.abs(continued_fraction.value - full_dense)))
    reference_scale = jnp.maximum(jnp.max(jnp.abs(full_dense)), 1e-30)
    relative_error = float(
        jnp.max(jnp.abs(continued_fraction.value - full_dense)) / reference_scale
    )
    projected_error = float(jnp.max(jnp.abs(continued_fraction.value - projected_dense)))
    status_counts = {
        status.name.lower(): int(jnp.sum(continued_fraction.status == int(status)))
        for status in la.LanczosResolventStatus
    }
    passed = (
        bool(continued_fraction.all_successful)
        and absolute_error < 1e-10
        and projected_error < 1e-10
    )
    return {
        "dimension": size,
        "frequency_count": frequency_count,
        "preparation_ms": preparation_ms,
        "continued_fraction_ms": continued_fraction_ms,
        "continued_fraction_std_ms": continued_fraction_std,
        "projected_dense_solve_ms": projected_dense_ms,
        "projected_dense_solve_std_ms": projected_dense_std,
        "full_dense_solve_ms": full_dense_ms,
        "full_dense_solve_std_ms": full_dense_std,
        "speedup_over_projected_dense": projected_dense_ms
        / max(continued_fraction_ms, 1e-12),
        "maximum_absolute_error": absolute_error,
        "maximum_relative_error": relative_error,
        "projected_dense_difference": projected_error,
        "effective_dimension": int(continued_fraction.diagnostics.effective_dimension),
        "indicator_available_count": int(
            jnp.sum(continued_fraction.diagnostics.indicator_available)
        ),
        "status_counts": status_counts,
        "passed": passed,
    }, passed


def _matrix_continued_fraction_benchmark(
    size: int,
    /,
    *,
    frequency_count: int,
    repeats: int,
) -> tuple[dict[str, Any], bool]:
    block_size = 2 if size < 8 else 4
    block_count = max(2, min(8, size // block_size))
    dimension = block_count * block_size
    diagonal_coordinates = jnp.arange(
        block_count * block_size * block_size,
        dtype=jnp.float64,
    ).reshape((block_count, block_size, block_size))
    diagonal_perturbation = 0.025 * jnp.sin(diagonal_coordinates + 1.0)
    diagonal_blocks = (
        jnp.eye(block_size, dtype=jnp.float64)[None, ...]
        * (
            2.0
            + 0.3 * jnp.arange(block_count, dtype=jnp.float64)[:, None, None]
            + 0.1 * jnp.arange(block_size, dtype=jnp.float64)[None, :, None]
        )
        + diagonal_perturbation
        + jnp.swapaxes(diagonal_perturbation, -1, -2)
    )
    coupling_coordinates = jnp.arange(
        (block_count - 1) * block_size * block_size,
        dtype=jnp.float64,
    ).reshape((block_count - 1, block_size, block_size))
    upper_couplings = 0.08 * jnp.cos(coupling_coordinates + 0.5)
    lower_couplings = jnp.swapaxes(upper_couplings, -1, -2)
    dense_matrix = jnp.zeros((dimension, dimension), dtype=jnp.float64)
    for index in range(block_count):
        start = index * block_size
        dense_matrix = dense_matrix.at[
            start : start + block_size,
            start : start + block_size,
        ].set(diagonal_blocks[index])
        if index < block_count - 1:
            next_start = start + block_size
            dense_matrix = dense_matrix.at[
                start : start + block_size,
                next_start : next_start + block_size,
            ].set(upper_couplings[index])
            dense_matrix = dense_matrix.at[
                next_start : next_start + block_size,
                start : start + block_size,
            ].set(lower_couplings[index])

    shifts = jnp.linspace(1.5, 5.0, frequency_count, dtype=jnp.float64) + 0.25j
    fraction_action = jax.jit(
        lambda: la.matrix_continued_fraction(
            diagonal_blocks,
            upper_couplings,
            shifts,
            lower_couplings=lower_couplings,
        )
    )
    fraction, fraction_ms, fraction_std = _measure(
        fraction_action,
        repeats=repeats,
    )
    dense_complex = dense_matrix.astype(jnp.complex128)
    identity = jnp.eye(dimension, dtype=jnp.complex128)
    right_hand_side = identity[:, :block_size]
    dense_action = jax.jit(
        lambda: jax.vmap(
            lambda shift: jnp.linalg.solve(
                shift * identity - dense_complex,
                right_hand_side,
            )[:block_size]
        )(shifts)
    )
    dense, dense_ms, dense_std = _measure(dense_action, repeats=repeats)
    absolute_error = float(jnp.max(jnp.abs(fraction.value - dense)))
    reference_scale = jnp.maximum(jnp.max(jnp.abs(dense)), 1e-30)
    relative_error = float(jnp.max(jnp.abs(fraction.value - dense)) / reference_scale)
    status_counts = {
        status.name.lower(): int(jnp.sum(fraction.status == int(status)))
        for status in la.MatrixContinuedFractionStatus
    }
    inverse_residual = float(
        jnp.max(fraction.diagnostics.maximum_relative_inverse_residual)
    )
    passed = (
        bool(fraction.all_successful)
        and absolute_error < 1e-10
        and inverse_residual < 1e-10
    )
    return {
        "block_count": block_count,
        "block_size": block_size,
        "dimension": dimension,
        "frequency_count": frequency_count,
        "continued_fraction_ms": fraction_ms,
        "continued_fraction_std_ms": fraction_std,
        "dense_solve_ms": dense_ms,
        "dense_solve_std_ms": dense_std,
        "speedup_over_dense": dense_ms / max(fraction_ms, 1e-12),
        "maximum_absolute_error": absolute_error,
        "maximum_relative_error": relative_error,
        "maximum_relative_inverse_residual": inverse_residual,
        "status_counts": status_counts,
        "passed": passed,
    }, passed


def _shifted_and_rational_benchmark(
    matrix: jax.Array,
    operator: Any,
    rhs: jax.Array,
    /,
    *,
    shift_count: int,
    repeats: int,
) -> tuple[dict[str, Any], bool]:
    size = matrix.shape[0]
    shifts = jnp.linspace(5.0, 8.0, shift_count, dtype=jnp.float64)
    family = la.ShiftedLinearSystemFamily(operator, shifts, family_id="advanced-shifts")
    policy = la.ShiftedSolvePolicy(
        "lanczos",
        max_dimension=size,
        relative_tolerance=1e-11,
        absolute_tolerance=1e-12,
    )
    prepared, preparation_ms = _prepare(
        lambda: la.prepare_shifted_solve(family, rhs, policy)
    )
    shifted_action = jax.jit(lambda: la.solve_shifted(prepared))
    shifted, shifted_ms, shifted_std = _measure(shifted_action, repeats=repeats)
    dense_shifted_action = jax.jit(
        lambda: jax.vmap(
            lambda shift: jnp.linalg.solve(shift * jnp.eye(size) - matrix, rhs)
        )(shifts)
    )
    dense_shifted, dense_shifted_ms, dense_shifted_std = _measure(
        dense_shifted_action, repeats=repeats
    )
    shifted_error = float(jnp.max(jnp.abs(shifted.value - dense_shifted)))

    stream_shifts = -jnp.linspace(0.5, 3.0, shift_count, dtype=jnp.float64)
    stream_family = la.ShiftedLinearSystemFamily(
        operator,
        stream_shifts,
        family_id="advanced-streaming-shifts",
    )
    stream_policy = la.ShiftedSolvePolicy(
        "lanczos",
        execution="streaming",
        differentiation="none",
        orthogonalization="three-term",
        max_dimension=size,
        relative_tolerance=1e-11,
        absolute_tolerance=1e-12,
    )
    stream_prepared, stream_preparation_ms = _prepare(
        lambda: la.prepare_shifted_solve(stream_family, rhs, stream_policy)
    )
    stream_action = jax.jit(lambda: la.solve_shifted(stream_prepared))
    streamed, stream_ms, stream_std = _measure(stream_action, repeats=repeats)
    dense_stream_action = jax.jit(
        lambda: jax.vmap(
            lambda shift: jnp.linalg.solve(shift * jnp.eye(size) - matrix, rhs)
        )(stream_shifts)
    )
    dense_stream, dense_stream_ms, dense_stream_std = _measure(
        dense_stream_action, repeats=repeats
    )
    stream_error = float(jnp.max(jnp.abs(streamed.value - dense_stream)))

    residues = jnp.linspace(0.25, 0.75, shift_count, dtype=jnp.float64)
    rational = la.PartialFractionRationalFunction(
        shifts,
        residues,
        polynomial_coefficients=jnp.asarray([0.1, -0.025], dtype=jnp.float64),
        function_id="advanced-rational",
    )
    rational_policy = la.RationalFunctionPolicy(shifted=policy)
    prepared_rational, rational_preparation_ms = _prepare(
        lambda: la.prepare_rational_function_action(
            operator,
            rhs,
            rational,
            rational_policy,
        )
    )
    rational_action = jax.jit(lambda: la.rational_function_action(prepared_rational))
    rational_result, rational_ms, rational_std = _measure(
        rational_action, repeats=repeats
    )
    dense_rational = (
        0.1 * rhs
        - 0.025 * (matrix @ rhs)
        + jnp.sum(residues[:, None] * dense_shifted, axis=0)
    )
    rational_error = float(jnp.max(jnp.abs(rational_result.value - dense_rational)))

    stream_rational = la.PartialFractionRationalFunction(
        stream_shifts,
        residues,
        polynomial_coefficients=jnp.asarray([0.1, -0.025], dtype=jnp.float64),
        function_id="advanced-streaming-rational",
    )
    stream_rational_policy = la.RationalFunctionPolicy(shifted=stream_policy)
    prepared_stream_rational, stream_rational_preparation_ms = _prepare(
        lambda: la.prepare_rational_function_action(
            operator,
            rhs,
            stream_rational,
            stream_rational_policy,
        )
    )
    stream_rational_action = jax.jit(
        lambda: la.rational_function_action(prepared_stream_rational)
    )
    stream_rational_result, stream_rational_ms, stream_rational_std = _measure(
        stream_rational_action,
        repeats=repeats,
    )
    dense_stream_rational = (
        0.1 * rhs
        - 0.025 * (matrix @ rhs)
        + jnp.sum(residues[:, None] * dense_stream, axis=0)
    )
    stream_rational_error = float(
        jnp.max(jnp.abs(stream_rational_result.value - dense_stream_rational))
    )
    shifted_success = bool(jnp.all(shifted.status == int(la.ShiftedSolveStatus.SUCCESS)))
    streaming_success = bool(
        jnp.all(streamed.status == int(la.ShiftedSolveStatus.SUCCESS))
    )
    rational_success = int(rational_result.status) == int(
        la.RationalFunctionStatus.SUCCESS
    )
    stream_rational_success = int(stream_rational_result.status) == int(
        la.RationalFunctionStatus.SUCCESS
    )
    passed = (
        shifted_success
        and streaming_success
        and rational_success
        and stream_rational_success
        and shifted_error < 1e-8
        and stream_error < 1e-8
        and rational_error < 1e-8
        and stream_rational_error < 1e-8
        and bool(jnp.all(streamed.diagnostics.forward_error_bound_available))
    )
    return {
        "dimension": size,
        "shift_count": shift_count,
        "retained": {
            "preparation_ms": preparation_ms,
            "solve_ms": shifted_ms,
            "solve_std_ms": shifted_std,
            "dense_solve_ms": dense_shifted_ms,
            "dense_solve_std_ms": dense_shifted_std,
            "speedup": dense_shifted_ms / max(shifted_ms, 1e-12),
            "maximum_absolute_error": shifted_error,
            "statuses": [int(value) for value in shifted.status.tolist()],
            "storage_bytes": prepared.plan.cost.total_storage_bytes,
            "workspace_bytes": prepared.plan.cost.workspace_bytes,
            "setup_matvec_count": int(shifted.diagnostics.setup_matvec_count),
            "solve_matvec_count": int(shifted.diagnostics.solve_matvec_count),
        },
        "streaming": {
            "preparation_ms": stream_preparation_ms,
            "solve_ms": stream_ms,
            "solve_std_ms": stream_std,
            "dense_solve_ms": dense_stream_ms,
            "dense_solve_std_ms": dense_stream_std,
            "speedup": dense_stream_ms / max(stream_ms, 1e-12),
            "maximum_absolute_error": stream_error,
            "statuses": [int(value) for value in streamed.status.tolist()],
            "storage_bytes": stream_prepared.plan.cost.total_storage_bytes,
            "workspace_bytes": stream_prepared.plan.cost.workspace_bytes,
            "setup_matvec_count": int(streamed.diagnostics.setup_matvec_count),
            "solve_matvec_count": int(streamed.diagnostics.solve_matvec_count),
            "certification_matvec_count": int(
                streamed.diagnostics.certification_matvec_count
            ),
            "maximum_forward_error_bound": float(
                jnp.max(streamed.diagnostics.forward_error_upper_bound)
            ),
        },
        "rational": {
            "retained_preparation_ms": rational_preparation_ms,
            "retained_action_ms": rational_ms,
            "retained_action_std_ms": rational_std,
            "retained_maximum_absolute_error": rational_error,
            "streaming_preparation_ms": stream_rational_preparation_ms,
            "streaming_action_ms": stream_rational_ms,
            "streaming_action_std_ms": stream_rational_std,
            "streaming_maximum_absolute_error": stream_rational_error,
            "streaming_solve_error_bound": float(
                stream_rational_result.diagnostics.solve_error_upper_bound
            ),
            "streaming_bound_certified": bool(
                stream_rational_result.diagnostics.solve_error_bound_certified
            ),
        },
        "passed": passed,
    }, passed


def _matrix_equation_benchmark(
    size: int,
    /,
    *,
    repeats: int,
) -> tuple[dict[str, Any], bool]:
    diagonal = -jnp.linspace(1.0, 2.0, size, dtype=jnp.float64)
    matrix = jnp.diag(diagonal) + 0.2 * jnp.eye(size, k=1, dtype=jnp.float64)
    right_hand_side = jnp.eye(size, dtype=jnp.float64)
    problem = la.continuous_lyapunov_equation(
        matrix,
        right_hand_side,
        problem_id=f"advanced-lyapunov-{size}",
    )
    policy = la.MatrixEquationPolicy(
        linear=la.LinearSolvePolicy(la.DenseLU()),
    )
    prepared, preparation_ms = _prepare(
        lambda: la.prepare_matrix_equation(problem, policy)
    )
    solve_action = jax.jit(lambda: la.solve_matrix_equation(prepared))
    result, solve_ms, solve_std = _measure(solve_action, repeats=repeats)
    dense_action = jax.jit(
        lambda: jsp.linalg.solve_sylvester(
            matrix,
            matrix.T,
            -right_hand_side,
        )
    )
    dense, dense_ms, dense_std = _measure(dense_action, repeats=repeats)
    error = float(jnp.max(jnp.abs(result.value - dense)))
    passed = int(result.status) == int(la.MatrixEquationStatus.SUCCESS) and error < 1e-9
    return {
        "dimension": size,
        "linearized_dimension": size * size,
        "preparation_ms": preparation_ms,
        "prepared_solve_ms": solve_ms,
        "prepared_solve_std_ms": solve_std,
        "dense_sylvester_ms": dense_ms,
        "dense_sylvester_std_ms": dense_std,
        "maximum_absolute_error": error,
        "relative_residual": float(result.diagnostics.relative_residual),
        "self_adjoint_error": float(result.diagnostics.self_adjoint_error),
        "status": int(result.status),
        "passed": passed,
    }, passed


def _spectral_subspace_benchmark(
    size: int,
    key: jax.Array,
    /,
    *,
    repeats: int,
) -> tuple[dict[str, Any], bool]:
    selected_dimension = size // 2
    eigenvalues = jnp.concatenate(
        (
            -jnp.linspace(2.0, 0.5, selected_dimension, dtype=jnp.float64),
            jnp.linspace(0.75, 2.25, size - selected_dimension, dtype=jnp.float64),
        )
    )
    nonnormal = 0.15 * jnp.triu(
        jr.normal(key, (size, size), dtype=jnp.float64),
        k=1,
    )
    matrix = jnp.diag(eigenvalues) + nonnormal
    problem = eig.SchurEigenproblem(
        la.DenseLinearOperator(matrix, operator_id=f"advanced-subspace-{size}"),
        problem_id=f"advanced-subspace-{size}",
    )
    selection = eig.SpectralSelection.real_below(
        0.0,
        expected_dimension=selected_dimension,
    )
    prepared, preparation_ms = _prepare(
        lambda: eig.prepare_spectral_subspace(problem, selection)
    )
    perturbation = 0.05 * jr.normal(key, (size, size), dtype=jnp.float64)
    derivative_action = jax.jit(
        lambda: eig.spectral_projector_derivative(prepared, perturbation)
    )
    derivative, derivative_ms, derivative_std = _measure(
        derivative_action, repeats=repeats
    )
    step = 1e-5

    def prepared_projector(value: jax.Array) -> jax.Array:
        shifted_problem = eig.SchurEigenproblem(
            la.DenseLinearOperator(
                value,
                operator_id=f"advanced-subspace-{size}",
            ),
            problem_id=f"advanced-subspace-{size}",
        )
        return eig.prepare_spectral_subspace(shifted_problem, selection).projector

    finite_difference = (
        prepared_projector(matrix + step * perturbation)
        - prepared_projector(matrix - step * perturbation)
    ) / (2.0 * step)
    derivative_error = float(jnp.max(jnp.abs(derivative.value - finite_difference)))
    projector_residual = float(
        jnp.linalg.norm(prepared.projector @ prepared.projector - prepared.projector)
    )
    passed = (
        int(prepared.status) == int(eig.SpectralSubspaceStatus.SUCCESS)
        and int(derivative.status) == int(eig.SpectralProjectorDerivativeStatus.SUCCESS)
        and derivative_error < 1e-7
        and projector_residual < 1e-10
    )
    return {
        "dimension": size,
        "selected_dimension": int(prepared.selected_dimension),
        "preparation_ms": preparation_ms,
        "projector_derivative_ms": derivative_ms,
        "projector_derivative_std_ms": derivative_std,
        "projector_norm": float(prepared.diagnostics.projector_norm),
        "sylvester_separation": float(prepared.diagnostics.sylvester_separation),
        "projector_idempotence_residual": projector_residual,
        "derivative_maximum_absolute_error": derivative_error,
        "derivative_commutator_residual": float(
            derivative.diagnostics.commutator_residual_norm
        ),
        "derivative_tangent_residual": float(
            derivative.diagnostics.tangent_residual_norm
        ),
        "status": int(prepared.status),
        "derivative_status": int(derivative.status),
        "passed": passed,
    }, passed


def _low_rank_benchmark(
    size: int,
    key: jax.Array,
    /,
    *,
    repeats: int,
) -> tuple[dict[str, Any], bool]:
    rank = min(4, max(1, size // 4))
    base_matrix = jnp.diag(jnp.linspace(2.0, 4.0, size, dtype=jnp.float64))
    base = la.DenseLinearOperator(
        base_matrix,
        properties=_properties(),
        operator_id=f"advanced-low-rank-base-{size}",
    )
    left_key, right_key, rhs_key = jr.split(key, 3)
    left = 0.1 * jr.normal(left_key, (size, rank), dtype=jnp.float64)
    right = 0.1 * jr.normal(right_key, (size, rank), dtype=jnp.float64)
    core = jnp.diag(jnp.linspace(0.5, 1.0, rank, dtype=jnp.float64))
    operator = la.BasePlusLowRankLinearOperator(
        base,
        left,
        right,
        core,
        operator_id=f"advanced-low-rank-{size}",
    )
    policy = la.LowRankSolvePolicy(
        la.LinearSolvePolicy(la.DenseLU()),
        base_nonsingularity="certified",
    )
    prepared, preparation_ms = _prepare(
        lambda: la.prepare_low_rank_solve(operator, policy)
    )
    rhs = jr.normal(rhs_key, (size,), dtype=jnp.float64)
    solve_action = jax.jit(lambda: la.solve_low_rank(prepared, rhs))
    result, solve_ms, solve_std = _measure(solve_action, repeats=repeats)
    dense_matrix = base_matrix + left @ core @ right.T
    dense_action = jax.jit(lambda: jnp.linalg.solve(dense_matrix, rhs))
    dense, dense_ms, dense_std = _measure(dense_action, repeats=repeats)
    error = float(jnp.max(jnp.abs(result.value - dense)))
    passed = int(result.status) == int(la.LowRankSolveStatus.SUCCESS) and error < 1e-10
    return {
        "dimension": size,
        "rank": rank,
        "preparation_ms": preparation_ms,
        "woodbury_solve_ms": solve_ms,
        "woodbury_solve_std_ms": solve_std,
        "dense_solve_ms": dense_ms,
        "dense_solve_std_ms": dense_std,
        "maximum_absolute_error": error,
        "correction_condition": float(result.diagnostics.correction_condition),
        "status": int(result.status),
        "passed": passed,
    }, passed


def _equilibration_refinement_benchmark(
    size: int,
    /,
    *,
    repeats: int,
) -> tuple[dict[str, Any], bool]:
    scales = jnp.logspace(-6.0, 6.0, size, dtype=jnp.float64)
    matrix = jnp.diag(scales)
    matrix = matrix + 1e-3 * jnp.outer(jnp.sqrt(scales), jnp.sqrt(scales))
    operator = la.DenseLinearOperator(
        matrix,
        properties=_properties(),
        operator_id=f"advanced-equilibration-refinement-{size}",
    )
    problem = la.LinearSystem(
        operator, problem_id=f"advanced-equilibration-refinement-{size}"
    )
    policy = la.LinearSolvePolicy(
        la.IterativeRefinement(
            la.LinearSolvePolicy(la.DenseLU(), failure=la.FailurePolicy("status")),
            equilibration=la.EquilibrationPolicy(
                "symmetric-ruiz",
                diagnose_condition=True,
            ),
        ),
        tolerance=la.TolerancePolicy(relative=1e-10, max_steps=4),
        failure=la.FailurePolicy("status"),
    )
    prepared, preparation_ms = _prepare(lambda: la.prepare(problem, policy))
    rhs = jnp.linspace(-1.0, 1.0, size, dtype=jnp.float64)
    solve_action = jax.jit(lambda: la.solve(prepared, rhs))
    result, solve_ms, solve_std = _measure(solve_action, repeats=repeats)
    matrix_np = np.asarray(matrix, dtype=np.float64)
    rhs_np = np.asarray(rhs, dtype=np.float64)
    reference = np.linalg.solve(matrix_np, rhs_np)
    value_np = np.asarray(result.value, dtype=np.float64)
    relative_error = float(
        np.linalg.norm(value_np - reference) / np.linalg.norm(reference)
    )
    passed = (
        int(result.status) == int(la.LinearSolveStatus.SUCCESS) and relative_error < 1e-9
    )
    refinement = result.refinement
    if refinement is None:
        raise RuntimeError("Expected RefinementDiagnostics.")
    condition_before = float(refinement.condition_before)
    condition_after = float(refinement.condition_after)
    return {
        "dimension": size,
        "preparation_ms": preparation_ms,
        "solve_ms": solve_ms,
        "solve_std_ms": solve_std,
        "condition_before": condition_before,
        "condition_after": condition_after,
        "condition_reduction": condition_before / condition_after,
        "refinement_steps": int(result.diagnostics.refinement_steps),
        "relative_residual": float(result.diagnostics.relative_residual),
        "relative_solution_error": relative_error,
        "status": int(result.status),
        "passed": passed,
    }, passed


def _differentiable_spectral_benchmark(
    size: int,
    key: jax.Array,
    /,
    *,
    repeats: int,
) -> tuple[dict[str, Any], bool]:
    dimension = max(4, min(size, 12))
    selected_dimension = dimension // 2
    lower = jnp.linspace(1.0, 2.0, selected_dimension, dtype=jnp.float64)
    upper = jnp.linspace(
        4.0,
        6.0,
        dimension - selected_dimension,
        dtype=jnp.float64,
    )
    diagonal = jnp.concatenate((lower, upper))
    matrices = jnp.stack((jnp.diag(diagonal), jnp.diag(diagonal + 0.1)))
    random = jr.normal(key, matrices.shape, dtype=jnp.float64)
    perturbations = 0.05 * (random + jnp.swapaxes(random, -1, -2))
    properties = la.OperatorProperties(
        self_adjoint=True,
        evidence={"self_adjoint": "construction"},
    )
    problem = eig.Eigenproblem(la.DenseLinearOperator(matrices, properties=properties))
    prepared, preparation_ms = _prepare(
        lambda: eig.prepare_self_adjoint_spectrum(problem)
    )
    selection = eig.SpectralSelection.real_below(
        3.0,
        expected_dimension=selected_dimension,
    )
    subspace = eig.self_adjoint_spectral_subspace(prepared, selection)
    derivative_action = jax.jit(
        lambda: eig.self_adjoint_spectral_projector_derivative(
            prepared,
            selection,
            perturbations,
        )
    )
    derivative, derivative_ms, derivative_std = _measure(
        derivative_action,
        repeats=repeats,
    )

    function_policy = eig.SelfAdjointSpectralOperatorPolicy(differentiation="frechet")

    def squared_operator(current: jax.Array, /) -> jax.Array:
        current_problem = eig.Eigenproblem(
            la.DenseLinearOperator(current, properties=properties)
        )
        return eig.self_adjoint_spectral_operator(
            current_problem,
            eig.PolynomialSpectralFunction(jnp.asarray([0.0, 0.0, 1.0])),
            policy=function_policy,
        ).operator

    spectral_jvp_action = jax.jit(
        lambda: jax.jvp(
            squared_operator,
            (matrices,),
            (perturbations,),
        )
    )
    (squared, squared_tangent), spectral_ms, spectral_std = _measure(
        spectral_jvp_action,
        repeats=repeats,
    )
    expected_squared = matrices @ matrices
    expected_tangent = matrices @ perturbations + perturbations @ matrices
    value_error = float(jnp.max(jnp.abs(squared - expected_squared)))
    tangent_error = float(jnp.max(jnp.abs(squared_tangent - expected_tangent)))

    def coefficient_loss(coefficients: jax.Array, /) -> jax.Array:
        result = eig.self_adjoint_spectral_operator(
            prepared,
            eig.PolynomialSpectralFunction(coefficients),
            policy=function_policy,
        )
        return jnp.sum(jnp.square(jnp.abs(result.operator)))

    coefficients = jnp.asarray([0.2, -0.1, 0.05])
    training_step = jax.jit(jax.value_and_grad(coefficient_loss))
    (loss, gradient), training_ms, training_std = _measure(
        lambda: training_step(coefficients),
        repeats=repeats,
    )
    maximum_derivative_residual = float(jnp.max(derivative.diagnostics.relative_residual))
    passed = bool(
        jnp.all(subspace.successful)
        & jnp.all(derivative.successful)
        & jnp.isfinite(loss)
        & jnp.all(jnp.isfinite(gradient))
        & (maximum_derivative_residual < 1e-10)
        & (value_error < 1e-12)
        & (tangent_error < 1e-10)
    )
    return {
        "batch_size": matrices.shape[0],
        "dimension": dimension,
        "selected_dimension": selected_dimension,
        "preparation_ms": preparation_ms,
        "projector_derivative_ms": derivative_ms,
        "projector_derivative_std_ms": derivative_std,
        "spectral_jvp_ms": spectral_ms,
        "spectral_jvp_std_ms": spectral_std,
        "training_step_ms": training_ms,
        "training_step_std_ms": training_std,
        "maximum_derivative_relative_residual": maximum_derivative_residual,
        "squared_operator_error": value_error,
        "squared_operator_tangent_error": tangent_error,
        "loss": float(loss),
        "gradient_norm": float(jnp.linalg.norm(gradient)),
        "retained_storage_bytes": int(prepared.plan.cost.retained_bytes),
        "passed": passed,
    }, passed


def _adaptive_spectral_benchmark(
    matrix: jax.Array,
    operator: Any,
    key: jax.Array,
    /,
    *,
    repeats: int,
) -> tuple[dict[str, Any], bool]:
    size = matrix.shape[0]
    policy = la.AdaptiveStochasticPolicy(
        min_probes=4,
        max_probes=12,
        batch_size=2,
        max_dimension=min(size, 16),
        relative_tolerance=0.1,
        absolute_tolerance=1e-8,
    )
    trace_action = jax.jit(
        lambda: la.adaptive_stochastic_trace(operator, key=key, policy=policy)
    )
    estimate, estimate_ms, estimate_std = _measure(trace_action, repeats=repeats)
    exact = jnp.trace(matrix)
    relative_error = float(jnp.abs(estimate.estimate - exact) / jnp.abs(exact))
    passed = bool(estimate.finite) and relative_error < 0.25
    return {
        "dimension": size,
        "estimate_ms": estimate_ms,
        "estimate_std_ms": estimate_std,
        "estimate": float(estimate.estimate),
        "exact_trace": float(exact),
        "relative_error": relative_error,
        "statistical_error": float(estimate.standard_error),
        "projection_error": float(estimate.numerical_error_estimate),
        "num_probes": int(estimate.num_probes),
        "matvec_count": int(estimate.matvec_count),
        "converged": bool(estimate.converged),
        "stopped_early": bool(estimate.stopped_early),
        "passed": passed,
    }, passed


def run_benchmarks(
    *,
    size: int = 32,
    shift_count: int = 8,
    frequency_count: int = 2048,
    repeats: int = 5,
    seed: int = 0,
) -> dict[str, Any]:
    """Benchmark reusable, structured, spectral, and equilibration-refinement linear algebra APIs."""
    if size < 4:
        raise ValueError("size must be at least four.")
    if shift_count < 1:
        raise ValueError("shift_count must be positive.")
    if frequency_count < 1:
        raise ValueError("frequency_count must be positive.")
    if repeats < 1:
        raise ValueError("repeats must be positive.")

    keys = jr.split(jr.key(seed), 6)
    matrix, operator, rhs = _base_problem(size, keys[0])
    matrix_equation_size = max(2, min(10, int(size**0.5) + 1))
    subspace_size = max(4, min(14, size))

    records: dict[str, Any] = {}
    passed: list[bool] = []
    records["krylov_reuse"], status = _krylov_reuse_benchmark(
        matrix, operator, rhs, repeats=repeats
    )
    passed.append(status)
    records["lanczos_resolvent"], status = _lanczos_resolvent_benchmark(
        matrix,
        operator,
        rhs,
        frequency_count=frequency_count,
        repeats=repeats,
    )
    passed.append(status)
    records["matrix_continued_fraction"], status = _matrix_continued_fraction_benchmark(
        size,
        frequency_count=frequency_count,
        repeats=repeats,
    )
    passed.append(status)
    records["shifted_and_rational"], status = _shifted_and_rational_benchmark(
        matrix,
        operator,
        rhs,
        shift_count=shift_count,
        repeats=repeats,
    )
    passed.append(status)
    records["matrix_equation"], status = _matrix_equation_benchmark(
        matrix_equation_size,
        repeats=repeats,
    )
    passed.append(status)
    records["spectral_subspace"], status = _spectral_subspace_benchmark(
        subspace_size,
        keys[1],
        repeats=repeats,
    )
    passed.append(status)
    records["low_rank"], status = _low_rank_benchmark(
        size,
        keys[2],
        repeats=repeats,
    )
    passed.append(status)
    records["equilibration_refinement"], status = _equilibration_refinement_benchmark(
        size,
        repeats=repeats,
    )
    passed.append(status)
    records["adaptive_spectral"], status = _adaptive_spectral_benchmark(
        matrix,
        operator,
        keys[3],
        repeats=repeats,
    )
    passed.append(status)
    records["differentiable_spectral"], status = _differentiable_spectral_benchmark(
        size,
        keys[4],
        repeats=repeats,
    )
    passed.append(status)

    return {
        "configuration": {
            "size": size,
            "shift_count": shift_count,
            "frequency_count": frequency_count,
            "repeats": repeats,
            "seed": seed,
        },
        "environment": capture_environment().to_dict(),
        "benchmarks": records,
        "passed": all(passed),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark advanced Phydrax linear algebra lifecycles."
    )
    parser.add_argument("--size", type=int, default=32)
    parser.add_argument("--shift-count", type=int, default=8)
    parser.add_argument("--frequency-count", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small single-repeat correctness and execution smoke benchmark.",
    )
    return parser


def pencil_pseudospectrum_capacity_metrics(
    dimension: int,
    shift_count: int,
    /,
) -> dict[str, int | float]:
    """Prepared QZ and fixed-shift workspace counters for one dense pencil."""
    size = int(dimension)
    count = int(shift_count)
    diagonal = jnp.linspace(1.0, 2.0, size, dtype=jnp.complex128)
    operator = la.DenseLinearOperator(jnp.diag(diagonal))
    mass = la.DenseLinearOperator(jnp.eye(size, dtype=jnp.complex128))
    shifts = jnp.stack(
        (
            jnp.linspace(-1.0, 1.0, count, dtype=jnp.float64),
            jnp.ones((count,), dtype=jnp.float64),
        ),
        axis=-1,
    )
    prepared = eig.prepare_pencil_pseudospectrum(
        eig.PencilPseudospectrumProblem(
            eig.GeneralEigenproblem(operator, mass),
            shifts,
            eig.PencilPerturbationNorm(1.0, 1.0),
        )
    )
    result = eig.pencil_pseudospectrum(prepared)
    return {
        "dimension": size,
        "shift_count": count,
        "workspace_bytes": prepared.plan.workspace_bytes,
        "decomposition_count": int(result.diagnostics.decomposition_count),
        "maximum_qz_reconstruction_residual": float(
            jnp.maximum(
                result.diagnostics.operator_reconstruction_residual,
                result.diagnostics.mass_reconstruction_residual,
            )
        ),
    }


def main() -> None:
    arguments = _parser().parse_args()
    report = run_benchmarks(
        size=6 if arguments.smoke else arguments.size,
        shift_count=3 if arguments.smoke else arguments.shift_count,
        frequency_count=16 if arguments.smoke else arguments.frequency_count,
        repeats=1 if arguments.smoke else arguments.repeats,
        seed=arguments.seed,
    )
    if arguments.smoke and not report["passed"]:
        raise RuntimeError("At least one advanced linear algebra smoke benchmark failed.")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
