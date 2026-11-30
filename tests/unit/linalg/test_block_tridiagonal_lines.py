#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Block-tridiagonal line solvers, collision-free stencil probing, and nested solves.

Oracles are independent NumPy dense block-tridiagonal solves and exact stencil
reference operators.
"""

from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax.linalg as la


def _assemble_dense_block_tridiagonal(
    lower: np.ndarray,
    diagonal: np.ndarray,
    upper: np.ndarray,
    /,
) -> np.ndarray:
    """Assemble ``(L, m, m)`` blocks into one ``(L*m, L*m)`` dense NumPy matrix."""
    length, block_size, _ = diagonal.shape
    dense = np.zeros((length * block_size, length * block_size), dtype=diagonal.dtype)
    for row in range(length):
        row_slice = slice(row * block_size, (row + 1) * block_size)
        dense[row_slice, row_slice] = diagonal[row]
        if row > 0:
            prev_slice = slice((row - 1) * block_size, row * block_size)
            dense[row_slice, prev_slice] = lower[row]
        if row < length - 1:
            next_slice = slice((row + 1) * block_size, (row + 2) * block_size)
            dense[row_slice, next_slice] = upper[row]
    return dense


def _make_block_tridiagonal(
    batch: tuple[int, ...],
    length: int,
    block_size: int,
    *,
    complex_valued: bool,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    shape = (*batch, length, block_size, block_size)
    rhs_shape = (*batch, length, block_size)

    def rand(target_shape: tuple[int, ...]) -> np.ndarray:
        real = rng.normal(size=target_shape)
        if not complex_valued:
            return real
        return real + 1j * rng.normal(size=target_shape)

    lower = 0.15 * rand(shape)
    upper = 0.15 * rand(shape)
    diagonal = 0.35 * rand(shape) + (block_size + 4.0) * np.eye(
        block_size, dtype=np.complex128 if complex_valued else np.float64
    )
    rhs = rand(rhs_shape)
    return lower, diagonal, upper, rhs


def _solve_dense_batch(
    lower: np.ndarray,
    diagonal: np.ndarray,
    upper: np.ndarray,
    rhs: np.ndarray,
    *,
    adjoint: bool,
) -> np.ndarray:
    batch = diagonal.shape[:-3]
    length, block_size = diagonal.shape[-3], diagonal.shape[-2]
    count = math.prod(batch) if batch else 1
    l_flat = lower.reshape((count, length, block_size, block_size))
    d_flat = diagonal.reshape((count, length, block_size, block_size))
    u_flat = upper.reshape((count, length, block_size, block_size))
    b_flat = rhs.reshape((count, length * block_size))
    out = np.empty_like(b_flat)
    for index in range(count):
        matrix = _assemble_dense_block_tridiagonal(
            l_flat[index], d_flat[index], u_flat[index]
        )
        if adjoint:
            matrix = np.conj(matrix.T)
        out[index] = np.linalg.solve(matrix, b_flat[index])
    return out.reshape((*batch, length, block_size))


@pytest.mark.strict_jax
@pytest.mark.parametrize("method", ("thomas", "cyclic-reduction"))
@pytest.mark.parametrize("length", (1, 2, 3, 5, 16, 31))
@pytest.mark.parametrize("complex_valued", (False, True))
def test_scalar_tridiagonal_lines_methods_match_dense_oracle(
    method: la.TridiagonalLineMethod,
    length: int,
    complex_valued: bool,
) -> None:
    lower, diagonal, upper, rhs = _make_block_tridiagonal(
        (3,), length, 1, complex_valued=complex_valued, seed=20 + length
    )
    l_s = lower[..., 0, 0]
    d_s = diagonal[..., 0, 0]
    u_s = upper[..., 0, 0]
    b_s = rhs[..., 0]
    expected = _solve_dense_batch(lower, diagonal, upper, rhs, adjoint=False)[..., 0]
    dtype = jnp.complex128 if complex_valued else jnp.float64

    result = jax.jit(
        lambda a, b, c, d: la.solve_tridiagonal_lines(a, b, c, d, method=method)
    )(
        jnp.asarray(l_s, dtype=dtype),
        jnp.asarray(d_s, dtype=dtype),
        jnp.asarray(u_s, dtype=dtype),
        jnp.asarray(b_s, dtype=dtype),
    )
    assert bool(result.successful)
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=1e-12, atol=1e-13)
    assert float(result.residual_norm) <= 1e-11


@pytest.mark.strict_jax
@pytest.mark.parametrize("method", ("cyclic-reduction", "thomas"))
@pytest.mark.parametrize("length", (1, 2, 3, 5, 7, 16, 31, 64))
@pytest.mark.parametrize("block_size", (1, 2, 4, 5, 6, 8))
@pytest.mark.parametrize("complex_valued", (False, True))
def test_block_tridiagonal_factor_primal_and_adjoint_match_dense_oracle(
    method: la.TridiagonalLineMethod,
    length: int,
    block_size: int,
    complex_valued: bool,
) -> None:
    batch = (2,)
    lower, diagonal, upper, rhs = _make_block_tridiagonal(
        batch,
        length,
        block_size,
        complex_valued=complex_valued,
        seed=100 * block_size + length + int(complex_valued),
    )
    dtype = jnp.complex128 if complex_valued else jnp.float64
    l_arr = jnp.asarray(lower, dtype=dtype)
    d_arr = jnp.asarray(diagonal, dtype=dtype)
    u_arr = jnp.asarray(upper, dtype=dtype)
    b_arr = jnp.asarray(rhs, dtype=dtype)

    @jax.jit
    def run_all(
        a: jax.Array, b: jax.Array, c: jax.Array, r: jax.Array
    ) -> tuple[
        la.BlockTridiagonalFactor,
        la.BlockTridiagonalLineSolveResult,
        la.BlockTridiagonalLineSolveResult,
        la.BlockTridiagonalLineSolveResult,
        la.BlockTridiagonalLineSolveResult,
    ]:
        fac = la.factor_block_tridiagonal(a, b, c, method=method)
        p_fast = la.solve_factored_block_tridiagonal(fac, r, adjoint=False)
        a_fast = la.solve_factored_block_tridiagonal(fac, r, adjoint=True)
        p_checked = la.solve_factored_block_tridiagonal(
            fac, r, adjoint=False, compute_residual=True, blocks=(a, b, c)
        )
        a_checked = la.solve_factored_block_tridiagonal(
            fac, r, adjoint=True, compute_residual=True, blocks=(a, b, c)
        )
        return fac, p_fast, a_fast, p_checked, a_checked

    factor, primal_factored, adjoint_factored, primal_direct, adjoint_direct = run_all(
        l_arr, d_arr, u_arr, b_arr
    )
    assert bool(factor.successful)

    expected_primal = _solve_dense_batch(lower, diagonal, upper, rhs, adjoint=False)
    expected_adjoint = _solve_dense_batch(lower, diagonal, upper, rhs, adjoint=True)

    assert bool(primal_factored.successful)
    assert bool(adjoint_factored.successful)
    assert bool(primal_direct.successful)
    assert bool(adjoint_direct.successful)
    assert bool(jnp.isnan(primal_factored.residual_norm))
    assert bool(jnp.isnan(adjoint_factored.residual_norm))
    assert float(primal_direct.residual_norm) <= 1e-10
    assert float(adjoint_direct.residual_norm) <= 1e-10
    np.testing.assert_allclose(
        np.asarray(primal_factored.value), expected_primal, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(adjoint_factored.value), expected_adjoint, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(primal_direct.value), expected_primal, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(adjoint_direct.value), expected_adjoint, rtol=1e-11, atol=1e-12
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("method", ("cyclic-reduction", "thomas"))
def test_block_tridiagonal_non_default_axis_and_lapack_fallback(
    method: la.TridiagonalLineMethod,
) -> None:
    # Line along axis=0 with block_size=10 exercises non-default axis + LAPACK LU fallback.
    lower, diagonal, upper, rhs = _make_block_tridiagonal(
        (2,), 9, 10, complex_valued=True, seed=777
    )
    l_t = np.moveaxis(lower, 1, 0)
    d_t = np.moveaxis(diagonal, 1, 0)
    u_t = np.moveaxis(upper, 1, 0)
    b_t = np.moveaxis(rhs, 1, 0)
    expected_primal = np.moveaxis(
        _solve_dense_batch(lower, diagonal, upper, rhs, adjoint=False), 1, 0
    )
    expected_adjoint = np.moveaxis(
        _solve_dense_batch(lower, diagonal, upper, rhs, adjoint=True), 1, 0
    )
    factor = la.factor_block_tridiagonal(
        jnp.asarray(l_t), jnp.asarray(d_t), jnp.asarray(u_t), axis=0, method=method
    )
    primal = la.solve_factored_block_tridiagonal(factor, jnp.asarray(b_t), adjoint=False)
    adjoint = la.solve_factored_block_tridiagonal(factor, jnp.asarray(b_t), adjoint=True)
    assert bool(primal.successful) and bool(adjoint.successful)
    np.testing.assert_allclose(
        np.asarray(primal.value), expected_primal, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(adjoint.value), expected_adjoint, rtol=1e-11, atol=1e-12
    )


@pytest.mark.parametrize("method", ("cyclic-reduction", "thomas"))
def test_block_tridiagonal_singular_block_reports_failure_evidence(
    method: la.TridiagonalLineMethod,
) -> None:
    lower, diagonal, upper, rhs = _make_block_tridiagonal(
        (2,), 6, 4, complex_valued=False, seed=42
    )
    # Zero out one diagonal block and its row couplings so the system is singular.
    diagonal[1, 3] = 0.0
    lower[1, 3] = 0.0
    upper[1, 3] = 0.0
    result = la.solve_block_tridiagonal_lines(
        jnp.asarray(lower),
        jnp.asarray(diagonal),
        jnp.asarray(upper),
        jnp.asarray(rhs),
        method=method,
    )
    assert not bool(result.nonsingular)
    assert not bool(result.successful)
    assert float(result.minimum_pivot) == 0.0


@pytest.mark.parametrize("method", ("cyclic-reduction", "thomas"))
@pytest.mark.parametrize("adjoint", (False, True))
def test_block_tridiagonal_jvp_and_vjp_match_implicit_differentiation(
    method: la.TridiagonalLineMethod,
    adjoint: bool,
) -> None:
    lower, diagonal, upper, rhs = _make_block_tridiagonal(
        (), 7, 5, complex_valued=False, seed=512
    )
    dl, dd, du, db = _make_block_tridiagonal((), 7, 5, complex_valued=False, seed=513)
    cotangent = np.random.default_rng(514).normal(size=rhs.shape)

    def solve_fn(a: jax.Array, b: jax.Array, c: jax.Array, r: jax.Array) -> jax.Array:
        return la.solve_block_tridiagonal_lines(
            a, b, c, r, method=method, adjoint=adjoint
        ).value

    inputs = (
        jnp.asarray(lower),
        jnp.asarray(diagonal),
        jnp.asarray(upper),
        jnp.asarray(rhs),
    )
    tangents = (
        jnp.asarray(dl),
        jnp.asarray(dd),
        jnp.asarray(du),
        jnp.asarray(db),
    )
    value, forward = jax.jit(lambda x, dx: jax.jvp(solve_fn, x, dx))(inputs, tangents)
    _, pullback = jax.vjp(solve_fn, *inputs)
    cotangents = jax.jit(pullback)(jnp.asarray(cotangent))

    a_dense = _assemble_dense_block_tridiagonal(lower, diagonal, upper)
    da_dense = _assemble_dense_block_tridiagonal(dl, dd, du)
    if adjoint:
        a_dense = a_dense.T
        da_dense = da_dense.T
    expected_val = np.linalg.solve(a_dense, rhs.reshape((-1,)))
    expected_jvp = np.linalg.solve(
        a_dense, db.reshape((-1,)) - da_dense @ expected_val
    ).reshape(rhs.shape)

    np.testing.assert_allclose(
        np.asarray(value), expected_val.reshape(rhs.shape), rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(forward), expected_jvp, rtol=1e-10, atol=1e-11)
    lhs_inner = float(jnp.sum(jnp.asarray(cotangent) * forward))
    rhs_inner = float(
        sum(jnp.sum(g * t) for g, t in zip(cotangents, tangents, strict=True))
    )
    np.testing.assert_allclose(lhs_inner, rhs_inner, rtol=1e-10, atol=1e-11)


def _reference_stencil_offsets(
    ndim: int,
    line_axis: int,
    stencil: la.LineProbingStencil,
    /,
) -> tuple[tuple[int, ...], ...]:
    if stencil == "isolated-1d":
        zero = [0] * ndim
        left = list(zero)
        left[line_axis] = -1
        right = list(zero)
        right[line_axis] = 1
        return (tuple(left), tuple(zero), tuple(right))
    if stencil == "star-1":
        offsets: list[tuple[int, ...]] = [(0,) * ndim]
        for axis in range(ndim):
            for delta in (-1, 1):
                point = [0] * ndim
                point[axis] = delta
                offsets.append(tuple(point))
        return tuple(offsets)
    if stencil == "moore-1":
        return tuple(itertools.product((-1, 0, 1), repeat=ndim))
    if stencil == "diamond-2":
        return tuple(
            point
            for point in itertools.product((-2, -1, 0, 1, 2), repeat=ndim)
            if sum(abs(delta) for delta in point) <= 2
        )
    raise ValueError(f"Unexpected stencil {stencil!r}.")


def _stencil_operator_on_grid(
    grid_shape: tuple[int, ...],
    component_count: int,
    line_axis: int,
    stencil: la.LineProbingStencil,
    periodic_axes: tuple[bool, ...],
    seed: int,
) -> tuple[
    la.FunctionLinearOperator,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Build a linear operator with exact known stencil couplings and ground-truth line blocks."""
    rng = np.random.default_rng(seed)
    ndim = len(grid_shape)
    offsets = _reference_stencil_offsets(ndim, line_axis, stencil)
    coeffs: dict[tuple[int, ...], np.ndarray] = {}
    for offset in offsets:
        weight = 0.08 * rng.normal(size=(*grid_shape, component_count, component_count))
        if all(delta == 0 for delta in offset):
            weight = weight + (component_count + 5.0) * np.eye(
                component_count, dtype=np.float64
            )
        coeffs[offset] = weight

    coeffs_jax = {offset: jnp.asarray(value) for offset, value in coeffs.items()}

    def shift_field(field: jax.Array, offset: tuple[int, ...]) -> jax.Array:
        # Neighbor cell at r - offset contributes to row r.
        result = field
        for axis, delta in enumerate(offset):
            if delta == 0:
                continue
            if periodic_axes[axis]:
                result = jnp.roll(result, delta, axis=axis)
            else:
                length = field.shape[axis]
                zeros_shape = list(result.shape)
                zeros_shape[axis] = min(abs(delta), length)
                pad = jnp.zeros(tuple(zeros_shape), dtype=result.dtype)
                if abs(delta) >= length:
                    result = jnp.zeros_like(result)
                elif delta > 0:
                    src = [slice(None)] * result.ndim
                    src[axis] = slice(0, length - delta)
                    result = jnp.concatenate((pad, result[tuple(src)]), axis=axis)
                else:
                    src = [slice(None)] * result.ndim
                    src[axis] = slice(-delta, length)
                    result = jnp.concatenate((result[tuple(src)], pad), axis=axis)
        return result

    def mv(vector: jax.Array) -> jax.Array:
        field = vector.reshape((*grid_shape, component_count))
        output = jnp.zeros_like(field)
        for offset, matrix in coeffs_jax.items():
            shifted = shift_field(field, offset)
            output = output + jnp.matmul(matrix, shifted[..., None])[..., 0]
        return output.reshape(vector.shape)

    space = la.ArraySpace((*grid_shape, component_count), dtype=jnp.float64)
    operator = la.FunctionLinearOperator(mv, source=space, target=space)

    zero_offset = (0,) * ndim
    left_offset_list = [0] * ndim
    left_offset_list[line_axis] = 1
    right_offset_list = [0] * ndim
    right_offset_list[line_axis] = -1
    left_offset = tuple(left_offset_list)
    right_offset = tuple(right_offset_list)

    expected_diag = coeffs[zero_offset].copy()
    expected_lower = coeffs[left_offset].copy()
    expected_upper = coeffs[right_offset].copy()
    first_slice: list[slice | int] = [slice(None)] * (ndim + 2)
    last_slice: list[slice | int] = [slice(None)] * (ndim + 2)
    first_slice[line_axis] = 0
    last_slice[line_axis] = grid_shape[line_axis] - 1
    expected_lower[tuple(first_slice)] = 0.0
    expected_upper[tuple(last_slice)] = 0.0
    return operator, expected_lower, expected_diag, expected_upper


@pytest.mark.parametrize(
    ("grid_shape", "line_axis", "stencil", "periodic_axes"),
    [
        ((17,), 0, "isolated-1d", (True,)),
        ((29,), 0, "diamond-2", (True,)),
        ((17, 29), 1, "star-1", (True, True)),
        ((32, 17), 0, "star-1", (False, True)),
        ((17, 29), 1, "moore-1", (True, True)),
        ((17, 29), 1, "diamond-2", (True, True)),
        ((32, 29), 1, "diamond-2", (False, True)),
        ((7, 9, 11), 2, "star-1", (True, True, True)),
        ((7, 9, 11), 1, "diamond-2", (True, False, True)),
    ],
    ids=[
        "1d-isolated-17-periodic",
        "1d-diamond2-29-periodic",
        "2d-star1-17x29-periodic",
        "2d-star1-32x17-mixed",
        "2d-moore1-17x29-periodic",
        "2d-diamond2-17x29-periodic",
        "2d-diamond2-32x29-mixed",
        "3d-star1-7x9x11-periodic",
        "3d-diamond2-7x9x11-mixed",
    ],
)
def test_probed_line_builder_recovers_exact_tridiagonal_blocks_collision_free(
    grid_shape: tuple[int, ...],
    line_axis: int,
    stencil: la.LineProbingStencil,
    periodic_axes: tuple[bool, ...],
) -> None:
    component_count = 3
    operator, exp_lower, exp_diag, exp_upper = _stencil_operator_on_grid(
        grid_shape,
        component_count,
        line_axis,
        stencil,
        periodic_axes,
        seed=800 + sum(grid_shape),
    )
    builder = la.ProbedBlockTridiagonalPreconditionerBuilder(
        grid_shape,
        component_count,
        line_axis,
        stencil=stencil,
        periodic_axes=periodic_axes,
    )
    planned = builder.plan_setup(operator)
    assert planned.cost.accepted
    assert planned.cost.setup_matvec_count == builder.num_colors * component_count
    prepared = builder.prepare_planned(
        planned, operator, materialization=la.MaterializationPolicy()
    )
    assert not bool(prepared.preparation_failed)

    # Verify exact collision-free recovery strictly through the public apply/apply_adjoint API.
    rhs = np.random.default_rng(900 + sum(grid_shape)).normal(
        size=(*grid_shape, component_count)
    )
    l_moved = np.moveaxis(exp_lower, line_axis, -3)
    d_moved = np.moveaxis(exp_diag, line_axis, -3)
    u_moved = np.moveaxis(exp_upper, line_axis, -3)
    rhs_moved = np.moveaxis(rhs, line_axis, -2)
    expected_primal = np.moveaxis(
        _solve_dense_batch(l_moved, d_moved, u_moved, rhs_moved, adjoint=False),
        -2,
        line_axis,
    )
    expected_adjoint = np.moveaxis(
        _solve_dense_batch(l_moved, d_moved, u_moved, rhs_moved, adjoint=True),
        -2,
        line_axis,
    )
    np.testing.assert_allclose(
        np.asarray(prepared.apply(jnp.asarray(rhs))),
        expected_primal,
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(prepared.apply_adjoint(jnp.asarray(rhs))),
        expected_adjoint,
        rtol=1e-11,
        atol=1e-12,
    )


def test_probed_line_preconditioner_in_gmres_adjoint_and_implicit_grad() -> None:
    grid_shape = (5, 7)
    component_count = 6
    group_slices = (slice(0, 4), slice(4, 6))
    operator, _, _, _ = _stencil_operator_on_grid(
        grid_shape,
        component_count,
        line_axis=1,
        stencil="star-1",
        periodic_axes=(True, False),
        seed=901,
    )
    # Materialize explicitly so transpose/adjoint actions are available for GMRES adjoint + VJP.
    matrix = la.materialize(
        operator,
        la.MaterializationPolicy(max_entries=100_000, max_bytes=4 * 1024 * 1024),
    )
    dense_op = la.DenseLinearOperator(
        matrix,
        source=operator.source,
        target=operator.target,
    )
    rhs = jnp.asarray(
        np.random.default_rng(902).normal(size=(*grid_shape, component_count)),
        dtype=jnp.float64,
    )
    builder = la.ProbedBlockTridiagonalPreconditionerBuilder(
        grid_shape,
        component_count,
        line_axis=1,
        stencil="star-1",
        periodic_axes=(True, False),
        group_slices=group_slices,
    )
    preconditioner = builder.prepare(dense_op, materialization=la.MaterializationPolicy())
    # Verify exact Hermitian adjoint of the preconditioner via inner-product identity.
    probe_u = rhs
    probe_v = jnp.asarray(
        np.random.default_rng(903).normal(size=(*grid_shape, component_count)),
        dtype=jnp.float64,
    )
    np.testing.assert_allclose(
        float(jnp.vdot(probe_v, preconditioner.apply(probe_u))),
        float(jnp.vdot(preconditioner.apply_adjoint(probe_v), probe_u)),
        rtol=1e-12,
        atol=1e-13,
    )

    policy = la.LinearSolvePolicy(
        la.GMRES(restart=20),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=60),
        derivative_solve=la.LinearDerivativeSolvePolicy(
            relative_tolerance=1e-12, absolute_tolerance=0.0
        ),
        preconditioning=la.PreconditioningPolicy(builder),
    )
    primal = la.solve(la.LinearSystem(dense_op), rhs, policy=policy)
    assert int(primal.status) == int(la.LinearSolveStatus.SUCCESS)
    expected = np.linalg.solve(
        np.asarray(matrix), np.asarray(rhs).reshape((-1,))
    ).reshape(rhs.shape)
    np.testing.assert_allclose(np.asarray(primal.value), expected, rtol=1e-9, atol=1e-11)

    # Refresh updates numeric values without rebuilding symbolic structure.
    scaled_op = la.DenseLinearOperator(
        1.5 * matrix, source=operator.source, target=operator.target
    )
    refreshed = builder.refresh(
        preconditioner, scaled_op, materialization=la.MaterializationPolicy()
    )
    np.testing.assert_allclose(
        np.asarray(refreshed.apply(rhs)),
        np.asarray(preconditioner.apply(rhs)) / 1.5,
        rtol=1e-12,
    )

    # Adjoint & transpose solves with the same preconditioned GMRES policy.
    prepared = la.prepare(la.LinearSystem(dense_op), policy)
    adjoint_res = la.solve_adjoint(prepared, rhs)
    transpose_res = la.solve_transpose(prepared, rhs)
    expected_adj = np.linalg.solve(
        np.asarray(matrix).T, np.asarray(rhs).reshape((-1,))
    ).reshape(rhs.shape)
    assert int(adjoint_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(transpose_res.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(adjoint_res.value), expected_adj, rtol=1e-9, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(transpose_res.value), expected_adj, rtol=1e-9, atol=1e-11
    )

    # Implicit differentiation through preconditioned GMRES uses apply_adjoint via _TransposePreconditioner.
    def objective(scale: jax.Array) -> jax.Array:
        op = la.DenseLinearOperator(
            scale * matrix, source=operator.source, target=operator.target
        )
        solved = la.solve(la.LinearSystem(op), rhs, policy=policy)
        return jnp.sum(solved.value * probe_v)

    grad_scale = jax.grad(objective)(jnp.asarray(2.0, dtype=jnp.float64))
    # d/ds (v^T (s A)^-1 b) = -v^T A^-1 b / s^2
    expected_grad = -float(np.sum(np.asarray(probe_v) * expected)) / 4.0
    np.testing.assert_allclose(float(grad_scale), expected_grad, rtol=1e-9, atol=1e-11)


def test_singular_line_preconditioner_propagates_breakdown_status() -> None:
    lower, diagonal, upper, rhs = _make_block_tridiagonal(
        (2,), 4, 2, complex_valued=False, seed=940
    )
    diagonal[0, 1] = 0.0
    lower[0, 1] = 0.0
    upper[0, 1] = 0.0
    factor = la.factor_block_tridiagonal(
        jnp.asarray(lower), jnp.asarray(diagonal), jnp.asarray(upper)
    )
    preconditioner = la.BlockTridiagonalLinePreconditioner((factor,))
    assert bool(preconditioner.preparation_failed)
    assert bool(jnp.all(jnp.isnan(preconditioner.apply(jnp.asarray(rhs)))))

    op = la.IdentityLinearOperator(preconditioner.space)
    result = la.solve(
        la.LinearSystem(op),
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            la.GMRES(restart=4),
            preconditioning=la.PreconditioningPolicy(preconditioner),
            failure=la.FailurePolicy("status"),
        ),
    )
    assert int(result.status) == int(la.LinearSolveStatus.BREAKDOWN)


def test_linear_solve_preconditioner_in_fgmres_adjoint_and_implicit_grad() -> None:
    size = 16
    rng = np.random.default_rng(950)
    # Outer matrix A and nearby inner preconditioner operator P.
    base = 5.0 * np.eye(size, dtype=np.float64) + 0.3 * rng.normal(size=(size, size))
    outer_matrix = base + 0.15 * rng.normal(size=(size, size))
    rhs = rng.normal(size=(size,))
    probe = rng.normal(size=(size,))

    inner_op = la.DenseLinearOperator(jnp.asarray(base))
    outer_op = la.DenseLinearOperator(jnp.asarray(outer_matrix))

    # Iterative inner GMRES preconditioner -> non-stationary -> requires FGMRES.
    inner_policy = la.LinearSolvePolicy(
        la.GMRES(restart=6),
        tolerance=la.TolerancePolicy(relative=1e-2, absolute=0.0, max_steps=6),
    )
    nested_prec = la.LinearSolvePreconditioner(inner_op, inner_policy)
    assert not nested_prec.properties.stationary

    # Direct inner DenseLU preconditioner -> linear & stationary, exact adjoint reuse.
    direct_prec = la.LinearSolvePreconditioner(
        inner_op, la.LinearSolvePolicy(la.DenseLU())
    )
    assert direct_prec.properties.linear and direct_prec.properties.stationary
    np.testing.assert_allclose(
        np.asarray(direct_prec.apply_adjoint(jnp.asarray(rhs))),
        np.linalg.solve(base.T, rhs),
        rtol=1e-12,
        atol=1e-13,
    )

    fgmres_policy = la.LinearSolvePolicy(
        la.FGMRES(restart=16),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=40),
        derivative_solve=la.LinearDerivativeSolvePolicy(
            relative_tolerance=1e-12, absolute_tolerance=0.0
        ),
        preconditioning=la.PreconditioningPolicy(nested_prec),
    )
    result = la.solve(la.LinearSystem(outer_op), jnp.asarray(rhs), policy=fgmres_policy)
    assert int(result.status) == int(la.LinearSolveStatus.SUCCESS)
    expected = np.linalg.solve(outer_matrix, rhs)
    np.testing.assert_allclose(np.asarray(result.value), expected, rtol=1e-9, atol=1e-11)

    # Adjoint solve via apply_adjoint on LinearSolvePreconditioner.
    adj_prec_out = nested_prec.apply_adjoint(jnp.asarray(rhs))
    expected_inner_adj = np.linalg.solve(base.T, rhs)
    assert np.linalg.norm(
        np.asarray(adj_prec_out) - expected_inner_adj
    ) <= 5e-2 * np.linalg.norm(expected_inner_adj)

    adj_result = la.solve_adjoint(
        la.LinearSystem(outer_op),
        jnp.asarray(rhs),
        policy=la.LinearSolvePolicy(
            la.FGMRES(restart=16),
            tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=40),
            preconditioning=la.PreconditioningPolicy(
                la.LinearSolvePreconditioner(la.adjoint(inner_op), inner_policy)
            ),
        ),
    )
    assert int(adj_result.status) == int(la.LinearSolveStatus.SUCCESS)
    np.testing.assert_allclose(
        np.asarray(adj_result.value),
        np.linalg.solve(outer_matrix.T, rhs),
        rtol=1e-9,
        atol=1e-11,
    )

    # Implicit differentiation through FGMRES preconditioned by LinearSolvePreconditioner.
    def objective(scale: jax.Array) -> jax.Array:
        op = la.DenseLinearOperator(scale * jnp.asarray(outer_matrix))
        solved = la.solve(la.LinearSystem(op), jnp.asarray(rhs), policy=fgmres_policy)
        return jnp.sum(solved.value * jnp.asarray(probe))

    grad_val = jax.grad(objective)(jnp.asarray(1.5, dtype=jnp.float64))
    expected_grad = -float(np.dot(probe, expected)) / (1.5**2)
    np.testing.assert_allclose(float(grad_val), expected_grad, rtol=1e-9, atol=1e-11)


@pytest.mark.strict_jax
@pytest.mark.parametrize("method", ("cyclic-reduction", "thomas"))
@pytest.mark.parametrize("block_size", (4, 10))
def test_block_tridiagonal_real_factor_complex_rhs_strict_jax(
    method: la.TridiagonalLineMethod,
    block_size: int,
) -> None:
    lower, diagonal, upper, _ = _make_block_tridiagonal(
        (2,), 7, block_size, complex_valued=False, seed=1100 + block_size
    )
    rng = np.random.default_rng(1150 + block_size)
    rhs = rng.normal(size=(2, 7, block_size)) + 1j * rng.normal(size=(2, 7, block_size))
    factor = la.factor_block_tridiagonal(
        jnp.asarray(lower, dtype=jnp.float64),
        jnp.asarray(diagonal, dtype=jnp.float64),
        jnp.asarray(upper, dtype=jnp.float64),
        method=method,
    )
    primal = jax.jit(
        lambda f, b: la.solve_factored_block_tridiagonal(f, b, adjoint=False)
    )(factor, jnp.asarray(rhs, dtype=jnp.complex128))
    adjoint = jax.jit(
        lambda f, b: la.solve_factored_block_tridiagonal(f, b, adjoint=True)
    )(factor, jnp.asarray(rhs, dtype=jnp.complex128))

    assert bool(primal.successful) and bool(adjoint.successful)
    assert bool(jnp.isnan(primal.residual_norm))
    assert bool(jnp.isnan(adjoint.residual_norm))
    expected_primal = _solve_dense_batch(
        lower.astype(np.complex128),
        diagonal.astype(np.complex128),
        upper.astype(np.complex128),
        rhs,
        adjoint=False,
    )
    expected_adjoint = _solve_dense_batch(
        lower.astype(np.complex128),
        diagonal.astype(np.complex128),
        upper.astype(np.complex128),
        rhs,
        adjoint=True,
    )
    np.testing.assert_allclose(
        np.asarray(primal.value), expected_primal, rtol=1e-11, atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(adjoint.value), expected_adjoint, rtol=1e-11, atol=1e-12
    )


def test_tridiagonal_axis_bool_and_group_slice_contracts() -> None:
    lower, diagonal, upper, rhs = _make_block_tridiagonal(
        (2,), 5, 2, complex_valued=False, seed=1200
    )
    with pytest.raises(TypeError, match="exact integer"):
        la.solve_tridiagonal_lines(
            lower[..., 0, 0],
            diagonal[..., 0, 0],
            upper[..., 0, 0],
            rhs[..., 0],
            True,
        )
    with pytest.raises(ValueError, match="out of bounds"):
        la.solve_tridiagonal_lines(
            lower[..., 0, 0],
            diagonal[..., 0, 0],
            upper[..., 0, 0],
            rhs[..., 0],
            3,
        )
    with pytest.raises(TypeError, match="exact integer"):
        la.factor_block_tridiagonal(lower, diagonal, upper, axis=True)

    factor = la.factor_block_tridiagonal(lower, diagonal, upper)
    with pytest.raises(TypeError, match="exact integer"):
        la.BlockTridiagonalLinePreconditioner((factor,), line_axis=True)
    with pytest.raises(TypeError, match="real number"):
        la.ProbedBlockTridiagonalPreconditionerBuilder((4, 5), 4, 1, pivot_tolerance=True)
    with pytest.raises(ValueError, match="out of bounds"):
        la.ProbedBlockTridiagonalPreconditionerBuilder(
            (4, 5), 4, 1, group_slices=(slice(0, 10),)
        )
    with pytest.raises(ValueError, match="out of bounds"):
        la.ProbedBlockTridiagonalPreconditionerBuilder(
            (4, 5), 4, 1, group_slices=(slice(-6, 4),)
        )

    # Out-of-order group_slices must partition cleanly and match dense oracle.
    grid_shape = (4, 5)
    operator, exp_l, exp_d, exp_u = _stencil_operator_on_grid(
        grid_shape,
        component_count=4,
        line_axis=1,
        stencil="star-1",
        periodic_axes=(True, False),
        seed=1205,
    )
    out_of_order = (slice(2, 4), slice(0, 2))
    builder = la.ProbedBlockTridiagonalPreconditionerBuilder(
        grid_shape,
        4,
        1,
        stencil="star-1",
        periodic_axes=(True, False),
        group_slices=out_of_order,
    )
    prec = builder.prepare(operator, materialization=la.MaterializationPolicy())
    test_rhs = np.random.default_rng(1206).normal(size=(*grid_shape, 4))
    expected_out = np.zeros_like(test_rhs)
    expected_adj = np.zeros_like(test_rhs)
    for grp in out_of_order:
        expected_out[..., grp] = _solve_dense_batch(
            exp_l[..., grp, grp],
            exp_d[..., grp, grp],
            exp_u[..., grp, grp],
            test_rhs[..., grp],
            adjoint=False,
        )
        expected_adj[..., grp] = _solve_dense_batch(
            exp_l[..., grp, grp],
            exp_d[..., grp, grp],
            exp_u[..., grp, grp],
            test_rhs[..., grp],
            adjoint=True,
        )
    np.testing.assert_allclose(
        np.asarray(prec.apply(jnp.asarray(test_rhs))),
        expected_out,
        rtol=1e-11,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(prec.apply_adjoint(jnp.asarray(test_rhs))),
        expected_adj,
        rtol=1e-11,
        atol=1e-12,
    )


def test_weighted_space_line_preconditioner_adjoint_and_transpose() -> None:
    grid_shape = (3, 5)
    component_count = 2
    rng = np.random.default_rng(1250)
    weights = jnp.asarray(
        0.5 + rng.uniform(0.1, 3.0, size=(*grid_shape, component_count)),
        dtype=jnp.float64,
    )
    space = la.ArraySpace(
        (*grid_shape, component_count),
        dtype=jnp.float64,
        pairing=la.DiagonalPairing(weights),
    )
    base_op, _, _, _ = _stencil_operator_on_grid(
        grid_shape,
        component_count,
        line_axis=1,
        stencil="star-1",
        periodic_axes=(False, False),
        seed=1251,
    )
    matrix = la.materialize(base_op, la.MaterializationPolicy())
    op = la.DenseLinearOperator(matrix, source=space, target=space)
    builder = la.ProbedBlockTridiagonalPreconditionerBuilder(
        grid_shape, component_count, line_axis=1, stencil="star-1"
    )
    prec = builder.prepare(op, materialization=la.MaterializationPolicy())
    u = jnp.asarray(rng.normal(size=(*grid_shape, component_count)), dtype=jnp.float64)
    v = jnp.asarray(rng.normal(size=(*grid_shape, component_count)), dtype=jnp.float64)
    np.testing.assert_allclose(
        float(space.inner(prec.apply_adjoint(v), u)),
        float(space.inner(v, prec.apply(u))),
        rtol=1e-12,
        atol=1e-13,
    )

    policy = la.LinearSolvePolicy(
        la.GMRES(restart=15),
        tolerance=la.TolerancePolicy(relative=1e-11, absolute=0.0, max_steps=40),
        preconditioning=la.PreconditioningPolicy(builder),
    )
    prepared = la.prepare(la.LinearSystem(op), policy)
    adj_res = la.solve_adjoint(prepared, u)
    trans_res = la.solve_transpose(prepared, u)
    assert int(adj_res.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(trans_res.status) == int(la.LinearSolveStatus.SUCCESS)

    w_flat = np.asarray(weights).reshape((-1,))
    mat_np = np.asarray(matrix)
    adj_matrix = (mat_np.T * w_flat[None, :]) / w_flat[:, None]
    expected_adj = np.linalg.solve(adj_matrix, np.asarray(u).reshape((-1,))).reshape(
        u.shape
    )
    expected_trans = np.linalg.solve(mat_np.T, np.asarray(u).reshape((-1,))).reshape(
        u.shape
    )
    np.testing.assert_allclose(
        np.asarray(adj_res.value), expected_adj, rtol=1e-9, atol=1e-11
    )
    np.testing.assert_allclose(
        np.asarray(trans_res.value), expected_trans, rtol=1e-9, atol=1e-11
    )


def test_singular_and_mixed_precision_linear_solve_preconditioner_contracts() -> None:
    singular_matrix = np.eye(4, dtype=np.float64)
    singular_matrix[2, :] = 0.0
    singular_op = la.DenseLinearOperator(jnp.asarray(singular_matrix))
    singular_prec = la.LinearSolvePreconditioner(
        singular_op, la.LinearSolvePolicy(la.DenseLU())
    )
    rhs = jnp.asarray([1.0, 2.0, 3.0, 4.0], dtype=jnp.float64)
    assert bool(singular_prec.preparation_failed)
    assert bool(jnp.all(jnp.isnan(singular_prec.apply(rhs))))
    assert bool(jnp.all(jnp.isnan(singular_prec.apply_adjoint(rhs))))

    outer = la.solve(
        la.LinearSystem(la.IdentityLinearOperator(singular_op.source)),
        rhs,
        policy=la.LinearSolvePolicy(
            la.GMRES(restart=4),
            preconditioning=la.PreconditioningPolicy(singular_prec),
            failure=la.FailurePolicy("status"),
        ),
    )
    assert int(outer.status) == int(la.LinearSolveStatus.BREAKDOWN)

    # Mixed-precision DenseLU with adaptive iterative refinement is not stationary.
    well_cond = la.DenseLinearOperator(jnp.asarray(3.0 * np.eye(4, dtype=np.float64)))
    mp_prec = la.LinearSolvePreconditioner(
        well_cond,
        la.LinearSolvePolicy(
            la.DenseLU(),
            precision=la.MixedPrecisionPolicy(
                factorization_dtype=jnp.float32,
                maximum_refinement_steps=2,
            ),
        ),
    )
    assert not mp_prec.properties.linear
    assert not mp_prec.properties.stationary
    cost = mp_prec.cost_for(well_cond)
    assert cost.storage_bytes > 0
    assert cost.apply_workspace_bytes_per_rhs > 0


def test_iterative_linear_solve_preconditioner_apply_adjoint_reuses_prepared_inner() -> (
    None
):
    grid_shape = (3, 4)
    component_count = 2
    base_op, _, _, _ = _stencil_operator_on_grid(
        grid_shape,
        component_count,
        line_axis=1,
        stencil="star-1",
        periodic_axes=(False, False),
        seed=1300,
    )
    matrix = la.materialize(base_op, la.MaterializationPolicy())
    dense_op = la.DenseLinearOperator(
        matrix, source=base_op.source, target=base_op.target
    )

    prepare_calls = 0
    inner_builder = la.ProbedBlockTridiagonalPreconditionerBuilder(
        grid_shape, component_count, line_axis=1, stencil="star-1"
    )

    class _CountingBuilder(la.AbstractPreconditionerBuilder):
        @property
        def builder_id(self) -> str:
            return inner_builder.builder_id

        @property
        def default_refresh(self) -> la.PreconditionerRefreshPolicy:
            return inner_builder.default_refresh

        def properties_for(
            self, setup_operator: la.AbstractLinearOperator, /
        ) -> la.PreconditionerProperties:
            return inner_builder.properties_for(setup_operator)

        def cost_for(
            self,
            setup_operator: la.AbstractLinearOperator,
            /,
            *,
            materialization: la.MaterializationPolicy | None = None,
        ) -> la.PreconditionerCostEstimate:
            return inner_builder.cost_for(setup_operator, materialization=materialization)

        def prepare(
            self,
            setup_operator: la.AbstractLinearOperator,
            /,
            *,
            materialization: la.MaterializationPolicy,
        ) -> la.AbstractPreconditioner:
            nonlocal prepare_calls
            prepare_calls += 1
            return inner_builder.prepare(setup_operator, materialization=materialization)

        def refresh(
            self,
            preconditioner: la.AbstractPreconditioner,
            setup_operator: la.AbstractLinearOperator,
            /,
            *,
            materialization: la.MaterializationPolicy,
        ) -> la.AbstractPreconditioner:
            return inner_builder.refresh(
                preconditioner, setup_operator, materialization=materialization
            )

    inner_policy = la.LinearSolvePolicy(
        la.GMRES(restart=8),
        tolerance=la.TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=24),
        preconditioning=la.PreconditioningPolicy(_CountingBuilder()),
    )
    nested = la.LinearSolvePreconditioner(dense_op, inner_policy)
    assert prepare_calls == 1

    rhs = jnp.asarray(
        np.random.default_rng(1301).normal(size=(*grid_shape, component_count)),
        dtype=jnp.float64,
    )
    adj_out = nested.apply_adjoint(rhs)
    # Applying adjoint must reuse the already-probed inner preconditioner without re-probing.
    assert prepare_calls == 1
    expected_adj = np.linalg.solve(
        np.asarray(matrix).T, np.asarray(rhs).reshape((-1,))
    ).reshape(rhs.shape)
    np.testing.assert_allclose(np.asarray(adj_out), expected_adj, rtol=1e-8, atol=1e-10)


def test_mixed_precision_preconditioner_solve_adjoint_and_complex_self_adjoint_transpose() -> (
    None
):
    # 1. MixedPrecisionPolicy(preconditioner_dtype=float32) + solve_adjoint/solve_transpose.
    size = 8
    rng = np.random.default_rng(1350)
    matrix = 4.0 * np.eye(size, dtype=np.float64) + 0.2 * rng.normal(size=(size, size))
    rhs = jnp.asarray(rng.normal(size=(size,)), dtype=jnp.float64)
    op = la.DenseLinearOperator(jnp.asarray(matrix, dtype=jnp.float64))

    for krylov_dtype in (None, jnp.float32):
        mp_policy = la.LinearSolvePolicy(
            la.GMRES(restart=size),
            tolerance=la.TolerancePolicy(relative=1e-10, absolute=0.0, max_steps=20),
            preconditioning=la.PreconditioningPolicy(la.JacobiPreconditionerBuilder()),
            precision=la.MixedPrecisionPolicy(
                preconditioner_dtype=jnp.float32,
                krylov_dtype=krylov_dtype,
            ),
        )
        prepared = la.prepare(la.LinearSystem(op), mp_policy)
        adj_res = la.solve_adjoint(prepared, rhs)
        trans_res = la.solve_transpose(prepared, rhs)
        expected = np.linalg.solve(matrix.T, np.asarray(rhs))
        assert int(adj_res.status) == int(la.LinearSolveStatus.SUCCESS)
        assert int(trans_res.status) == int(la.LinearSolveStatus.SUCCESS)
        np.testing.assert_allclose(np.asarray(adj_res.value), expected, rtol=1e-7)
        np.testing.assert_allclose(np.asarray(trans_res.value), expected, rtol=1e-7)

    # 2. Complex self-adjoint preconditioner M^H = M has M^T = conj(M) != M.
    # For an exact Hermitian block-diagonal A = M^-1, preconditioning A^T with
    # M^T = conj(M) yields A^T M^T = I and converges in exactly 1 GMRES step.
    block_a = np.asarray([[4.0, 1.0 + 1.5j], [1.0 - 1.5j, 5.0]], dtype=np.complex128)
    block_b = np.asarray([[6.0, -0.5 + 2.0j], [-0.5 - 2.0j, 4.5]], dtype=np.complex128)
    herm_matrix = np.zeros((4, 4), dtype=np.complex128)
    herm_matrix[:2, :2] = block_a
    herm_matrix[2:, 2:] = block_b
    herm_op = la.DenseLinearOperator(jnp.asarray(herm_matrix))
    herm_prec = la.BlockDiagonalPreconditioner(
        (jnp.asarray(block_a), jnp.asarray(block_b)),
        space=herm_op.source,
        positive_definite=True,
    )
    assert herm_prec.properties.certifies("self_adjoint")
    complex_rhs = jnp.asarray(
        rng.normal(size=(4,)) + 1j * rng.normal(size=(4,)),
        dtype=jnp.complex128,
    )
    complex_policy = la.LinearSolvePolicy(
        la.GMRES(restart=4),
        tolerance=la.TolerancePolicy(relative=1e-12, absolute=0.0, max_steps=10),
        derivative_solve=la.LinearDerivativeSolvePolicy(
            relative_tolerance=1e-12, absolute_tolerance=0.0
        ),
        preconditioning=la.PreconditioningPolicy(herm_prec),
    )
    prepared_c = la.prepare(la.LinearSystem(herm_op), complex_policy)
    trans_c = la.solve_transpose(prepared_c, complex_rhs)
    assert int(trans_c.status) == int(la.LinearSolveStatus.SUCCESS)
    assert int(trans_c.diagnostics.iterations) == 1
    np.testing.assert_allclose(
        np.asarray(trans_c.value),
        np.linalg.solve(herm_matrix.T, np.asarray(complex_rhs)),
        rtol=1e-11,
        atol=1e-12,
    )

    # Implicit complex VJP through _implicit_custom_root also uses M^T = conj(M).
    complex_cotangent = jnp.asarray(
        rng.normal(size=(4,)) + 1j * rng.normal(size=(4,)),
        dtype=jnp.complex128,
    )

    def complex_solve_value(rhs_in: jax.Array) -> jax.Array:
        return la.solve(la.LinearSystem(herm_op), rhs_in, policy=complex_policy).value

    _, pullback = jax.vjp(complex_solve_value, complex_rhs)
    (rhs_cotangent,) = pullback(complex_cotangent)
    np.testing.assert_allclose(
        np.asarray(rhs_cotangent),
        np.linalg.solve(herm_matrix.T, np.asarray(complex_cotangent)),
        rtol=1e-10,
        atol=1e-12,
    )
