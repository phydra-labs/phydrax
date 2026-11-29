#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Contract tests for Chebyshev BBFMM, nested H² operators, and H² preconditioners."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax import config as pxconfig
from phydrax.linalg import (
    ArraySpace,
    assemble_diagonal,
    DenseLinearOperator,
    GMRES,
    LinearSolvePolicy,
    LinearSystem,
    MaterializationPolicy,
    materialize,
    OperatorProperties,
    PCG,
    PreconditioningPolicy,
    solve,
    TolerancePolicy,
)
from phydrax.operators.integral import (
    CardinalRBFPreconditioner,
    ChebyshevBBFMMPlan,
    ExtendedSparseFormPreconditioner,
    h2_cholesky_logdet,
    M2LCompressionKind,
    NestedH2LinearOperator,
    partially_pivoted_aca,
)


type _KernelFn = Callable[[Array, Array], Array]


# ---------------------------------------------------------------------------
# Independent reference kernels and direct O(N^2) matvec helpers
# ---------------------------------------------------------------------------


def _pairwise_distance(x: Array, y: Array, /) -> Array:
    diff = x[:, None, :] - y[None, :, :]
    return jnp.sqrt(jnp.sum(diff * diff, axis=-1))


def _laplace_kernel(x: Array, y: Array, /) -> Array:
    r = _pairwise_distance(x, y)
    return jnp.where(r > 0.0, 1.0 / jnp.where(r > 0.0, r, 1.0), 0.0)


def _yukawa_kernel(kappa: float) -> _KernelFn:
    def kernel(x: Array, y: Array) -> Array:
        r = _pairwise_distance(x, y)
        safe_r = jnp.where(r > 0.0, r, 1.0)
        return jnp.where(r > 0.0, jnp.exp(-kappa * safe_r) / safe_r, 0.0)

    return kernel


def _matern32_kernel(lengthscale: float | Array) -> _KernelFn:
    def kernel(x: Array, y: Array) -> Array:
        diff = x[:, None, :] - y[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1)
        r = jnp.sqrt(jnp.maximum(r2, 0.0))
        scaled = jnp.sqrt(3.0) * r / lengthscale
        return (1.0 + scaled) * jnp.exp(-scaled)

    return kernel


def _gaussian_rbf_kernel(lengthscale: float | Array) -> _KernelFn:
    def kernel(x: Array, y: Array) -> Array:
        diff = x[:, None, :] - y[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1)
        return jnp.exp(-0.5 * r2 / (lengthscale * lengthscale))

    return kernel


def _helmholtz_complex_kernel(wavenumber: float) -> _KernelFn:
    def kernel(x: Array, y: Array) -> Array:
        r = _pairwise_distance(x, y)
        safe_r = jnp.where(r > 0.0, r, 1.0)
        return jnp.where(
            r > 0.0,
            jnp.exp(1.0j * wavenumber * safe_r) / safe_r,
            jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128),
        )

    return kernel


def _stokeslet_3d_kernel(x: Array, y: Array) -> Array:
    diff = x[:, None, :] - y[None, :, :]
    r2 = jnp.sum(diff * diff, axis=-1)
    r = jnp.sqrt(jnp.where(r2 > 0.0, r2, 1.0))
    eye = jnp.eye(3, dtype=x.dtype)[None, None, :, :]
    outer = diff[:, :, :, None] * diff[:, :, None, :]
    val = eye / r[:, :, None, None] + outer / (r[:, :, None, None] ** 3)
    return jnp.where((r2 > 0.0)[:, :, None, None], val, 0.0)


def _kelvin_elasticity_3d_kernel(poisson: float = 0.25) -> _KernelFn:
    factor = 1.0 / (16.0 * np.pi * (1.0 - poisson))
    c_iso = 3.0 - 4.0 * poisson

    def kernel(x: Array, y: Array) -> Array:
        diff = x[:, None, :] - y[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1)
        r = jnp.sqrt(jnp.where(r2 > 0.0, r2, 1.0))
        eye = jnp.eye(3, dtype=x.dtype)[None, None, :, :]
        outer = diff[:, :, :, None] * diff[:, :, None, :]
        val = factor * (
            c_iso * eye / r[:, :, None, None] + outer / (r[:, :, None, None] ** 3)
        )
        return jnp.where((r2 > 0.0)[:, :, None, None], val, 0.0)

    return kernel


def _direct_scalar_matvec(
    kernel: _KernelFn,
    target_pts: Array,
    source_pts: Array,
    weights: Array,
    /,
) -> Array:
    return kernel(target_pts, source_pts) @ weights


def _direct_tensor_matvec(
    kernel: _KernelFn,
    target_pts: Array,
    source_pts: Array,
    weights: Array,
    /,
) -> Array:
    return jnp.tensordot(kernel(target_pts, source_pts), weights, axes=([1, 3], [0, 1]))


def _sample_points(seed: int, count: int, dim: int, /) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(count, dim)).astype(np.float64)


# ---------------------------------------------------------------------------
# 1. 1D, 2D, and 3D scalar kernels & monotonic convergence with order p
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "kernel_name", "order"),
    [
        (1, "laplace", 5),
        (1, "matern32", 5),
        (1, "gaussian", 5),
        (1, "yukawa", 5),
        (2, "laplace", 5),
        (2, "matern32", 5),
        (2, "gaussian", 5),
        (2, "yukawa", 5),
        (3, "laplace", 5),
        (3, "matern32", 5),
        (3, "gaussian", 5),
        (3, "yukawa", 5),
    ],
    ids=[
        "1d-laplace",
        "1d-matern32",
        "1d-gaussian",
        "1d-yukawa",
        "2d-laplace",
        "2d-matern32",
        "2d-gaussian",
        "2d-yukawa",
        "3d-laplace",
        "3d-matern32",
        "3d-gaussian",
        "3d-yukawa",
    ],
)
def test_scalar_kernels_1d_2d_3d_match_direct_matvec(
    dim: int,
    kernel_name: str,
    order: int,
) -> None:
    count = 120 if dim < 3 else 96
    pts = _sample_points(100 + dim, count, dim)
    rng = np.random.default_rng(200 + dim)
    weights = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    kernels: dict[str, _KernelFn] = {
        "laplace": _laplace_kernel,
        "matern32": _matern32_kernel(0.6),
        "gaussian": _gaussian_rbf_kernel(0.6),
        "yukawa": _yukawa_kernel(1.5),
    }
    kernel = kernels[kernel_name]
    plan = ChebyshevBBFMMPlan(
        interpolation_order=order,
        leaf_size=12,
        admissibility=0.5,
        m2l_compression="svd",
        compression_tolerance=1.0e-10,
    )
    op = plan.build(pts, kernel)
    assert isinstance(op, NestedH2LinearOperator)
    assert op.evidence.far_block_count > 0
    approx = op.mv(weights)
    exact = _direct_scalar_matvec(kernel, jnp.asarray(pts), jnp.asarray(pts), weights)
    rel_err = float(jnp.linalg.norm(approx - exact) / jnp.linalg.norm(exact))
    assert rel_err < 1.0e-6


def test_monotonic_convergence_with_chebyshev_order() -> None:
    pts = _sample_points(314, 160, 2)
    rng = np.random.default_rng(315)
    weights = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    exact = _direct_scalar_matvec(
        _laplace_kernel, jnp.asarray(pts), jnp.asarray(pts), weights
    )
    errors: list[float] = []
    for order in (2, 3, 4, 5):
        plan = ChebyshevBBFMMPlan(
            interpolation_order=order,
            leaf_size=12,
            admissibility=0.8,
            m2l_compression="none",
        )
        op = plan.build(pts, _laplace_kernel)
        approx = op.mv(weights)
        errors.append(float(jnp.linalg.norm(approx - exact) / jnp.linalg.norm(exact)))
    assert errors[0] > errors[1] > errors[2] > errors[3]
    assert errors[-1] < 1.0e-6


def test_nonsymmetric_rectangular_point_clouds() -> None:
    src = _sample_points(401, 120, 2)
    tgt = _sample_points(402, 95, 2) + np.array([0.2, -0.1])
    rng = np.random.default_rng(403)
    x = jnp.asarray(rng.standard_normal(src.shape[0]), dtype=jnp.float64)
    kernel = _yukawa_kernel(2.0)
    plan = ChebyshevBBFMMPlan(
        interpolation_order=5,
        leaf_size=12,
        admissibility=0.55,
        m2l_compression="svd",
        compression_tolerance=1.0e-9,
    )
    op = plan.build(src, kernel, target_points=tgt)
    assert not op.symmetric_tree
    assert isinstance(op.source, ArraySpace) and isinstance(op.target, ArraySpace)
    assert op.source.shape == (120,)
    assert op.target.shape == (95,)
    approx = op.mv(x)
    exact = _direct_scalar_matvec(kernel, jnp.asarray(tgt), jnp.asarray(src), x)
    rel_err = float(jnp.linalg.norm(approx - exact) / jnp.linalg.norm(exact))
    assert rel_err < 1.0e-6


# ---------------------------------------------------------------------------
# 2. Matrix-valued 3D Stokeslet, Kelvin elasticity & rectangular multi-output
# ---------------------------------------------------------------------------


def test_matrix_valued_stokeslet_and_kelvin_elasticity_3d() -> None:
    pts = _sample_points(501, 120, 3)
    rng = np.random.default_rng(502)
    forces = jnp.asarray(rng.standard_normal((pts.shape[0], 3)), dtype=jnp.float64)
    plan = ChebyshevBBFMMPlan(
        interpolation_order=4,
        leaf_size=16,
        admissibility=0.55,
        m2l_compression="svd",
        compression_tolerance=1.0e-8,
    )
    topology = plan.prepare(pts)

    for kernel in (_stokeslet_3d_kernel, _kelvin_elasticity_3d_kernel(0.3)):
        op = topology.assemble(kernel)
        assert op.output_channels == 3
        assert op.input_channels == 3
        assert isinstance(op.source, ArraySpace) and isinstance(op.target, ArraySpace)
        assert op.source.shape == (pts.shape[0], 3)
        assert op.target.shape == (pts.shape[0], 3)
        approx = op.mv(forces)
        exact = _direct_tensor_matvec(kernel, jnp.asarray(pts), jnp.asarray(pts), forces)
        rel_err = float(jnp.linalg.norm(approx - exact) / jnp.linalg.norm(exact))
        assert rel_err < 1.0e-5


def test_rectangular_multioutput_kernel() -> None:
    src = _sample_points(510, 80, 2)
    tgt = _sample_points(511, 65, 2)
    rng = np.random.default_rng(512)
    x = jnp.asarray(rng.standard_normal((src.shape[0], 3)), dtype=jnp.float64)
    mix = jnp.asarray([[1.0, 0.3, -0.2], [-0.4, 0.8, 0.5]], dtype=jnp.float64)

    def rect_kernel(a: Array, b: Array) -> Array:
        diff = a[:, None, :] - b[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1)
        base = jnp.exp(-1.5 * r2)
        return base[:, :, None, None] * mix[None, None, :, :]

    plan = ChebyshevBBFMMPlan(
        interpolation_order=5,
        leaf_size=12,
        admissibility=0.6,
        m2l_compression="svd",
        compression_tolerance=1.0e-9,
    )
    op = plan.build(src, rect_kernel, target_points=tgt)
    assert isinstance(op.source, ArraySpace) and isinstance(op.target, ArraySpace)
    assert op.source.shape == (80, 3)
    assert op.target.shape == (65, 2)
    approx = op.mv(x)
    exact = _direct_tensor_matvec(rect_kernel, jnp.asarray(tgt), jnp.asarray(src), x)
    rel_err = float(jnp.linalg.norm(approx - exact) / jnp.linalg.norm(exact))
    assert rel_err < 1.0e-6


# ---------------------------------------------------------------------------
# 3. Fong-Darve SVD & ACA M2L compression + partially_pivoted_aca bridge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compression", ["svd", "aca"])
def test_m2l_compression_reduces_bytes_and_preserves_accuracy(
    compression: M2LCompressionKind,
) -> None:
    pts = _sample_points(601, 96, 3)
    rng = np.random.default_rng(602)
    weights = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    kernel = _gaussian_rbf_kernel(0.6)
    exact = _direct_scalar_matvec(kernel, jnp.asarray(pts), jnp.asarray(pts), weights)

    uncompressed_op = ChebyshevBBFMMPlan(
        interpolation_order=4,
        leaf_size=16,
        admissibility=0.6,
        m2l_compression="none",
    ).build(pts, kernel)

    compressed_op = ChebyshevBBFMMPlan(
        interpolation_order=4,
        leaf_size=16,
        admissibility=0.6,
        m2l_compression=compression,
        compression_tolerance=1.0e-6,
    ).build(pts, kernel)

    assert compressed_op.evidence.far_block_count > 0
    assert (
        compressed_op.evidence.resident_m2l_bytes
        < uncompressed_op.evidence.resident_m2l_bytes
    )
    assert compressed_op.evidence.m2l_compression_ratio > 1.0
    assert compressed_op.evidence.maximum_m2l_rank < compressed_op.nodes_per_cell

    approx = compressed_op.mv(weights)
    rel_err = float(jnp.linalg.norm(approx - exact) / jnp.linalg.norm(exact))
    assert rel_err < 1.0e-5


@pytest.mark.strict_jax
def test_partially_pivoted_aca_bridge_and_invalid_selector_refusal() -> None:
    x = _sample_points(610, 24, 3)
    y = _sample_points(611, 20, 3) + np.array([2.5, 0.0, 0.0])
    full = np.asarray(_laplace_kernel(jnp.asarray(x), jnp.asarray(y)))

    result = partially_pivoted_aca(
        full.shape[0],
        full.shape[1],
        lambda row: full[row, :],
        lambda col: full[:, col],
        tolerance=1.0e-8,
        maximum_rank=20,
    )
    assert result.converged
    assert result.rank < min(full.shape)
    recon = np.asarray(result.left_factor @ result.right_factor.T)
    assert np.linalg.norm(recon - full) / np.linalg.norm(full) < 1.0e-7

    with pytest.raises(ValueError, match="m2l_compression"):
        ChebyshevBBFMMPlan(m2l_compression="invalid")  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# 4. Exact mv/transpose_mv/adjoint_mv duality, block action, diagonal, jax.grad
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compression", ["none", "svd", "aca"])
def test_exact_transpose_and_complex_adjoint_duality(
    compression: M2LCompressionKind,
) -> None:
    src = _sample_points(701, 90, 2)
    tgt = _sample_points(702, 75, 2) + np.array([0.05, 0.05])
    rng = np.random.default_rng(703)

    c_kernel = _helmholtz_complex_kernel(3.5)
    op = ChebyshevBBFMMPlan(
        interpolation_order=4,
        leaf_size=12,
        admissibility=0.9,
        m2l_compression=compression,
        compression_tolerance=1.0e-7,
    ).build(src, c_kernel, target_points=tgt)

    x = jnp.asarray(
        rng.standard_normal(src.shape[0]) + 1.0j * rng.standard_normal(src.shape[0]),
        dtype=jnp.complex128,
    )
    y = jnp.asarray(
        rng.standard_normal(tgt.shape[0]) + 1.0j * rng.standard_normal(tgt.shape[0]),
        dtype=jnp.complex128,
    )
    ax = op.mv(x)
    a_t_y = op.transpose_mv(y)
    a_h_y = op.adjoint_mv(y)

    lhs_t = jnp.sum(ax * y)
    rhs_t = jnp.sum(x * a_t_y)
    assert float(jnp.abs(lhs_t - rhs_t) / jnp.abs(lhs_t)) < 1.0e-12

    lhs_h = jnp.vdot(y, ax)
    rhs_h = jnp.vdot(a_h_y, x)
    assert float(jnp.abs(lhs_h - rhs_h) / jnp.abs(lhs_h)) < 1.0e-12

    x_blk = jnp.stack((x, 2.0 * x - 1.0j * x), axis=-1)
    y_blk = jnp.stack((y, -0.5 * y + 1.0j * y), axis=-1)
    assert float(jnp.max(jnp.abs(op.mv_block(x_blk)[:, 0] - ax))) < 1.0e-12
    assert float(jnp.max(jnp.abs(op.transpose_mv_block(y_blk)[:, 0] - a_t_y))) < 1.0e-12
    assert float(jnp.max(jnp.abs(op.adjoint_mv_block(y_blk)[:, 0] - a_h_y))) < 1.0e-12


def test_assemble_diagonal_matches_materialized_diagonal() -> None:
    pts = _sample_points(720, 64, 2)
    op = ChebyshevBBFMMPlan(
        interpolation_order=4,
        leaf_size=12,
        admissibility=0.9,
        m2l_compression="svd",
    ).build(pts, _matern32_kernel(0.3), diagonal_shift=0.25)
    diag = assemble_diagonal(op)
    dense = materialize(
        op, MaterializationPolicy(max_entries=10_000, max_bytes=1_000_000)
    )
    assert float(jnp.max(jnp.abs(diag - jnp.diag(dense)))) < 1.0e-13


def test_jax_grad_wrt_kernel_lengthscale_matches_finite_differences() -> None:
    pts = _sample_points(730, 84, 2)
    rng = np.random.default_rng(731)
    x = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    y = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)

    topology = ChebyshevBBFMMPlan(
        interpolation_order=4,
        leaf_size=12,
        admissibility=0.9,
        m2l_compression="none",
    ).prepare(pts)

    @jax.jit
    def objective(lengthscale: Array) -> Array:
        op = topology.assemble(_gaussian_rbf_kernel(lengthscale))
        return jnp.sum(y * op.mv(x))

    theta0 = jnp.asarray(0.35, dtype=jnp.float64)
    grad_ad = float(jax.grad(objective)(theta0))
    eps = 1.0e-6
    grad_fd = float((objective(theta0 + eps) - objective(theta0 - eps)) / (2.0 * eps))
    assert abs(grad_ad - grad_fd) / max(abs(grad_fd), 1.0) < 1.0e-6


# ---------------------------------------------------------------------------
# 5. ExtendedSparseFormPreconditioner & CardinalRBFPreconditioner in Krylov
# ---------------------------------------------------------------------------


def test_extended_sparse_and_cardinal_preconditioners_slash_gmres_iterations() -> None:
    pts = _sample_points(801, 160, 2)
    rng = np.random.default_rng(802)
    rhs = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    kernel = _matern32_kernel(0.5)
    shift = 1.0e-3
    spd_props = OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={"self_adjoint": "asserted", "positive_definite": "asserted"},
    )
    op = ChebyshevBBFMMPlan(
        interpolation_order=4,
        leaf_size=16,
        admissibility=0.7,
        m2l_compression="svd",
        compression_tolerance=1.0e-8,
    ).build(pts, kernel, diagonal_shift=shift, properties=spd_props)

    tol_policy = TolerancePolicy(
        relative=1.0e-8,
        absolute=1.0e-10,
        max_steps=150,
    )
    unprecond = solve(
        LinearSystem(op),
        rhs,
        policy=LinearSolvePolicy(GMRES(restart=40), tolerance=tol_policy),
    )
    iters_base = int(unprecond.diagnostics.iterations)

    ext_precond = ExtendedSparseFormPreconditioner(op)
    res_ext = solve(
        LinearSystem(op),
        rhs,
        policy=LinearSolvePolicy(
            GMRES(restart=40),
            tolerance=tol_policy,
            preconditioning=PreconditioningPolicy(ext_precond, side="right"),
        ),
    )
    iters_ext = int(res_ext.diagnostics.iterations)
    assert bool(res_ext.successful)
    assert (
        float(jnp.linalg.norm(op.mv(res_ext.value) - rhs) / jnp.linalg.norm(rhs)) < 1.0e-7
    )
    assert iters_ext < iters_base
    assert iters_ext <= 5

    cardinal_precond = CardinalRBFPreconditioner(
        pts,
        kernel,
        stencil_size=16,
        diagonal_shift=shift,
        polynomial_degree=-1,
    )
    res_card = solve(
        LinearSystem(op),
        rhs,
        policy=LinearSolvePolicy(
            GMRES(restart=40),
            tolerance=tol_policy,
            preconditioning=PreconditioningPolicy(cardinal_precond, side="right"),
        ),
    )
    iters_card = int(res_card.diagnostics.iterations)
    assert bool(res_card.successful)
    assert (
        float(jnp.linalg.norm(op.mv(res_card.value) - rhs) / jnp.linalg.norm(rhs))
        < 1.0e-7
    )
    assert iters_card < iters_base
    assert iters_card * 4 <= iters_base

    # Verify polynomial-augmented cardinal weights annihilate linear polynomials.
    card_poly = CardinalRBFPreconditioner(
        pts,
        kernel,
        stencil_size=16,
        diagonal_shift=shift,
        polynomial_degree=1,
    )
    linear_fn = jnp.asarray(1.0 + 2.0 * pts[:, 0] - 0.5 * pts[:, 1], dtype=jnp.float64)
    assert float(jnp.max(jnp.abs(card_poly.apply(linear_fn)))) < 1.0e-10

    u = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    v = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    for precond in (ext_precond, cardinal_precond):
        lhs = jnp.vdot(v, precond.apply(u))
        rhs_d = jnp.vdot(precond.apply_adjoint(v), u)
        assert float(jnp.abs(lhs - rhs_d) / jnp.abs(lhs)) < 1.0e-11


@pytest.mark.strict_jax
def test_cardinal_small_stencil_and_vector_kernel() -> None:
    pts = _sample_points(820, 48, 2)
    rng = np.random.default_rng(821)
    card_small = CardinalRBFPreconditioner(
        pts,
        _matern32_kernel(0.3),
        stencil_size=4,
        diagonal_shift=1.0e-2,
    )
    vec = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    out = card_small.apply(vec)
    assert out.shape == (pts.shape[0],)
    assert bool(jnp.all(jnp.isfinite(out)))

    mix = jnp.asarray([[1.0, 0.2], [0.2, 1.3]], dtype=jnp.float64)

    def vec_kernel(a: Array, b: Array) -> Array:
        diff = a[:, None, :] - b[None, :, :]
        r = jnp.sqrt(jnp.sum(diff * diff, axis=-1))
        base = jnp.exp(-3.0 * r)
        return base[:, :, None, None] * mix[None, None, :, :]

    card_vec = CardinalRBFPreconditioner(
        pts,
        vec_kernel,
        stencil_size=8,
        diagonal_shift=1.0e-2,
    )
    vec2 = jnp.asarray(rng.standard_normal((pts.shape[0], 2)), dtype=jnp.float64)
    out2 = card_vec.apply(vec2)
    assert out2.shape == (pts.shape[0], 2)
    assert bool(jnp.all(jnp.isfinite(out2)))


def test_h2_cholesky_preconditioner_accelerates_pcg() -> None:
    pts = _sample_points(840, 128, 1)
    rng = np.random.default_rng(841)
    rhs = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    kernel = _matern32_kernel(0.25)
    shift = 1.0e-4
    spd_props = OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={"self_adjoint": "asserted", "positive_definite": "asserted"},
    )
    op = ChebyshevBBFMMPlan(
        interpolation_order=4,
        leaf_size=12,
        admissibility=0.9,
        m2l_compression="none",
    ).build(pts, kernel, diagonal_shift=shift, properties=spd_props)

    tol_policy = TolerancePolicy(relative=1.0e-9, absolute=1.0e-11, max_steps=120)
    res_plain = solve(
        LinearSystem(op),
        rhs,
        policy=LinearSolvePolicy(PCG(), tolerance=tol_policy),
    )
    chol_precond = h2_cholesky_logdet(op).factor.as_preconditioner()
    res_pcg = solve(
        LinearSystem(op),
        rhs,
        policy=LinearSolvePolicy(
            PCG(),
            tolerance=tol_policy,
            preconditioning=PreconditioningPolicy(chol_precond),
        ),
    )
    assert bool(res_pcg.successful)
    assert int(res_pcg.diagnostics.iterations) < int(res_plain.diagnostics.iterations)
    assert int(res_pcg.diagnostics.iterations) <= 3


# ---------------------------------------------------------------------------
# 6. h2_cholesky_logdet: exact logdet & solve, fail-closed non-PD, jax.jit/grad
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "kernel_kind"),
    [
        (1, "matern32"),
        (1, "gaussian"),
        (2, "matern32"),
        (2, "gaussian"),
    ],
)
def test_h2_cholesky_logdet_matches_dense_slogdet_and_solve(
    dim: int,
    kernel_kind: str,
) -> None:
    count = 96 if dim == 1 else 112
    pts = _sample_points(900 + dim, count, dim)
    rng = np.random.default_rng(910 + dim)
    rhs = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    kernel = (
        _matern32_kernel(0.6) if kernel_kind == "matern32" else _gaussian_rbf_kernel(0.6)
    )
    shift = 0.05
    op = ChebyshevBBFMMPlan(
        interpolation_order=5,
        leaf_size=12,
        admissibility=0.55,
        m2l_compression="svd",
        compression_tolerance=1.0e-10,
    ).build(pts, kernel)

    res = h2_cholesky_logdet(op, diagonal_shift=shift, tolerance=1.0e-7)
    assert bool(res.successful)
    assert float(res.sign) == 1.0
    assert float(res.relative_residual) < 1.0e-10
    assert res.factor.maximum_factor_block_size < pts.shape[0]

    k_exact = kernel(jnp.asarray(pts), jnp.asarray(pts)) + shift * jnp.eye(
        pts.shape[0], dtype=jnp.float64
    )
    sign_ref, logdet_ref = jnp.linalg.slogdet(k_exact)
    assert float(sign_ref) == 1.0
    rel_logdet_err = float(
        jnp.abs(res.logdet - logdet_ref) / jnp.maximum(jnp.abs(logdet_ref), 1.0)
    )
    assert rel_logdet_err < 1.0e-4

    x_h2 = res.solve_fn(rhs)
    x_ref = solve(LinearSystem(DenseLinearOperator(k_exact)), rhs).value
    rel_sol_err = float(jnp.linalg.norm(x_h2 - x_ref) / jnp.linalg.norm(x_ref))
    assert rel_sol_err < 1.0e-4


def test_h2_cholesky_logdet_fail_closed_on_non_pd_and_nonsymmetric() -> None:
    pts = _sample_points(950, 64, 1)
    rhs = jnp.ones((pts.shape[0],), dtype=jnp.float64)
    plan = ChebyshevBBFMMPlan(
        interpolation_order=4,
        leaf_size=12,
        admissibility=0.9,
        m2l_compression="none",
    )
    matern = _matern32_kernel(0.3)

    def neg_kernel(x: Array, y: Array) -> Array:
        return -matern(x, y)

    op_neg = plan.build(pts, neg_kernel, diagonal_shift=-0.1)
    res_neg = h2_cholesky_logdet(op_neg)
    assert not bool(res_neg.successful)
    assert float(res_neg.sign) == 0.0
    assert bool(jnp.isnan(res_neg.logdet))
    assert bool(jnp.all(jnp.isnan(res_neg.solve_fn(rhs))))

    op_indef = plan.build(pts, matern)
    res_indef = h2_cholesky_logdet(op_indef, diagonal_shift=-10.0)
    assert not bool(res_indef.successful)
    assert float(res_indef.sign) == 0.0
    assert bool(jnp.isnan(res_indef.logdet))

    def asym_kernel(x: Array, y: Array) -> Array:
        diff = x[:, None, 0] - y[None, :, 0]
        return jnp.exp(-diff * diff) + 0.5 * diff

    op_asym = plan.build(pts, asym_kernel, diagonal_shift=5.0)
    res_asym = h2_cholesky_logdet(op_asym)
    assert not bool(res_asym.successful)
    assert float(res_asym.sign) == 0.0
    assert bool(jnp.isnan(res_asym.logdet))


def test_h2_cholesky_logdet_jit_and_grad_gp_marginal_likelihood() -> None:
    pts = _sample_points(970, 80, 1)
    rng = np.random.default_rng(971)
    y_obs = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    kernel = _matern32_kernel(0.3)
    op = ChebyshevBBFMMPlan(
        interpolation_order=4,
        leaf_size=12,
        admissibility=0.9,
        m2l_compression="none",
    ).build(pts, kernel)

    jit_factor = jax.jit(
        lambda operator, shift: h2_cholesky_logdet(operator, diagonal_shift=shift)
    )
    res = jit_factor(op, jnp.asarray(0.1, dtype=jnp.float64))
    assert bool(res.successful)
    assert float(res.sign) == 1.0

    jit_solve = jax.jit(lambda factor, rhs: factor.solve(rhs))
    sol = jit_solve(res.factor, y_obs)
    rel_res = float(
        jnp.linalg.norm((op.mv(sol) + 0.1 * sol) - y_obs) / jnp.linalg.norm(y_obs)
    )
    assert rel_res < 1.0e-11

    @jax.jit
    def gp_nlml(noise_var: Array) -> Array:
        chol = h2_cholesky_logdet(op, diagonal_shift=noise_var)
        alpha = chol.solve(y_obs)
        return 0.5 * (
            jnp.dot(y_obs, alpha) + chol.logdet + pts.shape[0] * jnp.log(2.0 * jnp.pi)
        )

    s0 = jnp.asarray(0.15, dtype=jnp.float64)
    grad_ad = float(jax.grad(gp_nlml)(s0))
    eps = 1.0e-6
    grad_fd = float((gp_nlml(s0 + eps) - gp_nlml(s0 - eps)) / (2.0 * eps))
    assert abs(grad_ad - grad_fd) / max(abs(grad_fd), 1.0) < 1.0e-6


def test_h2_cholesky_logdet_single_leaf_and_multioutput() -> None:
    pts = _sample_points(990, 12, 2)
    rng = np.random.default_rng(991)
    mix = jnp.asarray([[1.0, 0.3], [0.3, 1.2]], dtype=jnp.float64)

    def mo_kernel(x: Array, y: Array) -> Array:
        diff = x[:, None, :] - y[None, :, :]
        r2 = jnp.sum(diff * diff, axis=-1)
        base = jnp.exp(-2.0 * r2)
        return base[:, :, None, None] * mix[None, None, :, :]

    op = ChebyshevBBFMMPlan(
        interpolation_order=3,
        leaf_size=16,
        admissibility=0.9,
        m2l_compression="none",
    ).build(pts, mo_kernel)
    assert op.evidence.tree_depth == 0
    res = h2_cholesky_logdet(op, diagonal_shift=0.1)
    assert bool(res.successful)
    k_dense = materialize(op, MaterializationPolicy(max_entries=5000, max_bytes=200_000))
    k_dense = k_dense + 0.1 * jnp.eye(k_dense.shape[0], dtype=jnp.float64)
    _, logdet_ref = jnp.linalg.slogdet(k_dense)
    assert float(jnp.abs(res.logdet - logdet_ref)) < 1.0e-11

    rhs = jnp.asarray(rng.standard_normal((pts.shape[0], 2)), dtype=jnp.float64)
    sol = res.solve(rhs)
    assert float(jnp.linalg.norm((op.mv(sol) + 0.1 * sol) - rhs)) < 1.0e-11


def test_jax_grad_default_svd_m2l_compression_with_padded_blocks() -> None:
    pts = _sample_points(995, 80, 2)
    rng = np.random.default_rng(996)
    x = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    y = jnp.asarray(rng.standard_normal(pts.shape[0]), dtype=jnp.float64)
    theta0 = jnp.asarray(0.25, dtype=jnp.float64)
    eps = jnp.asarray(1.0e-6, dtype=jnp.float64)

    for max_rank in (None, 4):
        topology = ChebyshevBBFMMPlan(
            interpolation_order=3,
            leaf_size=10,
            admissibility=0.9,
            m2l_compression="svd",
            maximum_m2l_rank=max_rank,
        ).prepare(pts)
        assert len(topology.far_pairs_static) > 0

        @jax.jit
        def objective(lengthscale: Array) -> Array:
            op = topology.assemble(_gaussian_rbf_kernel(lengthscale))
            return jnp.sum(y * op.mv(x))

        grad_ad = jax.grad(objective)(theta0)
        assert bool(jnp.isfinite(grad_ad))
        grad_fd = (objective(theta0 + eps) - objective(theta0 - eps)) / (2.0 * eps)
        assert abs(float(grad_ad - grad_fd)) / max(abs(float(grad_fd)), 1.0) < 1.0e-5


def test_h2_cholesky_logdet_complex_hermitian_pd() -> None:
    pts = _sample_points(997, 40, 1)
    rng = np.random.default_rng(998)
    rhs = jnp.asarray(
        rng.standard_normal(pts.shape[0]) + 1.0j * rng.standard_normal(pts.shape[0]),
        dtype=jnp.complex128,
    )

    def complex_hpd_kernel(x: Array, y: Array) -> Array:
        diff = x[:, None, 0] - y[None, :, 0]
        return jnp.exp(-(diff * diff) / 0.08) * jnp.exp(2.0j * diff)

    shift = 0.5
    op = ChebyshevBBFMMPlan(
        interpolation_order=5,
        leaf_size=8,
        admissibility=0.6,
        m2l_compression="svd",
        compression_tolerance=1.0e-10,
    ).build(pts, complex_hpd_kernel)
    assert op.evidence.far_block_count > 0

    res = h2_cholesky_logdet(op, diagonal_shift=shift, tolerance=1.0e-7)
    assert bool(res.successful)
    assert float(res.sign) == 1.0
    assert float(res.relative_residual) < 1.0e-10

    k_exact = complex_hpd_kernel(jnp.asarray(pts), jnp.asarray(pts)) + shift * jnp.eye(
        pts.shape[0], dtype=jnp.complex128
    )
    sign_ref, logdet_ref = jnp.linalg.slogdet(k_exact)
    assert float(jnp.real(sign_ref)) > 0.999999
    rel_logdet_err = float(
        jnp.abs(res.logdet - logdet_ref) / jnp.maximum(jnp.abs(logdet_ref), 1.0)
    )
    assert rel_logdet_err < 1.0e-4

    sol_h2 = res.solve(rhs)
    sol_ref = solve(LinearSystem(DenseLinearOperator(k_exact)), rhs).value
    rel_sol_err = float(jnp.linalg.norm(sol_h2 - sol_ref) / jnp.linalg.norm(sol_ref))
    assert rel_sol_err < 1.0e-4


def test_h2_scientific_identity_distinguishes_clouds_kernels_and_shifts() -> None:
    pts_a = _sample_points(1001, 48, 2)
    pts_b = _sample_points(1002, 48, 2)
    plan = ChebyshevBBFMMPlan(
        interpolation_order=3,
        leaf_size=12,
        admissibility=0.9,
        m2l_compression="none",
    )
    topo_a = plan.prepare(pts_a)
    topo_b = plan.prepare(pts_b)
    assert topo_a.topology_id != topo_b.topology_id

    op_gauss = topo_a.assemble(_gaussian_rbf_kernel(0.4))
    op_matern = topo_a.assemble(_matern32_kernel(0.4))
    assert op_gauss.evidence.evidence_id != op_matern.evidence.evidence_id
    assert op_gauss.operator_id != op_matern.operator_id

    op_shift_lo = topo_a.assemble(_gaussian_rbf_kernel(0.4), diagonal_shift=0.1)
    op_shift_hi = topo_a.assemble(_gaussian_rbf_kernel(0.4), diagonal_shift=10.0)
    assert op_shift_lo.operator_id != op_shift_hi.operator_id

    chol_lo = h2_cholesky_logdet(op_gauss, diagonal_shift=0.1)
    chol_hi = h2_cholesky_logdet(op_gauss, diagonal_shift=10.0)
    assert chol_lo.factor.factor_id != chol_hi.factor.factor_id
    assert (
        chol_lo.factor.as_preconditioner().preconditioner_id
        != chol_hi.factor.as_preconditioner().preconditioner_id
    )

    card_a = CardinalRBFPreconditioner(
        pts_a, _gaussian_rbf_kernel(0.4), stencil_size=8, diagonal_shift=0.1
    )
    card_b = CardinalRBFPreconditioner(
        pts_b, _gaussian_rbf_kernel(0.4), stencil_size=8, diagonal_shift=0.1
    )
    card_matern = CardinalRBFPreconditioner(
        pts_a, _matern32_kernel(0.4), stencil_size=8, diagonal_shift=0.1
    )
    assert card_a.preconditioner_id != card_b.preconditioner_id
    assert card_a.preconditioner_id != card_matern.preconditioner_id


def test_h2_operator_and_preconditioners_strict_jax_runtime() -> None:
    pts = _sample_points(1005, 48, 2)
    rhs = jnp.ones((pts.shape[0],), dtype=jnp.float64)
    kernel = _gaussian_rbf_kernel(0.4)
    # Prepare topology outside strict_jax until non-owned _morton.cell_geometry is strict.
    topology = ChebyshevBBFMMPlan(
        interpolation_order=3,
        leaf_size=12,
        admissibility=0.9,
        m2l_compression="svd",
    ).prepare(pts)

    with pxconfig.context(
        pxconfig.NumericsConfig(dtype_promotion="strict", rank_promotion="raise")
    ):
        op = topology.assemble(kernel, diagonal_shift=0.1)
        y = op.mv(rhs)
        yt = op.transpose_mv(rhs)
        yh = op.adjoint_mv(rhs)
        chol = h2_cholesky_logdet(op)
        ext = ExtendedSparseFormPreconditioner(op)
        card = CardinalRBFPreconditioner(pts, kernel, stencil_size=8, diagonal_shift=0.1)
        assert bool(jnp.all(jnp.isfinite(y)))
        assert bool(jnp.all(jnp.isfinite(yt)))
        assert bool(jnp.all(jnp.isfinite(yh)))
        assert bool(chol.successful)
        assert bool(jnp.all(jnp.isfinite(ext.apply(rhs))))
        assert bool(jnp.all(jnp.isfinite(card.apply(rhs))))
