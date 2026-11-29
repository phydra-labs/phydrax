#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for Wave 1 particle-continuum foundation primitives."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from scipy import integrate

from phydrax.discretization.particle import (
    AbstractSPHSmoothingKernel,
    AdhesionSPHKernel,
    B7SPHKernel,
    CohesionSPHKernel,
    CubicRidgeRegularizationPlan,
    CubicSplineSPHKernel,
    DenseParticleNeighborhoodPlan,
    invert_regularized_moment_matrix,
    particle_pair_geometry,
    ParticleExecutionPolicy,
    ParticleSetPlan,
    QuinticSplineSPHKernel,
    regularize_moment_matrix_cubic,
    sph_first_order_correction,
    SPHFirstOrderGradientCorrectionPlan,
    WendlandC2SPHKernel,
    WendlandC4SPHKernel,
    WendlandC6SPHKernel,
)
from phydrax.equations import LinearBarotropicMaterial
from phydrax.linalg import SmallLinearSolvePlan
from phydrax.rheology import (
    GeneralizedNewtonianLaw,
    YieldStressRegularization,
)


pytestmark = pytest.mark.strict_jax


type KernelConstructor = Callable[[int], AbstractSPHSmoothingKernel]

_ALL_KERNELS: tuple[tuple[str, KernelConstructor], ...] = (
    ("wendland-c2", WendlandC2SPHKernel),
    ("wendland-c4", WendlandC4SPHKernel),
    ("wendland-c6", WendlandC6SPHKernel),
    ("cubic-spline", CubicSplineSPHKernel),
    ("quintic-spline", QuinticSplineSPHKernel),
    ("b7", B7SPHKernel),
    ("cohesion", CohesionSPHKernel),
    ("adhesion", AdhesionSPHKernel),
)


def _reference_quality_np(matrix: np.ndarray) -> float:
    dim = matrix.shape[-1]
    mean_diag = float(np.trace(matrix)) / dim
    if mean_diag <= 0.0:
        return 0.0
    return float(np.linalg.det(matrix)) / (mean_diag**dim)


def _rotation_3d(angle_x: float, angle_y: float) -> np.ndarray:
    cx, sx = np.cos(angle_x), np.sin(angle_x)
    cy, sy = np.cos(angle_y), np.sin(angle_y)
    rx = np.asarray([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    return rx @ ry


def _rotation_2d(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.asarray([[c, -s], [s, c]], dtype=np.float64)


# ---------------------------------------------------------------------------
# 1. Cubic Ridge Moment Regularization
# ---------------------------------------------------------------------------


def test_cubic_ridge_plan_validation_and_identity() -> None:
    default_plan = CubicRidgeRegularizationPlan()
    same_plan = CubicRidgeRegularizationPlan(
        quality_target=0.1, newton_iterations=8, minimum_trace_scale=1.0e-12
    )
    other_plan = CubicRidgeRegularizationPlan(quality_target=0.25)
    assert default_plan.plan_id == same_plan.plan_id
    assert default_plan.plan_id != other_plan.plan_id

    for bad_target in (0.0, -0.1, 1.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="quality_target"):
            CubicRidgeRegularizationPlan(quality_target=bad_target)
    with pytest.raises(ValueError, match="newton_iterations"):
        CubicRidgeRegularizationPlan(newton_iterations=0)
    with pytest.raises(ValueError, match="newton_iterations"):
        CubicRidgeRegularizationPlan(newton_iterations=True)
    for bad_scale in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="minimum_trace_scale"):
            CubicRidgeRegularizationPlan(minimum_trace_scale=bad_scale)

    with pytest.raises(TypeError, match="CubicRidgeRegularizationPlan"):
        regularize_moment_matrix_cubic(
            jnp.eye(2, dtype=jnp.float64),
            plan="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="square"):
        regularize_moment_matrix_cubic(jnp.ones((2, 3), dtype=jnp.float64))
    with pytest.raises(ValueError, match="dimensions 1, 2, and 3"):
        regularize_moment_matrix_cubic(jnp.eye(4, dtype=jnp.float64))
    with pytest.raises(ValueError, match="real floating"):
        regularize_moment_matrix_cubic(jnp.eye(2, dtype=jnp.complex64))
    with pytest.raises(ValueError, match="solve_plan dimension"):
        invert_regularized_moment_matrix(
            jnp.eye(2, dtype=jnp.float64), solve_plan=SmallLinearSolvePlan(3)
        )


@pytest.mark.parametrize("quality_target", [0.05, 0.1, 0.25, 0.5], ids=lambda q: f"q={q}")
def test_cubic_ridge_quality_invariant_and_minimality_2d_3d(
    quality_target: float,
) -> None:
    rot2 = _rotation_2d(0.73)
    rot3 = _rotation_3d(0.41, -0.63)

    matrices_2d = np.stack(
        [
            np.eye(2, dtype=np.float64) * 2.5,
            rot2 @ np.diag([1.0, 0.01]) @ rot2.T,
            rot2 @ np.diag([1.0, 0.0]) @ rot2.T,
            rot2 @ np.diag([1.0, -0.25]) @ rot2.T,
            -np.eye(2, dtype=np.float64),
            np.zeros((2, 2), dtype=np.float64),
            np.asarray([[1.0, 0.4], [-0.2, 0.02]], dtype=np.float64),
        ],
        axis=0,
    )
    res2 = jax.jit(
        lambda m: regularize_moment_matrix_cubic(m, quality_target=quality_target)
    )(jnp.asarray(matrices_2d, dtype=jnp.float64))
    assert jnp.all(res2.successful)
    assert jnp.all(res2.shift >= 0.0)
    assert float(res2.shift[0]) == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_allclose(
        np.asarray(res2.regularized_matrix[0]), matrices_2d[0], atol=1e-15
    )

    for index in range(matrices_2d.shape[0]):
        reg_np = np.asarray(res2.regularized_matrix[index])
        q_ref = _reference_quality_np(reg_np)
        assert q_ref >= quality_target - 1e-12
        np.testing.assert_allclose(
            float(res2.final_quality[index]), q_ref, rtol=1e-12, atol=1e-12
        )
        if index in (1, 2, 3):
            np.testing.assert_allclose(q_ref, quality_target, rtol=1e-12, atol=1e-12)
            assert np.all(np.linalg.eigvalsh(reg_np) > 0.0)
            under = matrices_2d[index] + 0.99 * float(res2.shift[index]) * np.eye(2)
            assert (
                np.min(np.linalg.eigvalsh(under)) <= 0.0
                or _reference_quality_np(under) < quality_target
            )

    matrices_3d = np.stack(
        [
            np.eye(3, dtype=np.float64) * 3.0,
            rot3 @ np.diag([1.0, 0.2, 0.005]) @ rot3.T,
            rot3 @ np.diag([1.0, 0.0, 0.0]) @ rot3.T,
            rot3 @ np.diag([1.0, 0.5, -0.2]) @ rot3.T,
            # Indefinite matrix whose naive det / (tr/3)^3 == 81 > 1.
            rot3 @ np.diag([-1.0, -1.0, 3.0]) @ rot3.T,
            -np.eye(3, dtype=np.float64),
            np.zeros((3, 3), dtype=np.float64),
            np.asarray(
                [[1.0, 0.3, -0.1], [-0.2, 0.05, 0.4], [0.15, -0.05, 0.01]],
                dtype=np.float64,
            ),
        ],
        axis=0,
    )
    res3 = jax.jit(
        lambda m: regularize_moment_matrix_cubic(m, quality_target=quality_target)
    )(jnp.asarray(matrices_3d, dtype=jnp.float64))
    assert jnp.all(res3.successful)
    assert jnp.all(res3.shift >= 0.0)
    assert float(res3.shift[0]) == pytest.approx(0.0, abs=1e-15)

    for index in range(matrices_3d.shape[0]):
        reg_np = np.asarray(res3.regularized_matrix[index])
        q_ref = _reference_quality_np(reg_np)
        assert q_ref >= quality_target - 1e-12
        np.testing.assert_allclose(
            float(res3.final_quality[index]), q_ref, rtol=1e-12, atol=1e-12
        )
        if index in (1, 2, 3, 4):
            np.testing.assert_allclose(q_ref, quality_target, rtol=1e-11, atol=1e-12)
            eigs = np.linalg.eigvalsh(reg_np)
            assert np.all(eigs > 0.0)
            under = matrices_3d[index] + 0.99 * float(res3.shift[index]) * np.eye(3)
            assert (
                np.min(np.linalg.eigvalsh(under)) <= 0.0
                or _reference_quality_np(under) < quality_target
            )


def test_cubic_ridge_1d_and_nan_isolation() -> None:
    mats_1d = jnp.asarray([[[2.0]], [[0.0]], [[-1.5]], [[jnp.nan]]], dtype=jnp.float64)
    res = regularize_moment_matrix_cubic(mats_1d, quality_target=0.1)
    assert jnp.array_equal(res.successful, jnp.asarray([True, True, True, False]))
    assert float(res.shift[0]) == 0.0
    assert float(res.regularized_matrix[0, 0, 0]) == pytest.approx(2.0)
    assert float(res.regularized_matrix[1, 0, 0]) == pytest.approx(1e-12)
    assert float(res.regularized_matrix[2, 0, 0]) > 0.0


@pytest.mark.parametrize("scale", [1.0e-18, 1.0e18], ids=["scale=1e-18", "scale=1e+18"])
@pytest.mark.parametrize("dimension", [2, 3], ids=["2d", "3d"])
def test_cubic_ridge_fp32_extreme_scaling_and_inverse(
    scale: float, dimension: int
) -> None:
    if dimension == 2:
        rot = _rotation_2d(0.61)
        base = np.stack(
            [
                np.eye(2, dtype=np.float64),
                rot @ np.diag([1.0, 0.005]) @ rot.T,
                rot @ np.diag([1.0, 0.0]) @ rot.T,
                rot @ np.diag([1.0, -0.3]) @ rot.T,
            ],
            axis=0,
        )
    else:
        rot = _rotation_3d(0.37, 0.89)
        base = np.stack(
            [
                np.eye(3, dtype=np.float64),
                rot @ np.diag([1.0, 0.15, 0.004]) @ rot.T,
                rot @ np.diag([1.0, 0.0, 0.0]) @ rot.T,
                rot @ np.diag([1.0, 0.4, -0.2]) @ rot.T,
            ],
            axis=0,
        )
    unit_fp32 = jnp.asarray(base, dtype=jnp.float32)
    scaled_fp32 = jnp.asarray(base * scale, dtype=jnp.float32)

    unit_res = regularize_moment_matrix_cubic(unit_fp32, quality_target=0.1)
    scaled_res = regularize_moment_matrix_cubic(scaled_fp32, quality_target=0.1)

    assert jnp.all(unit_res.successful)
    assert jnp.all(scaled_res.successful)
    assert jnp.all(jnp.isfinite(scaled_res.regularized_matrix))
    assert jnp.all(jnp.isfinite(scaled_res.shift))
    assert jnp.all(scaled_res.final_quality >= jnp.float32(0.1 - 1e-5))
    # Exact scale equivariance across 36 orders of magnitude in FP32.
    np.testing.assert_allclose(
        np.asarray(scaled_res.shift, dtype=np.float64),
        np.asarray(unit_res.shift, dtype=np.float64) * scale,
        rtol=2e-5,
        atol=0.0,
    )

    inv_res = invert_regularized_moment_matrix(scaled_fp32, quality_target=0.1)
    assert jnp.all(inv_res.successful)
    assert jnp.all(jnp.isfinite(inv_res.inverse))
    product = inv_res.regularization.regularized_matrix @ inv_res.inverse
    expected_eye = np.broadcast_to(np.eye(dimension, dtype=np.float32), product.shape)
    np.testing.assert_allclose(np.asarray(product), expected_eye, rtol=2e-5, atol=2e-5)


def test_cubic_ridge_autodiff_and_jvp_finite_everywhere() -> None:
    rot3 = _rotation_3d(0.5, 0.9)
    anisotropic = jnp.asarray(
        rot3 @ np.diag([1.0, 0.2, 0.01]) @ rot3.T, dtype=jnp.float64
    )

    def shift_loss(matrix: Array) -> Array:
        return regularize_moment_matrix_cubic(matrix, quality_target=0.15).shift

    grad_ad = jax.jit(jax.grad(shift_loss))(anisotropic)
    assert jnp.all(jnp.isfinite(grad_ad))
    eps = 1.0e-6
    grad_fd = np.zeros((3, 3), dtype=np.float64)
    aniso_np = np.asarray(anisotropic)
    for row in range(3):
        for col in range(3):
            delta = np.zeros((3, 3), dtype=np.float64)
            delta[row, col] = eps
            plus = float(shift_loss(jnp.asarray(aniso_np + delta, dtype=jnp.float64)))
            minus = float(shift_loss(jnp.asarray(aniso_np - delta, dtype=jnp.float64)))
            grad_fd[row, col] = (plus - minus) / (2.0 * eps)
    np.testing.assert_allclose(np.asarray(grad_ad), grad_fd, rtol=1e-6, atol=1e-8)

    # Check finite grad and JVP at every boundary/singular/zero regime.
    probe_matrices = (
        jnp.eye(3, dtype=jnp.float64),
        jnp.diag(jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)),
        jnp.zeros((3, 3), dtype=jnp.float64),
        -jnp.eye(3, dtype=jnp.float64),
        jnp.eye(2, dtype=jnp.float64),
        jnp.diag(jnp.asarray([1.0, 0.0], dtype=jnp.float64)),
        jnp.zeros((2, 2), dtype=jnp.float64),
    )

    for mat in probe_matrices:

        def inv_trace(m: Array) -> Array:
            res = invert_regularized_moment_matrix(m, quality_target=0.1)
            return jnp.sum(res.regularization.regularized_matrix) + jnp.sum(res.inverse)

        grad_val = jax.grad(inv_trace)(mat)
        tangent = jnp.ones_like(mat) * jnp.asarray(1e-3, dtype=mat.dtype)
        primal, jvp_val = jax.jvp(
            lambda m: (
                regularize_moment_matrix_cubic(m, quality_target=0.1).regularized_matrix
            ),
            (mat,),
            (tangent,),
        )
        assert jnp.all(jnp.isfinite(grad_val))
        assert jnp.all(jnp.isfinite(primal))
        assert jnp.all(jnp.isfinite(jvp_val))

    # FP32 extreme scaling AD: regularization gradients are finite and scale-invariant.
    base_aniso = rot3 @ np.diag([1.0, 0.01, 0.01]) @ rot3.T
    small_fp32 = jnp.asarray(base_aniso * 1.0e-18, dtype=jnp.float32)
    large_fp32 = jnp.asarray(base_aniso * 1.0e18, dtype=jnp.float32)

    def reg_sum(m: Array) -> Array:
        return jnp.sum(
            regularize_moment_matrix_cubic(m, quality_target=0.1).regularized_matrix
        )

    g_small = jax.grad(reg_sum)(small_fp32)
    g_large = jax.grad(reg_sum)(large_fp32)
    assert jnp.all(jnp.isfinite(g_small))
    assert jnp.all(jnp.isfinite(g_large))
    np.testing.assert_allclose(
        np.asarray(g_small), np.asarray(g_large), rtol=1e-5, atol=1e-5
    )

    # Scale-normalized inverse gradient stays finite even at 1e-18 and 1e+18 in FP32.
    g_inv_small = jax.grad(
        lambda m: (
            jnp.sum(invert_regularized_moment_matrix(m, quality_target=0.1).inverse)
            * jnp.asarray(1.0e-18, dtype=jnp.float32)
        )
    )(small_fp32)
    g_inv_large = jax.grad(
        lambda m: (
            jnp.sum(invert_regularized_moment_matrix(m, quality_target=0.1).inverse)
            * jnp.asarray(1.0e18, dtype=jnp.float32)
        )
    )(large_fp32)
    assert jnp.all(jnp.isfinite(g_inv_small))
    assert jnp.all(jnp.isfinite(g_inv_large))


def test_cubic_ridge_minimum_unscaled_trace_continuity_and_sph_correction() -> None:
    """Verify unscaled trace floor eliminates the M=0 vs M=1e-20*I discontinuity."""
    floor = 1.0e-12
    plan = CubicRidgeRegularizationPlan(
        quality_target=0.1,
        minimum_trace_scale=floor,
        minimum_unscaled_trace=floor,
    )
    zero_mat = jnp.zeros((2, 2), dtype=jnp.float64)
    tiny_mat = jnp.asarray(1.0e-20, dtype=jnp.float64) * jnp.eye(2, dtype=jnp.float64)

    res_zero = regularize_moment_matrix_cubic(zero_mat, plan=plan)
    res_tiny = regularize_moment_matrix_cubic(tiny_mat, plan=plan)
    assert bool(res_zero.successful) and bool(res_tiny.successful)
    np.testing.assert_allclose(float(res_zero.shift), floor, rtol=1e-7, atol=1e-18)
    np.testing.assert_allclose(float(res_tiny.shift), floor, rtol=1e-7, atol=1e-18)
    np.testing.assert_allclose(
        np.asarray(res_tiny.regularized_matrix),
        np.asarray(res_zero.regularized_matrix),
        rtol=1e-7,
        atol=1e-18,
    )

    inv_zero = invert_regularized_moment_matrix(zero_mat, plan=plan)
    inv_tiny = invert_regularized_moment_matrix(tiny_mat, plan=plan)
    assert bool(inv_zero.successful) and bool(inv_tiny.successful)
    assert jnp.all(jnp.isfinite(inv_tiny.inverse))
    np.testing.assert_allclose(
        np.asarray(inv_tiny.regularization.regularized_matrix @ inv_tiny.inverse),
        np.eye(2, dtype=jnp.float64),
        rtol=1e-12,
        atol=1e-12,
    )

    # Verify sph_first_order_correction with cubic-ridge stays well-conditioned on tiny volumes.
    positions = jnp.asarray([[0.0, 0.0], [1.0e-5, 0.0], [0.0, 1.0e-5]], dtype=jnp.float64)
    particles = ParticleSetPlan(
        jnp.arange(3, dtype=jnp.int32),
        jnp.full((3,), 1.0e-18, dtype=jnp.float64),
        ambient_dimension=2,
    ).prepare()
    pairs = (
        DenseParticleNeighborhoodPlan(3).prepare(particles).build(positions).pair_relation
    )
    kernel = WendlandC2SPHKernel(2)
    h = 0.1
    density = jnp.full((3,), 1000.0, dtype=jnp.float64)
    execution = ParticleExecutionPolicy()
    corr_plan = SPHFirstOrderGradientCorrectionPlan(regularization_mode="cubic-ridge")

    def eval_corr(pos: Array) -> Array:
        geom = particle_pair_geometry(pos, pairs)
        phys = geom.valid & (geom.distance < kernel.support_radius(h))
        corr = sph_first_order_correction(
            corr_plan, particles, density, pairs, geom, phys, kernel, h, execution
        )
        return jnp.sum(corr.correction_matrix)

    geom0 = particle_pair_geometry(positions, pairs)
    phys0 = geom0.valid & (geom0.distance < kernel.support_radius(h))
    corr0 = sph_first_order_correction(
        corr_plan, particles, density, pairs, geom0, phys0, kernel, h, execution
    )
    assert bool(jnp.all(corr0.successful))
    assert bool(jnp.all(jnp.isfinite(corr0.correction_matrix)))
    assert bool(jnp.all(jnp.isfinite(jax.grad(eval_corr)(positions))))


# ---------------------------------------------------------------------------
# 2. LinearBarotropicMaterial
# ---------------------------------------------------------------------------


def test_linear_barotropic_material_contracts() -> None:
    material = LinearBarotropicMaterial(
        997.0,
        25.0,
        background_pressure=101.325,
        density_floor=1.0e-6,
    )
    same = LinearBarotropicMaterial(
        997.0,
        25.0,
        background_pressure=101.325,
        density_floor=1.0e-6,
    )
    different = LinearBarotropicMaterial(997.0, 25.0, background_pressure=0.0)
    assert material.material_id == same.material_id
    assert material.material_id != different.material_id

    rho0 = jnp.asarray(997.0, dtype=jnp.float64)
    assert float(material.pressure(rho0)) == pytest.approx(101.325)
    assert float(material.sound_speed(rho0)) == pytest.approx(25.0)
    assert float(material.specific_internal_energy(rho0)) == pytest.approx(0.0, abs=1e-15)

    for density_val in (720.0, 997.0, 1000.0, 1250.0):
        rho = jnp.asarray(density_val, dtype=jnp.float64)
        p = material.pressure(rho)
        np.testing.assert_allclose(
            float(p),
            25.0**2 * (density_val - 997.0) + 101.325,
            rtol=1e-14,
        )
        np.testing.assert_allclose(
            float(material.density_from_pressure(p)), density_val, rtol=1e-14
        )
        np.testing.assert_allclose(float(material.sound_speed(rho)), 25.0, rtol=1e-14)
        # Exact thermodynamic identity: de/drho == p(rho) / rho^2.
        de_drho = jax.grad(material.specific_internal_energy)(rho)
        np.testing.assert_allclose(
            float(de_drho),
            float(p / rho**2),
            rtol=1e-13,
            atol=1e-15,
        )
        # Strict convexity of volumetric internal energy U(rho) = rho * e(rho): U'' == c0^2 / rho.
        d2u = jax.grad(jax.grad(lambda r: r * material.specific_internal_energy(r)))(rho)
        np.testing.assert_allclose(float(d2u), 25.0**2 / density_val, rtol=1e-12)

    # FP32 dtype preservation under strict_jax.
    rho_fp32 = jnp.asarray([900.0, 997.0, 1100.0], dtype=jnp.float32)
    assert material.pressure(rho_fp32).dtype == jnp.float32
    assert material.sound_speed(rho_fp32).dtype == jnp.float32
    assert material.specific_internal_energy(rho_fp32).dtype == jnp.float32

    # Admissibility & invalid inputs.
    probe = jnp.asarray([997.0, 1.0e-6, 0.5e-6, jnp.nan], dtype=jnp.float64)
    assert jnp.array_equal(
        material.admissible(probe),
        jnp.asarray([True, True, False, False]),
    )
    with pytest.raises(Exception, match="invertible density range"):
        material.density_from_pressure(
            jnp.asarray(-1.0e9, dtype=jnp.float64)
        ).block_until_ready()
    with pytest.raises(ValueError, match="positive finite"):
        LinearBarotropicMaterial(0.0, 10.0)
    with pytest.raises(ValueError, match="positive finite"):
        LinearBarotropicMaterial(1.0, -5.0)
    with pytest.raises(ValueError, match="background pressure"):
        LinearBarotropicMaterial(1.0, 10.0, background_pressure=float("nan"))
    with pytest.raises(ValueError, match="density floor"):
        LinearBarotropicMaterial(1.0, 10.0, density_floor=0.0)


# ---------------------------------------------------------------------------
# 3. GeneralizedNewtonianLaw Enhancements
# ---------------------------------------------------------------------------


def test_rheology_yield_regularizations_and_zero_rate_gradients() -> None:
    papa = GeneralizedNewtonianLaw(
        "bingham",
        1.0,
        consistency_pa_s_n=2.5,
        yield_stress_pa=4.0,
        regularization_s=12.0,
        yield_regularization="papanastasiou",
    )
    be = GeneralizedNewtonianLaw(
        "bingham",
        1.0,
        consistency_pa_s_n=2.5,
        yield_stress_pa=4.0,
        regularization_s=12.0,
        yield_regularization="bercovier-engelman",
    )
    assert papa.law_id != be.law_id

    zero = jnp.asarray(0.0, dtype=jnp.float64)
    expected_zero = 2.5 + 4.0 * 12.0
    assert float(papa.viscosity(zero).viscosity_pa_s) == pytest.approx(
        expected_zero, rel=1e-14
    )
    assert float(be.viscosity(zero).viscosity_pa_s) == pytest.approx(
        expected_zero, rel=1e-14
    )

    rates = jnp.asarray([0.0, 1e-100, 1e-4, 0.5, 50.0], dtype=jnp.float64)
    be_eval = jax.jit(be.viscosity)(rates)
    assert jnp.all(be_eval.successful)
    eps = 1.0 / 12.0
    np.testing.assert_allclose(
        np.asarray(be_eval.viscosity_pa_s),
        2.5 + 4.0 / np.hypot(np.asarray(rates), eps),
        rtol=1e-14,
    )

    grad_papa_0 = jax.jit(jax.grad(lambda r: papa.viscosity(r).viscosity_pa_s))(zero)
    grad_be_0 = jax.jit(jax.grad(lambda r: be.viscosity(r).viscosity_pa_s))(zero)
    np.testing.assert_allclose(float(grad_papa_0), -0.5 * 4.0 * 12.0**2, rtol=1e-14)
    np.testing.assert_allclose(float(grad_be_0), 0.0, atol=1e-15)

    # FP32 extreme m = 1e18 Bercovier-Engelman stays finite and NaN-free at gdot = 0.
    be_huge_m = GeneralizedNewtonianLaw(
        "bingham",
        1.0,
        consistency_pa_s_n=1.0,
        yield_stress_pa=2.0,
        regularization_s=1.0e18,
        yield_regularization="bercovier-engelman",
    )
    zero_fp32 = jnp.asarray(0.0, dtype=jnp.float32)
    assert jnp.isfinite(be_huge_m.viscosity(zero_fp32).viscosity_pa_s)
    assert jnp.isfinite(
        jax.grad(lambda r: be_huge_m.viscosity(r).viscosity_pa_s)(zero_fp32)
    )

    with pytest.raises(ValueError):
        GeneralizedNewtonianLaw(
            "bingham",
            1.0,
            yield_regularization="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="physical bounds"):
        GeneralizedNewtonianLaw("power-law", 1.0, rate_regularization=-1.0e-3)


@pytest.mark.parametrize(
    "yield_reg",
    ["papanastasiou", "bercovier-engelman"],
    ids=["papanastasiou", "bercovier-engelman"],
)
def test_rheology_shear_thinning_rate_regularization(
    yield_reg: YieldStressRegularization,
) -> None:
    pl = GeneralizedNewtonianLaw(
        "power-law",
        1.0,
        consistency_pa_s_n=3.0,
        power_index=0.4,
        rate_regularization=1.0e-2,
    )
    hb = GeneralizedNewtonianLaw(
        "herschel-bulkley",
        1.0,
        consistency_pa_s_n=3.0,
        power_index=0.5,
        yield_stress_pa=5.0,
        regularization_s=20.0,
        yield_regularization=yield_reg,
        rate_regularization=1.0e-2,
    )
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    pl_eval = pl.viscosity(zero)
    hb_eval = hb.viscosity(zero)
    assert bool(pl_eval.viscosity_defined) and bool(pl_eval.successful)
    assert bool(hb_eval.viscosity_defined) and bool(hb_eval.successful)
    np.testing.assert_allclose(
        float(pl_eval.viscosity_pa_s), 3.0 * (1.0e-2) ** (0.4 - 1.0), rtol=1e-14
    )
    np.testing.assert_allclose(
        float(hb_eval.viscosity_pa_s),
        3.0 * (1.0e-2) ** (0.5 - 1.0) + 5.0 * 20.0,
        rtol=1e-14,
    )

    grad_pl_0 = jax.jit(jax.grad(lambda r: pl.viscosity(r).viscosity_pa_s))(zero)
    grad_hb_0 = jax.jit(jax.grad(lambda r: hb.viscosity(r).viscosity_pa_s))(zero)
    np.testing.assert_allclose(float(grad_pl_0), 0.0, atol=1e-15)
    expected_hb_grad_0 = -0.5 * 5.0 * 20.0**2 if yield_reg == "papanastasiou" else 0.0
    np.testing.assert_allclose(
        float(grad_hb_0), expected_hb_grad_0, rtol=1e-13, atol=1e-14
    )

    # Away from zero, AD matches central finite differences.
    probe = jnp.asarray(0.75, dtype=jnp.float64)
    grad_hb = jax.grad(lambda r: hb.viscosity(r).viscosity_pa_s)(probe)
    h = 1.0e-6
    fd_hb = (
        float(hb.viscosity(probe + h).viscosity_pa_s)
        - float(hb.viscosity(probe - h).viscosity_pa_s)
    ) / (2.0 * h)
    np.testing.assert_allclose(float(grad_hb), fd_hb, rtol=1e-8)


def test_rheology_maximum_apparent_viscosity_bounds() -> None:
    finite_laws: tuple[tuple[GeneralizedNewtonianLaw, float], ...] = (
        (
            GeneralizedNewtonianLaw(
                "power-law", 1.0, consistency_pa_s_n=1.7, power_index=1.0
            ),
            1.7,
        ),
        (
            GeneralizedNewtonianLaw(
                "power-law",
                1.0,
                consistency_pa_s_n=2.0,
                power_index=0.5,
                rate_regularization=0.01,
            ),
            20.0,
        ),
        (
            GeneralizedNewtonianLaw(
                "bingham",
                1.0,
                consistency_pa_s_n=2.0,
                yield_stress_pa=3.0,
                regularization_s=10.0,
                yield_regularization="papanastasiou",
            ),
            32.0,
        ),
        (
            GeneralizedNewtonianLaw(
                "bingham",
                1.0,
                consistency_pa_s_n=2.0,
                yield_stress_pa=3.0,
                regularization_s=10.0,
                yield_regularization="bercovier-engelman",
            ),
            32.0,
        ),
        (
            GeneralizedNewtonianLaw(
                "herschel-bulkley",
                1.0,
                consistency_pa_s_n=2.0,
                power_index=0.5,
                yield_stress_pa=3.0,
                regularization_s=10.0,
                yield_regularization="bercovier-engelman",
                rate_regularization=0.01,
            ),
            50.0,
        ),
        (
            GeneralizedNewtonianLaw(
                "carreau-yasuda",
                7.5,
                infinite_shear_viscosity_pa_s=0.3,
                power_index=0.4,
                yasuda_exponent=2.0,
            ),
            7.5,
        ),
        (
            # Cross model (Carreau-Yasuda with yasuda_exponent = 1 - n).
            GeneralizedNewtonianLaw(
                "carreau-yasuda",
                5.0,
                infinite_shear_viscosity_pa_s=0.1,
                power_index=0.35,
                yasuda_exponent=0.65,
            ),
            5.0,
        ),
    )
    grid = jnp.concatenate(
        [
            jnp.asarray([0.0], dtype=jnp.float64),
            jnp.geomspace(1e-8, 1e6, 64, dtype=jnp.float64),
        ]
    )
    for law, expected in finite_laws:
        mu_max = jax.jit(law.maximum_apparent_viscosity)()
        np.testing.assert_allclose(float(mu_max), expected, rtol=1e-14)
        evaluated = law.viscosity(grid).viscosity_pa_s
        assert jnp.all(evaluated <= mu_max + 1e-12)

    singular_pl = GeneralizedNewtonianLaw("power-law", 1.0, power_index=0.5)
    assert jnp.isinf(singular_pl.maximum_apparent_viscosity())

    dilatant_pl = GeneralizedNewtonianLaw(
        "power-law", 1.0, consistency_pa_s_n=2.0, power_index=1.5
    )
    assert jnp.isinf(dilatant_pl.maximum_apparent_viscosity())
    bounded = jax.jit(dilatant_pl.maximum_apparent_viscosity)(
        jnp.asarray(4.0, dtype=jnp.float64)
    )
    np.testing.assert_allclose(float(bounded), 4.0, rtol=1e-14)


# ---------------------------------------------------------------------------
# 4. SPH Smoothing Kernels & Analytical Hessian
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,kernel_cls", _ALL_KERNELS, ids=[k[0] for k in _ALL_KERNELS]
)
@pytest.mark.parametrize("dimension", [1, 2, 3], ids=["1d", "2d", "3d"])
def test_all_sph_kernels_exact_normalization_and_support(
    name: str,
    kernel_cls: KernelConstructor,
    dimension: int,
) -> None:
    kernel = kernel_cls(dimension)
    surface_area = {1: 2.0, 2: 2.0 * np.pi, 3: 4.0 * np.pi}[dimension]

    for smoothing_length in (1.0, 0.43):
        radius_max = kernel.support_factor * smoothing_length
        knots = [k * smoothing_length for k in range(1, int(kernel.support_factor))]
        integral, _ = integrate.quad(
            lambda r: (
                surface_area
                * (r ** (dimension - 1))
                * float(
                    kernel.value(
                        jnp.asarray(r, dtype=jnp.float64),
                        jnp.asarray(smoothing_length, dtype=jnp.float64),
                    )
                )
            ),
            0.0,
            radius_max,
            points=knots,
            epsabs=1e-12,
            epsrel=1e-12,
            limit=200,
        )
        np.testing.assert_allclose(integral, 1.0, rtol=1e-10, atol=1e-10)

        # Compact support vanishes at and outside support_radius.
        at_edge = kernel.value(
            jnp.asarray(radius_max, dtype=jnp.float64),
            jnp.asarray(smoothing_length, dtype=jnp.float64),
        )
        outside = kernel.value(
            jnp.asarray(1.05 * radius_max, dtype=jnp.float64),
            jnp.asarray(smoothing_length, dtype=jnp.float64),
        )
        assert float(at_edge) == pytest.approx(0.0, abs=1e-15)
        assert float(outside) == pytest.approx(0.0, abs=1e-15)

    # Physical sign checks for Akinci cohesion and adhesion kernels.
    if name == "cohesion":
        assert float(kernel.value(jnp.asarray(0.0, dtype=jnp.float64), 1.0)) < 0.0
        assert float(kernel.value(jnp.asarray(1.5, dtype=jnp.float64), 1.0)) > 0.0
    if name == "adhesion":
        assert float(kernel.value(jnp.asarray(0.0, dtype=jnp.float64), 1.0)) == 0.0
        assert float(kernel.value(jnp.asarray(0.5, dtype=jnp.float64), 1.0)) == 0.0
        assert float(kernel.value(jnp.asarray(1.5, dtype=jnp.float64), 1.0)) > 0.0


@pytest.mark.parametrize(
    "name,kernel_cls", _ALL_KERNELS, ids=[k[0] for k in _ALL_KERNELS]
)
@pytest.mark.parametrize("dimension", [1, 2, 3], ids=["1d", "2d", "3d"])
def test_all_sph_kernels_hessian_matches_autodiff_and_zero_safe(
    name: str,
    kernel_cls: KernelConstructor,
    dimension: int,
) -> None:
    kernel = kernel_cls(dimension)
    h = jnp.asarray(0.67, dtype=jnp.float64)

    # Choose interior points strictly away from piecewise knots and endpoints.
    if name == "adhesion":
        q_samples = (1.35, 1.65)
    elif kernel.support_factor >= 4.0:
        q_samples = (0.37, 1.43, 2.51, 3.39)
    elif kernel.support_factor >= 3.0:
        q_samples = (0.37, 1.43, 2.51)
    else:
        q_samples = (0.37, 1.43)

    direction_raw = np.asarray([0.6, -0.5, 0.625][:dimension], dtype=np.float64)
    direction = direction_raw / np.linalg.norm(direction_raw)

    for q_val in q_samples:
        r_val = jnp.asarray(q_val * float(h), dtype=jnp.float64)
        disp = jnp.asarray(direction * float(r_val), dtype=jnp.float64)

        # Radial 1st, 2nd, slope, and smoothing-length derivatives match jax.grad.
        d1_ref = jax.grad(lambda r: kernel.value(r, h))(r_val)
        d2_ref = jax.grad(lambda r: kernel.radial_derivative(r, h))(r_val)
        dh_ref = jax.grad(lambda h_: kernel.value(r_val, h_))(h)
        np.testing.assert_allclose(
            float(kernel.radial_derivative(r_val, h)),
            float(d1_ref),
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            float(kernel.radial_second_derivative(r_val, h)),
            float(d2_ref),
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            float(kernel.regularized_radial_slope(r_val, h)),
            float(d1_ref / r_val),
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            float(kernel.smoothing_length_derivative(r_val, h)),
            float(dh_ref),
            rtol=1e-11,
            atol=1e-11,
        )

        # Analytical Hessian matches jax.hessian(W(||x||, h)) to < 1e-11.
        hess_analytical = jax.jit(kernel.hessian)(disp, h)
        hess_ad = jax.hessian(lambda x: kernel.value(jnp.sqrt(jnp.sum(x * x)), h))(disp)
        np.testing.assert_allclose(
            np.asarray(hess_analytical),
            np.asarray(hess_ad),
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            np.asarray(hess_analytical),
            np.asarray(hess_analytical).T,
            rtol=1e-14,
            atol=1e-14,
        )

    # Exact r = 0 safety: finite, matches W''(0) * I, and jax.grad is NaN-free.
    zero_disp = jnp.zeros((dimension,), dtype=jnp.float64)
    zero_r = jnp.asarray(0.0, dtype=jnp.float64)
    hess_zero = jax.jit(kernel.hessian)(zero_disp, h)
    w_dd_zero = kernel.radial_second_derivative(zero_r, h)
    slope_zero = kernel.regularized_radial_slope(zero_r, h)
    assert jnp.all(jnp.isfinite(hess_zero))
    np.testing.assert_allclose(
        float(slope_zero), float(w_dd_zero), rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(hess_zero),
        float(w_dd_zero) * np.eye(dimension, dtype=np.float64),
        rtol=1e-13,
        atol=1e-13,
    )

    grad_x_zero = jax.jit(jax.grad(lambda x: jnp.sum(kernel.hessian(x, h))))(zero_disp)
    grad_h_zero = jax.jit(jax.grad(lambda h_: jnp.sum(kernel.hessian(zero_disp, h_))))(h)
    assert jnp.all(jnp.isfinite(grad_x_zero))
    assert jnp.all(jnp.isfinite(grad_h_zero))

    # Batched displacements and per-item smoothing lengths work cleanly.
    batch_disp = jnp.stack(
        [zero_disp, jnp.asarray(direction * 0.8, dtype=jnp.float64)], axis=0
    )
    batch_h = jnp.asarray([0.67, 0.55], dtype=jnp.float64)
    batch_hess = kernel.hessian(batch_disp, batch_h)
    assert batch_hess.shape == (2, dimension, dimension)
    assert jnp.all(jnp.isfinite(batch_hess))


def test_sph_kernel_invalid_dimensions_and_hessian_inputs() -> None:
    for _, kernel_cls in _ALL_KERNELS:
        for bad_dim in (0, 4, True):
            with pytest.raises(ValueError, match="dimensions 1, 2, and 3"):
                kernel_cls(bad_dim)

    kernel = WendlandC4SPHKernel(2)
    with pytest.raises(ValueError, match="kernel dimension"):
        kernel.hessian(jnp.zeros((3,), dtype=jnp.float64), 0.5)
    with pytest.raises(Exception, match="positive"):
        kernel.hessian(jnp.zeros((2,), dtype=jnp.float64), 0.0).block_until_ready()
    with pytest.raises(Exception, match="finite"):
        kernel.hessian(
            jnp.asarray([jnp.nan, 0.0], dtype=jnp.float64), 0.5
        ).block_until_ready()
