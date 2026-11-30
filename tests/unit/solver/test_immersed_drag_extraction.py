#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.solver._immersed_drag_extraction import (
    extract_pipe_momentum_deficit_drag,
    extract_shell_cauchy_wrench,
    FlowAxis,
    ImmersedDragExtractionResult,
)
from phydrax.typing import validate


def _sphere_quadrature(
    center: Array,
    radius: float,
    *,
    n_theta: int = 16,
    n_phi: int = 32,
    dtype: jnp.dtype = jnp.dtype(jnp.float64),
) -> tuple[Array, Array, Array]:
    """Exact tensor-product Gauss-Legendre x trapezoidal quadrature on a sphere."""
    xi_np, w_xi_np = np.polynomial.legendre.leggauss(n_theta)
    phi_np = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    dphi = 2.0 * np.pi / n_phi

    xi_grid, phi_grid = np.meshgrid(xi_np, phi_np, indexing="ij")
    sin_theta = np.sqrt(np.maximum(1.0 - xi_grid**2, 0.0))
    nx = sin_theta * np.cos(phi_grid)
    ny = sin_theta * np.sin(phi_grid)
    nz = xi_grid

    normals_np = np.stack((nx, ny, nz), axis=-1).reshape((-1, 3))
    weights_np = (
        (radius**2) * dphi * np.broadcast_to(w_xi_np[:, None], (n_theta, n_phi))
    ).reshape((-1,))

    normals = jnp.asarray(normals_np, dtype=dtype)
    weights = jnp.asarray(weights_np, dtype=dtype)
    points = center[None, :] + jnp.asarray(radius, dtype=dtype) * normals
    return points, normals, weights


def _disk_quadrature(
    radius: float,
    *,
    n_radial: int = 12,
    n_azimuth: int = 24,
    dtype: jnp.dtype = jnp.dtype(jnp.float64),
) -> tuple[Array, Array]:
    """Exact Gauss-Legendre quadrature in r^2 on a circular pipe cross-section."""
    s_np, w_s_np = np.polynomial.legendre.leggauss(n_radial)
    # Map [-1, 1] -> r^2 in [0, R^2]: r^2 = 0.5 * R^2 * (s + 1), d(r^2) = 0.5 * R^2 ds
    # Area element: r dr dphi = 0.5 d(r^2) dphi = 0.25 * R^2 * ds * dphi
    r_sq_np = 0.5 * (radius**2) * (s_np + 1.0)
    r_np = np.sqrt(r_sq_np)
    dphi = 2.0 * np.pi / n_azimuth
    w_radial_np = 0.25 * (radius**2) * dphi * w_s_np

    r_grid = np.broadcast_to(r_np[:, None], (n_radial, n_azimuth)).reshape((-1,))
    w_grid = np.broadcast_to(w_radial_np[:, None], (n_radial, n_azimuth)).reshape((-1,))
    return jnp.asarray(r_grid, dtype=dtype), jnp.asarray(w_grid, dtype=dtype)


def _stokes_translating_sphere_fields(
    points: Array,
    center: Array,
    sphere_radius: float,
    viscosity: float,
    far_field_velocity: Array,
    *,
    p_inf: float = 0.0,
) -> tuple[Array, Array, Array]:
    """Independent analytical Stokes solution past a stationary sphere of radius a."""
    dtype = points.dtype
    a = jnp.asarray(sphere_radius, dtype=dtype)
    mu = jnp.asarray(viscosity, dtype=dtype)
    u_inf = far_field_velocity.astype(dtype)

    def velocity_at(point: Array) -> Array:
        rel = point - center
        r = jnp.sqrt(jnp.sum(rel * rel))
        r_hat = rel / r
        u_dot_r = jnp.sum(u_inf * r_hat)
        c1 = jnp.asarray(0.75, dtype=dtype) * a / r
        c3 = jnp.asarray(0.25, dtype=dtype) * (a / r) ** 3
        return (
            u_inf
            - c1 * (u_inf + u_dot_r * r_hat)
            - c3 * (u_inf - jnp.asarray(3.0, dtype=dtype) * u_dot_r * r_hat)
        )

    def pressure_at(point: Array) -> Array:
        rel = point - center
        r = jnp.sqrt(jnp.sum(rel * rel))
        return jnp.asarray(p_inf, dtype=dtype) - jnp.asarray(
            1.5, dtype=dtype
        ) * mu * a * jnp.sum(u_inf * rel) / (r**3)

    velocity = jax.vmap(velocity_at)(points)
    velocity_gradient = jax.vmap(jax.jacfwd(velocity_at))(points)
    pressure = jax.vmap(pressure_at)(points)
    return velocity, velocity_gradient, pressure


def _stokes_rotating_sphere_fields(
    points: Array,
    center: Array,
    sphere_radius: float,
    angular_velocity: Array,
    *,
    p_inf: float = 0.0,
) -> tuple[Array, Array, Array]:
    """Independent analytical Stokes solution for a rotating sphere in quiescent fluid."""
    dtype = points.dtype
    a = jnp.asarray(sphere_radius, dtype=dtype)
    omega = angular_velocity.astype(dtype)

    def velocity_at(point: Array) -> Array:
        rel = point - center
        r = jnp.sqrt(jnp.sum(rel * rel))
        return ((a / r) ** 3) * jnp.cross(omega, rel)

    velocity = jax.vmap(velocity_at)(points)
    velocity_gradient = jax.vmap(jax.jacfwd(velocity_at))(points)
    pressure = jnp.full((points.shape[0],), p_inf, dtype=dtype)
    return velocity, velocity_gradient, pressure


@pytest.mark.strict_jax
def test_shell_cauchy_wrench_reproduces_exact_stokes_sphere_drag_and_split() -> None:
    center = jnp.asarray((0.3, -0.4, 0.7), dtype=jnp.float64)
    sphere_radius = 0.15
    shell_radius = 2.4 * sphere_radius
    viscosity = 1.3e-3
    far_field_velocity = jnp.asarray((0.25, -0.1, 0.05), dtype=jnp.float64)

    points, normals, weights = _sphere_quadrature(center, shell_radius)
    velocity, grad_u, pressure = _stokes_translating_sphere_fields(
        points,
        center,
        sphere_radius,
        viscosity,
        far_field_velocity,
        p_inf=0.0,
    )
    exact_drag = 6.0 * np.pi * viscosity * sphere_radius * far_field_velocity
    exact_pressure = 2.0 * np.pi * viscosity * sphere_radius * far_field_velocity
    exact_viscous = 4.0 * np.pi * viscosity * sphere_radius * far_field_velocity

    extract_jit = jax.jit(extract_shell_cauchy_wrench)
    result = extract_jit(
        velocity,
        grad_u,
        pressure,
        points,
        normals,
        weights,
        jnp.asarray(viscosity, dtype=jnp.float64),
        center,
        reference_ledger_force=exact_drag,
    )

    validate(result)
    assert isinstance(result, ImmersedDragExtractionResult)
    assert bool(result.finite)
    assert bool(result.valid)
    np.testing.assert_allclose(result.force, exact_drag, rtol=1.0e-12, atol=1.0e-15)
    np.testing.assert_allclose(
        result.pressure_contribution, exact_pressure, rtol=1.0e-12, atol=1.0e-15
    )
    np.testing.assert_allclose(
        result.viscous_contribution, exact_viscous, rtol=1.0e-12, atol=1.0e-15
    )
    np.testing.assert_allclose(result.torque, jnp.zeros((3,)), atol=1.0e-14)
    np.testing.assert_allclose(
        result.momentum_flux_contribution, jnp.zeros((3,)), atol=1.0e-15
    )
    np.testing.assert_allclose(
        result.wall_shear_contribution, jnp.zeros((3,)), atol=1.0e-15
    )
    assert result.ledger_comparison_residual is not None
    np.testing.assert_allclose(result.ledger_comparison_residual, 0.0, atol=1.0e-14)

    # Constant ambient pressure offset cancels over a closed shell
    ambient_result = extract_jit(
        velocity,
        grad_u,
        pressure + jnp.asarray(101.325, dtype=jnp.float64),
        points,
        normals,
        weights,
        jnp.asarray(viscosity, dtype=jnp.float64),
        center,
        reference_ledger_force=exact_drag,
    )
    np.testing.assert_allclose(
        ambient_result.force, exact_drag, rtol=1.0e-9, atol=1.0e-12
    )

    # Planted sign-error fault-adequacy controls: flipped normals and flipped pressure
    # MUST fail against exact Stokes drag by the exact analytical discrepancy.
    flipped_normal = extract_jit(
        velocity,
        grad_u,
        pressure,
        points,
        -normals,
        weights,
        jnp.asarray(viscosity, dtype=jnp.float64),
        center,
        reference_ledger_force=exact_drag,
    )
    assert flipped_normal.ledger_comparison_residual is not None
    expected_flip_error = 2.0 * float(jnp.linalg.norm(exact_drag))
    np.testing.assert_allclose(
        flipped_normal.ledger_comparison_residual, expected_flip_error, rtol=1.0e-12
    )
    assert float(flipped_normal.ledger_comparison_residual) > 0.5 * expected_flip_error

    flipped_pressure = extract_jit(
        velocity,
        grad_u,
        -pressure,
        points,
        normals,
        weights,
        jnp.asarray(viscosity, dtype=jnp.float64),
        center,
        reference_ledger_force=exact_drag,
    )
    assert flipped_pressure.ledger_comparison_residual is not None
    expected_pressure_flip_error = 2.0 * float(jnp.linalg.norm(exact_pressure))
    np.testing.assert_allclose(
        flipped_pressure.ledger_comparison_residual,
        expected_pressure_flip_error,
        rtol=1.0e-12,
    )


@pytest.mark.strict_jax
def test_shell_cauchy_wrench_reproduces_rotating_sphere_torque_and_shift() -> None:
    center = jnp.asarray((-0.2, 0.5, 0.1), dtype=jnp.float64)
    sphere_radius = 0.2
    shell_radius = 1.9 * sphere_radius
    viscosity = 2.5e-3
    omega = jnp.asarray((0.4, -0.7, 1.1), dtype=jnp.float64)
    far_field = jnp.asarray((0.12, 0.08, -0.05), dtype=jnp.float64)

    points, normals, weights = _sphere_quadrature(center, shell_radius)
    v_rot, g_rot, p_rot = _stokes_rotating_sphere_fields(
        points, center, sphere_radius, omega
    )
    v_tr, g_tr, p_tr = _stokes_translating_sphere_fields(
        points, center, sphere_radius, viscosity, far_field
    )

    # Pure rotation about center: zero net force, exact -8 pi mu a^3 Omega torque
    rot_result = extract_shell_cauchy_wrench(
        v_rot, g_rot, p_rot, points, normals, weights, viscosity, center
    )
    exact_torque = -8.0 * np.pi * viscosity * (sphere_radius**3) * omega
    assert bool(rot_result.valid)
    np.testing.assert_allclose(rot_result.force, jnp.zeros((3,)), atol=1.0e-14)
    np.testing.assert_allclose(rot_result.torque, exact_torque, rtol=1.0e-12)

    # Superposed translation + rotation with shifted reference center c' = c + shift:
    # tau(c') = tau(c) + (c - c') x F
    shift = jnp.asarray((0.35, -0.25, 0.15), dtype=jnp.float64)
    shifted_result = extract_shell_cauchy_wrench(
        v_rot + v_tr,
        g_rot + g_tr,
        p_rot + p_tr,
        points,
        normals,
        weights,
        viscosity,
        center + shift,
    )
    exact_force = 6.0 * np.pi * viscosity * sphere_radius * far_field
    expected_shifted_torque = exact_torque + jnp.cross(-shift, exact_force)
    assert bool(shifted_result.valid)
    np.testing.assert_allclose(shifted_result.force, exact_force, rtol=1.0e-12)
    np.testing.assert_allclose(
        shifted_result.torque, expected_shifted_torque, rtol=1.0e-12
    )


@pytest.mark.strict_jax
def test_shell_cauchy_wrench_optional_convective_momentum_flux() -> None:
    center = jnp.zeros((3,), dtype=jnp.float64)
    shell_radius = 1.0
    points, normals, weights = _sphere_quadrature(center, shell_radius)
    # Linear velocity u_x = alpha * x gives u . n = alpha * x * n_x,
    # -integral rho u_x (u . n) dS on sphere of radius R:
    # u = (alpha x, 0, 0) => u . n = alpha R n_x^2 => u_x (u . n) = alpha^2 R^2 n_x^3 (odd -> 0).
    # Use u = (U0 + alpha x, 0, 0): u_x (u . n) = (U0 + alpha R n_x)^2 n_x
    # = (U0^2 n_x + 2 U0 alpha R n_x^2 + alpha^2 R^2 n_x^3)
    # integral over sphere of radius R: 2 U0 alpha R * (4/3 pi R^2) = (8/3) pi U0 alpha R^3
    u0 = 0.5
    alpha = 0.3
    rho = 1.2
    u_x = u0 + alpha * points[:, 0]
    velocity = jnp.stack((u_x, jnp.zeros_like(u_x), jnp.zeros_like(u_x)), axis=-1)
    grad_u = jnp.zeros((points.shape[0], 3, 3), dtype=jnp.float64).at[:, 0, 0].set(alpha)
    pressure = jnp.zeros((points.shape[0],), dtype=jnp.float64)

    result = extract_shell_cauchy_wrench(
        velocity,
        grad_u,
        pressure,
        points,
        normals,
        weights,
        0.0,
        center,
        density=rho,
    )
    expected_flux_x = -rho * (8.0 / 3.0) * np.pi * u0 * alpha * (shell_radius**3)
    assert bool(result.valid)
    np.testing.assert_allclose(
        result.momentum_flux_contribution,
        jnp.asarray((expected_flux_x, 0.0, 0.0), dtype=jnp.float64),
        rtol=1.0e-12,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        result.force, result.momentum_flux_contribution, rtol=1.0e-12, atol=1.0e-14
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("flow_axis", [0, 1, 2], ids=["x", "y", "z"])
def test_pipe_momentum_deficit_reproduces_poiseuille_and_obstruction_drag(
    flow_axis: FlowAxis,
) -> None:
    radius = 0.05
    length = 0.4
    viscosity = 1.0e-3
    density = 1000.0
    u_max = 0.02

    r_in, w_in = _disk_quadrature(radius, n_radial=12, n_azimuth=24)
    r_out, w_out = _disk_quadrature(radius, n_radial=14, n_azimuth=28)

    u_poiseuille_in = u_max * (1.0 - (r_in / radius) ** 2)
    u_poiseuille_out = u_max * (1.0 - (r_out / radius) ** 2)

    axis_vec = jnp.zeros((3,), dtype=jnp.float64).at[flow_axis].set(1.0)
    vel_in = u_poiseuille_in[:, None] * axis_vec[None, :]
    vel_out = u_poiseuille_out[:, None] * axis_vec[None, :]

    # Case 1: Pure Hagen-Poiseuille pipe with zero obstruction drag
    dp_poiseuille = 4.0 * viscosity * u_max * length / (radius**2)
    area = np.pi * (radius**2)
    wall_shear_axis = -dp_poiseuille * area  # wall drags fluid backward
    p_in_pure = jnp.full_like(r_in, dp_poiseuille)
    p_out_pure = jnp.zeros_like(r_out)

    extract_jit = jax.jit(extract_pipe_momentum_deficit_drag, static_argnums=(6,))
    pure = extract_jit(
        vel_in,
        vel_out,
        p_in_pure,
        p_out_pure,
        w_in,
        w_out,
        flow_axis,
        jnp.asarray(density, dtype=jnp.float64),
        jnp.asarray(wall_shear_axis, dtype=jnp.float64) * axis_vec,
        reference_ledger_force=jnp.zeros((3,), dtype=jnp.float64),
    )

    validate(pure)
    assert bool(pure.finite)
    assert bool(pure.valid)
    np.testing.assert_allclose(pure.force, jnp.zeros((3,)), atol=1.0e-14)
    np.testing.assert_allclose(
        pure.pressure_contribution, dp_poiseuille * area * axis_vec, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        pure.wall_shear_contribution, wall_shear_axis * axis_vec, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        pure.momentum_flux_contribution, jnp.zeros((3,)), atol=1.0e-14
    )
    assert pure.ledger_comparison_residual is not None
    np.testing.assert_allclose(pure.ledger_comparison_residual, 0.0, atol=1.0e-14)

    # Case 2: Pipe + immersed obstruction with exact wake momentum deficit + body force
    # Perturbation delta_u(r) = eps * (1 - 2 (r/R)^2) integrates to zero flux (mass conserved)
    # while altering integral rho u^2 dA analytically.
    wake_eps = 0.004
    u_wake_out = u_poiseuille_out + wake_eps * (1.0 - 2.0 * (r_out / radius) ** 2)
    vel_wake_out = u_wake_out[:, None] * axis_vec[None, :]
    # Exact integrals over disk of radius R:
    # int u_pois^2 dA = (1/3) U_max^2 pi R^2
    # int 2 u_pois * eps (1 - 2 s) dA = 2 U_max eps pi R^2 * int_0^1 (1 - s)(1 - 2s) ds
    #   = 2 U_max eps pi R^2 * (1/6) = (1/3) U_max eps pi R^2
    # int eps^2 (1 - 2s)^2 dA = (1/3) eps^2 pi R^2
    delta_momentum_flux = -density * area * (u_max * wake_eps + wake_eps**2) / 3.0
    target_drag = 7.5e-5
    body_force_axis = 1.2e-5
    extra_dp = (target_drag - delta_momentum_flux - body_force_axis) / area
    p_in_drag = jnp.full_like(r_in, dp_poiseuille + extra_dp)

    # Include an off-axis lift component in reference_ledger_force to verify axial residual
    perp_axis = (flow_axis + 1) % 3
    ledger_3d = (
        jnp.zeros((3,), dtype=jnp.float64)
        .at[flow_axis]
        .set(target_drag)
        .at[perp_axis]
        .set(3.0e-5)
    )

    obstructed = extract_jit(
        vel_in,
        vel_wake_out,
        p_in_drag,
        p_out_pure,
        w_in,
        w_out,
        flow_axis,
        jnp.asarray(density, dtype=jnp.float64),
        jnp.asarray(wall_shear_axis, dtype=jnp.float64),
        body_force_integral=jnp.asarray(body_force_axis, dtype=jnp.float64) * axis_vec,
        reference_ledger_force=ledger_3d,
    )

    assert bool(obstructed.valid)
    np.testing.assert_allclose(
        obstructed.force, target_drag * axis_vec, rtol=1.0e-12, atol=1.0e-16
    )
    np.testing.assert_allclose(
        obstructed.momentum_flux_contribution,
        delta_momentum_flux * axis_vec,
        rtol=1.0e-12,
        atol=1.0e-16,
    )
    assert obstructed.ledger_comparison_residual is not None
    np.testing.assert_allclose(obstructed.ledger_comparison_residual, 0.0, atol=1.0e-15)

    # Planted sign-error control: reversing wall shear sign MUST fail cleanly
    wrong_wall_sign = extract_jit(
        vel_in,
        vel_wake_out,
        p_in_drag,
        p_out_pure,
        w_in,
        w_out,
        flow_axis,
        jnp.asarray(density, dtype=jnp.float64),
        jnp.asarray(-wall_shear_axis, dtype=jnp.float64),
        body_force_integral=jnp.asarray(body_force_axis, dtype=jnp.float64) * axis_vec,
        reference_ledger_force=ledger_3d,
    )
    assert wrong_wall_sign.ledger_comparison_residual is not None
    np.testing.assert_allclose(
        wrong_wall_sign.ledger_comparison_residual,
        2.0 * abs(wall_shear_axis),
        rtol=1.0e-12,
    )


@pytest.mark.strict_jax
def test_drag_extractors_validate_boundaries_and_differentiate() -> None:
    points, normals, weights = _sphere_quadrature(
        jnp.zeros((3,), dtype=jnp.float64), 0.5, n_theta=6, n_phi=12
    )
    vel = jnp.zeros_like(points)
    grad_u = jnp.zeros((points.shape[0], 3, 3), dtype=jnp.float64)
    pressure = jnp.zeros((points.shape[0],), dtype=jnp.float64)

    # Non-unit normals mark valid=False without host sync
    bad_normals = extract_shell_cauchy_wrench(
        vel, grad_u, pressure, points, 2.0 * normals, weights, 1.0e-3, (0.0, 0.0, 0.0)
    )
    assert bool(bad_normals.finite)
    assert not bool(bad_normals.valid)

    # Negative viscosity marks valid=False
    bad_mu = extract_shell_cauchy_wrench(
        vel, grad_u, pressure, points, normals, weights, -1.0e-3, (0.0, 0.0, 0.0)
    )
    assert bool(bad_mu.finite)
    assert not bool(bad_mu.valid)

    # NaN pressure marks finite=False and valid=False
    nan_pressure = pressure.at[0].set(jnp.nan)
    bad_nan = extract_shell_cauchy_wrench(
        vel, grad_u, nan_pressure, points, normals, weights, 1.0e-3, (0.0, 0.0, 0.0)
    )
    assert not bool(bad_nan.finite)
    assert not bool(bad_nan.valid)

    # Invalid flow_axis raises TypeError / ValueError
    ones = jnp.ones((4,), dtype=jnp.float64)
    with pytest.raises(ValueError, match="flow_axis"):
        extract_pipe_momentum_deficit_drag(
            ones,
            ones,
            ones,
            ones,
            ones,
            ones,
            # ty: ignore[invalid-argument-type]
            3,
            1.0,
            0.0,
        )
    with pytest.raises(TypeError, match="flow_axis"):
        extract_pipe_momentum_deficit_drag(
            ones,
            ones,
            ones,
            ones,
            ones,
            ones,
            # ty: ignore[invalid-argument-type]
            True,
            1.0,
            0.0,
        )

    # Differentiability through extract_shell_cauchy_wrench w.r.t. dynamic_viscosity
    vel_s, grad_s, press_s = _stokes_translating_sphere_fields(
        points,
        jnp.zeros((3,), dtype=jnp.float64),
        0.2,
        1.0e-3,
        jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float64),
    )

    def viscous_force_x(mu_val: Array) -> Array:
        return extract_shell_cauchy_wrench(
            vel_s,
            grad_s,
            press_s,
            points,
            normals,
            weights,
            mu_val,
            jnp.zeros((3,), dtype=jnp.float64),
        ).viscous_contribution[0]

    d_viscous_d_mu = jax.grad(viscous_force_x)(jnp.asarray(1.0e-3, dtype=jnp.float64))
    np.testing.assert_allclose(d_viscous_d_mu, 4.0 * np.pi * 0.2, rtol=1.0e-12)


@pytest.mark.strict_jax
def test_shell_extraction_exact_agreement_ad() -> None:
    center = jnp.zeros((3,), dtype=jnp.float64)
    sphere_radius = 0.2
    shell_radius = 1.6 * sphere_radius
    viscosity = 1.5e-3
    far_field = jnp.asarray((0.3, -0.1, 0.2), dtype=jnp.float64)
    points, normals, weights = _sphere_quadrature(center, shell_radius)
    vel, grad_u, press = _stokes_translating_sphere_fields(
        points, center, sphere_radius, viscosity, far_field
    )
    exact_drag = 6.0 * np.pi * viscosity * sphere_radius * far_field

    # H1: AD through ledger_comparison_residual at exact agreement (diff == 0) is finite
    def _residual_at_exact(mu_val: Array) -> Array:
        res = extract_shell_cauchy_wrench(
            vel,
            grad_u,
            press,
            points,
            normals,
            weights,
            mu_val,
            center,
            reference_ledger_force=exact_drag,
        )
        assert res.ledger_comparison_residual is not None
        return res.ledger_comparison_residual

    grad_res = jax.grad(_residual_at_exact)(jnp.asarray(viscosity, dtype=jnp.float64))
    assert bool(jnp.isfinite(grad_res))


def test_extraction_mixed_dtype_promotes_without_downcasting() -> None:
    center = jnp.zeros((3,), dtype=jnp.float64)
    sphere_radius = 0.2
    shell_radius = 1.6 * sphere_radius
    viscosity = 1.5e-3
    far_field = jnp.asarray((0.3, -0.1, 0.2), dtype=jnp.float64)
    points, normals, weights = _sphere_quadrature(center, shell_radius)
    vel, grad_u, press = _stokes_translating_sphere_fields(
        points, center, sphere_radius, viscosity, far_field
    )

    # H5: Mixed float32 velocity + float64 pressure/weights promotes to float64 (no downcasting)
    mixed_shell = extract_shell_cauchy_wrench(
        vel.astype(jnp.float32),
        grad_u,
        press,
        points,
        normals,
        weights,
        jnp.asarray(viscosity, dtype=jnp.float64),
        center,
    )
    assert mixed_shell.force.dtype == jnp.float64
    assert mixed_shell.torque.dtype == jnp.float64

    mixed_pipe = extract_pipe_momentum_deficit_drag(
        jnp.ones((4, 3), dtype=jnp.float32),
        jnp.ones((4, 3), dtype=jnp.float64),
        jnp.ones((4,), dtype=jnp.float64),
        jnp.zeros((4,), dtype=jnp.float64),
        jnp.full((4,), 0.25, dtype=jnp.float64),
        jnp.full((4,), 0.25, dtype=jnp.float64),
        0,
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(-0.2, dtype=jnp.float64),
    )
    assert mixed_pipe.force.dtype == jnp.float64
