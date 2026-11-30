#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX verification of 3D magnetostatic core helpers and field providers."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.electromagnetics import (
    advance_phase,
    AffineCoilFieldProvider,
    BiotSavartCoilFieldProvider,
    compute_field_and_derivatives,
    FinitePermanentMagnetFieldProvider,
    MagneticFieldSample,
    MagnetostaticStatus,
    MovingMagnetState,
    pack_symmetric_traceless_gradient,
    PointDipoleMagneticFieldProvider,
    SuperposedMagneticFieldProvider,
    UniformWaveformMagneticFieldProvider,
    UniformWaveformState,
    unpack_symmetric_traceless_gradient,
    VACUUM_PERMEABILITY_SI,
)


pytestmark = pytest.mark.strict_jax


def _quat_from_axis_angle(axis: np.ndarray, angle: float) -> jnp.ndarray:
    unit = axis / float(np.linalg.norm(axis))
    half = 0.5 * angle
    return jnp.asarray(
        [math.cos(half), *(math.sin(half) * unit)],
        dtype=jnp.float64,
    )


def _cylinder_surface_quadrature(
    point: np.ndarray,
    radius: float,
    half_length: float,
    remanence_t: float,
    *,
    n_z: int = 64,
    n_phi: int = 64,
) -> np.ndarray:
    """Independent Biot-Savart surface-current oracle for an axially magnetized cylinder."""
    zg, wz = np.polynomial.legendre.leggauss(n_z)
    zp = half_length * zg
    wz = half_length * wz
    phi = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    dphi = 2.0 * math.pi / n_phi
    zp_grid, phi_grid = np.meshgrid(zp, phi, indexing="ij")
    wz_grid, _ = np.meshgrid(wz, phi, indexing="ij")
    rx = point[0] - radius * np.cos(phi_grid)
    ry = point[1] - radius * np.sin(phi_grid)
    rz = point[2] - zp_grid
    r3 = (rx * rx + ry * ry + rz * rz) ** 1.5
    cx = np.cos(phi_grid) * rz
    cy = np.sin(phi_grid) * rz
    cz = -np.sin(phi_grid) * ry - np.cos(phi_grid) * rx
    factor = (remanence_t / (4.0 * math.pi)) * radius * dphi
    return np.array(
        [
            factor * float(np.sum(wz_grid * cx / r3)),
            factor * float(np.sum(wz_grid * cy / r3)),
            factor * float(np.sum(wz_grid * cz / r3)),
        ],
        dtype=np.float64,
    )


def _cuboid_surface_quadrature(
    point: np.ndarray,
    half_extents: np.ndarray,
    remanence_z: float,
    *,
    order: int = 28,
) -> np.ndarray:
    """Independent Biot-Savart side-face surface-current oracle for a z-magnetized cuboid."""
    hx, hy, hz = float(half_extents[0]), float(half_extents[1]), float(half_extents[2])
    g, w = np.polynomial.legendre.leggauss(order)
    total = np.zeros(3, dtype=np.float64)
    u_yz, v_yz = np.meshgrid(hy * g, hz * g, indexing="ij")
    w_yz = np.outer(hy * w, hz * w)
    for sx in (1.0, -1.0):
        rx = point[0] - sx * hx
        ry = point[1] - u_yz
        rz = point[2] - v_yz
        r3 = (rx * rx + ry * ry + rz * rz) ** 1.5
        total[0] += sx * float(np.sum(w_yz * rz / r3))
        total[2] += sx * float(np.sum(w_yz * (-rx) / r3))
    u_xz, v_xz = np.meshgrid(hx * g, hz * g, indexing="ij")
    w_xz = np.outer(hx * w, hz * w)
    for sy in (1.0, -1.0):
        rx = point[0] - u_xz
        ry = point[1] - sy * hy
        rz = point[2] - v_xz
        r3 = (rx * rx + ry * ry + rz * rz) ** 1.5
        total[1] += sy * float(np.sum(w_xz * rz / r3))
        total[2] += sy * float(np.sum(w_xz * (-ry) / r3))
    return (remanence_z / (4.0 * math.pi)) * total


def test_pack_and_unpack_symmetric_traceless_gradient_roundtrip() -> None:
    g5 = jnp.asarray(
        [[0.3, -0.7, 1.2, 0.5, -0.4], [-1.1, 0.2, 0.0, 0.8, 0.9]], dtype=jnp.float64
    )
    mat = unpack_symmetric_traceless_gradient(g5)
    assert mat.shape == (2, 3, 3)
    np.testing.assert_allclose(mat, jnp.swapaxes(mat, -1, -2), atol=1.0e-15, rtol=0.0)
    traces = mat[:, 0, 0] + mat[:, 1, 1] + mat[:, 2, 2]
    np.testing.assert_allclose(traces, 0.0, atol=1.0e-15, rtol=0.0)
    repacked = pack_symmetric_traceless_gradient(mat)
    np.testing.assert_allclose(repacked, g5, atol=1.0e-15, rtol=0.0)
    with pytest.raises(ValueError, match="trailing extent 5"):
        unpack_symmetric_traceless_gradient(jnp.zeros((4,), dtype=jnp.float64))
    with pytest.raises(ValueError, match="trailing shape"):
        pack_symmetric_traceless_gradient(jnp.zeros((3, 2), dtype=jnp.float64))


def test_compute_field_and_derivatives_harmonic_cubic_field() -> None:
    # B = grad(x^2 z - y^2 z) = (2 x z, -2 y z, x^2 - y^2) is exactly curl/div free.
    def harmonic_b(pt: jax.Array) -> jax.Array:
        x, y, z = pt[0], pt[1], pt[2]
        return jnp.stack((2.0 * x * z, -2.0 * y * z, x * x - y * y), axis=-1)

    pts = jnp.asarray([[0.2, -0.3, 0.5], [-0.4, 0.1, -0.2]], dtype=jnp.float64)
    field_t, grad_t, hess_t, div_res, curl_res = compute_field_and_derivatives(
        harmonic_b, pts, include_hessian=True
    )
    assert field_t.shape == (2, 3)
    assert grad_t.shape == (2, 3, 3)
    assert hess_t is not None
    assert hess_t.shape == (2, 3, 3, 3)
    np.testing.assert_allclose(div_res, 0.0, atol=1.0e-15)
    np.testing.assert_allclose(curl_res, 0.0, atol=1.0e-15)
    # d^2 B_z / dx^2 = 2, d^2 B_z / dy^2 = -2, d^2 B_x / (dx dz) = 2.
    np.testing.assert_allclose(hess_t[:, 2, 0, 0], 2.0, atol=1.0e-15)
    np.testing.assert_allclose(hess_t[:, 2, 1, 1], -2.0, atol=1.0e-15)
    np.testing.assert_allclose(hess_t[:, 0, 0, 2], 2.0, atol=1.0e-15)


def test_uniform_waveform_all_modes_and_continuous_float64_phase() -> None:
    pts = jnp.asarray([[0.0, 0.0, 0.0], [0.05, -0.03, 0.02]], dtype=jnp.float64)
    state = UniformWaveformState(0.02, phase_rad=0.4, frequency_hz=5.0)
    for kind, cone, chirp in (
        ("constant", 0.0, 0.0),
        ("rotating", 0.0, 0.0),
        ("conical-precessing", 0.6, 0.0),
        ("oscillating", 0.0, 0.0),
        ("chirp", 0.0, 12.0),
    ):
        provider = UniformWaveformMagneticFieldProvider(
            kind,
            axis=(0.0, 0.0, 1.0),
            cone_angle_rad=cone,
            chirp_rate_hz_per_s=chirp,
        )
        sample = provider.evaluate(pts, state, 0.1, include_hessian=True)
        assert isinstance(sample, MagneticFieldSample)
        assert sample.hessian_t_per_m2 is not None
        np.testing.assert_allclose(sample.gradient_t_per_m, 0.0, atol=1.0e-15)
        np.testing.assert_allclose(sample.hessian_t_per_m2, 0.0, atol=1.0e-15)
        np.testing.assert_allclose(sample.divergence_residual, 0.0, atol=1.0e-15)
        np.testing.assert_allclose(sample.curl_residual, 0.0, atol=1.0e-15)
        assert bool(sample.admissibility.globally_eligible)
        np.testing.assert_allclose(sample.field_t[0], sample.field_t[1], atol=1.0e-15)

    # Frequency-sweep phase integration has zero discontinuous jump and keeps float64 precision.
    s_f32_amp = UniformWaveformState(
        jnp.asarray(0.01, dtype=jnp.float32),
        phase_rad=jnp.asarray(1.0e7, dtype=jnp.float64),
        frequency_hz=jnp.asarray(10.0, dtype=jnp.float32),
    )
    assert s_f32_amp.phase_rad.dtype == jnp.float64
    dt = 1.0e-4
    s_next = advance_phase(s_f32_amp, 25.0, dt)
    expected_delta = 2.0 * math.pi * 25.0 * dt
    # In float32, 1e7 + 0.0157 rounds identically back to 1e7 (100% phase loss!).
    assert (
        float(np.float32(1.0e7) + np.float32(expected_delta) - np.float32(1.0e7)) == 0.0
    )
    # In float64, 1 ULP at 1e7 is ~1.86e-9 rad so the increment stays resolved to < 2e-9 rad!
    np.testing.assert_allclose(
        float(s_next.phase_rad - s_f32_amp.phase_rad),
        expected_delta,
        rtol=0.0,
        atol=2.0e-9,
    )
    # Continuous rotating field across a step change in frequency.
    rot_provider = UniformWaveformMagneticFieldProvider("rotating")
    pts_f32 = pts[:1].astype(jnp.float32)
    b_before = rot_provider.evaluate(pts_f32, s_f32_amp).field_t[0]
    b_after = rot_provider.evaluate(pts_f32, s_next).field_t[0]
    angle_step = float(
        jnp.arccos(
            jnp.clip(
                jnp.dot(b_before, b_after)
                / (jnp.linalg.norm(b_before) * jnp.linalg.norm(b_after)),
                -1.0,
                1.0,
            )
        )
    )
    np.testing.assert_allclose(angle_step, expected_delta, rtol=1.0e-4, atol=1.0e-5)


def test_point_dipole_analytic_maxwell_and_near_field_without_slope() -> None:
    m_body = jnp.asarray([0.0, 0.0, 0.25], dtype=jnp.float64)
    provider = PointDipoleMagneticFieldProvider(m_body, minimum_radius_m=0.01)
    src = MovingMagnetState(
        position_m=jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64),
        orientation_quat=_quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), 0.0),
    )
    src_pos = provider.source_positions(src)
    assert src_pos is not None
    np.testing.assert_allclose(src_pos, src.position_m)

    # On-axis and equatorial analytic checks.
    d_axis = 0.05
    pts = jnp.asarray(
        [
            [0.01, -0.02, 0.03 + d_axis],
            [0.01 + d_axis, -0.02, 0.03],
            [0.04, 0.02, 0.09],
        ],
        dtype=jnp.float64,
    )
    sample = provider.evaluate(pts, src, include_hessian=True)
    assert sample.hessian_t_per_m2 is not None
    assert bool(sample.admissibility.globally_eligible)
    assert bool(jnp.all(sample.status_bits == int(MagnetostaticStatus.OK)))

    k = VACUUM_PERMEABILITY_SI / (4.0 * math.pi)
    expected_axis = np.array([0.0, 0.0, 2.0 * k * 0.25 / d_axis**3])
    expected_eq = np.array([0.0, 0.0, -k * 0.25 / d_axis**3])
    np.testing.assert_allclose(
        sample.field_t[0], expected_axis, rtol=1.0e-13, atol=1.0e-15
    )
    np.testing.assert_allclose(sample.field_t[1], expected_eq, rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(sample.divergence_residual, 0.0, atol=1.0e-13)
    np.testing.assert_allclose(sample.curl_residual, 0.0, atol=1.0e-13)

    # Check Hessian against central finite difference of gradient at generic point.
    eps = 1.0e-6
    p_ref = pts[2]
    for axis_k in range(3):
        shift = jnp.zeros((3,), dtype=jnp.float64).at[axis_k].set(eps)
        gp = provider.evaluate(p_ref + shift, src).gradient_t_per_m[0]
        gm = provider.evaluate(p_ref - shift, src).gradient_t_per_m[0]
        fd_hess = (gp - gm) / (2.0 * eps)
        np.testing.assert_allclose(
            sample.hessian_t_per_m2[2, :, :, axis_k],
            fd_hess,
            rtol=1.0e-6,
            atol=1.0e-9,
        )

    # Near-field singularity guard: finite primal, status bit set, slope poisoned on singular point only.
    mixed_pts = jnp.asarray(
        [
            [0.01, -0.02, 0.03 + 0.002],  # inside r < 0.01
            [0.01, -0.02, 0.03 + 0.05],  # outside r >= 0.01
        ],
        dtype=jnp.float64,
    )
    mixed_sample = provider.evaluate(mixed_pts, src)
    assert bool(jnp.all(jnp.isfinite(mixed_sample.field_t)))
    assert bool(jnp.all(jnp.isfinite(mixed_sample.gradient_t_per_m)))
    assert int(mixed_sample.status_bits[0]) == int(
        MagnetostaticStatus.SINGULAR_NEAR_FIELD
    )
    assert int(mixed_sample.status_bits[1]) == int(MagnetostaticStatus.OK)
    assert not bool(mixed_sample.admissibility.eligible[0])
    assert bool(mixed_sample.admissibility.eligible[1])

    def eval_bz(p: jax.Array) -> jax.Array:
        return provider.evaluate(p, src).field_t[0, 2]

    grad_inside = jax.grad(eval_bz)(mixed_pts[0])
    grad_outside = jax.grad(eval_bz)(mixed_pts[1])
    assert bool(jnp.all(jnp.isnan(grad_inside)))
    assert bool(jnp.all(jnp.isfinite(grad_outside)))
    np.testing.assert_allclose(
        grad_outside, mixed_sample.gradient_t_per_m[1, 2, :], rtol=1.0e-13, atol=1.0e-15
    )


def test_finite_permanent_magnet_sphere_exact_interior_exterior() -> None:
    radius = 0.012
    br = 1.35
    provider = FinitePermanentMagnetFieldProvider("sphere", br, radius)
    state = MovingMagnetState(
        position_m=(0.0, 0.0, 0.0),
        orientation_quat=_quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), math.pi / 3.0),
    )
    dipole_ref = PointDipoleMagneticFieldProvider(
        provider.dipole_moment_body_a_m2, minimum_radius_m=radius
    )
    pts_int = jnp.asarray([[0.0, 0.0, 0.0], [0.003, -0.004, 0.002]], dtype=jnp.float64)
    pts_ext = jnp.asarray([[0.03, 0.02, -0.015], [0.0, 0.0, 0.04]], dtype=jnp.float64)

    s_int = provider.evaluate(pts_int, state, include_hessian=True)
    m_hat_world = jnp.asarray(
        [math.sin(math.pi / 3.0), 0.0, math.cos(math.pi / 3.0)], dtype=jnp.float64
    )
    expected_int = (2.0 / 3.0) * br * m_hat_world
    np.testing.assert_allclose(s_int.field_t[0], expected_int, rtol=1.0e-14, atol=1.0e-15)
    np.testing.assert_allclose(s_int.field_t[1], expected_int, rtol=1.0e-14, atol=1.0e-15)
    np.testing.assert_allclose(s_int.gradient_t_per_m, 0.0, atol=1.0e-15)
    assert bool(s_int.admissibility.globally_eligible)

    s_ext = provider.evaluate(pts_ext, state, include_hessian=True)
    s_dip = dipole_ref.evaluate(pts_ext, state, include_hessian=True)
    np.testing.assert_allclose(s_ext.field_t, s_dip.field_t, rtol=1.0e-13, atol=1.0e-15)
    np.testing.assert_allclose(
        s_ext.gradient_t_per_m, s_dip.gradient_t_per_m, rtol=1.0e-12, atol=1.0e-14
    )
    assert s_ext.hessian_t_per_m2 is not None and s_dip.hessian_t_per_m2 is not None
    np.testing.assert_allclose(
        s_ext.hessian_t_per_m2, s_dip.hessian_t_per_m2, rtol=1.0e-11, atol=1.0e-12
    )

    # Boundary shell sets SINGULAR_NEAR_FIELD.
    s_surf = provider.evaluate(
        jnp.asarray([[radius, 0.0, 0.0]], dtype=jnp.float64), state
    )
    assert int(s_surf.status_bits[0]) == int(MagnetostaticStatus.SINGULAR_NEAR_FIELD)


def test_finite_permanent_magnet_cylinder_oracles_axis_rim_and_far_field() -> None:
    radius = 0.01
    length = 0.03
    half_len = 0.5 * length
    br = 1.2
    provider = FinitePermanentMagnetFieldProvider("cylinder", br, (radius, length))

    # 1. Exact on-axis formula + smooth Hessian right ON the axis rho = 0.
    eval_hess_jit = jax.jit(lambda x: provider.evaluate(x, include_hessian=True))
    eval_grad_jit = jax.jit(lambda x: provider.evaluate(x, include_hessian=False))
    z_vals = np.array([-0.04, 0.0, 0.007, 0.025, 0.06], dtype=np.float64)
    axis_pts = jnp.asarray(
        np.column_stack((np.zeros_like(z_vals), np.zeros_like(z_vals), z_vals))
    )
    s_axis = eval_hess_jit(axis_pts)
    expected_bz = (
        0.5
        * br
        * (
            (z_vals + half_len) / np.sqrt((z_vals + half_len) ** 2 + radius**2)
            - (z_vals - half_len) / np.sqrt((z_vals - half_len) ** 2 + radius**2)
        )
    )
    np.testing.assert_allclose(s_axis.field_t[:, 0], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(s_axis.field_t[:, 1], 0.0, atol=1.0e-15)
    np.testing.assert_allclose(
        s_axis.field_t[:, 2], expected_bz, rtol=1.0e-13, atol=1.0e-15
    )
    np.testing.assert_allclose(s_axis.divergence_residual, 0.0, atol=1.0e-13)
    np.testing.assert_allclose(s_axis.curl_residual, 0.0, atol=1.0e-13)
    assert s_axis.hessian_t_per_m2 is not None
    assert bool(jnp.all(jnp.isfinite(s_axis.hessian_t_per_m2)))

    # Verify on-axis Hessian d^2 B_z / dx^2 = -0.5 * d^2 B_z / dz^2 via central FD.
    dx = 1.0e-5
    g_plus = eval_grad_jit(
        jnp.asarray([[dx, 0.0, 0.025]], dtype=jnp.float64)
    ).gradient_t_per_m[0]
    g_minus = eval_grad_jit(
        jnp.asarray([[-dx, 0.0, 0.025]], dtype=jnp.float64)
    ).gradient_t_per_m[0]
    np.testing.assert_allclose(
        s_axis.hessian_t_per_m2[3, :, :, 0],
        (g_plus - g_minus) / (2.0 * dx),
        rtol=1.0e-6,
        atol=1.0e-8,
    )

    # 2. Off-axis exterior, interior, and directly above rim (rho == radius, |z| > b) vs quadrature.
    test_pts = np.array(
        [
            [0.004, 0.003, 0.025],
            [0.004, 0.003, 0.005],
            [radius, 0.0, 0.025],
            [0.025, 0.01, -0.008],
        ],
        dtype=np.float64,
    )
    s_off = eval_grad_jit(jnp.asarray(test_pts))
    for idx in range(test_pts.shape[0]):
        ref = _cylinder_surface_quadrature(test_pts[idx], radius, half_len, br)
        np.testing.assert_allclose(s_off.field_t[idx], ref, rtol=1.0e-11, atol=1.0e-12)
    np.testing.assert_allclose(s_off.divergence_residual, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(s_off.curl_residual, 0.0, atol=1.0e-12)
    assert bool(s_off.admissibility.globally_eligible)

    # 3. Far-field asymptotic agreement with exact point dipole.
    far_pts = jnp.asarray([[0.35, -0.25, 0.40], [0.0, 0.0, 0.50]], dtype=jnp.float64)
    dip = PointDipoleMagneticFieldProvider(
        provider.dipole_moment_body_a_m2, minimum_radius_m=0.01
    )
    np.testing.assert_allclose(
        eval_grad_jit(far_pts).field_t,
        dip.evaluate(far_pts).field_t,
        rtol=2.0e-3,
        atol=1.0e-10,
    )


def test_finite_permanent_magnet_cuboid_oracle_symmetry_and_far_field() -> None:
    dims = (0.02, 0.03, 0.04)
    half_ext = 0.5 * np.array(dims, dtype=np.float64)
    br = 1.15
    provider = FinitePermanentMagnetFieldProvider("cuboid", br, dims)
    pts = np.array(
        [
            [0.025, 0.018, 0.035],
            [0.0, 0.0, 0.045],
            [half_ext[0], 0.03, 0.005],
            [0.003, -0.005, 0.008],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    sample = provider.evaluate(jnp.asarray(pts), include_hessian=True)
    for idx in range(pts.shape[0]):
        ref = _cuboid_surface_quadrature(pts[idx], half_ext, br, order=36)
        tol = 1.0e-12 if idx < 3 else 1.0e-9
        np.testing.assert_allclose(sample.field_t[idx], ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(sample.divergence_residual, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(sample.curl_residual, 0.0, atol=1.0e-12)
    assert sample.hessian_t_per_m2 is not None
    assert bool(jnp.all(jnp.isfinite(sample.hessian_t_per_m2)))

    # Tilted magnetization direction matches far-field dipole and Maxwell identities.
    tilted = FinitePermanentMagnetFieldProvider(
        "cuboid", br, dims, dipole_axis_body=(1.0, -2.0, 1.5)
    )
    far_pts = jnp.asarray([[0.85, 0.55, -0.65], [-0.75, 0.45, 0.90]], dtype=jnp.float64)
    dip = PointDipoleMagneticFieldProvider(
        tilted.dipole_moment_body_a_m2, minimum_radius_m=0.01
    )
    s_far = tilted.evaluate(far_pts)
    np.testing.assert_allclose(
        s_far.field_t, dip.evaluate(far_pts).field_t, rtol=2.0e-3, atol=5.0e-9
    )
    np.testing.assert_allclose(s_far.divergence_residual, 0.0, atol=1.0e-14)
    np.testing.assert_allclose(s_far.curl_residual, 0.0, atol=1.0e-14)


def test_biot_savart_circular_loop_helmholtz_and_polygonal_and_thick_solenoid() -> None:
    # 1. Helmholtz circular loop pair: exact center B_z and zero 1st & 2nd axial derivatives!
    radius = 0.05
    current = 2.5
    helmholtz = BiotSavartCoilFieldProvider(
        "circular-loop",
        loop_radii_m=[radius, radius],
        coil_positions_m=[[0.0, 0.0, -0.5 * radius], [0.0, 0.0, 0.5 * radius]],
        wire_radius_m=1.0e-4,
    )
    center_sample = helmholtz.evaluate(
        jnp.asarray([[0.0, 0.0, 0.0], [0.005, -0.004, 0.003]], dtype=jnp.float64),
        jnp.asarray([current, current], dtype=jnp.float64),
        include_hessian=True,
    )
    expected_helmholtz_bz = (4.0 / 5.0) ** 1.5 * VACUUM_PERMEABILITY_SI * current / radius
    np.testing.assert_allclose(
        center_sample.field_t[0],
        np.array([0.0, 0.0, expected_helmholtz_bz]),
        rtol=1.0e-13,
        atol=1.0e-15,
    )
    np.testing.assert_allclose(center_sample.gradient_t_per_m[0], 0.0, atol=1.0e-13)
    assert center_sample.hessian_t_per_m2 is not None
    np.testing.assert_allclose(
        center_sample.hessian_t_per_m2[0, 2, 2, 2], 0.0, atol=1.0e-11
    )
    np.testing.assert_allclose(center_sample.divergence_residual, 0.0, atol=1.0e-13)
    np.testing.assert_allclose(center_sample.curl_residual, 0.0, atol=1.0e-13)

    # 2. Polygonal square loop exact center oracle B_z = 2 sqrt(2) mu_0 I / (pi L).
    side = 0.04
    half = 0.5 * side
    corners = np.array(
        [
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
        ],
        dtype=np.float64,
    )
    ends = np.roll(corners, -1, axis=0)
    square = BiotSavartCoilFieldProvider(
        "polygonal-segments",
        segment_starts_m=corners,
        segment_ends_m=ends,
        wire_radius_m=1.0e-4,
    )
    sq_sample = square.evaluate(
        jnp.asarray([[0.0, 0.0, 0.0], [0.005, 0.003, 0.015]], dtype=jnp.float64),
        jnp.asarray([3.0], dtype=jnp.float64),
    )
    expected_sq = 2.0 * math.sqrt(2.0) * VACUUM_PERMEABILITY_SI * 3.0 / (math.pi * side)
    np.testing.assert_allclose(
        sq_sample.field_t[0],
        np.array([0.0, 0.0, expected_sq]),
        rtol=1.0e-13,
        atol=1.0e-15,
    )
    np.testing.assert_allclose(sq_sample.divergence_residual, 0.0, atol=1.0e-13)
    np.testing.assert_allclose(sq_sample.curl_residual, 0.0, atol=1.0e-13)

    # Wire-core singularity guard flags SINGULAR_NEAR_FIELD and poisons slope.
    near_wire = square.evaluate(
        jnp.asarray([[half, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([3.0], dtype=jnp.float64),
    )
    assert int(near_wire.status_bits[0]) == int(MagnetostaticStatus.SINGULAR_NEAR_FIELD)
    assert bool(jnp.all(jnp.isfinite(near_wire.field_t)))

    # 3. Thick solenoid exact Fabry-factor center oracle!
    r1, r2, length_s, n_turns = 0.02, 0.04, 0.06, 200.0
    solenoid = BiotSavartCoilFieldProvider(
        "thick-solenoid",
        inner_radii_m=[r1],
        outer_radii_m=[r2],
        lengths_m=[length_s],
        turns=[n_turns],
        radial_quadrature_order=12,
        axial_quadrature_order=24,
        wire_radius_m=1.0e-4,
    )
    sol_eval_jit = jax.jit(
        lambda p, curr: solenoid.evaluate(p, curr, include_hessian=False)
    )
    sol_sample = sol_eval_jit(
        jnp.asarray([[0.0, 0.0, 0.0], [0.005, -0.003, 0.01]], dtype=jnp.float64),
        jnp.asarray([1.5], dtype=jnp.float64),
    )
    hl = 0.5 * length_s
    fabry_bz = (
        VACUUM_PERMEABILITY_SI
        * n_turns
        * 1.5
        / (2.0 * (r2 - r1))
        * math.log((r2 + math.hypot(r2, hl)) / (r1 + math.hypot(r1, hl)))
    )
    np.testing.assert_allclose(
        sol_sample.field_t[0], np.array([0.0, 0.0, fabry_bz]), rtol=1.0e-11, atol=1.0e-14
    )
    np.testing.assert_allclose(sol_sample.divergence_residual, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(sol_sample.curl_residual, 0.0, atol=1.0e-12)
    in_winding = sol_eval_jit(
        jnp.asarray([[0.5 * (r1 + r2), 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([1.5], dtype=jnp.float64),
    )
    assert int(in_winding.status_bits[0]) == int(MagnetostaticStatus.SINGULAR_NEAR_FIELD)


def test_affine_coil_and_superposed_providers() -> None:
    b0 = jnp.asarray([[0.01, 0.0, 0.0], [0.0, 0.01, 0.0]], dtype=jnp.float64)
    g0 = jnp.asarray(
        [
            [[0.2, 0.05, 0.0], [0.05, -0.1, 0.0], [0.0, 0.0, -0.1]],
            [[-0.05, 0.0, 0.04], [0.0, 0.15, -0.02], [0.04, -0.02, -0.1]],
        ],
        dtype=jnp.float64,
    )
    affine = AffineCoilFieldProvider(
        b0,
        g0,
        field_origin=(0.0, 0.0, 0.0),
        position_bounds=((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05)),
        calibration_id="cal-001",
    )
    # Rejects non-symmetric or non-traceless gradient tensors.
    with pytest.raises(ValueError, match="symmetric"):
        bad_g = g0.at[0, 0, 1].set(0.99)
        AffineCoilFieldProvider(
            b0,
            bad_g,
            (0.0, 0.0, 0.0),
            position_bounds=((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05)),
            calibration_id="bad-sym",
        )
    with pytest.raises(ValueError, match="trace-free"):
        bad_tr = g0.at[0, 2, 2].set(0.5)
        AffineCoilFieldProvider(
            b0,
            bad_tr,
            (0.0, 0.0, 0.0),
            position_bounds=((-0.05, -0.05, -0.05), (0.05, 0.05, 0.05)),
            calibration_id="bad-tr",
        )

    pts = jnp.asarray([[0.01, -0.02, 0.01], [0.08, 0.0, 0.0]], dtype=jnp.float64)
    currents = jnp.asarray([2.0, -1.5], dtype=jnp.float64)
    s_aff = affine.evaluate(pts, currents, include_hessian=True)
    assert int(s_aff.status_bits[0]) == int(MagnetostaticStatus.OK)
    assert int(s_aff.status_bits[1]) == int(MagnetostaticStatus.OUTSIDE_ROI)
    assert bool(s_aff.admissibility.eligible[0])
    assert not bool(s_aff.admissibility.eligible[1])
    np.testing.assert_allclose(s_aff.divergence_residual, 0.0, atol=1.0e-15)
    np.testing.assert_allclose(s_aff.curl_residual, 0.0, atol=1.0e-15)

    # SuperposedMagneticFieldProvider linearly sums providers and merges status/source_positions.
    dipole = PointDipoleMagneticFieldProvider((0.0, 0.0, 0.05), minimum_radius_m=0.005)
    uniform = UniformWaveformMagneticFieldProvider("constant")
    sup = SuperposedMagneticFieldProvider((affine, dipole, uniform))
    dip_state = MovingMagnetState((0.0, 0.0, -0.04))
    uni_state = UniformWaveformState(0.003)
    states = (currents, dip_state, uni_state)
    s_sup = sup.evaluate(pts, states, include_hessian=True)
    s_dip = dipole.evaluate(pts, dip_state, include_hessian=True)
    s_uni = uniform.evaluate(pts, uni_state, include_hessian=True)
    np.testing.assert_allclose(
        s_sup.field_t,
        s_aff.field_t + s_dip.field_t + s_uni.field_t,
        rtol=1.0e-14,
        atol=1.0e-15,
    )
    np.testing.assert_allclose(
        s_sup.gradient_t_per_m,
        s_aff.gradient_t_per_m + s_dip.gradient_t_per_m + s_uni.gradient_t_per_m,
        rtol=1.0e-14,
        atol=1.0e-15,
    )
    assert int(s_sup.status_bits[1]) & int(MagnetostaticStatus.OUTSIDE_ROI)
    src_pos = sup.source_positions(states)
    assert src_pos is not None
    np.testing.assert_allclose(src_pos, dip_state.position_m)


def test_finite_permanent_magnet_cuboid_edge_extension_gradient_and_maxwell() -> None:
    """C2 regression: Van Oosterom-Strackee cuboid B_z is smooth on free-space edge extensions."""
    dims = (0.02, 0.02, 0.02)
    half_ext = 0.5 * np.array(dims, dtype=np.float64)
    br = 1.25
    pt_edge = jnp.asarray([0.01, 0.03, 0.01], dtype=jnp.float64)

    for axis in ((0.0, 0.0, 1.0), (1.0, -2.0, 1.5)):
        provider = FinitePermanentMagnetFieldProvider(
            "cuboid", br, dims, dipole_axis_body=axis
        )
        sample = provider.evaluate(pt_edge[None, :], include_hessian=True)
        assert int(sample.status_bits[0]) == int(MagnetostaticStatus.OK)
        assert bool(sample.admissibility.globally_eligible)
        assert float(sample.divergence_residual[0]) < 1.0e-10
        assert float(sample.curl_residual[0]) < 1.0e-10
        assert sample.hessian_t_per_m2 is not None
        assert bool(jnp.all(jnp.isfinite(sample.hessian_t_per_m2)))

        eps = 1.0e-6
        fd_grad = np.zeros((3, 3), dtype=np.float64)
        for col in range(3):
            shift = jnp.zeros((3,), dtype=jnp.float64).at[col].set(eps)
            bp = provider.evaluate((pt_edge + shift)[None, :]).field_t[0]
            bm = provider.evaluate((pt_edge - shift)[None, :]).field_t[0]
            fd_grad[:, col] = np.asarray((bp - bm) / (2.0 * eps))
        max_err = float(np.max(np.abs(np.asarray(sample.gradient_t_per_m[0]) - fd_grad)))
        assert max_err < 1.0e-6

        if axis == (0.0, 0.0, 1.0):
            ref = _cuboid_surface_quadrature(np.asarray(pt_edge), half_ext, br, order=36)
            np.testing.assert_allclose(sample.field_t[0], ref, rtol=1.0e-11, atol=1.0e-12)


def test_singular_observer_reverse_and_forward_ad_nan_consistency() -> None:
    """C9 regression: reverse-mode grad w.r.t. source parameters matches forward-mode NaN."""
    # 1. PointDipoleMagneticFieldProvider
    dipole = PointDipoleMagneticFieldProvider(
        jnp.asarray([0.0, 0.0, 0.25], dtype=jnp.float64), minimum_radius_m=0.01
    )
    sing_pt = jnp.asarray([[0.0, 0.0, 0.002]], dtype=jnp.float64)
    valid_pt = jnp.asarray([[0.0, 0.0, 0.05]], dtype=jnp.float64)
    src0 = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    tangent = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)

    def dip_bz_sing(src_pos: jax.Array) -> jax.Array:
        return dipole.evaluate(sing_pt, MovingMagnetState(src_pos)).field_t[0, 2]

    def dip_bz_valid(src_pos: jax.Array) -> jax.Array:
        return dipole.evaluate(valid_pt, MovingMagnetState(src_pos)).field_t[0, 2]

    _, jvp_sing = jax.jvp(dip_bz_sing, (src0,), (tangent,))
    grad_sing = jax.grad(dip_bz_sing)(src0)
    assert bool(jnp.isnan(jvp_sing))
    assert bool(jnp.all(jnp.isnan(grad_sing)))
    assert bool(jnp.all(jnp.isfinite(jax.grad(dip_bz_valid)(src0))))

    # 2. FinitePermanentMagnetFieldProvider (sphere surface)
    sphere = FinitePermanentMagnetFieldProvider("sphere", 1.2, 0.01)
    surf_pt = jnp.asarray([[0.01, 0.0, 0.0]], dtype=jnp.float64)

    def sph_bz_surf(src_pos: jax.Array) -> jax.Array:
        return sphere.evaluate(surf_pt, MovingMagnetState(src_pos)).field_t[0, 2]

    _, sph_jvp = jax.jvp(sph_bz_surf, (src0,), (tangent,))
    sph_grad = jax.grad(sph_bz_surf)(src0)
    assert bool(jnp.isnan(sph_jvp))
    assert bool(jnp.all(jnp.isnan(sph_grad)))

    # 3. BiotSavartCoilFieldProvider (inside wire core)
    loop = BiotSavartCoilFieldProvider(
        "circular-loop", loop_radii_m=[0.05], wire_radius_m=1.0e-3
    )
    wire_pt = jnp.asarray([[0.05, 0.0, 0.0]], dtype=jnp.float64)
    curr0 = jnp.asarray([2.0], dtype=jnp.float64)

    def loop_bz_wire(curr: jax.Array) -> jax.Array:
        return loop.evaluate(wire_pt, curr).field_t[0, 2]

    _, loop_jvp = jax.jvp(
        loop_bz_wire, (curr0,), (jnp.asarray([1.0], dtype=jnp.float64),)
    )
    loop_grad = jax.grad(loop_bz_wire)(curr0)
    assert bool(jnp.isnan(loop_jvp))
    assert bool(jnp.all(jnp.isnan(loop_grad)))


def test_biot_savart_provider_id_distinguishes_geometry_pose_and_turns() -> None:
    """H1 regression: BiotSavartCoilFieldProvider.provider_id hashes coil arrays."""
    loop_a = BiotSavartCoilFieldProvider(
        "circular-loop",
        loop_radii_m=[0.05],
        coil_positions_m=[[0.0, 0.0, 0.0]],
        turns=[10.0],
    )
    loop_same = BiotSavartCoilFieldProvider(
        "circular-loop",
        loop_radii_m=[0.05],
        coil_positions_m=[[0.0, 0.0, 0.0]],
        turns=[10.0],
    )
    loop_diff_r = BiotSavartCoilFieldProvider(
        "circular-loop",
        loop_radii_m=[0.06],
        coil_positions_m=[[0.0, 0.0, 0.0]],
        turns=[10.0],
    )
    loop_diff_pos = BiotSavartCoilFieldProvider(
        "circular-loop",
        loop_radii_m=[0.05],
        coil_positions_m=[[0.0, 0.0, 0.02]],
        turns=[10.0],
    )
    loop_diff_turns = BiotSavartCoilFieldProvider(
        "circular-loop",
        loop_radii_m=[0.05],
        coil_positions_m=[[0.0, 0.0, 0.0]],
        turns=[20.0],
    )
    assert loop_a.provider_id == loop_same.provider_id
    assert (
        len(
            {
                loop_a.provider_id,
                loop_diff_r.provider_id,
                loop_diff_pos.provider_id,
                loop_diff_turns.provider_id,
            }
        )
        == 4
    )

    sol_a = BiotSavartCoilFieldProvider(
        "thick-solenoid",
        inner_radii_m=[0.02],
        outer_radii_m=[0.04],
        lengths_m=[0.06],
    )
    sol_b = BiotSavartCoilFieldProvider(
        "thick-solenoid",
        inner_radii_m=[0.025],
        outer_radii_m=[0.04],
        lengths_m=[0.06],
    )
    assert sol_a.provider_id != sol_b.provider_id
