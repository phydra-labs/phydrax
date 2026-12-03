#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.metrix import (
    bundle_connection_laplacian,
    bundle_metric_compatibility_residual,
    bundle_parallel_transport_rhs,
    BundleParallelTransportMethod,
    BundleParallelTransportResult,
    integrate_bundle_parallel_transport,
    VectorBundleConnection,
)


pytestmark = pytest.mark.strict_jax


def _s2_orthonormal_frame_connection(
    chart: phx.metrix.CoordinateChart,
) -> VectorBundleConnection:
    """Levi-Civita connection on TS^2 in the orthonormal frame (d_theta, csc(theta) d_phi)."""

    def coeffs(q: Array) -> Array:
        theta = q[0]
        c = jnp.cos(theta)
        zero = jnp.zeros_like(c)
        a_theta = jnp.zeros((2, 2), dtype=q.dtype)
        a_phi = jnp.asarray([[zero, -c], [c, zero]], dtype=q.dtype)
        return jnp.stack((a_theta, a_phi), axis=-1)

    return VectorBundleConnection(coeffs, chart=chart, fiber_dimension=2)


def _latitude_loop(
    theta0: float | Array,
    num_samples: int,
    *,
    duration: float = 1.0,
) -> tuple[Array, Array]:
    t = jnp.linspace(0.0, duration, num_samples, dtype=jnp.float64)
    omega = (2.0 * jnp.pi) / duration
    theta = jnp.broadcast_to(jnp.asarray(theta0, dtype=jnp.float64), t.shape)
    phi = omega * t
    points = jnp.stack((theta, phi), axis=-1)
    velocities = jnp.stack(
        (jnp.zeros_like(t), jnp.full_like(t, omega)),
        axis=-1,
    )
    return points, velocities


def test_rank1_flat_bundle_laplacian_matches_polar_and_hodge_oracles() -> None:
    polar_chart = phx.metrix.CoordinateChart("polar", ("r", "phi"))
    polar_metric = phx.metrix.diagonal_metric(
        lambda q: jnp.asarray([jnp.ones_like(q[0]), q[0] ** 2]),
        chart=polar_chart,
    )
    flat_connection = VectorBundleConnection(
        lambda q: jnp.zeros((1, 1, 2), dtype=q.dtype),
        chart=polar_chart,
        fiber_dimension=1,
    )

    def scalar_field(q: Array) -> Array:
        r, phi = q[0], q[1]
        return r**2 * jnp.cos(2.0 * phi) + jnp.sin(r) * jnp.exp(-0.3 * phi)

    def section(q: Array) -> Array:
        return scalar_field(q)[None]

    zero_form = phx.metrix.DifferentialForm(
        lambda q: scalar_field(q)[None],
        chart=polar_chart,
        degree=0,
    )
    hodge = phx.metrix.hodge_laplacian(zero_form, polar_metric)

    points = jnp.asarray([[1.2, 0.4], [2.5, -0.7], [0.8, 1.3]], dtype=jnp.float64)
    actual = bundle_connection_laplacian(section, flat_connection, polar_metric, points)
    expected_lb = -phx.metrix.laplace_beltrami(scalar_field, polar_metric, points)
    expected_hodge = hodge(points)

    # Analytical polar Laplacian: -(f_rr + (1/r) f_r + (1/r^2) f_phiphi).
    r = points[:, 0]
    phi = points[:, 1]
    exp_phi = jnp.exp(-0.3 * phi)
    f_r = 2.0 * r * jnp.cos(2.0 * phi) + jnp.cos(r) * exp_phi
    f_rr = 2.0 * jnp.cos(2.0 * phi) - jnp.sin(r) * exp_phi
    f_phiphi = -4.0 * r**2 * jnp.cos(2.0 * phi) + 0.09 * jnp.sin(r) * exp_phi
    expected_analytic = -(f_rr + f_r / r + f_phiphi / (r**2))

    assert actual.shape == (3, 1)
    np.testing.assert_allclose(actual[:, 0], expected_lb, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(actual, expected_hodge, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(actual[:, 0], expected_analytic, atol=1e-11, rtol=1e-11)

    single = bundle_connection_laplacian(
        section, flat_connection, polar_metric, points[0]
    )
    assert single.shape == (1,)
    np.testing.assert_allclose(single, actual[0], atol=1e-12, rtol=1e-12)


def test_rank1_flat_bundle_laplacian_matches_s2_spherical_harmonic_and_hodge() -> None:
    sphere_chart = phx.metrix.CoordinateChart("s2", ("theta", "phi"))
    sphere_metric = phx.metrix.diagonal_metric(
        lambda q: jnp.asarray([jnp.ones_like(q[0]), jnp.sin(q[0]) ** 2]),
        chart=sphere_chart,
    )
    flat_connection = VectorBundleConnection(
        lambda q: jnp.zeros((1, 1, 2), dtype=q.dtype),
        chart=sphere_chart,
        fiber_dimension=1,
    )

    # l=2, m=1 real spherical harmonic: eigenvalue l(l+1) = 6 under PSD Laplacian.
    def y21(q: Array) -> Array:
        theta, phi = q[0], q[1]
        return jnp.sin(theta) * jnp.cos(theta) * jnp.cos(phi)

    zero_form = phx.metrix.DifferentialForm(
        lambda q: y21(q)[None],
        chart=sphere_chart,
        degree=0,
    )
    hodge = phx.metrix.hodge_laplacian(zero_form, sphere_metric)

    points = jnp.asarray([[0.7, 0.3], [1.2, -1.1], [2.1, 2.0]], dtype=jnp.float64)
    actual = bundle_connection_laplacian(
        lambda q: y21(q)[None], flat_connection, sphere_metric, points
    )
    expected_lb = -phx.metrix.laplace_beltrami(y21, sphere_metric, points)
    expected_hodge = hodge(points)
    expected_eigen = 6.0 * jax.vmap(y21)(points)

    np.testing.assert_allclose(actual[:, 0], expected_lb, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(actual, expected_hodge, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(actual[:, 0], expected_eigen, atol=1e-11, rtol=1e-11)


def test_curved_so2_and_u1_magnetic_laplacian_on_flat_torus() -> None:
    torus_chart = phx.metrix.CoordinateChart("torus", ("x", "y"))
    torus_metric = phx.metrix.euclidean_metric(torus_chart)

    kx, ky = 2.0, -3.0
    alpha0, alpha1 = 0.4, 0.7
    beta0, beta1 = -0.25, 1.3

    def potential(q: Array) -> tuple[Array, Array]:
        x, y = q[0], q[1]
        ax = alpha0 + alpha1 * jnp.cos(x) * jnp.sin(y)
        ay = beta0 + beta1 * jnp.sin(x) * jnp.cos(y)
        return ax, ay

    def divergence_potential(q: Array) -> Array:
        x, y = q[0], q[1]
        d_ax_dx = -alpha1 * jnp.sin(x) * jnp.sin(y)
        d_ay_dy = -beta1 * jnp.sin(x) * jnp.sin(y)
        return d_ax_dx + d_ay_dy

    j_mat = jnp.asarray([[0.0, -1.0], [1.0, 0.0]], dtype=jnp.float64)

    def so2_coeffs(q: Array) -> Array:
        ax, ay = potential(q)
        return jnp.stack((ax * j_mat, ay * j_mat), axis=-1)

    so2_connection = VectorBundleConnection(
        so2_coeffs, chart=torus_chart, fiber_dimension=2
    )

    def so2_section(q: Array) -> Array:
        phase = kx * q[0] + ky * q[1]
        return jnp.asarray([jnp.cos(phase), jnp.sin(phase)], dtype=jnp.float64)

    points = jnp.asarray([[0.3, 0.8], [1.7, -0.5], [2.4, 1.9]], dtype=jnp.float64)

    # Confirm non-zero curvature F_{xy} != 0 (genuinely curved connection).
    curvature = phx.metrix.bundle_curvature(so2_connection, points)
    assert float(jnp.max(jnp.abs(curvature))) > 0.1

    actual_so2 = bundle_connection_laplacian(
        so2_section, so2_connection, torus_metric, points
    )

    def expected_so2_point(q: Array) -> Array:
        ax, ay = potential(q)
        div_a = divergence_potential(q)
        s = so2_section(q)
        return ((kx + ax) ** 2 + (ky + ay) ** 2) * s - div_a * (j_mat @ s)

    expected_so2 = jax.vmap(expected_so2_point)(points)
    np.testing.assert_allclose(actual_so2, expected_so2, atol=1e-11, rtol=1e-11)

    # Complex rank-1 U(1) gauge connection A_j = i a_j on flat 2-torus.
    def u1_coeffs(q: Array) -> Array:
        ax, ay = potential(q)
        real_stack = jnp.stack((ax.reshape((1, 1)), ay.reshape((1, 1))), axis=-1)
        return jax.lax.complex(jnp.zeros_like(real_stack), real_stack)

    u1_connection = VectorBundleConnection(
        u1_coeffs, chart=torus_chart, fiber_dimension=1
    )

    def u1_section(q: Array) -> Array:
        phase = kx * q[0] + ky * q[1]
        return jax.lax.complex(jnp.cos(phase), jnp.sin(phase))[None]

    actual_u1 = bundle_connection_laplacian(
        u1_section, u1_connection, torus_metric, points
    )

    def expected_u1_point(q: Array) -> Array:
        ax, ay = potential(q)
        div_a = divergence_potential(q)
        s = u1_section(q)
        eigen_factor = jax.lax.complex((kx + ax) ** 2 + (ky + ay) ** 2, -div_a)
        return eigen_factor * s

    expected_u1 = jax.vmap(expected_u1_point)(points)
    np.testing.assert_allclose(actual_u1, expected_u1, atol=1e-11, rtol=1e-11)


def test_bundle_connection_laplacian_gauge_covariance_oracle() -> None:
    chart = phx.metrix.CoordinateChart("warped", ("u", "v"))
    # Non-flat curved Riemannian metric with off-diagonal coupling and non-zero Christoffel symbols.
    metric = phx.metrix.RiemannianMetric(
        lambda q: jnp.asarray(
            [
                [1.4 + 0.3 * jnp.cos(q[0]), 0.15 * jnp.sin(q[0] + q[1])],
                [0.15 * jnp.sin(q[0] + q[1]), 1.1 + 0.25 * jnp.sin(q[1])],
            ],
            dtype=jnp.float64,
        ),
        chart=chart,
    )

    # Non-abelian rank-2 connection with non-commuting A_0 and A_1.
    def coeffs(q: Array) -> Array:
        u, v = q[0], q[1]
        a0 = jnp.asarray(
            [[0.2 * u, -0.5 - 0.3 * jnp.cos(v)], [0.5 + 0.3 * jnp.cos(v), -0.1 * v]],
            dtype=jnp.float64,
        )
        a1 = jnp.asarray(
            [[0.3 * jnp.sin(u), 0.4 * v], [-0.2 * jnp.cos(u), 0.25 * u]],
            dtype=jnp.float64,
        )
        return jnp.stack((a0, a1), axis=-1)

    connection = VectorBundleConnection(coeffs, chart=chart, fiber_dimension=2)

    # Position-dependent general non-orthogonal gauge transformation G(u, v) in GL(2).
    def gauge(q: Array) -> Array:
        u, v = q[0], q[1]
        angle = 0.4 * u - 0.3 * v
        c, s = jnp.cos(angle), jnp.sin(angle)
        rot = jnp.asarray([[c, -s], [s, c]], dtype=jnp.float64)
        shear = jnp.asarray(
            [[1.2 + 0.15 * jnp.sin(u), 0.2 * jnp.cos(v)], [0.0, 0.85 + 0.1 * jnp.cos(u)]],
            dtype=jnp.float64,
        )
        return rot @ shear

    def section(q: Array) -> Array:
        u, v = q[0], q[1]
        return jnp.asarray(
            [jnp.sin(1.3 * u + 0.7 * v) + 0.2 * u * v, jnp.cos(0.9 * u - 1.1 * v)],
            dtype=jnp.float64,
        )

    transformed_connection = phx.metrix.gauge_transform_connection(connection, gauge)

    def transformed_section(q: Array) -> Array:
        return jnp.linalg.solve(gauge(q), section(q))

    points = jnp.asarray([[0.2, -0.3], [0.8, 0.5], [-0.4, 0.9]], dtype=jnp.float64)
    lap_original = bundle_connection_laplacian(section, connection, metric, points)
    lap_transformed = bundle_connection_laplacian(
        transformed_section, transformed_connection, metric, points
    )
    expected = jax.vmap(lambda q, lap: jnp.linalg.solve(gauge(q), lap))(
        points, lap_original
    )
    np.testing.assert_allclose(lap_transformed, expected, atol=1e-11, rtol=1e-11)


def test_bundle_metric_compatibility_residual_compatible_and_incompatible() -> None:
    chart = phx.metrix.CoordinateChart("plane", ("x", "y"))
    points = jnp.asarray([[0.1, -0.2], [0.7, 0.4], [-0.5, 0.9]], dtype=jnp.float64)

    # 1. Skew-symmetric SO(2) connection is compatible with Euclidean fiber metric h = I.
    j_mat = jnp.asarray([[0.0, -1.0], [1.0, 0.0]], dtype=jnp.float64)
    skew_connection = VectorBundleConnection(
        lambda q: jnp.stack(
            ((0.3 + jnp.sin(q[0])) * j_mat, (0.5 * jnp.cos(q[1])) * j_mat),
            axis=-1,
        ),
        chart=chart,
        fiber_dimension=2,
    )
    eye_metric = lambda q: jnp.eye(2, dtype=q.dtype)
    skew_res = bundle_metric_compatibility_residual(skew_connection, eye_metric, points)
    assert skew_res.shape == (3,)
    np.testing.assert_allclose(skew_res, 0.0, atol=1e-13)
    assert (
        bundle_metric_compatibility_residual(skew_connection, eye_metric, points[0]).shape
        == ()
    )

    # 2. Nontrivial position-dependent fiber metric h(x) = M(x)^T M(x) with
    #    metric-compatible curved connection A_i = M^{-1} d_i M + M^{-1} Omega_i M.
    def frame(q: Array) -> Array:
        x, y = q[0], q[1]
        return jnp.asarray(
            [[jnp.exp(0.3 * x), 0.25 * jnp.sin(y)], [0.0, jnp.exp(-0.2 * y)]],
            dtype=q.dtype,
        )

    def fiber_metric(q: Array) -> Array:
        m = frame(q)
        return m.T @ m

    def compatible_coeffs(q: Array) -> Array:
        m = frame(q)
        dm = jax.jacfwd(frame)(q)
        # Solve M @ term_i = d_i M for each base axis i.
        m_inv_dm = jax.vmap(
            lambda rhs: jnp.linalg.solve(m, rhs), in_axes=-1, out_axes=-1
        )(dm)
        omega0 = (0.4 + 0.2 * q[1]) * j_mat
        omega1 = (-0.3 * jnp.cos(q[0])) * j_mat
        omegas = jnp.stack((omega0, omega1), axis=-1)
        m_inv_omega_m = jax.vmap(
            lambda om: jnp.linalg.solve(m, om @ m), in_axes=-1, out_axes=-1
        )(omegas)
        return m_inv_dm + m_inv_omega_m

    compatible_connection = VectorBundleConnection(
        compatible_coeffs, chart=chart, fiber_dimension=2
    )
    compat_res = bundle_metric_compatibility_residual(
        compatible_connection, fiber_metric, points
    )
    np.testing.assert_allclose(compat_res, 0.0, atol=1e-12)

    # 3. Incompatible connection (symmetric perturbation S_i with h = I gives |nabla h| = 2|S|).
    sym_perturb = jnp.asarray([[0.25, 0.1], [0.1, -0.15]], dtype=jnp.float64)
    incompatible_connection = VectorBundleConnection(
        lambda q: (
            skew_connection.coefficients(q)
            + jnp.stack((sym_perturb, jnp.zeros_like(sym_perturb)), axis=-1)
        ),
        chart=chart,
        fiber_dimension=2,
    )
    incompat_res = bundle_metric_compatibility_residual(
        incompatible_connection, eye_metric, points
    )
    assert float(jnp.min(incompat_res)) > 0.4
    np.testing.assert_allclose(incompat_res, 0.5, atol=1e-12)


def test_parallel_transport_rhs_broadcasting_and_values() -> None:
    chart = phx.metrix.CoordinateChart("s2", ("theta", "phi"))
    connection = _s2_orthonormal_frame_connection(chart)
    point = jnp.asarray([jnp.pi / 3.0, 0.2], dtype=jnp.float64)
    velocity = jnp.asarray([[0.0, 2.0], [1.0, -3.0], [0.5, 4.0]], dtype=jnp.float64)
    fiber = jnp.asarray([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=jnp.float64)

    rhs = bundle_parallel_transport_rhs(connection, point, velocity, fiber)
    assert rhs.shape == (2, 3, 2)

    # For A_theta = 0, A_phi = [[0, -cos(theta)], [cos(theta), 0]] and cos(pi/3) = 0.5:
    # -A_phi v^phi s = 0.5 * v^phi * [s^1, -s^0].
    v_phi = velocity[:, 1]
    expected_0 = jnp.stack((jnp.zeros_like(v_phi), -0.5 * v_phi), axis=-1)
    expected_1 = jnp.stack((0.5 * v_phi, jnp.zeros_like(v_phi)), axis=-1)
    expected = jnp.stack((expected_0, expected_1), axis=0)
    np.testing.assert_allclose(rhs, expected, atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize(
    "theta0",
    [np.pi / 6.0, np.pi / 3.0, np.pi / 2.0, 2.0 * np.pi / 3.0],
    ids=["pi_over_6", "pi_over_3", "equator", "2pi_over_3"],
)
def test_s2_latitude_parallel_transport_gauss_bonnet_holonomy_oracle(
    theta0: float,
) -> None:
    chart = phx.metrix.CoordinateChart("s2", ("theta", "phi"))
    connection = _s2_orthonormal_frame_connection(chart)
    points, velocities = _latitude_loop(theta0, num_samples=65, duration=2.5)
    initial = jnp.asarray([1.0, 0.0], dtype=jnp.float64)

    result = integrate_bundle_parallel_transport(
        connection,
        points,
        velocities,
        initial,
        duration=2.5,
        method="midpoint_magnus",
    )
    assert isinstance(result, BundleParallelTransportResult)
    assert result.steps == 64
    assert result.method == "midpoint_magnus"
    assert result.trajectory is None
    assert result.orthogonality_residual is not None
    assert float(result.orthogonality_residual) < 1e-13

    # Gauss-Bonnet solid angle holonomy: Omega = 2 * pi * (1 - cos(theta_0)).
    solid_angle = 2.0 * np.pi * (1.0 - np.cos(theta0))
    expected = jnp.asarray([np.cos(solid_angle), np.sin(solid_angle)], dtype=jnp.float64)
    np.testing.assert_allclose(result.transported, expected, atol=1e-12, rtol=1e-12)

    rk4_coarse = integrate_bundle_parallel_transport(
        connection,
        *_latitude_loop(theta0, num_samples=33, duration=2.5),
        initial,
        duration=2.5,
        method="rk4",
    )
    rk4_result = integrate_bundle_parallel_transport(
        connection,
        points,
        velocities,
        initial,
        duration=2.5,
        method="rk4",
    )
    rk4_fine = integrate_bundle_parallel_transport(
        connection,
        *_latitude_loop(theta0, num_samples=257, duration=2.5),
        initial,
        duration=2.5,
        method="rk4",
    )
    assert rk4_result.method == "rk4"
    # Theoretical RK4 global error on linear rotation of angle omega=2*pi*cos(theta0)
    # is omega^5 / (120 * steps^4), which is < 1e-8 at steps=256.
    np.testing.assert_allclose(rk4_fine.transported, expected, atol=1e-8, rtol=1e-8)
    if not np.isclose(np.cos(theta0), 0.0):
        err_32 = float(jnp.linalg.norm(rk4_coarse.transported - expected))
        err_64 = float(jnp.linalg.norm(rk4_result.transported - expected))
        # Verify 4th-order RK4 convergence: halving dt reduces error by ~16x.
        assert err_32 / err_64 > 15.0


def test_nonabelian_so3_transport_magnus_norm_preservation_and_rk4_convergence() -> None:
    chart = phx.metrix.CoordinateChart("base", ("x", "y"))

    # Non-abelian SO(3) connection with position-dependent skew-symmetric generators.
    def skew3(w: Array) -> Array:
        z = jnp.zeros_like(w[0])
        return jnp.asarray(
            [[z, -w[2], w[1]], [w[2], z, -w[0]], [-w[1], w[0], z]],
            dtype=w.dtype,
        )

    def so3_coeffs(q: Array) -> Array:
        x, y = q[0], q[1]
        a0 = skew3(jnp.asarray([0.7 * jnp.cos(y), -0.4 * x, 0.5], dtype=q.dtype))
        a1 = skew3(jnp.asarray([0.3 * x, 0.8 * jnp.sin(x), -0.6 * y], dtype=q.dtype))
        return jnp.stack((a0, a1), axis=-1)

    connection = VectorBundleConnection(so3_coeffs, chart=chart, fiber_dimension=3)
    initial = jnp.asarray([0.6, -0.5, 0.6244997998398398], dtype=jnp.float64)

    # 1. Closed curved loop: Magnus preserves norm to machine precision at all step sizes
    #    and converges at 2nd order, while RK4 attains full 4th-order convergence via
    #    cubic Hermite midpoint interpolation.
    def closed_loop(num_samples: int) -> tuple[Array, Array]:
        t = jnp.linspace(0.0, 1.0, num_samples, dtype=jnp.float64)
        ang = 2.0 * jnp.pi * t
        pts = jnp.stack((0.8 * jnp.cos(ang), 0.6 * jnp.sin(ang)), axis=-1)
        vels = jnp.stack(
            (-1.6 * jnp.pi * jnp.sin(ang), 1.2 * jnp.pi * jnp.cos(ang)),
            axis=-1,
        )
        return pts, vels

    ref_pts, ref_vels = closed_loop(1025)
    ref_loop = integrate_bundle_parallel_transport(
        connection, ref_pts, ref_vels, initial, method="rk4"
    )

    magnus_32 = integrate_bundle_parallel_transport(
        connection, *closed_loop(33), initial, method="midpoint_magnus"
    )
    magnus_64 = integrate_bundle_parallel_transport(
        connection, *closed_loop(65), initial, method="midpoint_magnus"
    )
    magnus_128 = integrate_bundle_parallel_transport(
        connection, *closed_loop(129), initial, method="midpoint_magnus"
    )
    rk4_64 = integrate_bundle_parallel_transport(
        connection, *closed_loop(65), initial, method="rk4"
    )
    rk4_128 = integrate_bundle_parallel_transport(
        connection, *closed_loop(129), initial, method="rk4"
    )

    assert magnus_32.orthogonality_residual is not None
    assert float(magnus_32.orthogonality_residual) < 1e-13
    assert magnus_128.orthogonality_residual is not None
    assert float(magnus_128.orthogonality_residual) < 1e-13

    m_err_32 = float(jnp.linalg.norm(magnus_32.transported - ref_loop.transported))
    m_err_64 = float(jnp.linalg.norm(magnus_64.transported - ref_loop.transported))
    m_err_128 = float(jnp.linalg.norm(magnus_128.transported - ref_loop.transported))
    assert m_err_32 / m_err_64 > 3.5
    assert m_err_64 / m_err_128 > 3.5
    r_err_64 = float(jnp.linalg.norm(rk4_64.transported - ref_loop.transported))
    r_err_128 = float(jnp.linalg.norm(rk4_128.transported - ref_loop.transported))
    assert r_err_64 / r_err_128 > 15.0
    np.testing.assert_allclose(
        magnus_128.transported, rk4_128.transported, atol=2e-4, rtol=2e-4
    )

    # 2. Affine segment with non-commuting A(x(t)): exact midpoints expose full
    #    4th-order convergence for RK4 and 2nd-order convergence for Magnus.
    def affine_segment(num_samples: int) -> tuple[Array, Array]:
        t = jnp.linspace(0.0, 1.0, num_samples, dtype=jnp.float64)
        pts = jnp.stack((-0.5 + 1.7 * t, 0.3 - 1.4 * t), axis=-1)
        vels = jnp.broadcast_to(
            jnp.asarray([1.7, -1.4], dtype=jnp.float64),
            (num_samples, 2),
        )
        return pts, vels

    seg_ref = integrate_bundle_parallel_transport(
        connection, *affine_segment(513), initial, method="rk4"
    )
    seg_rk4_16 = integrate_bundle_parallel_transport(
        connection, *affine_segment(17), initial, method="rk4"
    )
    seg_rk4_32 = integrate_bundle_parallel_transport(
        connection, *affine_segment(33), initial, method="rk4"
    )
    seg_rk4_64 = integrate_bundle_parallel_transport(
        connection, *affine_segment(65), initial, method="rk4"
    )
    seg_mag_32 = integrate_bundle_parallel_transport(
        connection, *affine_segment(33), initial, method="midpoint_magnus"
    )
    seg_mag_64 = integrate_bundle_parallel_transport(
        connection, *affine_segment(65), initial, method="midpoint_magnus"
    )

    seg_rk4_err_16 = float(jnp.linalg.norm(seg_rk4_16.transported - seg_ref.transported))
    seg_rk4_err_32 = float(jnp.linalg.norm(seg_rk4_32.transported - seg_ref.transported))
    seg_rk4_err_64 = float(jnp.linalg.norm(seg_rk4_64.transported - seg_ref.transported))
    assert seg_rk4_err_16 / seg_rk4_err_32 > 15.0
    assert seg_rk4_err_32 / seg_rk4_err_64 > 15.0
    assert seg_rk4_err_64 < 1e-8

    seg_mag_err_32 = float(jnp.linalg.norm(seg_mag_32.transported - seg_ref.transported))
    seg_mag_err_64 = float(jnp.linalg.norm(seg_mag_64.transported - seg_ref.transported))
    assert seg_mag_err_32 / seg_mag_err_64 > 3.8
    assert seg_mag_64.orthogonality_residual is not None
    assert float(seg_mag_64.orthogonality_residual) < 1e-13


@pytest.mark.parametrize("method", ["midpoint_magnus", "rk4"])
def test_parallel_transport_batched_and_trajectory(
    method: BundleParallelTransportMethod,
) -> None:
    chart = phx.metrix.CoordinateChart("s2", ("theta", "phi"))
    connection = _s2_orthonormal_frame_connection(chart)
    thetas = jnp.asarray([[0.5, 0.9, 1.3], [1.7, 2.0, 2.4]], dtype=jnp.float64)
    num_samples = 129

    def make_curve(theta0: Array) -> tuple[Array, Array]:
        return _latitude_loop(theta0, num_samples=num_samples)

    points, velocities = jax.vmap(jax.vmap(make_curve))(thetas)
    initial = jnp.broadcast_to(
        jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        (2, 3, 2),
    )

    result = integrate_bundle_parallel_transport(
        connection,
        points,
        velocities,
        initial,
        method=method,
        return_trajectory=True,
    )
    assert result.transported.shape == (2, 3, 2)
    assert result.trajectory is not None
    assert result.trajectory.shape == (2, 3, num_samples, 2)
    assert result.orthogonality_residual is not None
    assert result.orthogonality_residual.shape == (2, 3)
    assert result.steps == num_samples - 1
    assert result.method == method

    np.testing.assert_allclose(result.trajectory[..., 0, :], initial, atol=1e-14)
    np.testing.assert_allclose(
        result.trajectory[..., -1, :], result.transported, atol=1e-14
    )

    expected_angles = 2.0 * jnp.pi * (1.0 - jnp.cos(thetas))
    expected = jnp.stack(
        (jnp.cos(expected_angles), jnp.sin(expected_angles)),
        axis=-1,
    )
    tol = 1e-12 if method == "midpoint_magnus" else 3e-7
    np.testing.assert_allclose(result.transported, expected, atol=tol, rtol=tol)
    if method == "midpoint_magnus":
        step_norms = jnp.linalg.norm(result.trajectory, axis=-1)
        np.testing.assert_allclose(step_norms, 1.0, atol=1e-13)


@pytest.mark.parametrize("method", ["midpoint_magnus", "rk4"])
def test_jit_and_grad_differentiability(method: BundleParallelTransportMethod) -> None:
    chart = phx.metrix.CoordinateChart("s2", ("theta", "phi"))
    connection = _s2_orthonormal_frame_connection(chart)
    metric = phx.metrix.diagonal_metric(
        lambda q: jnp.asarray([jnp.ones_like(q[0]), jnp.sin(q[0]) ** 2]),
        chart=chart,
    )

    @jax.jit
    def transport_x_component(theta0: Array, initial: Array) -> Array:
        points, velocities = _latitude_loop(theta0, num_samples=65)
        result = integrate_bundle_parallel_transport(
            connection,
            points,
            velocities,
            initial,
            method=method,
            return_trajectory=True,
        )
        return result.transported[0]

    theta0 = jnp.asarray(0.95, dtype=jnp.float64)
    initial = jnp.asarray([1.0, 0.0], dtype=jnp.float64)
    d_theta, d_init = jax.grad(transport_x_component, argnums=(0, 1))(theta0, initial)

    # Analytical derivative: d/dtheta0 [cos(2*pi*(1 - cos(theta0)))]
    #   = -sin(Omega) * 2*pi*sin(theta0).
    omega = 2.0 * jnp.pi * (1.0 - jnp.cos(theta0))
    expected_d_theta = -jnp.sin(omega) * 2.0 * jnp.pi * jnp.sin(theta0)
    expected_d_init = jnp.asarray([jnp.cos(omega), -jnp.sin(omega)], dtype=jnp.float64)
    tol = 1e-11 if method == "midpoint_magnus" else 1e-6
    np.testing.assert_allclose(d_theta, expected_d_theta, atol=tol, rtol=tol)
    np.testing.assert_allclose(d_init, expected_d_init, atol=tol, rtol=tol)

    @jax.jit
    def laplacian_energy(point: Array) -> Array:
        def sec(q: Array) -> Array:
            return jnp.asarray([jnp.sin(q[0]) * jnp.cos(q[1]), jnp.cos(q[0])])

        lap = bundle_connection_laplacian(sec, connection, metric, point)
        return jnp.sum(lap**2)

    probe = jnp.asarray([1.1, 0.4], dtype=jnp.float64)
    grad_val = jax.grad(laplacian_energy)(probe)
    assert grad_val.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(grad_val)))

    # Finite-difference check of grad(laplacian_energy).
    eps = 1e-6
    fd = jnp.asarray(
        [
            (
                laplacian_energy(probe + jnp.asarray([eps, 0.0]))
                - laplacian_energy(probe - jnp.asarray([eps, 0.0]))
            )
            / (2.0 * eps),
            (
                laplacian_energy(probe + jnp.asarray([0.0, eps]))
                - laplacian_energy(probe - jnp.asarray([0.0, eps]))
            )
            / (2.0 * eps),
        ],
        dtype=jnp.float64,
    )
    np.testing.assert_allclose(grad_val, fd, atol=1e-6, rtol=1e-6)


def test_bundle_connection_validation_and_refusals() -> None:
    chart_a = phx.metrix.CoordinateChart("chart-a", ("x", "y"))
    chart_b = phx.metrix.CoordinateChart("chart-b", ("x", "y"))
    chart_a_alt = phx.metrix.CoordinateChart("chart-a", ("u", "v"))

    connection = VectorBundleConnection(
        lambda q: jnp.zeros((2, 2, 2), dtype=q.dtype),
        chart=chart_a,
        fiber_dimension=2,
    )
    metric_a = phx.metrix.euclidean_metric(chart_a)
    metric_b = phx.metrix.euclidean_metric(chart_b)
    metric_a_alt = phx.metrix.euclidean_metric(chart_a_alt)
    lorentz = phx.metrix.minkowski_metric(chart_a)

    point = jnp.asarray([0.1, 0.2], dtype=jnp.float64)
    section = lambda q: jnp.asarray([q[0], q[1]], dtype=q.dtype)

    # Chart mismatch refusals in bundle_connection_laplacian.
    with pytest.raises(ValueError, match="charts must match"):
        bundle_connection_laplacian(section, connection, metric_b, point)
    with pytest.raises(ValueError, match="charts must match"):
        bundle_connection_laplacian(section, connection, metric_a_alt, point)

    # Type refusals in bundle_connection_laplacian.
    with pytest.raises(TypeError, match="section must be callable"):
        bundle_connection_laplacian(
            "not-callable",  # ty: ignore[invalid-argument-type]
            connection,
            metric_a,
            point,
        )
    with pytest.raises(TypeError, match="VectorBundleConnection"):
        bundle_connection_laplacian(
            section,
            "not-a-connection",  # ty: ignore[invalid-argument-type]
            metric_a,
            point,
        )
    with pytest.raises(TypeError, match="RiemannianMetric"):
        bundle_connection_laplacian(
            section,
            connection,
            lorentz,  # ty: ignore[invalid-argument-type]
            point,
        )
    with pytest.raises(ValueError, match="Bundle section must have shape"):
        bundle_connection_laplacian(
            lambda q: jnp.asarray([q[0]]), connection, metric_a, point
        )

    # Validation in bundle_metric_compatibility_residual.
    with pytest.raises(TypeError, match="VectorBundleConnection"):
        bundle_metric_compatibility_residual(
            "bad",  # ty: ignore[invalid-argument-type]
            lambda q: jnp.eye(2),
            point,
        )
    with pytest.raises(TypeError, match="fiber_metric must be callable"):
        bundle_metric_compatibility_residual(
            connection,
            jnp.eye(2),  # ty: ignore[invalid-argument-type]
            point,
        )
    with pytest.raises(ValueError, match="Fiber metric must have shape"):
        bundle_metric_compatibility_residual(connection, lambda q: jnp.eye(3), point)

    # Validation in bundle_parallel_transport_rhs.
    with pytest.raises(TypeError, match="VectorBundleConnection"):
        bundle_parallel_transport_rhs(
            "bad",  # ty: ignore[invalid-argument-type]
            point,
            point,
            point,
        )
    with pytest.raises(ValueError, match="Curve velocity"):
        bundle_parallel_transport_rhs(connection, point, jnp.ones((3,)), point)
    with pytest.raises(ValueError, match="Fiber vector"):
        bundle_parallel_transport_rhs(connection, point, point, jnp.ones((3,)))
    with pytest.raises(ValueError):
        bundle_parallel_transport_rhs(
            connection,
            jnp.ones((2, 2)),
            jnp.ones((3, 2)),
            jnp.ones((2,)),
        )

    # Validation in integrate_bundle_parallel_transport.
    pts = jnp.zeros((5, 2), dtype=jnp.float64)
    vels = jnp.zeros((5, 2), dtype=jnp.float64)
    init = jnp.asarray([1.0, 0.0], dtype=jnp.float64)

    with pytest.raises(TypeError, match="VectorBundleConnection"):
        integrate_bundle_parallel_transport(
            "bad",  # ty: ignore[invalid-argument-type]
            pts,
            vels,
            init,
        )
    with pytest.raises(ValueError, match="method"):
        integrate_bundle_parallel_transport(
            connection,
            pts,
            vels,
            init,
            method="euler",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="duration must be positive"):
        integrate_bundle_parallel_transport(connection, pts, vels, init, duration=0.0)
    with pytest.raises(ValueError, match="duration must be finite"):
        integrate_bundle_parallel_transport(
            connection, pts, vels, init, duration=float("inf")
        )
    with pytest.raises(TypeError, match="duration"):
        integrate_bundle_parallel_transport(
            connection,
            pts,
            vels,
            init,
            duration=True,
        )
    with pytest.raises(TypeError, match="return_trajectory must be a bool"):
        integrate_bundle_parallel_transport(
            connection,
            pts,
            vels,
            init,
            return_trajectory=1,  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="curve_points must have shape"):
        integrate_bundle_parallel_transport(connection, jnp.zeros((2,)), vels, init)
    with pytest.raises(ValueError, match="at least 2 samples"):
        integrate_bundle_parallel_transport(
            connection, jnp.zeros((1, 2)), jnp.zeros((1, 2)), init
        )
    with pytest.raises(ValueError, match="curve_velocities must match"):
        integrate_bundle_parallel_transport(connection, pts, jnp.zeros((4, 2)), init)
    with pytest.raises(ValueError, match="initial_fiber must have shape"):
        integrate_bundle_parallel_transport(connection, pts, vels, jnp.zeros((3,)))

    # Validation in BundleParallelTransportResult.
    with pytest.raises(ValueError, match="transported must have at least one axis"):
        BundleParallelTransportResult(jnp.asarray(1.0), steps=2, method="rk4")
    with pytest.raises(ValueError, match="steps must be positive"):
        BundleParallelTransportResult(init, steps=0, method="rk4")
    with pytest.raises(ValueError, match="method"):
        BundleParallelTransportResult(
            init,
            steps=2,
            method="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="trajectory must have shape"):
        BundleParallelTransportResult(
            init, trajectory=jnp.zeros((2, 2)), steps=2, method="rk4"
        )
    with pytest.raises(ValueError, match="orthogonality_residual must have shape"):
        BundleParallelTransportResult(
            init, orthogonality_residual=jnp.zeros((2,)), steps=2, method="rk4"
        )


def test_curved_unit_circle_so2_rk4_fourth_order_convergence() -> None:
    chart = phx.metrix.CoordinateChart("plane", ("x", "y"))
    j_mat = jnp.asarray([[0.0, -1.0], [1.0, 0.0]], dtype=jnp.float64)

    def so2_coeffs(q: Array) -> Array:
        x, y = q[0], q[1]
        ax = -0.5 * y + 0.7 * (y**3)
        ay = 0.5 * x + 0.4 * (x**3)
        return jnp.stack((ax * j_mat, ay * j_mat), axis=-1)

    connection = VectorBundleConnection(so2_coeffs, chart=chart, fiber_dimension=2)

    def unit_circle(num_samples: int) -> tuple[Array, Array]:
        t = jnp.linspace(0.0, 1.0, num_samples, dtype=jnp.float64)
        omega = 2.0 * jnp.pi
        ang = omega * t
        pts = jnp.stack((jnp.cos(ang), jnp.sin(ang)), axis=-1)
        vels = jnp.stack((-omega * jnp.sin(ang), omega * jnp.cos(ang)), axis=-1)
        return pts, vels

    # Exact holonomy via Green's theorem over unit disk:
    # integral_D (d_x ay - d_y ax) dA = pi + (1.2 - 2.1) * (pi / 4) = 0.775 * pi.
    holonomy = 0.775 * np.pi
    initial = jnp.asarray([1.0, 0.0], dtype=jnp.float64)
    expected = jnp.asarray([np.cos(holonomy), -np.sin(holonomy)], dtype=jnp.float64)

    errs = []
    for steps in (32, 64, 128):
        result = integrate_bundle_parallel_transport(
            connection,
            *unit_circle(steps + 1),
            initial,
            duration=1.0,
            method="rk4",
        )
        errs.append(float(jnp.linalg.norm(result.transported - expected)))

    order_32_64 = np.log2(errs[0] / errs[1])
    order_64_128 = np.log2(errs[1] / errs[2])
    assert order_32_64 > 3.9
    assert order_64_128 > 3.9
    assert errs[2] < 1e-7

    # Midpoint Magnus also converges accurately and preserves norm to machine precision.
    magnus = integrate_bundle_parallel_transport(
        connection,
        *unit_circle(65),
        initial,
        duration=1.0,
        method="midpoint_magnus",
    )
    assert magnus.orthogonality_residual is not None
    assert float(magnus.orthogonality_residual) < 1e-13
    np.testing.assert_allclose(magnus.transported, expected, atol=5e-3, rtol=5e-3)


def test_complex_u1_hermitian_bundle_metric_compatibility() -> None:
    chart = phx.metrix.CoordinateChart("plane", ("x", "y"))
    points = jnp.asarray([[0.2, -0.3], [0.8, 0.5], [-0.4, 1.1]], dtype=jnp.float64)

    # Skew-Hermitian u(1) connection A_j = i a_j(x) is compatible with Hermitian h = I.
    def u1_coeffs(q: Array) -> Array:
        ax = 0.5 + 0.7 * jnp.cos(q[0]) * jnp.sin(q[1])
        ay = -0.3 + 0.6 * jnp.sin(q[0] + q[1])
        imag_stack = jnp.stack((ax.reshape((1, 1)), ay.reshape((1, 1))), axis=-1)
        return jax.lax.complex(jnp.zeros_like(imag_stack), imag_stack)

    u1_connection = VectorBundleConnection(u1_coeffs, chart=chart, fiber_dimension=1)
    eye_hermitian = lambda q: jnp.eye(1, dtype=jnp.complex128)
    compat = bundle_metric_compatibility_residual(u1_connection, eye_hermitian, points)
    assert compat.shape == (3,)
    np.testing.assert_allclose(compat, 0.0, atol=1e-13)

    # Adding a real shift 0.3 to A_x violates Hermitian compatibility: |nabla_x h| = 0.6.
    def shifted_coeffs(q: Array) -> Array:
        shift = jnp.asarray([[[0.3 + 0.0j, 0.0 + 0.0j]]], dtype=jnp.complex128)
        return u1_coeffs(q) + shift

    incompat_conn = VectorBundleConnection(shifted_coeffs, chart=chart, fiber_dimension=1)
    incompat = bundle_metric_compatibility_residual(incompat_conn, eye_hermitian, points)
    np.testing.assert_allclose(incompat, 0.6, atol=1e-12)

    # Position-dependent rank-2 complex Hermitian metric h(x) = M(x)^dagger M(x)
    # with compatible U(2) connection A_i = M^{-1} d_i M + M^{-1} Omega_i M.
    def complex_frame(q: Array) -> Array:
        x, y = q[0], q[1]
        real_part = jnp.asarray(
            [[jnp.exp(0.2 * x), 0.2 * jnp.sin(y)], [0.0, jnp.exp(-0.15 * y)]],
            dtype=jnp.float64,
        )
        imag_part = jnp.asarray(
            [[0.0, 0.15 * jnp.cos(x)], [0.0, 0.1 * jnp.sin(x)]],
            dtype=jnp.float64,
        )
        return jax.lax.complex(real_part, imag_part)

    def hermitian_metric(q: Array) -> Array:
        m = complex_frame(q)
        return jnp.conj(m.T) @ m

    def u2_compatible_coeffs(q: Array) -> Array:
        m = complex_frame(q)
        dm = jax.jacfwd(complex_frame)(q)
        m_inv_dm = jax.vmap(
            lambda rhs: jnp.linalg.solve(m, rhs), in_axes=-1, out_axes=-1
        )(dm)
        omega0 = jnp.asarray(
            [[0.4j, -0.25 + 0.1j], [0.25 + 0.1j, -0.3j]],
            dtype=jnp.complex128,
        ) * (1.0 + 0.2 * q[1]).astype(jnp.complex128)
        omega1 = jnp.asarray(
            [[-0.2j, 0.3j], [0.3j, 0.5j]],
            dtype=jnp.complex128,
        ) * jnp.cos(q[0]).astype(jnp.complex128)
        omegas = jnp.stack((omega0, omega1), axis=-1)
        m_inv_omega_m = jax.vmap(
            lambda om: jnp.linalg.solve(m, om @ m), in_axes=-1, out_axes=-1
        )(omegas)
        return m_inv_dm + m_inv_omega_m

    u2_conn = VectorBundleConnection(u2_compatible_coeffs, chart=chart, fiber_dimension=2)
    u2_res = bundle_metric_compatibility_residual(u2_conn, hermitian_metric, points)
    np.testing.assert_allclose(u2_res, 0.0, atol=1e-12)
