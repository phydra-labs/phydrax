#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._polynomial._orthogonal import _gauss_legendre_host_table


def _central_fd_grad(fn: object, x: jax.Array, eps: float = 1.0e-6) -> np.ndarray:
    """Central finite-difference gradient of scalar function fn(x)."""
    assert callable(fn)
    x_host = np.asarray(x, dtype=np.float64)
    flat = x_host.reshape((-1,))
    grad = np.zeros_like(flat)
    for i in range(flat.size):
        plus = flat.copy()
        minus = flat.copy()
        plus[i] += eps
        minus[i] -= eps
        f_p = float(np.asarray(fn(jnp.asarray(plus.reshape(x_host.shape)))))
        f_m = float(np.asarray(fn(jnp.asarray(minus.reshape(x_host.shape)))))
        grad[i] = (f_p - f_m) / (2.0 * eps)
    return grad.reshape(x_host.shape)


def _central_fd_jac(fn: object, x: jax.Array, eps: float = 1.0e-6) -> np.ndarray:
    """Central finite-difference Jacobian of vector function fn(x)."""
    assert callable(fn)
    x_host = np.asarray(x, dtype=np.float64)
    flat = x_host.reshape((-1,))
    y0 = np.asarray(fn(jnp.asarray(x_host)), dtype=np.float64)
    jac = np.zeros((*y0.shape, flat.size), dtype=np.float64)
    for i in range(flat.size):
        plus = flat.copy()
        minus = flat.copy()
        plus[i] += eps
        minus[i] -= eps
        y_p = np.asarray(fn(jnp.asarray(plus.reshape(x_host.shape))), dtype=np.float64)
        y_m = np.asarray(fn(jnp.asarray(minus.reshape(x_host.shape))), dtype=np.float64)
        jac[..., i] = (y_p - y_m) / (2.0 * eps)
    return jac.reshape((*y0.shape, *x_host.shape))


def _integrate_boundary_atlas(
    atlas: phx.geometry.BoundaryAtlas, order: int = 24, panels: int = 1
) -> float:
    """Independent composite tensor Gauss-Legendre surface integral over a 2D-chart atlas."""
    nodes, weights = _gauss_legendre_host_table(order)
    u_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    panel_width = 1.0 / float(panels)
    for p in range(panels):
        lo = p * panel_width
        u_list.append(lo + 0.5 * panel_width * (nodes + 1.0))
        w_list.append(0.5 * panel_width * weights)
    u = np.concatenate(u_list)
    w = np.concatenate(w_list)
    uu, vv = np.meshgrid(u, u, indexing="ij")
    ww = np.outer(w, w).reshape((-1,))
    refs = jnp.asarray(
        np.stack((uu.reshape(-1), vv.reshape(-1)), axis=-1), dtype=jnp.float64
    )
    total = 0.0
    for c in range(atlas.num_charts):
        charts = jnp.full((refs.shape[0],), c, dtype=jnp.int32)
        jac = np.asarray(atlas.jacobian(charts, refs), dtype=np.float64)
        mask = np.asarray(atlas.reference_mask(charts, refs), dtype=np.bool_)
        total += float(np.sum(np.where(mask, ww * jac, 0.0)))
    return total


def _inertia_from_samples(
    points: np.ndarray, weights: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Independent numerical volume, centroid, and centroidal inertia tensor."""
    volume = float(np.sum(weights))
    centroid = np.sum(weights[:, None] * points, axis=0) / volume
    rel = points - centroid[None, :]
    r2 = np.sum(rel * rel, axis=-1)
    cov = (weights[:, None] * rel).T @ rel
    inertia = float(np.sum(weights * r2)) * np.eye(3) - cov
    return volume, centroid, inertia


def _rotation_from_axis_angle(
    axis: tuple[float, float, float], angle: float
) -> tuple[float, float, float, float]:
    vec = np.asarray(axis, dtype=np.float64)
    vec = vec / np.linalg.norm(vec)
    half = 0.5 * angle
    return (
        float(math.cos(half)),
        float(vec[0] * math.sin(half)),
        float(vec[1] * math.sin(half)),
        float(vec[2] * math.sin(half)),
    )


@pytest.mark.strict_jax
def test_ball_cylinder_ellipsoid_mass_properties_and_support_map() -> None:
    # 1. Sphere (3D Ball)
    sphere = phx.geometry.Sphere((1.0, -2.0, 0.5), 1.7, feature_id="sph").compile()
    assert sphere.has_capability(phx.geometry.GeometryCapability.MASS_PROPERTIES)
    assert sphere.has_capability(phx.geometry.GeometryCapability.SUPPORT_MAP)
    assert isinstance(sphere.kernel, phx.geometry.MassPropertiesProvider)
    assert isinstance(sphere.kernel, phx.geometry.SupportMapProvider)

    mp_s = sphere.mass_properties()
    expected_v = (4.0 / 3.0) * math.pi * (1.7**3)
    np.testing.assert_allclose(float(mp_s.volume), expected_v, rtol=1.0e-13)
    np.testing.assert_allclose(np.asarray(mp_s.centroid), [1.0, -2.0, 0.5], atol=1.0e-14)
    np.testing.assert_allclose(
        np.asarray(mp_s.inertia_unit_density),
        0.4 * expected_v * (1.7**2) * np.eye(3),
        rtol=1.0e-13,
    )

    dirs = jnp.asarray(
        [[1.0, 0.0, 0.0], [1.0, 2.0, -2.0], [0.0, 0.0, 0.0]], dtype=jnp.float64
    )
    sup_s = sphere.support_map(dirs)
    assert sup_s.shape == (3, 3)
    np.testing.assert_allclose(np.asarray(sup_s[0]), [2.7, -2.0, 0.5], atol=1.0e-13)
    np.testing.assert_allclose(
        np.asarray(sup_s[1]),
        np.asarray([1.0, -2.0, 0.5]) + 1.7 * np.asarray([1.0, 2.0, -2.0]) / 3.0,
        atol=1.0e-13,
    )
    assert np.all(np.isfinite(np.asarray(sup_s[2])))
    # Single-direction support + derivative wrt direction
    d_single = jnp.asarray([0.4, -0.7, 0.5], dtype=jnp.float64)
    jac_ad = np.asarray(jax.jacfwd(sphere.support_map)(d_single))
    jac_fd = _central_fd_jac(sphere.support_map, d_single)
    np.testing.assert_allclose(jac_ad, jac_fd, atol=1.0e-7, rtol=1.0e-6)

    # 2D Circle has SUPPORT_MAP, not MASS_PROPERTIES
    circle = phx.geometry.Circle((0.5, -0.5), 2.0).compile()
    assert circle.has_capability(phx.geometry.GeometryCapability.SUPPORT_MAP)
    assert not circle.has_capability(phx.geometry.GeometryCapability.MASS_PROPERTIES)
    with pytest.raises(NotImplementedError, match="mass_properties"):
        circle.mass_properties()

    # 2. Full Cylinder with tilted axis
    cyl = phx.geometry.Cylinder(
        base_center=(0.2, -0.3, 0.4),
        axis=(0.6, 1.2, -0.4),
        radius=0.8,
        feature_id="cyl",
    ).compile()
    assert cyl.has_capability(phx.geometry.GeometryCapability.MASS_PROPERTIES)
    assert cyl.has_capability(phx.geometry.GeometryCapability.SUPPORT_MAP)
    mp_c = cyl.mass_properties()
    # Independent cylindrical Gauss-Legendre volume quadrature
    gl_n, gl_w = _gauss_legendre_host_table(16)
    axis_vec = np.asarray([0.6, 1.2, -0.4], dtype=np.float64)
    height = float(np.linalg.norm(axis_vec))
    a_unit = axis_vec / height
    e1 = np.cross(a_unit, np.asarray([1.0, 0.0, 0.0]))
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a_unit, e1)
    base_vec = np.asarray([0.2, -0.3, 0.4], dtype=np.float64)
    r_nodes = 0.4 * (gl_n + 1.0)
    r_weights = 0.4 * gl_w
    z_nodes = 0.5 * height * (gl_n + 1.0)
    z_weights = 0.5 * height * gl_w
    thetas = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    dtheta = 2.0 * math.pi / 32.0
    rr, zz, tt = np.meshgrid(r_nodes, z_nodes, thetas, indexing="ij")
    ww = (r_weights[:, None, None] * rr * z_weights[None, :, None] * dtheta).reshape(
        (-1,)
    )
    pts = (
        base_vec[None, :]
        + zz.reshape((-1, 1)) * a_unit[None, :]
        + rr.reshape((-1, 1))
        * (
            np.cos(tt.reshape((-1, 1))) * e1[None, :]
            + np.sin(tt.reshape((-1, 1))) * e2[None, :]
        )
    )
    v_ref, c_ref, i_ref = _inertia_from_samples(pts, ww)
    np.testing.assert_allclose(float(mp_c.volume), v_ref, rtol=1.0e-12)
    np.testing.assert_allclose(np.asarray(mp_c.centroid), c_ref, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(mp_c.inertia_unit_density), i_ref, rtol=1.0e-11)

    # Support map check against dense boundary samples
    b_samples = np.asarray(cyl.sample_boundary(4096, key=jax.random.key(11)).points)
    test_dirs = jnp.asarray(
        [[1.0, 0.0, 0.0], [0.6, 1.2, -0.4], [-0.3, 0.5, 0.9], [0.2, -0.9, -0.7]],
        dtype=jnp.float64,
    )
    sup_c = np.asarray(cyl.support_map(test_dirs))
    for i, d_row in enumerate(np.asarray(test_dirs)):
        dot_sup = float(np.dot(d_row, sup_c[i]))
        dot_max = float(np.max(b_samples @ d_row))
        assert dot_sup >= dot_max - 1.0e-6
        assert abs(float(cyl.signed_distance(jnp.asarray(sup_c[i])))) < 1.0e-12

    # Sector cylinder refuses SUPPORT_MAP and MASS_PROPERTIES
    sector = phx.geometry.Cylinder(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0, angle=math.pi
    ).compile()
    assert not sector.has_capability(phx.geometry.GeometryCapability.SUPPORT_MAP)
    assert not sector.has_capability(phx.geometry.GeometryCapability.MASS_PROPERTIES)

    # 3. Ellipsoid
    ell = phx.geometry.Ellipsoid(
        (0.3, -0.4, 0.2), (1.5, 0.8, 2.2), feature_id="ell"
    ).compile()
    assert ell.has_capability(phx.geometry.GeometryCapability.MASS_PROPERTIES)
    assert ell.has_capability(phx.geometry.GeometryCapability.SUPPORT_MAP)
    mp_e = ell.mass_properties()
    radii = np.asarray([1.5, 0.8, 2.2], dtype=np.float64)
    v_e = (4.0 / 3.0) * math.pi * float(np.prod(radii))
    i_e = (
        0.2
        * v_e
        * np.diag(
            [
                radii[1] ** 2 + radii[2] ** 2,
                radii[0] ** 2 + radii[2] ** 2,
                radii[0] ** 2 + radii[1] ** 2,
            ]
        )
    )
    np.testing.assert_allclose(float(mp_e.volume), v_e, rtol=1.0e-13)
    np.testing.assert_allclose(np.asarray(mp_e.centroid), [0.3, -0.4, 0.2], atol=1.0e-14)
    np.testing.assert_allclose(np.asarray(mp_e.inertia_unit_density), i_e, rtol=1.0e-13)

    d_ell = jnp.asarray([0.7, -0.3, 1.1], dtype=jnp.float64)
    sup_e = ell.support_map(d_ell)
    assert abs(float(ell.boundary_field(sup_e))) < 1.0e-12
    jac_e_ad = np.asarray(jax.jacfwd(ell.support_map)(d_ell))
    jac_e_fd = _central_fd_jac(ell.support_map, d_ell)
    np.testing.assert_allclose(jac_e_ad, jac_e_fd, atol=1.0e-7, rtol=1.0e-6)


@pytest.mark.strict_jax
def test_capsule_sdf_closest_point_curvature_support_atlas_and_mass_properties() -> None:
    base = (0.2, -0.3, 0.1)
    axis = (1.0, 2.0, -0.5)
    length = 2.4
    radius = 0.6
    cap = phx.geometry.Capsule(base, axis, length, radius, feature_id="cap").compile()

    # Independent segment-distance oracle
    a_unit = np.asarray(axis, dtype=np.float64)
    a_unit /= np.linalg.norm(a_unit)
    p0 = np.asarray(base, dtype=np.float64)
    query_pts = np.asarray(
        [
            p0 + 1.2 * a_unit + 0.3 * np.asarray([0.0, 0.0, 1.0]),  # inside barrel
            p0 - 0.8 * a_unit,  # outside base cap
            p0 + (length + 0.9) * a_unit,  # outside top cap
            p0 + 0.5 * a_unit + 1.5 * np.asarray([1.0, 0.0, 0.0]),  # outside barrel
        ],
        dtype=np.float64,
    )
    sdf = np.asarray(cap.signed_distance(jnp.asarray(query_pts)))
    for i, pt in enumerate(query_pts):
        t = float(np.clip(np.dot(pt - p0, a_unit), 0.0, length))
        expected = float(np.linalg.norm(pt - (p0 + t * a_unit))) - radius
        np.testing.assert_allclose(sdf[i], expected, atol=1.0e-13)

    # Closest point & contact curvature
    cp = cap.closest_point(jnp.asarray(query_pts))
    assert np.all(np.asarray(cp.unique))
    assert np.all(np.abs(np.asarray(cap.signed_distance(cp.closest_point))) < 1.0e-12)
    np.testing.assert_array_equal(np.asarray(cp.source_entity_id), [0, 1, 2, 0])

    # Medial-axis non-uniqueness
    medial = jnp.asarray([p0 + 0.5 * length * a_unit], dtype=jnp.float64)
    assert not bool(np.asarray(cap.closest_point(medial).unique)[0])

    # Contact curvature: barrel (0, 1/R), caps (1/R, 1/R), seam invalid
    e1 = np.cross(a_unit, np.asarray([1.0, 0.0, 0.0]))
    e1 /= np.linalg.norm(e1)
    curv_pts = jnp.asarray(
        [
            p0 + 0.5 * length * a_unit + radius * e1,  # barrel
            p0 - radius * a_unit,  # base hemisphere
            p0 + radius * e1,  # equator seam
        ],
        dtype=jnp.float64,
    )
    cc = cap.contact_curvature(curv_pts)
    np.testing.assert_allclose(
        np.asarray(cc.principal_curvatures[0]), [0.0, 1.0 / radius], atol=1.0e-12
    )
    np.testing.assert_allclose(
        np.asarray(cc.principal_curvatures[1]), [1.0 / radius, 1.0 / radius], atol=1.0e-12
    )
    assert np.array_equal(np.asarray(cc.valid), [True, True, False])

    # Support map + derivative wrt direction & shape parameters
    d_vec = jnp.asarray([0.5, -0.8, 0.6], dtype=jnp.float64)
    sup = cap.support_map(d_vec)
    assert abs(float(cap.signed_distance(sup))) < 1.0e-12
    np.testing.assert_allclose(
        np.asarray(jax.jacfwd(cap.support_map)(d_vec)),
        _central_fd_jac(cap.support_map, d_vec),
        atol=1.0e-7,
    )

    # 3-chart BoundaryAtlas integration == exact boundary_measure
    atlas = cap.boundary_atlas
    assert atlas.num_charts == 3
    area_num = _integrate_boundary_atlas(atlas, order=20)
    expected_area = 2.0 * math.pi * radius * length + 4.0 * math.pi * radius * radius
    np.testing.assert_allclose(float(cap.boundary_measure), expected_area, rtol=1.0e-13)
    np.testing.assert_allclose(area_num, expected_area, rtol=1.0e-11)

    # Outward normal consistency across all 3 charts
    ref_probe = jnp.asarray([[0.23, 0.41], [0.67, 0.52], [0.19, 0.61]], dtype=jnp.float64)
    charts_probe = jnp.asarray([0, 1, 2], dtype=jnp.int32)
    frame = atlas.frame(charts_probe, ref_probe)
    np.testing.assert_allclose(
        np.asarray(frame.normal),
        np.asarray(cap.boundary_normal(frame.origin)),
        atol=1.0e-12,
    )

    # Mass properties vs independent 3D cylindrical + hemispherical numerical quadrature
    mp = cap.mass_properties()
    gl_n, gl_w = _gauss_legendre_host_table(16)
    e2 = np.cross(a_unit, e1)
    # Cylinder volume samples
    r_n = 0.5 * radius * (gl_n + 1.0)
    r_w = 0.5 * radius * gl_w
    z_n = 0.5 * length * (gl_n + 1.0)
    z_w = 0.5 * length * gl_w
    thetas = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    dt = 2.0 * math.pi / 32.0
    rr, zz, tt = np.meshgrid(r_n, z_n, thetas, indexing="ij")
    w_cyl = (r_w[:, None, None] * rr * z_w[None, :, None] * dt).reshape((-1,))
    pts_cyl = (
        p0[None, :]
        + zz.reshape((-1, 1)) * a_unit[None, :]
        + rr.reshape((-1, 1))
        * (
            np.cos(tt.reshape((-1, 1))) * e1[None, :]
            + np.sin(tt.reshape((-1, 1))) * e2[None, :]
        )
    )
    # Two hemispheres via spherical (rho, mu in [0, 1], theta)
    mu_n = 0.5 * (gl_n + 1.0)
    mu_w = 0.5 * gl_w
    rh, mm, th = np.meshgrid(r_n, mu_n, thetas, indexing="ij")
    w_hem = (r_w[:, None, None] * (rh**2) * mu_w[None, :, None] * dt).reshape((-1,))
    sin_m = np.sqrt(np.maximum(1.0 - mm**2, 0.0))
    dir_top = (
        (sin_m * np.cos(th)).reshape((-1, 1)) * e1[None, :]
        + (sin_m * np.sin(th)).reshape((-1, 1)) * e2[None, :]
        + mm.reshape((-1, 1)) * a_unit[None, :]
    )
    dir_bot = (
        (sin_m * np.cos(th)).reshape((-1, 1)) * e1[None, :]
        + (sin_m * np.sin(th)).reshape((-1, 1)) * e2[None, :]
        - mm.reshape((-1, 1)) * a_unit[None, :]
    )
    pts_top = (p0 + length * a_unit)[None, :] + rh.reshape((-1, 1)) * dir_top
    pts_bot = p0[None, :] + rh.reshape((-1, 1)) * dir_bot

    all_pts = np.concatenate((pts_cyl, pts_top, pts_bot), axis=0)
    all_w = np.concatenate((w_cyl, w_hem, w_hem), axis=0)
    v_ref, c_ref, i_ref = _inertia_from_samples(all_pts, all_w)
    np.testing.assert_allclose(float(mp.volume), v_ref, rtol=1.0e-11)
    np.testing.assert_allclose(np.asarray(mp.centroid), c_ref, atol=1.0e-11)
    np.testing.assert_allclose(np.asarray(mp.inertia_unit_density), i_ref, rtol=1.0e-10)

    # Zero-length limit equals Sphere
    zero_cap = phx.geometry.Capsule((1.0, 2.0, 3.0), (0.0, 0.0, 1.0), 0.0, 0.9).compile()
    sph = phx.geometry.Sphere((1.0, 2.0, 3.0), 0.9).compile()
    np.testing.assert_allclose(
        np.asarray(zero_cap.mass_properties().inertia_unit_density),
        np.asarray(sph.mass_properties().inertia_unit_density),
        rtol=1.0e-13,
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("starts", [2, 3, 4], ids=["starts2", "starts3", "starts4"])
def test_helical_screw_exact_mass_properties_and_atlas_vs_numerical_integration(
    starts: int,
) -> None:
    radius = 0.85
    length = 3.1
    nu = 1.35
    alpha = 0.32
    center = (0.4, -0.5, 0.25)
    quat = _rotation_from_axis_angle((1.0, -2.0, 0.5), 0.9)
    screw = phx.geometry.HelicalScrew(
        radius,
        length,
        nu,
        alpha,
        starts,
        center=center,
        orientation=quat,
        feature_id=f"screw-{starts}",
    ).compile()

    mp = screw.mass_properties()
    expected_v = math.pi * radius * radius * length * (1.0 + 0.5 * alpha * alpha)
    np.testing.assert_allclose(float(mp.volume), expected_v, rtol=1.0e-13)
    np.testing.assert_allclose(float(screw.measure), expected_v, rtol=1.0e-13)
    np.testing.assert_allclose(np.asarray(mp.centroid), center, atol=1.0e-13)

    # Independent high-order 3D cylindrical quadrature in local coordinates rotated to world
    gl_x, w_x = _gauss_legendre_host_table(24)
    gl_r, w_r = _gauss_legendre_host_table(8)
    n_theta = 64
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    dtheta = 2.0 * math.pi / n_theta
    xs = 0.5 * length * gl_x
    wxs = 0.5 * length * w_x
    s_vals = 0.5 * (gl_r + 1.0)
    ws = 0.5 * w_r

    xx, tt, ss = np.meshgrid(xs, thetas, s_vals, indexing="ij")
    phi = float(starts) * (tt - (nu / radius) * (xx + 0.5 * length))
    rho = radius * (1.0 + alpha * np.sin(phi))
    r_phys = ss * rho
    jac = rho * rho * ss
    weights = (wxs[:, None, None] * dtheta * ws[None, None, :] * jac).reshape((-1,))
    local_pts = np.stack(
        (
            xx.reshape(-1),
            (r_phys * np.cos(tt)).reshape(-1),
            (r_phys * np.sin(tt)).reshape(-1),
        ),
        axis=-1,
    )
    rot = np.asarray(
        phx.geometry.analytic._superquadric.quaternion_rotation_matrix(
            jnp.asarray(quat, dtype=jnp.float64)
        ),
        dtype=np.float64,
    )
    world_pts = np.asarray(center, dtype=np.float64)[None, :] + local_pts @ rot.T
    v_num, c_num, i_num = _inertia_from_samples(world_pts, weights)

    np.testing.assert_allclose(float(mp.volume), v_num, rtol=1.0e-11)
    np.testing.assert_allclose(np.asarray(mp.centroid), c_num, atol=1.0e-11)
    np.testing.assert_allclose(np.asarray(mp.inertia_unit_density), i_num, rtol=1.0e-10)
    eigvals = np.linalg.eigvalsh(np.asarray(mp.inertia_unit_density))
    assert np.all(eigvals > 0.0)

    # 3-chart BoundaryAtlas area matches boundary_measure and outward normals match
    atlas = screw.boundary_atlas
    assert atlas.num_charts == 3
    atlas_area = _integrate_boundary_atlas(atlas, order=32, panels=6)
    np.testing.assert_allclose(atlas_area, float(screw.boundary_measure), rtol=1.0e-10)

    ref_probe = jnp.asarray([[0.37, 0.21], [0.43, 0.55], [0.71, 0.62]], dtype=jnp.float64)
    charts_probe = jnp.asarray([0, 1, 2], dtype=jnp.int32)
    frame = atlas.frame(charts_probe, ref_probe)
    np.testing.assert_allclose(
        np.asarray(frame.normal),
        np.asarray(screw.boundary_normal(frame.origin)),
        atol=1.0e-8,
    )


@pytest.mark.strict_jax
def test_helical_screw_validation_refuses_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        phx.geometry.HelicalScrew(1.0, 2.0, 1.0, 0.2, 1)  # starts=1 invalid
    with pytest.raises(ValueError):
        phx.geometry.HelicalScrew(1.0, 2.0, 1.0, 0.2, 5)  # starts=5 invalid
    with pytest.raises(TypeError):
        phx.geometry.HelicalScrew(1.0, 2.0, 1.0, 0.2, True)  # bool invalid
    with pytest.raises(ValueError):
        phx.geometry.HelicalScrew(1.0, 2.0, 1.0, 0.0, 3)  # modulation <= 0
    with pytest.raises(ValueError):
        phx.geometry.HelicalScrew(1.0, 2.0, 1.0, 0.6, 3)  # modulation > 0.5
    with pytest.raises(ValueError):
        phx.geometry.HelicalScrew(1.0, 2.0, 4.5, 0.2, 3)  # |nu| > 4.0


def _screw_bruteforce_sdf(
    points: np.ndarray,
    radius: float,
    length: float,
    nu: float,
    alpha: float,
    starts: int,
) -> np.ndarray:
    """Independent dense surface discretization oracle for HelicalScrew SDF (local frame)."""
    xs = np.linspace(-0.5 * length, 0.5 * length, 161)
    ts = np.linspace(0.0, 2.0 * math.pi, 192, endpoint=False)
    xx, tt = np.meshgrid(xs, ts, indexing="ij")
    phi = float(starts) * (tt - (nu / radius) * (xx + 0.5 * length))
    rho = radius * (1.0 + alpha * np.sin(phi))
    lat = np.stack(
        (xx.reshape(-1), (rho * np.cos(tt)).reshape(-1), (rho * np.sin(tt)).reshape(-1)),
        axis=-1,
    )

    rs = np.linspace(0.0, 1.0, 41)
    tr, rr = np.meshgrid(ts, rs, indexing="ij")
    rho_m = radius * (1.0 + alpha * np.sin(float(starts) * tr))
    rho_p = radius * (1.0 + alpha * np.sin(float(starts) * (tr - (nu / radius) * length)))
    cap_m = np.stack(
        (
            np.full(tr.size, -0.5 * length),
            (rr * rho_m * np.cos(tr)).reshape(-1),
            (rr * rho_m * np.sin(tr)).reshape(-1),
        ),
        axis=-1,
    )
    cap_p = np.stack(
        (
            np.full(tr.size, 0.5 * length),
            (rr * rho_p * np.cos(tr)).reshape(-1),
            (rr * rho_p * np.sin(tr)).reshape(-1),
        ),
        axis=-1,
    )
    surface = np.concatenate((lat, cap_m, cap_p), axis=0)

    out = np.empty((points.shape[0],), dtype=np.float64)
    for i, pt in enumerate(points):
        dist = float(np.min(np.linalg.norm(surface - pt[None, :], axis=-1)))
        rq = float(math.hypot(pt[1], pt[2]))
        tq = float(math.atan2(pt[2], pt[1]))
        rho_q = radius * (
            1.0
            + alpha
            * math.sin(float(starts) * (tq - (nu / radius) * (pt[0] + 0.5 * length)))
        )
        inside = (abs(pt[0]) <= 0.5 * length) and (rq <= rho_q)
        out[i] = -dist if inside else dist
    return out


@pytest.mark.strict_jax
def test_helical_screw_sdf_oracle_off_near_and_on_focal_set_and_seam() -> None:
    radius = 1.0
    length = 4.0
    nu = 1.2
    alpha = 0.25
    starts = 3
    screw = phx.geometry.HelicalScrew(
        radius, length, nu, alpha, starts, feature_id="hs"
    ).compile()

    # Off-focal points: exterior lateral, interior lateral, exterior cap, exterior rim cone, smooth surface
    theta_surf = 0.6
    x_surf = 0.3
    rho_surf = radius * (
        1.0
        + alpha
        * math.sin(starts * (theta_surf - (nu / radius) * (x_surf + 0.5 * length)))
    )
    off_points = np.asarray(
        [
            [0.3, 1.8 * math.cos(0.4), 1.8 * math.sin(0.4)],  # exterior lateral
            [0.2, 0.55 * math.cos(0.9), 0.55 * math.sin(0.9)],  # interior lateral
            [2.6, 0.25, -0.15],  # exterior plus cap
            [2.5, 1.6, 0.4],  # exterior rim cone
            [
                x_surf,
                rho_surf * math.cos(theta_surf),
                rho_surf * math.sin(theta_surf),
            ],  # on smooth surface
        ],
        dtype=np.float64,
    )
    sdf_fn = jax.jit(lambda pts: screw.signed_distance(pts))
    sdf_val = np.asarray(sdf_fn(jnp.asarray(off_points)))
    oracle = _screw_bruteforce_sdf(off_points[:4], radius, length, nu, alpha, starts)
    np.testing.assert_allclose(sdf_val[:4], oracle, atol=2.0e-3)
    assert abs(sdf_val[4]) < 1.0e-12

    # Coordinate gradient matches finite differences & unit normal on all off-focal points
    grad_fn = jax.jit(jax.grad(lambda pt: screw.signed_distance(pt)))
    for row in off_points:
        pt = jnp.asarray(row, dtype=jnp.float64)
        g_ad = np.asarray(grad_fn(pt))
        g_fd = _central_fd_grad(sdf_fn, pt)
        assert np.all(np.isfinite(g_ad))
        np.testing.assert_allclose(g_ad, g_fd, atol=1.0e-5, rtol=1.0e-5)
        np.testing.assert_allclose(float(np.linalg.norm(g_ad)), 1.0, atol=1.0e-7)

    # Shape parameter derivatives wrt radius, length, wavenumber, modulation
    probe = jnp.asarray([0.35, 1.55, 0.45], dtype=jnp.float64)
    for param_name in ("radius", "length", "normalized_wavenumber", "modulation"):
        pid = phx.geometry.ParameterId("hs", param_name)
        idx = screw.schema.index(pid)
        val0 = screw.state.values[idx]

        def eval_param(val: jax.Array, param_idx: int = idx) -> jax.Array:
            return screw.with_state(
                screw.state.replace_at(param_idx, val)
            ).signed_distance(probe)

        eval_param_jit = jax.jit(eval_param)
        g_ad = float(jax.jit(jax.grad(eval_param))(val0))
        g_fd = float(_central_fd_grad(eval_param_jit, val0))
        np.testing.assert_allclose(g_ad, g_fd, atol=1.0e-5, rtol=1.0e-5)

    # Exact focal/evolute point & axis & rim seam protection (nu=0, starts=2, alpha=0.2)
    # At crest theta=pi/4: rho=1.2, t_focal = 1.44 / (1.2 + 0.8) = 0.72 -> r_focal = 0.48
    straight_screw = phx.geometry.HelicalScrew(
        1.0, 4.0, 0.0, 0.2, 2, feature_id="focal"
    ).compile()
    straight_sdf = jax.jit(lambda pt: straight_screw.signed_distance(pt))
    straight_grad = jax.jit(jax.grad(lambda pt: straight_screw.signed_distance(pt)))
    c45 = math.cos(math.pi / 4.0)
    s45 = math.sin(math.pi / 4.0)
    q_near = jnp.asarray([0.0, 0.60 * c45, 0.60 * s45], dtype=jnp.float64)  # near evolute
    q_focal = jnp.asarray([0.0, 0.48 * c45, 0.48 * s45], dtype=jnp.float64)  # on evolute
    q_axis = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)  # on axis cut locus
    q_rim = jnp.asarray(
        [2.0, 1.2 * c45, 1.2 * s45], dtype=jnp.float64
    )  # on sharp rim seam

    # Near focal: primal exact AND derivative finite & accurate
    np.testing.assert_allclose(float(straight_sdf(q_near)), -0.60, atol=1.0e-10)
    g_near = np.asarray(straight_grad(q_near))
    assert np.all(np.isfinite(g_near))
    np.testing.assert_allclose(
        g_near, _central_fd_grad(straight_sdf, q_near), atol=1.0e-5
    )

    # On evolute, axis, and rim seam: primal is EXACT and FINITE; singular derivative guarded to NaN
    np.testing.assert_allclose(float(straight_sdf(q_focal)), -0.72, atol=1.0e-10)
    np.testing.assert_allclose(float(straight_sdf(q_axis)), -0.80, atol=1.0e-10)
    np.testing.assert_allclose(float(straight_sdf(q_rim)), 0.0, atol=1.0e-10)
    assert np.all(np.isnan(np.asarray(straight_grad(q_focal))))
    assert np.all(np.isnan(np.asarray(straight_grad(q_axis))))
    assert np.all(np.isnan(np.asarray(straight_grad(q_rim))))


@pytest.mark.strict_jax
def test_helical_screw_support_map_vs_dense_maximization_and_derivatives() -> None:
    radius = 0.9
    length = 3.2
    nu = 1.6
    alpha = 0.35
    starts = 3
    center = (0.1, -0.2, 0.3)
    quat = _rotation_from_axis_angle((0.3, 1.0, -0.4), 0.7)
    screw = phx.geometry.HelicalScrew(
        radius,
        length,
        nu,
        alpha,
        starts,
        center=center,
        orientation=quat,
        feature_id="sup",
    ).compile()

    # Independent dense boundary point cloud
    atlas = screw.boundary_atlas
    u = np.linspace(0.0, 1.0, 97)
    v = np.linspace(0.0, 1.0, 97)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    refs = jnp.asarray(
        np.stack((uu.reshape(-1), vv.reshape(-1)), axis=-1), dtype=jnp.float64
    )
    cloud_parts = [
        np.asarray(
            atlas.map(jnp.full((refs.shape[0],), c, dtype=jnp.int32), refs),
            dtype=np.float64,
        )
        for c in range(3)
    ]
    cloud = np.concatenate(cloud_parts, axis=0)

    rng = np.random.default_rng(42)
    raw_dirs = rng.normal(size=(16, 3))
    special_dirs = np.asarray(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    all_dirs = np.concatenate((special_dirs, raw_dirs), axis=0)
    sup_pts = np.asarray(jax.jit(lambda d: screw.support_map(d))(jnp.asarray(all_dirs)))
    sup_sdfs = np.asarray(
        jax.jit(lambda p: screw.signed_distance(p))(jnp.asarray(sup_pts))
    )

    for i, d_row in enumerate(all_dirs):
        dot_sup = float(np.dot(d_row, sup_pts[i]))
        dot_dense = float(np.max(cloud @ d_row))
        assert dot_sup >= dot_dense - 1.0e-4
        assert abs(float(sup_sdfs[i])) < 1.0e-7

    # Derivatives wrt direction and shape parameters on an interior lateral crest maximizer
    # Local screw (identity orientation) with nearly radial direction hits lateral crest strictly inside rim
    local_screw = phx.geometry.HelicalScrew(
        1.0, 4.0, 1.5, 0.3, 3, feature_id="lsup"
    ).compile()
    d_lat = jnp.asarray([0.05, 0.9, 0.43], dtype=jnp.float64)
    local_sup_jit = jax.jit(lambda d: local_screw.support_map(d))
    jac_d_ad = np.asarray(jax.jit(jax.jacfwd(local_sup_jit))(d_lat))
    jac_d_fd = _central_fd_jac(local_sup_jit, d_lat)
    np.testing.assert_allclose(jac_d_ad, jac_d_fd, atol=1.0e-4, rtol=1.0e-4)

    for param_name in ("radius", "modulation", "normalized_wavenumber"):
        pid = phx.geometry.ParameterId("lsup", param_name)
        idx = local_screw.schema.index(pid)
        val0 = local_screw.state.values[idx]

        def eval_sup(val: jax.Array, param_idx: int = idx) -> jax.Array:
            return local_screw.with_state(
                local_screw.state.replace_at(param_idx, val)
            ).support_map(d_lat)

        eval_sup_jit = jax.jit(eval_sup)
        j_ad = np.asarray(jax.jit(jax.jacfwd(eval_sup))(val0))
        j_fd = _central_fd_jac(eval_sup_jit, val0)
        np.testing.assert_allclose(j_ad, j_fd, atol=1.0e-4, rtol=1.0e-4)


@pytest.mark.strict_jax
@pytest.mark.parametrize("handedness", [1, -1], ids=["right", "left"])
@pytest.mark.parametrize("cap_kind", ["hemisphere", "flat"], ids=["hemi", "flat"])
def test_helical_filament_frames_sdf_atlas_and_mass_properties(
    handedness: int, cap_kind: phx.geometry.FilamentCapKind
) -> None:
    rh = 0.8
    pitch = 1.6
    turns = 1.5
    rw = 0.18
    center = (0.2, -0.1, 0.3)
    quat = _rotation_from_axis_angle((0.2, 0.6, 1.0), 0.5)
    fil_src = phx.geometry.HelicalFilament(
        rh,
        pitch,
        turns,
        rw,
        handedness=handedness,
        cap_kind=cap_kind,
        center=center,
        orientation=quat,
        feature_id="fil",
    )
    fil = fil_src.compile()

    # Exact right-handed Frenet frames
    s_vals = jnp.linspace(0.0, 1.0, 17, dtype=jnp.float64)
    pos, tan, norm, binorm = fil_src.centerline_frames(fil.state, s_vals)
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(tan), axis=-1), 1.0, atol=1.0e-13
    )
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(norm), axis=-1), 1.0, atol=1.0e-13
    )
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(binorm), axis=-1), 1.0, atol=1.0e-13
    )
    np.testing.assert_allclose(np.sum(np.asarray(tan * norm), axis=-1), 0.0, atol=1.0e-13)
    np.testing.assert_allclose(
        np.cross(np.asarray(tan), np.asarray(norm)), np.asarray(binorm), atol=1.0e-13
    )

    # Verify dc/ds == T and |dT/ds| == kappa via jax.jacfwd
    b = pitch / (2.0 * math.pi)
    arc_len = 2.0 * math.pi * turns * math.sqrt(rh * rh + b * b)
    expected_kappa = rh / (rh * rh + b * b)
    s_mid = jnp.asarray(0.4, dtype=jnp.float64)
    dc_ds = (
        np.asarray(
            jax.jacfwd(lambda sv: fil_src.centerline_frames(fil.state, sv)[0])(s_mid)
        )
        / arc_len
    )
    dt_ds = (
        np.asarray(
            jax.jacfwd(lambda sv: fil_src.centerline_frames(fil.state, sv)[1])(s_mid)
        )
        / arc_len
    )
    _, t_mid, n_mid, _ = fil_src.centerline_frames(fil.state, s_mid)
    np.testing.assert_allclose(dc_ds, np.asarray(t_mid), atol=1.0e-12)
    np.testing.assert_allclose(dt_ds, expected_kappa * np.asarray(n_mid), atol=1.0e-12)

    # SDF checks: inside, on tube surface, outside, and gradient accuracy
    p_mid, t_mid_v, n_mid_v, b_mid_v = fil_src.centerline_frames(
        fil.state, jnp.asarray(0.5)
    )
    q_in = p_mid + 0.5 * rw * n_mid_v
    q_surf = p_mid + rw * b_mid_v
    q_out = p_mid + 1.9 * rw * b_mid_v
    fil_sdf = jax.jit(lambda pt: fil.signed_distance(pt))
    np.testing.assert_allclose(float(fil_sdf(q_in)), -0.5 * rw, atol=1.0e-10)
    np.testing.assert_allclose(float(fil_sdf(q_surf)), 0.0, atol=1.0e-10)
    np.testing.assert_allclose(float(fil_sdf(q_out)), 0.9 * rw, atol=1.0e-10)
    assert bool(fil.contains(q_in))
    assert not bool(fil.contains(q_out))
    np.testing.assert_allclose(
        np.asarray(jax.jit(jax.grad(lambda pt: fil.signed_distance(pt)))(q_out)),
        _central_fd_grad(fil_sdf, q_out),
        atol=1.0e-6,
    )

    # 3-chart BoundaryAtlas integration == boundary_measure
    atlas = fil.boundary_atlas
    assert atlas.num_charts == 3
    area_atlas = _integrate_boundary_atlas(atlas, order=24)
    np.testing.assert_allclose(area_atlas, float(fil.boundary_measure), rtol=1.0e-9)

    # Mass properties vs independent 3D tubular + cap Gauss-Legendre integration
    mp = fil.mass_properties()
    np.testing.assert_allclose(float(mp.volume), float(fil.measure), rtol=1.0e-12)
    gl_phi, w_phi = _gauss_legendre_host_table(48)
    gl_r, w_r = _gauss_legendre_host_table(8)
    thetas = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    dt = 2.0 * math.pi / 32.0
    half_phi = math.pi * turns
    wphis = half_phi * w_phi
    rs = 0.5 * rw * (gl_r + 1.0)
    wrs = 0.5 * rw * w_r
    speed = math.sqrt(rh * rh + b * b)
    kappa = rh / (speed * speed)

    s_gl = jnp.asarray(0.5 * (gl_phi + 1.0), dtype=jnp.float64)
    c_gl, t_gl, n_gl, b_gl = fil_src.centerline_frames(fil.state, s_gl)
    c_gl_h = np.asarray(c_gl)
    n_gl_h = np.asarray(n_gl)
    b_gl_h = np.asarray(b_gl)
    pp_i, rr_i, tt_i = np.meshgrid(
        np.arange(48), np.arange(8), np.arange(32), indexing="ij"
    )
    r_v = rs[rr_i]
    t_v = thetas[tt_i]
    jac_tube = speed * (1.0 - kappa * r_v * np.cos(t_v)) * r_v
    w_tube = (wphis[pp_i] * wrs[rr_i] * dt * jac_tube).reshape((-1,))
    pts_tube = (
        c_gl_h[pp_i.reshape(-1)]
        + (r_v * np.cos(t_v)).reshape((-1, 1)) * n_gl_h[pp_i.reshape(-1)]
        + (r_v * np.sin(t_v)).reshape((-1, 1)) * b_gl_h[pp_i.reshape(-1)]
    )

    if cap_kind == "hemisphere":
        mu_n, mu_w = _gauss_legendre_host_table(12)
        mu_v = 0.5 * (mu_n + 1.0)
        w_mu = 0.5 * mu_w
        c_end, t_end, n_end, b_end = fil_src.centerline_frames(
            fil.state, jnp.asarray([0.0, 1.0], dtype=jnp.float64)
        )
        rr_h, mm_h, tt_h = np.meshgrid(rs, mu_v, thetas, indexing="ij")
        w_h = (wrs[:, None, None] * (rr_h**2) * w_mu[None, :, None] * dt).reshape((-1,))
        sin_h = np.sqrt(np.maximum(1.0 - mm_h**2, 0.0))
        pts_caps = []
        for end_idx, sign in ((0, -1.0), (1, 1.0)):
            ce = np.asarray(c_end[end_idx])
            te = sign * np.asarray(t_end[end_idx])
            ne = np.asarray(n_end[end_idx])
            be = np.asarray(b_end[end_idx])
            dirs = (
                (sin_h * np.cos(tt_h)).reshape((-1, 1)) * ne[None, :]
                + (sin_h * np.sin(tt_h)).reshape((-1, 1)) * be[None, :]
                + mm_h.reshape((-1, 1)) * te[None, :]
            )
            pts_caps.append(ce[None, :] + rr_h.reshape((-1, 1)) * dirs)
        all_pts = np.concatenate((pts_tube, pts_caps[0], pts_caps[1]), axis=0)
        all_w = np.concatenate((w_tube, w_h, w_h), axis=0)
    else:
        all_pts = pts_tube
        all_w = w_tube

    v_ref, c_ref, i_ref = _inertia_from_samples(all_pts, all_w)
    np.testing.assert_allclose(float(mp.volume), v_ref, rtol=1.0e-10)
    np.testing.assert_allclose(np.asarray(mp.centroid), c_ref, atol=1.0e-10)
    np.testing.assert_allclose(np.asarray(mp.inertia_unit_density), i_ref, rtol=1.0e-9)


@pytest.mark.strict_jax
def test_helical_filament_refuses_self_intersection() -> None:
    # kappa * rw >= 1
    with pytest.raises(ValueError, match="self-intersects"):
        phx.geometry.HelicalFilament(0.2, 0.5, 1.0, 0.3)
    # 2 * rw >= pitch for turns > 1
    with pytest.raises(ValueError, match="self-intersect"):
        phx.geometry.HelicalFilament(2.0, 0.5, 2.0, 0.3)


@pytest.mark.strict_jax
def test_vessel_lumen_straight_and_curved_spline_contracts_and_refusal() -> None:
    # 1. Straight cylindrical lumen (Phydrax sign: < 0 inside fluid, > 0 outside)
    straight_src = phx.geometry.VesselLumen(
        "straight-cylinder",
        radius=1.2,
        length=6.0,
        axis=(0.0, 0.0, 1.0),
        center=(0.5, -0.25, 0.0),
        feature_id="straight",
    )
    straight = straight_src.compile()
    pts_s = jnp.asarray(
        [[0.5, -0.25, 1.0], [1.1, -0.25, 1.0], [1.7, -0.25, 1.0], [2.2, -0.25, 1.0]],
        dtype=jnp.float64,
    )
    sdf_s = np.asarray(straight.signed_distance(pts_s))
    np.testing.assert_allclose(sdf_s, [-1.2, -0.6, 0.0, 0.5], atol=1.0e-13)
    assert np.array_equal(np.asarray(straight.contains(pts_s)), [True, True, True, False])
    np.testing.assert_allclose(
        np.asarray(straight.boundary_normal(pts_s[1:])),
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        atol=1.0e-13,
    )
    np.testing.assert_allclose(
        np.asarray(straight_src.axial_coordinate(straight.state, pts_s)),
        [1.0, 1.0, 1.0, 1.0],
        atol=1.0e-13,
    )
    np.testing.assert_allclose(
        np.asarray(straight_src.wall_curvatures(straight.state, pts_s[1:])),
        np.tile([0.0, 1.0 / 1.2], (3, 1)),
        atol=1.0e-13,
    )
    cc_s = straight.contact_curvature(pts_s[1:])
    assert np.all(np.asarray(cc_s.valid))
    np.testing.assert_allclose(
        _integrate_boundary_atlas(straight.boundary_atlas, order=16),
        float(straight.boundary_measure),
        rtol=1.0e-12,
    )

    # Infinite straight lumen
    inf_lumen = phx.geometry.VesselLumen("straight-cylinder", radius=1.0).compile()
    assert not inf_lumen.has_capability(phx.geometry.GeometryCapability.INTERIOR_MEASURE)
    assert float(
        inf_lumen.signed_distance(jnp.asarray([0.3, 0.4, 100.0]))
    ) == pytest.approx(-0.5)

    # 2. Curved B-spline lumen with variable radius (stenosis)
    ctrl_bend = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [4.0, 0.8, 0.0],
            [6.0, 2.2, 0.3],
            [8.0, 3.0, 0.6],
        ],
        dtype=np.float64,
    )
    rad_stenosis = np.asarray([0.5, 0.35, 0.30, 0.45, 0.5], dtype=np.float64)
    curved = phx.geometry.VesselLumen(
        "curved-spline",
        radius=0.5,
        centerline_points=ctrl_bend,
        radius_samples=rad_stenosis,
        feature_id="curved",
    ).compile()
    assert bool(curved.validity().accepted)

    # Independent dense wall surface oracle via BoundaryAtlas
    atlas_c = curved.boundary_atlas
    u_g = np.linspace(0.0, 1.0, 121)
    v_g = np.linspace(0.0, 1.0, 96, endpoint=False)
    uu, vv = np.meshgrid(u_g, v_g, indexing="ij")
    refs = jnp.asarray(
        np.stack((uu.reshape(-1), vv.reshape(-1)), axis=-1), dtype=jnp.float64
    )
    wall_cloud = np.asarray(
        atlas_c.map(jnp.zeros((refs.shape[0],), dtype=jnp.int32), refs),
        dtype=np.float64,
    )

    # Evaluate centerline at u=0.5 to build interior and exterior probe points
    mid_wall = np.asarray(
        atlas_c.map(jnp.asarray([0], dtype=jnp.int32), jnp.asarray([[0.5, 0.0]])),
        dtype=np.float64,
    )[0]
    mid_norm = np.asarray(
        atlas_c.frame(
            jnp.asarray([0], dtype=jnp.int32), jnp.asarray([[0.5, 0.0]])
        ).normal,
        dtype=np.float64,
    )[0]
    q_in = mid_wall - 0.12 * mid_norm
    q_out = mid_wall + 0.18 * mid_norm
    curved_sdf = jax.jit(lambda pt: curved.signed_distance(pt))
    curved_grad = jax.jit(jax.grad(lambda pt: curved.signed_distance(pt)))
    curved_norm = jax.jit(lambda pt: curved.boundary_normal(pt))
    for pt_h, sign in ((q_in, -1.0), (q_out, 1.0)):
        pt = jnp.asarray(pt_h, dtype=jnp.float64)
        sdf_v = float(curved_sdf(pt))
        oracle_d = sign * float(
            np.min(np.linalg.norm(wall_cloud - pt_h[None, :], axis=-1))
        )
        np.testing.assert_allclose(sdf_v, oracle_d, atol=3.0e-3)
        g_ad = np.asarray(curved_grad(pt))
        g_fd = _central_fd_grad(curved_sdf, pt)
        np.testing.assert_allclose(g_ad, g_fd, atol=1.0e-5, rtol=1.0e-5)
        np.testing.assert_allclose(g_ad, np.asarray(curved_norm(pt)), atol=1.0e-5)

    # Straight tapered cone spline: exact SDF (r - R(z)) cos(beta) and curvature (0, cos(beta)/R)
    cone_ctrl = np.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 4.0], [0.0, 0.0, 6.0]],
        dtype=np.float64,
    )
    cone_src = phx.geometry.VesselLumen(
        "curved-spline",
        radius=1.0,
        centerline_points=cone_ctrl,
        radius_samples=[1.0, 0.4],
        feature_id="cone-lumen",
    )
    cone = cone_src.compile()
    # Slope dR/dz = -0.6 / 6.0 = -0.1, cos(beta) = 1 / sqrt(1.01)
    cos_b = 1.0 / math.sqrt(1.0 + 0.01)
    q_cone = jnp.asarray([[0.5, 0.0, 3.0]], dtype=jnp.float64)  # R(3) = 0.7
    np.testing.assert_allclose(
        float(cone.signed_distance(q_cone[0])),
        (0.5 - 0.7) * cos_b,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(
        float(cone_src.axial_coordinate(cone.state, q_cone)[0]),
        3.0,
        atol=1.0e-10,
    )
    # Closest wall point has z* = 3 - 0.1 * (0.5 - 0.7) / 1.01, R(z*) = 0.7 - 0.1*(z* - 3)
    z_star = 3.0 + 0.02 / 1.01
    r_star = 1.0 - 0.1 * z_star
    np.testing.assert_allclose(
        np.asarray(cone_src.wall_curvatures(cone.state, q_cone)[0]),
        [0.0, cos_b / r_star],
        atol=1.0e-10,
    )

    # 3. Curvature self-intersection refusal (both construction & dynamic parameter update)
    tight_bend = np.asarray(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.2, 0.2, 0.0], [0.0, 0.2, 0.0]],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="self-intersects"):
        phx.geometry.VesselLumen(
            "curved-spline",
            radius=0.5,
            centerline_points=tight_bend,
        )

    valid_bend = phx.geometry.VesselLumen(
        "curved-spline",
        radius=0.02,
        centerline_points=tight_bend,
        feature_id="bend",
    ).compile()
    assert bool(valid_bend.validity().accepted)
    invalid_bend = valid_bend.with_parameters(
        {phx.geometry.ParameterId("bend", "radius"): 0.5}
    )
    evidence = invalid_bend.validity()
    assert not bool(evidence.accepted)
    margin_idx = evidence.margin_names.index("curvature_non_self_intersection")
    assert float(evidence.margins[margin_idx]) < 0.0


@pytest.mark.strict_jax
@pytest.mark.parametrize("starts", [2, 3, 4], ids=["s2", "s3", "s4"])
def test_helical_screw_sampling_covers_all_starts_lobes_uniformly(
    starts: int,
) -> None:
    screw = phx.geometry.HelicalScrew(
        1.0, 2.0, 0.0, 0.3, starts, feature_id=f"lobe-cov-{starts}"
    ).compile()
    key_int, key_bnd = jax.random.split(jax.random.key(123 + starts), 2)
    n_samples = 12000

    int_res = screw.sample_interior(n_samples, key=key_int)
    bnd_res = screw.sample_boundary(n_samples, key=key_bnd)

    for samples in (np.asarray(int_res.points), np.asarray(bnd_res.points)):
        thetas = np.mod(np.arctan2(samples[:, 2], samples[:, 1]), 2.0 * math.pi)
        sector = np.floor(thetas / (2.0 * math.pi / float(starts))).astype(np.int64)
        counts = np.bincount(np.clip(sector, 0, starts - 1), minlength=starts)
        expected = n_samples / float(starts)
        assert np.all(np.abs(counts - expected) < 0.12 * expected)
        np.testing.assert_allclose(np.mean(samples[:, 1:], axis=0), [0.0, 0.0], atol=0.04)


@pytest.mark.strict_jax
def test_curved_tapered_vessel_lumen_wall_curvatures_match_fd_weingarten() -> None:
    ctrl = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.6, 0.3, 0.0],
            [3.0, 1.4, 0.5],
            [4.5, 2.3, 1.5],
            [6.0, 2.5, 2.8],
        ],
        dtype=np.float64,
    )
    r_samples = np.asarray([0.55, 0.30, 0.25, 0.50, 0.62], dtype=np.float64)
    lumen_src = phx.geometry.VesselLumen(
        "curved-spline",
        radius=0.5,
        centerline_points=ctrl,
        radius_samples=r_samples,
        feature_id="weingarten-lumen",
    )
    lumen = lumen_src.compile()

    # Independent cubic B-spline evaluation in pure NumPy/SciPy for FD Weingarten oracle.
    from scipy.interpolate import BSpline

    knots_c = np.concatenate((np.zeros(4), [0.5], np.ones(4)))
    knots_r = np.concatenate((np.zeros(4), [0.5], np.ones(4)))
    spline_c = BSpline(knots_c, ctrl, 3)
    spline_dc = spline_c.derivative(1)
    spline_r = BSpline(knots_r, r_samples, 3)

    def wall_surface(u: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
        c0 = np.asarray(spline_c(u), dtype=np.float64)
        c1 = np.asarray(spline_dc(u), dtype=np.float64)
        t_hat = c1 / float(np.linalg.norm(c1))
        ref = (
            np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(t_hat[2]) < 0.8
            else np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        )
        e1 = ref - float(np.dot(ref, t_hat)) * t_hat
        e1 = e1 / float(np.linalg.norm(e1))
        e2 = np.cross(t_hat, e1)
        e_r = math.cos(theta) * e1 + math.sin(theta) * e2
        return c0 + float(spline_r(u)) * e_r, e_r

    eps = 2.0e-4
    for u0, th0 in ((0.28, 0.7), (0.46, 2.2), (0.64, 4.3), (0.76, 5.4)):
        p, e_r = wall_surface(u0, th0)
        xu = (wall_surface(u0 + eps, th0)[0] - wall_surface(u0 - eps, th0)[0]) / (
            2.0 * eps
        )
        xv = (wall_surface(u0, th0 + eps)[0] - wall_surface(u0, th0 - eps)[0]) / (
            2.0 * eps
        )
        xuu = (
            wall_surface(u0 + eps, th0)[0] - 2.0 * p + wall_surface(u0 - eps, th0)[0]
        ) / (eps * eps)
        xvv = (
            wall_surface(u0, th0 + eps)[0] - 2.0 * p + wall_surface(u0, th0 - eps)[0]
        ) / (eps * eps)
        xuv = (
            wall_surface(u0 + eps, th0 + eps)[0]
            - wall_surface(u0 + eps, th0 - eps)[0]
            - wall_surface(u0 - eps, th0 + eps)[0]
            + wall_surface(u0 - eps, th0 - eps)[0]
        ) / (4.0 * eps * eps)
        n_vec = np.cross(xv, xu)
        n_vec = n_vec / float(np.linalg.norm(n_vec))
        if float(np.dot(n_vec, e_r)) < 0.0:
            n_vec = -n_vec
        first_form = np.asarray(
            [[np.dot(xu, xu), np.dot(xu, xv)], [np.dot(xu, xv), np.dot(xv, xv)]],
            dtype=np.float64,
        )
        second_form = np.asarray(
            [
                [np.dot(xuu, n_vec), np.dot(xuv, n_vec)],
                [np.dot(xuv, n_vec), np.dot(xvv, n_vec)],
            ],
            dtype=np.float64,
        )
        fd_eigs = np.sort(
            np.linalg.eigvals(-np.linalg.solve(first_form, second_form)).real
        )
        got = np.asarray(
            lumen_src.wall_curvatures(lumen.state, jnp.asarray(p, dtype=jnp.float64)),
            dtype=np.float64,
        )
        rel_err = float(np.linalg.norm(got - fd_eigs) / np.linalg.norm(fd_eigs))
        assert rel_err < 1.0e-6


@pytest.mark.strict_jax
def test_boundary_atlas_map_polar_jacfwd_is_finite() -> None:
    capsule = phx.geometry.Capsule(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.5, 0.5, feature_id="cap-pole"
    ).compile()
    screw = phx.geometry.HelicalScrew(
        0.6, 2.0, 1.0, 0.25, 3, feature_id="screw-pole"
    ).compile()
    fil_hemi = phx.geometry.HelicalFilament(
        0.8, 1.6, 1.5, 0.18, cap_kind="hemisphere", feature_id="fil-hemi-pole"
    ).compile()
    fil_flat = phx.geometry.HelicalFilament(
        0.8, 1.6, 1.5, 0.18, cap_kind="flat", feature_id="fil-flat-pole"
    ).compile()

    cases = (
        (capsule.boundary_atlas, 1, jnp.asarray([0.25, 1.0], dtype=jnp.float64)),
        (capsule.boundary_atlas, 2, jnp.asarray([0.25, 1.0], dtype=jnp.float64)),
        (screw.boundary_atlas, 1, jnp.asarray([0.25, 0.0], dtype=jnp.float64)),
        (screw.boundary_atlas, 2, jnp.asarray([0.25, 0.0], dtype=jnp.float64)),
        (fil_hemi.boundary_atlas, 1, jnp.asarray([0.25, 1.0], dtype=jnp.float64)),
        (fil_hemi.boundary_atlas, 2, jnp.asarray([0.25, 1.0], dtype=jnp.float64)),
        (fil_flat.boundary_atlas, 1, jnp.asarray([0.25, 0.0], dtype=jnp.float64)),
        (fil_flat.boundary_atlas, 2, jnp.asarray([0.25, 0.0], dtype=jnp.float64)),
    )
    for atlas, chart, ref_pole in cases:
        chart_arr = jnp.asarray(chart, dtype=jnp.int32)
        jac = jax.jacfwd(lambda r, a=atlas, c=chart_arr: a.map(c, r))(ref_pole)
        assert bool(jnp.all(jnp.isfinite(jac)))
