#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for Minkowski-rounded ConvexCore geometry primitives and device packs."""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.geometry._capabilities import (
    ClosestPointProvider,
    GeometryCapability,
    MassPropertiesProvider,
    SupportMapProvider,
)
from phydrax.geometry._contracts import CompiledGeometry
from phydrax.geometry._convex_core import (
    convex_core_aabb,
    convex_core_contact_face,
    convex_core_kind_code,
    convex_core_kind_from_code,
    convex_core_mass_properties,
    convex_core_pack_aabb,
    convex_core_pack_contact_face,
    convex_core_pack_support,
    convex_core_support,
    ConvexCoreGeometry,
    ConvexCoreKind,
    ConvexCoreKindCode,
    ConvexCorePack,
    ConvexCoreParameters,
    cook_cubemap_gauss_map,
    CubemapGaussMap,
)
from phydrax.geometry.design._schema import DesignState, ParameterSchema


def _cube_polytope_mesh(
    hx: float = 0.5, hy: float = 0.7, hz: float = 0.9
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(
        (
            (-hx, -hy, -hz),
            (hx, -hy, -hz),
            (hx, hy, -hz),
            (-hx, hy, -hz),
            (-hx, -hy, hz),
            (hx, -hy, hz),
            (hx, hy, hz),
            (-hx, hy, hz),
        ),
        dtype=np.float64,
    )
    # Outward-oriented CCW faces (12 triangles).
    faces = np.asarray(
        (
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (2, 3, 7),
            (2, 7, 6),
            (1, 2, 6),
            (1, 6, 5),
            (3, 0, 4),
            (3, 4, 7),
        ),
        dtype=np.int32,
    )
    return verts, faces


def _regular_tetrahedron_mesh(scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    verts = scale * np.asarray(
        (
            (1.0, 1.0, 1.0),
            (1.0, -1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
        ),
        dtype=np.float64,
    )
    # Outward CCW orientation verified by positive signed volume.
    faces = np.asarray(
        (
            (0, 1, 2),
            (0, 3, 1),
            (0, 2, 3),
            (1, 3, 2),
        ),
        dtype=np.int32,
    )
    # Ensure outward normals point away from origin.
    fixed: list[tuple[int, int, int]] = []
    for f in faces:
        n = np.cross(verts[f[1]] - verts[f[0]], verts[f[2]] - verts[f[0]])
        if float(np.dot(n, verts[f[0]])) < 0.0:
            fixed.append((int(f[0]), int(f[2]), int(f[1])))
        else:
            fixed.append((int(f[0]), int(f[1]), int(f[2])))
    return verts, np.asarray(fixed, dtype=np.int32)


def _icosphere_mesh(subdivisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Build a subdivided unit icosphere (42 vertices for subdivisions=1)."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    raw_verts = [
        (-1.0, phi, 0.0),
        (1.0, phi, 0.0),
        (-1.0, -phi, 0.0),
        (1.0, -phi, 0.0),
        (0.0, -1.0, phi),
        (0.0, 1.0, phi),
        (0.0, -1.0, -phi),
        (0.0, 1.0, -phi),
        (phi, 0.0, -1.0),
        (phi, 0.0, 1.0),
        (-phi, 0.0, -1.0),
        (-phi, 0.0, 1.0),
    ]
    verts = [v / np.linalg.norm(v) for v in np.asarray(raw_verts, dtype=np.float64)]
    faces = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            if key in mid_cache:
                return mid_cache[key]
            m = 0.5 * (verts[a] + verts[b])
            m = m / np.linalg.norm(m)
            idx = len(verts)
            verts.append(m)
            mid_cache[key] = idx
            return idx

        new_faces: list[tuple[int, int, int]] = []
        for i0, i1, i2 in faces:
            a = midpoint(i0, i1)
            b = midpoint(i1, i2)
            c = midpoint(i2, i0)
            new_faces.extend(((i0, a, c), (i1, b, a), (i2, c, b), (a, b, c)))
        faces = new_faces
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _gauss_legendre_revolved_moments(
    profile_fn: Callable[[np.ndarray], np.ndarray],
    z_min: float,
    z_max: float,
    n_quad: int = 96,
) -> tuple[float, float, float, float]:
    """Independent Gauss-Legendre numerical quadrature of a body of revolution."""
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    z = 0.5 * (z_max - z_min) * nodes + 0.5 * (z_max + z_min)
    w = 0.5 * (z_max - z_min) * weights
    r = profile_fn(z)
    vol = float(np.sum(w * math.pi * r**2))
    m1 = float(np.sum(w * math.pi * z * r**2))
    m2 = float(np.sum(w * math.pi * z**2 * r**2))
    izz = float(np.sum(w * 0.5 * math.pi * r**4))
    zc = m1 / vol
    ixx = 0.5 * izz + (m2 - vol * zc * zc)
    return vol, zc, ixx, izz


@pytest.mark.strict_jax
def test_kind_selector_bijection_and_validation() -> None:
    kinds: tuple[ConvexCoreKind, ...] = (
        "point",
        "segment",
        "box",
        "ellipsoid",
        "cylinder",
        "cone",
        "polytope",
    )
    for kind in kinds:
        code = convex_core_kind_code(kind)
        assert isinstance(code, ConvexCoreKindCode)
        assert convex_core_kind_from_code(code) == kind

    with pytest.raises(ValueError, match="kind"):
        ConvexCoreParameters("sphere", (1.0, 1.0, 1.0))  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="nonnegative"):
        ConvexCoreParameters.box((-0.1, 1.0, 1.0))
    with pytest.raises(ValueError, match="nonnegative"):
        ConvexCoreParameters.point(margin=-0.5)
    with pytest.raises(ValueError, match="positive"):
        ConvexCoreParameters.ellipsoid((0.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="vertices and faces"):
        ConvexCoreParameters("polytope", (1.0, 1.0, 1.0))


@pytest.mark.strict_jax
def test_support_maps_and_safe_norm_ad_for_all_seven_kinds() -> None:
    verts, faces = _cube_polytope_mesh(0.5, 0.7, 0.9)
    margin = 0.15
    cores = {
        "point": ConvexCoreParameters.point(margin=margin),
        "segment": ConvexCoreParameters.segment(half_length=0.8, margin=margin),
        "box": ConvexCoreParameters.box((0.5, 0.7, 0.9), margin=margin),
        "ellipsoid": ConvexCoreParameters.ellipsoid((0.4, 0.6, 0.9), margin=margin),
        "cylinder": ConvexCoreParameters.cylinder(
            radius=0.5, half_height=0.8, margin=margin
        ),
        "cone": ConvexCoreParameters.cone(radius=0.6, half_height=0.9, margin=margin),
        "polytope": ConvexCoreParameters.polytope(verts, faces, margin=margin),
    }
    rng = np.random.default_rng(42)
    dirs = jnp.asarray(rng.normal(size=(32, 3)), dtype=jnp.float64)

    for kind, core in cores.items():
        pts_core = convex_core_support(core, dirs, include_margin=False)
        pts_full = convex_core_support(core, dirs, include_margin=True)
        norms = jnp.linalg.norm(dirs, axis=-1, keepdims=True)
        np.testing.assert_allclose(
            np.asarray(pts_full - pts_core),
            np.asarray(margin * (dirs / norms)),
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"Margin offset mismatch for {kind}",
        )

        # Singular directions (zero vector & pure z-axis) must have finite AD gradients.
        for singular_d in (
            jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
            jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
            jnp.asarray((0.0, 0.0, -1.0), dtype=jnp.float64),
        ):
            grad_d = jax.grad(
                lambda d: jnp.sum(convex_core_support(core, d, include_margin=True))
            )(singular_d)
            assert bool(jnp.all(jnp.isfinite(grad_d))), (
                f"Non-finite grad for {kind} at {singular_d}"
            )

    # Verify box and cube polytope supports agree identically.
    np.testing.assert_allclose(
        np.asarray(convex_core_support(cores["box"], dirs, include_margin=True)),
        np.asarray(convex_core_support(cores["polytope"], dirs, include_margin=True)),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.strict_jax
def test_cubemap_gauss_map_hill_climb_matches_bruteforce() -> None:
    verts, faces = _icosphere_mesh(subdivisions=1)  # 42 vertices, 80 faces
    # Anisotropically stretch icosphere so support vertices vary non-uniformly.
    verts_stretched = verts * np.asarray((1.4, 0.8, 1.1), dtype=np.float64)
    gauss_map = cook_cubemap_gauss_map(
        verts_stretched, faces, subdivision=8, max_hill_climb_steps=16
    )
    assert isinstance(gauss_map, CubemapGaussMap)
    assert gauss_map.subdivision == 8
    assert gauss_map.vertex_count == verts_stretched.shape[0]

    core_brute = ConvexCoreParameters.polytope(verts_stretched, faces, margin=0.05)
    core_map = ConvexCoreParameters.polytope(
        verts_stretched, faces, margin=0.05, gauss_map=gauss_map
    )

    rng = np.random.default_rng(7)
    dirs = jnp.asarray(rng.normal(size=(200, 3)), dtype=jnp.float64)
    pts_brute = jax.jit(
        lambda d: convex_core_support(core_brute, d, include_margin=False)
    )(dirs)
    pts_map = jax.jit(lambda d: convex_core_support(core_map, d, include_margin=False))(
        dirs
    )

    # Support values d · s(d) must agree to machine precision for every direction.
    val_brute = jnp.sum(pts_brute * dirs, axis=-1)
    val_map = jnp.sum(pts_map * dirs, axis=-1)
    np.testing.assert_allclose(
        np.asarray(val_map), np.asarray(val_brute), rtol=1e-12, atol=1e-12
    )


@pytest.mark.strict_jax
def test_exact_closed_form_mass_properties_all_seven_kinds() -> None:
    # 1. Point + margin -> sphere.
    r_sph = 0.65
    mp_sph = convex_core_mass_properties(ConvexCoreParameters.point(margin=r_sph))
    v_sph = (4.0 / 3.0) * math.pi * r_sph**3
    np.testing.assert_allclose(float(mp_sph.volume), v_sph, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(mp_sph.centroid), 0.0, atol=1e-14)
    np.testing.assert_allclose(
        np.asarray(mp_sph.inertia_unit_density),
        0.4 * v_sph * r_sph**2 * np.eye(3),
        rtol=1e-13,
    )

    # 2. Segment + margin -> capsule verified against smooth-interval quadrature.
    h_cap, r_cap = 0.9, 0.35
    mp_cap = convex_core_mass_properties(
        ConvexCoreParameters.segment(half_length=h_cap, margin=r_cap)
    )

    def cap_profile(z: np.ndarray) -> np.ndarray:
        az = np.abs(z)
        return np.where(
            az <= h_cap, r_cap, np.sqrt(np.maximum(r_cap**2 - (az - h_cap) ** 2, 0.0))
        )

    qc1 = _gauss_legendre_revolved_moments(
        cap_profile, -(h_cap + r_cap), -h_cap, n_quad=64
    )
    qc2 = _gauss_legendre_revolved_moments(cap_profile, -h_cap, h_cap, n_quad=64)
    qc3 = _gauss_legendre_revolved_moments(cap_profile, h_cap, h_cap + r_cap, n_quad=64)
    v_q = qc1[0] + qc2[0] + qc3[0]
    zc_q = (qc1[0] * qc1[1] + qc2[0] * qc2[1] + qc3[0] * qc3[1]) / v_q
    izz_q = qc1[3] + qc2[3] + qc3[3]
    ixx_q = sum(q[2] + q[0] * (q[1] - zc_q) ** 2 for q in (qc1, qc2, qc3))
    np.testing.assert_allclose(float(mp_cap.volume), v_q, rtol=1e-12)
    np.testing.assert_allclose(float(mp_cap.centroid[2]), zc_q, atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mp_cap.inertia_unit_density),
        np.diag((ixx_q, ixx_q, izz_q)),
        rtol=1e-12,
    )

    # 3. Sharp box + rounded box consistency limits.
    hx, hy, hz = 0.5, 0.7, 0.9
    mp_box = convex_core_mass_properties(
        ConvexCoreParameters.box((hx, hy, hz), margin=0.0)
    )
    v_box = 8.0 * hx * hy * hz
    np.testing.assert_allclose(float(mp_box.volume), v_box, rtol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mp_box.inertia_unit_density),
        (v_box / 3.0) * np.diag((hy**2 + hz**2, hx**2 + hz**2, hx**2 + hy**2)),
        rtol=1e-13,
    )
    # Rounded box with hx=hy=0 must equal capsule exactly!
    mp_box_cap = convex_core_mass_properties(
        ConvexCoreParameters.box((0.0, 0.0, h_cap), margin=r_cap)
    )
    np.testing.assert_allclose(float(mp_box_cap.volume), float(mp_cap.volume), rtol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mp_box_cap.inertia_unit_density),
        np.asarray(mp_cap.inertia_unit_density),
        rtol=1e-13,
    )

    # 4. Ellipsoid.
    a, b, c = 0.4, 0.7, 1.1
    mp_ell = convex_core_mass_properties(
        ConvexCoreParameters.ellipsoid((a, b, c), margin=0.0)
    )
    v_ell = (4.0 / 3.0) * math.pi * a * b * c
    np.testing.assert_allclose(float(mp_ell.volume), v_ell, rtol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mp_ell.inertia_unit_density),
        0.2 * v_ell * np.diag((b**2 + c**2, a**2 + c**2, a**2 + b**2)),
        rtol=1e-13,
    )

    # 5. Cylinder (sharp AND rounded vs independent quadrature).
    r_cyl, h_cyl, m_cyl = 0.6, 0.8, 0.2
    mp_cyl0 = convex_core_mass_properties(
        ConvexCoreParameters.cylinder(r_cyl, h_cyl, margin=0.0)
    )
    v_cyl0 = 2.0 * math.pi * r_cyl**2 * h_cyl
    np.testing.assert_allclose(float(mp_cyl0.volume), v_cyl0, rtol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mp_cyl0.inertia_unit_density),
        np.diag(
            (
                v_cyl0 * (0.25 * r_cyl**2 + (1.0 / 3.0) * h_cyl**2),
                v_cyl0 * (0.25 * r_cyl**2 + (1.0 / 3.0) * h_cyl**2),
                0.5 * v_cyl0 * r_cyl**2,
            )
        ),
        rtol=1e-13,
    )
    mp_cyl_r = convex_core_mass_properties(
        ConvexCoreParameters.cylinder(r_cyl, h_cyl, margin=m_cyl)
    )
    # Independent smooth Gauss-Legendre quadrature (polar angle on caps eliminates sqrt endpoint singularity).
    nodes_t, weights_t = np.polynomial.legendre.leggauss(64)
    theta_top = 0.25 * math.pi * (nodes_t + 1.0)
    w_top = 0.25 * math.pi * weights_t
    z_top = h_cyl + m_cyl * np.sin(theta_top)
    dz_top = m_cyl * np.cos(theta_top)
    r_top = r_cyl + m_cyl * np.cos(theta_top)
    v_caps = 2.0 * float(np.sum(w_top * math.pi * r_top**2 * dz_top))
    m2_caps = 2.0 * float(np.sum(w_top * math.pi * z_top**2 * r_top**2 * dz_top))
    izz_caps = 2.0 * float(np.sum(w_top * 0.5 * math.pi * r_top**4 * dz_top))
    v_mid = 2.0 * math.pi * (r_cyl + m_cyl) ** 2 * h_cyl
    m2_mid = v_mid * (h_cyl**2 / 3.0)
    izz_mid = 0.5 * v_mid * (r_cyl + m_cyl) ** 2
    vc_q = v_mid + v_caps
    izzc_q = izz_mid + izz_caps
    ixxc_q = 0.5 * izzc_q + (m2_mid + m2_caps)
    np.testing.assert_allclose(float(mp_cyl_r.volume), vc_q, rtol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mp_cyl_r.inertia_unit_density),
        np.diag((ixxc_q, ixxc_q, izzc_q)),
        rtol=1e-13,
    )

    # 6. Cone (sharp AND rounded vs independent quadrature).
    r_cone, h_cone, m_cone = 0.7, 0.9, 0.18
    mp_cone0 = convex_core_mass_properties(
        ConvexCoreParameters.cone(r_cone, h_cone, margin=0.0)
    )
    v_cone0 = (2.0 / 3.0) * math.pi * r_cone**2 * h_cone
    np.testing.assert_allclose(float(mp_cone0.volume), v_cone0, rtol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mp_cone0.centroid), (0.0, 0.0, -0.5 * h_cone), atol=1e-13
    )
    np.testing.assert_allclose(
        np.asarray(mp_cone0.inertia_unit_density),
        np.diag(
            (
                0.15 * v_cone0 * (r_cone**2 + h_cone**2),
                0.15 * v_cone0 * (r_cone**2 + h_cone**2),
                0.3 * v_cone0 * r_cone**2,
            )
        ),
        rtol=1e-13,
    )
    mp_cone_r = convex_core_mass_properties(
        ConvexCoreParameters.cone(r_cone, h_cone, margin=m_cone)
    )
    slant = math.hypot(r_cone, 2.0 * h_cone)
    sin_a = r_cone / slant
    cos_a = (2.0 * h_cone) / slant
    z_b = -h_cone + m_cone * sin_a
    z_t = h_cone + m_cone * sin_a

    # Integrate over the 3 smooth sub-intervals using polar angle on rounded arcs for 1e-13 accuracy!
    nodes_c, weights_c = np.polynomial.legendre.leggauss(64)
    alpha = math.atan2(sin_a, cos_a)
    th1 = 0.5 * (alpha + 0.5 * math.pi) * nodes_c + 0.5 * (alpha - 0.5 * math.pi)
    wt1 = 0.5 * (alpha + 0.5 * math.pi) * weights_c
    z1 = -h_cone + m_cone * np.sin(th1)
    dz1 = m_cone * np.cos(th1)
    r1 = r_cone + m_cone * np.cos(th1)

    th3 = 0.5 * (0.5 * math.pi - alpha) * nodes_c + 0.5 * (0.5 * math.pi + alpha)
    wt3 = 0.5 * (0.5 * math.pi - alpha) * weights_c
    z3 = h_cone + m_cone * np.sin(th3)
    dz3 = m_cone * np.cos(th3)
    r3 = m_cone * np.cos(th3)

    q2 = _gauss_legendre_revolved_moments(
        lambda z: (r_cone + m_cone * cos_a) - (r_cone / (2.0 * h_cone)) * (z - z_b),
        z_b,
        z_t,
        n_quad=64,
    )
    v1 = float(np.sum(wt1 * math.pi * r1**2 * dz1))
    m1_1 = float(np.sum(wt1 * math.pi * z1 * r1**2 * dz1))
    m2_1 = float(np.sum(wt1 * math.pi * z1**2 * r1**2 * dz1))
    izz1 = float(np.sum(wt1 * 0.5 * math.pi * r1**4 * dz1))

    v3 = float(np.sum(wt3 * math.pi * r3**2 * dz3))
    m1_3 = float(np.sum(wt3 * math.pi * z3 * r3**2 * dz3))
    m2_3 = float(np.sum(wt3 * math.pi * z3**2 * r3**2 * dz3))
    izz3 = float(np.sum(wt3 * 0.5 * math.pi * r3**4 * dz3))

    v_cn = v1 + q2[0] + v3
    zc_cn = (m1_1 + q2[0] * q2[1] + m1_3) / v_cn
    izz_cn = izz1 + q2[3] + izz3
    m2_2 = q2[2] - 0.5 * q2[3] + q2[0] * q2[1] ** 2
    ixx_cn = 0.5 * izz_cn + ((m2_1 + m2_2 + m2_3) - v_cn * zc_cn**2)
    np.testing.assert_allclose(float(mp_cone_r.volume), v_cn, rtol=1e-13)
    np.testing.assert_allclose(float(mp_cone_r.centroid[2]), zc_cn, atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mp_cone_r.inertia_unit_density),
        np.diag((ixx_cn, ixx_cn, izz_cn)),
        rtol=1e-13,
    )

    # 7. Polytope: cube matches box; regular tetrahedron matches exact analytical formula.
    cv, cf = _cube_polytope_mesh(hx, hy, hz)
    mp_poly = convex_core_mass_properties(
        ConvexCoreParameters.polytope(cv, cf, margin=0.0)
    )
    np.testing.assert_allclose(float(mp_poly.volume), v_box, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(mp_poly.centroid), 0.0, atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mp_poly.inertia_unit_density),
        np.asarray(mp_box.inertia_unit_density),
        rtol=1e-13,
    )

    tv, tf = _regular_tetrahedron_mesh(scale=1.0)
    mp_tet = convex_core_mass_properties(
        ConvexCoreParameters.polytope(tv, tf, margin=0.0)
    )
    # Regular tetrahedron inscribed in [-1, 1]^3 has edge length 2*sqrt(2), volume 8/3,
    # and isotropic inertia I = (8/3) * (2/5) * I_3? Verify: I_xx = (1/10)*V*(edge^2) = (1/10)*(8/3)*8 = 32/15?
    # Wait: for vertices (±1, ±1, ±1), cov = V * (1/5) * I_3, so I = 2 * cov = (2/5) * V * I_3 = 16/15 * I_3!
    np.testing.assert_allclose(float(mp_tet.volume), 8.0 / 3.0, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(mp_tet.centroid), 0.0, atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mp_tet.inertia_unit_density), (16.0 / 15.0) * np.eye(3), rtol=1e-13
    )


@pytest.mark.strict_jax
def test_contact_face_and_aabb_invariants() -> None:
    cv, cf = _cube_polytope_mesh(0.5, 0.7, 0.9)
    tv, tf = _regular_tetrahedron_mesh(1.0)

    # Box face count == 4, CCW normal matches axis.
    box = ConvexCoreParameters.box((0.5, 0.7, 0.9), margin=0.1)
    verts, count, normal = convex_core_contact_face(box, (0.0, 0.0, 1.0))
    assert verts.shape == (4, 3)
    assert int(count) == 4
    np.testing.assert_allclose(np.asarray(normal), (0.0, 0.0, 1.0), atol=1e-14)
    np.testing.assert_allclose(np.asarray(verts[:, 2]), 1.0, atol=1e-14)
    ccw_n = jnp.cross(verts[1] - verts[0], verts[2] - verts[0])
    assert float(jnp.dot(ccw_n, normal)) > 0.0

    # Cube polytope merges its two coplanar top triangles into a 4-vertex quad!
    cube_poly = ConvexCoreParameters.polytope(cv, cf, margin=0.1)
    pverts, pcount, pnorm = convex_core_contact_face(cube_poly, (0.0, 0.0, 1.0))
    assert int(pcount) == 4
    np.testing.assert_allclose(np.asarray(pnorm), (0.0, 0.0, 1.0), atol=1e-14)
    np.testing.assert_allclose(np.asarray(pverts[:, 2]), 1.0, atol=1e-14)

    # Tetrahedron polytope keeps unmerged triangular face count == 3.
    tet_poly = ConvexCoreParameters.polytope(tv, tf, margin=0.0)
    _, tcount, _ = convex_core_contact_face(tet_poly, (1.0, 1.0, -1.0))
    assert int(tcount) == 3

    # Cylinder: cap -> 4, side -> 2.
    cyl = ConvexCoreParameters.cylinder(0.4, 1.0, margin=0.05)
    _, c_cap, n_cap = convex_core_contact_face(cyl, (0.0, 0.0, -1.0))
    _, c_side, n_side = convex_core_contact_face(cyl, (1.0, 0.0, 0.0))
    assert int(c_cap) == 4
    np.testing.assert_allclose(np.asarray(n_cap), (0.0, 0.0, -1.0), atol=1e-14)
    assert int(c_side) == 2
    np.testing.assert_allclose(np.asarray(n_side), (1.0, 0.0, 0.0), atol=1e-14)

    # Cone: base -> 4, slant -> 2, apex -> 1.
    cone = ConvexCoreParameters.cone(0.5, 1.0, margin=0.0)
    _, k_base, _ = convex_core_contact_face(cone, (0.0, 0.0, -1.0))
    _, k_slant, _ = convex_core_contact_face(cone, (1.0, 0.0, 0.25))
    _, k_apex, _ = convex_core_contact_face(cone, (0.0, 0.0, 1.0))
    assert int(k_base) == 4
    assert int(k_slant) == 2
    assert int(k_apex) == 1

    # Segment: side -> 2, endpoint -> 1; point/ellipsoid -> 1.
    seg = ConvexCoreParameters.segment(1.0, margin=0.1)
    assert int(convex_core_contact_face(seg, (1.0, 0.0, 0.0))[1]) == 2
    assert int(convex_core_contact_face(seg, (0.0, 0.0, 1.0))[1]) == 1
    assert (
        int(convex_core_contact_face(ConvexCoreParameters.point(0.2), (1.0, 0.0, 0.0))[1])
        == 1
    )
    assert (
        int(
            convex_core_contact_face(
                ConvexCoreParameters.ellipsoid((1.0, 2.0, 3.0)), (1.0, 0.0, 0.0)
            )[1]
        )
        == 1
    )

    # Rotated AABB tightness check on box rotated 45 deg about z.
    ang = math.pi / 4.0
    rot = jnp.asarray(
        (
            (math.cos(ang), -math.sin(ang), 0.0),
            (math.sin(ang), math.cos(ang), 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=jnp.float64,
    )
    pos = jnp.asarray((1.0, -2.0, 3.0), dtype=jnp.float64)
    aabb = convex_core_aabb(box, pos, rot)
    ext_xy = (0.5 + 0.7) / math.sqrt(2.0) + 0.1
    ext_z = 0.9 + 0.1
    np.testing.assert_allclose(
        np.asarray(aabb[0]),
        np.asarray((1.0 - ext_xy, -2.0 - ext_xy, 3.0 - ext_z)),
        atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(aabb[1]),
        np.asarray((1.0 + ext_xy, -2.0 + ext_xy, 3.0 + ext_z)),
        atol=1e-13,
    )


@pytest.mark.strict_jax
def test_convex_core_geometry_providers_and_exact_sdf() -> None:
    empty_state = DesignState(ParameterSchema(()), ())
    cv, cf = _cube_polytope_mesh(0.5, 0.5, 0.5)
    cores = (
        ConvexCoreParameters.point(margin=0.6),
        ConvexCoreParameters.segment(half_length=0.5, margin=0.3),
        ConvexCoreParameters.box((0.5, 0.5, 0.5), margin=0.1),
        ConvexCoreParameters.ellipsoid((0.6, 0.8, 1.0), margin=0.05),
        ConvexCoreParameters.cylinder(0.5, 0.7, margin=0.05),
        ConvexCoreParameters.cone(0.6, 0.8, margin=0.05),
        ConvexCoreParameters.polytope(cv, cf, margin=0.1),
    )
    query_pts = jnp.asarray(
        ((0.0, 0.0, 0.0), (2.5, 0.0, 0.0), (0.0, 0.0, 2.5), (0.0, 0.0, -2.5)),
        dtype=jnp.float64,
    )
    for core in cores:
        geom = ConvexCoreGeometry(core)
        assert isinstance(geom, SupportMapProvider)
        assert isinstance(geom, MassPropertiesProvider)
        assert isinstance(geom, ClosestPointProvider)
        assert GeometryCapability.SUPPORT_MAP in geom.capabilities
        assert GeometryCapability.MASS_PROPERTIES in geom.capabilities
        assert GeometryCapability.CLOSEST_POINT in geom.capabilities

        compiled = CompiledGeometry(geom, empty_state)
        cp = compiled.closest_point(query_pts)
        sdf = compiled.signed_distance(query_pts)
        inside = compiled.contains(query_pts)
        np.testing.assert_allclose(
            np.asarray(cp.normal_coordinate), np.asarray(sdf), atol=1e-12
        )
        # Origin is strictly inside every core here; far points are strictly outside.
        assert bool(inside[0])
        assert not bool(jnp.any(inside[1:]))
        # Exact distance to closest surface point matches |sdf|!
        dist_to_cp = jnp.linalg.norm(query_pts - cp.closest_point, axis=-1)
        np.testing.assert_allclose(
            np.asarray(dist_to_cp[1:]), np.asarray(sdf[1:]), rtol=1e-10, atol=1e-10
        )
        # Support map and mass properties work via CompiledGeometry facade.
        mp = compiled.mass_properties()
        assert float(mp.volume) > 0.0
        sup = compiled.support_map(
            jnp.asarray(((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)), dtype=jnp.float64)
        )
        assert sup.shape == (2, 3)


@pytest.mark.strict_jax
def test_convex_core_pack_vmap_and_jit_match_unpacked() -> None:
    cv, cf = _cube_polytope_mesh(0.5, 0.7, 0.9)
    tv, tf = _regular_tetrahedron_mesh(0.6)
    cores = (
        ConvexCoreParameters.point(margin=0.4),
        ConvexCoreParameters.segment(0.7, margin=0.2),
        ConvexCoreParameters.box((0.5, 0.7, 0.9), margin=0.05),
        ConvexCoreParameters.ellipsoid((0.4, 0.6, 0.8), margin=0.02),
        ConvexCoreParameters.cylinder(0.4, 0.6, margin=0.03),
        ConvexCoreParameters.cone(0.5, 0.7, margin=0.04),
        ConvexCoreParameters.polytope(cv, cf, margin=0.05),
        ConvexCoreParameters.polytope(tv, tf, margin=0.02),
    )
    pack = ConvexCorePack.from_cores(cores)
    assert pack.count == len(cores)

    d = jnp.asarray((0.3, -0.5, 0.8), dtype=jnp.float64)
    indices = jnp.arange(len(cores), dtype=jnp.int32)
    packed_supports = jax.jit(
        jax.vmap(lambda idx: convex_core_pack_support(pack, idx, d, include_margin=True))
    )(indices)
    packed_aabbs = jax.jit(jax.vmap(lambda idx: convex_core_pack_aabb(pack, idx)))(
        indices
    )
    packed_faces = jax.jit(
        jax.vmap(
            lambda idx: convex_core_pack_contact_face(pack, idx, d, include_margin=True)
        )
    )(indices)

    for i, core in enumerate(cores):
        exp_sup = convex_core_support(core, d, include_margin=True)
        np.testing.assert_allclose(
            np.asarray(packed_supports[i]), np.asarray(exp_sup), atol=1e-12
        )
        exp_aabb = convex_core_aabb(core)
        np.testing.assert_allclose(
            np.asarray(packed_aabbs[i]), np.asarray(exp_aabb), atol=1e-12
        )
        exp_v, exp_c, exp_n = convex_core_contact_face(core, d, include_margin=True)
        assert int(packed_faces[1][i]) == int(exp_c)
        np.testing.assert_allclose(
            np.asarray(packed_faces[2][i]), np.asarray(exp_n), atol=1e-12
        )
        c_int = int(exp_c)
        np.testing.assert_allclose(
            np.asarray(packed_faces[0][i, :c_int]), np.asarray(exp_v[:c_int]), atol=1e-12
        )


@pytest.mark.strict_jax
def test_rounded_polytope_and_rounded_ellipsoid_steiner_mass_properties() -> None:
    # 1. Rounded unit cube polytope (he=(1,1,1), margin=0.5) must match exact rounded box
    #    volume = 8 + 6*4*0.5 + 12*(pi/4)*0.5^2*2 + (4/3)*pi*0.5^3 = 25.23598775598...
    cv, cf = _cube_polytope_mesh(1.0, 1.0, 1.0)
    margin = 0.5
    mp_poly = convex_core_mass_properties(
        ConvexCoreParameters.polytope(cv, cf, margin=margin)
    )
    mp_box = convex_core_mass_properties(
        ConvexCoreParameters.box((1.0, 1.0, 1.0), margin=margin)
    )
    expected_vol = (
        8.0
        + 6.0 * 4.0 * margin
        + 12.0 * (0.25 * math.pi) * (margin**2) * 2.0
        + (4.0 / 3.0) * math.pi * (margin**3)
    )
    np.testing.assert_allclose(
        float(mp_poly.volume), expected_vol, rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(
        float(mp_poly.volume), float(mp_box.volume), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(mp_poly.centroid), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(mp_poly.inertia_unit_density),
        np.asarray(mp_box.inertia_unit_density),
        rtol=1e-12,
        atol=1e-12,
    )

    # Shifted asymmetric rounded box polytope verifies parallel-axis COM & inertia.
    shift = np.asarray((0.7, -0.5, 0.3), dtype=np.float64)
    av, af = _cube_polytope_mesh(0.5, 0.7, 0.9)
    mp_asym_poly = convex_core_mass_properties(
        ConvexCoreParameters.polytope(av + shift[None, :], af, margin=0.25)
    )
    mp_asym_box = convex_core_mass_properties(
        ConvexCoreParameters.box((0.5, 0.7, 0.9), margin=0.25)
    )
    np.testing.assert_allclose(
        float(mp_asym_poly.volume), float(mp_asym_box.volume), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(np.asarray(mp_asym_poly.centroid), shift, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(mp_asym_poly.inertia_unit_density),
        np.asarray(mp_asym_box.inertia_unit_density),
        rtol=1e-12,
        atol=1e-12,
    )

    # 2. Pancake rounded ellipsoid (1, 1, c), margin=0.5 vs exact oblate spheroid Steiner
    #    volume and limiting zero-thickness disk+ball Steiner volume (6.1325925...).
    disk_vol = float(
        convex_core_mass_properties(
            ConvexCoreParameters.cylinder(1.0, 0.0, margin=0.5)
        ).volume
    )
    c_pan = 1.0e-4
    ecc = math.sqrt(1.0 - c_pan * c_pan)
    s_oblate = 2.0 * math.pi * (1.0 + (c_pan * c_pan / ecc) * math.atanh(ecc))
    m_oblate = 2.0 * math.pi * c_pan + 2.0 * math.pi * (math.acos(c_pan) / ecc)
    exact_pan_vol = (
        (4.0 / 3.0) * math.pi * c_pan
        + s_oblate * 0.5
        + m_oblate * 0.25
        + (4.0 / 3.0) * math.pi * 0.125
    )
    mp_pan = convex_core_mass_properties(
        ConvexCoreParameters.ellipsoid((1.0, 1.0, c_pan), margin=0.5)
    )
    np.testing.assert_allclose(
        float(mp_pan.volume), exact_pan_vol, rtol=1e-11, atol=1e-11
    )
    mp_pan_thin = convex_core_mass_properties(
        ConvexCoreParameters.ellipsoid((1.0, 1.0, 1.0e-7), margin=0.5)
    )
    np.testing.assert_allclose(float(mp_pan_thin.volume), disk_vol, rtol=1e-6, atol=1e-6)

    # 3. Triaxial rounded ellipsoid (1.5, 1.0, 0.5), margin=0.3 vs independent 2D octant quadrature.
    a, b, c, m_e = 1.5, 1.0, 0.5, 0.3
    mp_tri = convex_core_mass_properties(
        ConvexCoreParameters.ellipsoid((a, b, c), margin=m_e)
    )
    nt, wt = np.polynomial.legendre.leggauss(48)
    th = 0.25 * math.pi * (nt + 1.0)
    wth = 0.25 * math.pi * wt
    ph = 0.25 * math.pi * (nt + 1.0)
    wph = 0.25 * math.pi * wt
    th_g, ph_g = np.meshgrid(th, ph, indexing="ij")
    w_oct = np.outer(wth, wph) * np.sin(th_g) * 8.0
    ux = np.sin(th_g) * np.cos(ph_g)
    uy = np.sin(th_g) * np.sin(ph_g)
    uz = np.cos(th_g)
    px, py, pz = a * ux, b * uy, c * uz
    gx, gy, gz = ux / a, uy / b, uz / c
    gn = np.sqrt(gx**2 + gy**2 + gz**2)
    nx, ny, nz = gx / gn, gy / gn, gz / gn
    da = a * b * c * gn * w_oct
    h_curv = (
        0.5
        * (
            1.0 / (a * a)
            + 1.0 / (b * b)
            + 1.0 / (c * c)
            - (nx**2 / (a * a) + ny**2 / (b * b) + nz**2 / (c * c))
        )
        / gn
    )
    k_curv = 1.0 / (a * a * b * b * c * c * (gn**4))
    v0 = (4.0 / 3.0) * math.pi * a * b * c
    v_ref = float(v0 + np.sum(da * (m_e + h_curv * m_e**2 + k_curv * (m_e**3) / 3.0)))
    j_ref: list[float] = []
    for pi_a, ni_a, ri_a in ((px, nx, a), (py, ny, b), (pz, nz, c)):
        j_shell = float(
            np.sum(
                da
                * (
                    pi_a**2 * (m_e + h_curv * m_e**2 + k_curv * (m_e**3) / 3.0)
                    + pi_a
                    * ni_a
                    * (m_e**2 + (4.0 / 3.0) * h_curv * m_e**3 + 0.5 * k_curv * m_e**4)
                    + ni_a**2
                    * ((m_e**3) / 3.0 + 0.5 * h_curv * m_e**4 + 0.2 * k_curv * m_e**5)
                )
            )
        )
        j_ref.append(0.2 * v0 * ri_a**2 + j_shell)
    i_ref = np.diag((j_ref[1] + j_ref[2], j_ref[0] + j_ref[2], j_ref[0] + j_ref[1]))
    np.testing.assert_allclose(float(mp_tri.volume), v_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(mp_tri.inertia_unit_density), i_ref, rtol=1e-12, atol=1e-12
    )


@pytest.mark.strict_jax
def test_ellipsoid_closest_point_interior_symmetry_planes_f32_and_f64() -> None:
    empty_state = DesignState(ParameterSchema(()), ())
    radii_tuple = (3.0, 2.0, 1.0)
    # Exact analytical distance for [0.5, 0.0, 0.0] on (3, 2, 1):
    # x = (9/16, 0, sqrt(247)/16), dist = sqrt(62)/8.
    expected_x0 = (9.0 / 16.0, 0.0, math.sqrt(247.0) / 16.0)
    expected_d0 = -math.sqrt(62.0) / 8.0
    # Exact analytical distance for [0.5, 0.2, 0.0]:
    # x = (9/16, 4/15, sqrt(1 - (3/16)^2 - (2/15)^2)).
    x2_2 = math.sqrt(1.0 - (3.0 / 16.0) ** 2 - (2.0 / 15.0) ** 2)
    expected_d2 = -math.sqrt((9.0 / 16.0 - 0.5) ** 2 + (4.0 / 15.0 - 0.2) ** 2 + x2_2**2)

    for dtype, tol in ((jnp.float32, 1e-5), (jnp.float64, 1e-12)):
        geom = ConvexCoreGeometry(
            ConvexCoreParameters.ellipsoid(radii_tuple, margin=0.0, dtype=dtype)
        )
        pts = jnp.asarray(
            ((0.5, 0.0, 0.0), (0.0, 0.0, 0.0), (0.5, 0.2, 0.0), (2.9, 0.0, 0.0)),
            dtype=dtype,
        )
        bf = geom.boundary_field(empty_state, pts)
        assert bf.dtype == dtype
        assert bool(jnp.all(jnp.isfinite(bf)))
        cp = geom.closest_point(empty_state, pts)
        assert bool(jnp.all(jnp.isfinite(cp.closest_point)))
        assert bool(jnp.all(jnp.isfinite(cp.normal_coordinate)))
        assert bool(jnp.all(jnp.isfinite(cp.oriented_normal)))
        radii_arr = jnp.asarray(radii_tuple, dtype=cp.closest_point.dtype)
        surf_val = jnp.sum((cp.closest_point / radii_arr[None, :]) ** 2, axis=-1)
        np.testing.assert_allclose(np.asarray(surf_val), 1.0, rtol=tol, atol=tol)
        np.testing.assert_allclose(
            np.asarray(cp.closest_point[0]), expected_x0, rtol=tol, atol=tol
        )
        np.testing.assert_allclose(
            float(cp.normal_coordinate[0]), expected_d0, rtol=tol, atol=tol
        )
        np.testing.assert_allclose(
            float(cp.normal_coordinate[1]), -1.0, rtol=tol, atol=tol
        )
        np.testing.assert_allclose(
            float(cp.normal_coordinate[2]), expected_d2, rtol=tol, atol=tol
        )
        np.testing.assert_allclose(
            float(cp.normal_coordinate[3]), -0.1, rtol=tol, atol=tol
        )


@pytest.mark.strict_jax
def test_polytope_interior_uniqueness_cone_apex_cone_and_pack_capacity() -> None:
    # M1: Triangulated unit cube interior point (0.1, 0.2, 0.3) has unique closest face (+z).
    empty_state = DesignState(ParameterSchema(()), ())
    cv, cf = _cube_polytope_mesh(1.0, 1.0, 1.0)
    cube_poly = ConvexCoreParameters.polytope(cv, cf, margin=0.0)
    cp = ConvexCoreGeometry(cube_poly).closest_point(
        empty_state, jnp.asarray((0.1, 0.2, 0.3), dtype=jnp.float64)
    )
    assert bool(cp.unique)
    assert bool(cp.regular)
    np.testing.assert_allclose(float(cp.normal_coordinate), -0.7, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(cp.oriented_normal), (0.0, 0.0, 1.0), atol=1e-12
    )

    # M2: Cone apex normal cone selection for cone(r=1, half_height=0.5, margin=0.1), d=(0.6, 0, 0.8).
    cone = ConvexCoreParameters.cone(1.0, 0.5, margin=0.1)
    d_apex = jnp.asarray((0.6, 0.0, 0.8), dtype=jnp.float64)
    verts, count, normal = convex_core_contact_face(cone, d_apex, include_margin=True)
    assert int(count) == 1
    np.testing.assert_allclose(np.asarray(normal), np.asarray(d_apex), atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(verts[0]),
        np.asarray((0.0, 0.0, 0.5)) + 0.1 * np.asarray(d_apex),
        atol=1e-12,
    )
    # Base rim point when -1 + tol <= d_z < sin(alpha) - tol.
    d_rim = jnp.asarray((1.0, 0.0, 0.0), dtype=jnp.float64)
    r_verts, r_count, r_normal = convex_core_contact_face(
        cone, d_rim, include_margin=True
    )
    assert int(r_count) == 1
    np.testing.assert_allclose(np.asarray(r_normal), np.asarray(d_rim), atol=1e-12)
    np.testing.assert_allclose(np.asarray(r_verts[0]), (1.1, 0.0, -0.5), atol=1e-12)

    # M3: ConvexCorePack capacity bounds validated strictly before max(...).
    with pytest.raises(ValueError, match="max_vertices_per_polytope"):
        ConvexCorePack.from_cores((cube_poly,), max_vertices_per_polytope=1)
    with pytest.raises(ValueError, match="max_faces_per_polytope"):
        ConvexCorePack.from_cores((cube_poly,), max_faces_per_polytope=2)
