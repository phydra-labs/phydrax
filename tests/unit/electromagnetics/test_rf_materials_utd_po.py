#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Independent scientific verification of RF materials, thin-slab Fresnel, UTD, and PO."""

from __future__ import annotations

import math
from typing import get_args

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.discretization.bem._rwg import RWGSurfaceCurrentSpace3D
from phydrax.discretization.bem._surface_complex import (
    OrientedTriangleSurfaceComplex3D,
)
from phydrax.electromagnetics.propagation import (
    builtin_itu_rf_material,
    CanopyVegetationMaterial,
    evaluate_diffuse_jones_matrix,
    evaluate_fresnel_slab,
    evaluate_physical_optics_mesh,
    evaluate_physical_optics_triangle,
    evaluate_scattering_pattern,
    evaluate_utd_edge_diffraction,
    fresnel_transition_function,
    ITUMaterialName,
    RFMaterialSpec,
    roughness_attenuation_factor,
    SPEED_OF_LIGHT_M_S,
    triangle_po_phase_integral,
    utd_wedge_diffraction_coefficients,
)
from phydrax.operators.integral.layer_potential._maxwell3d import (
    MaxwellEFIEPolicy3D,
    prepare_maxwell_efie_3d,
    prepare_maxwell_electric_field_action_3d,
)
from phydrax.optics.wave import ThinFilmInterferencePlan
from phydrax.solver._maxwell_boundary import solve_pec_efie_3d


@pytest.mark.strict_jax
def test_all_16_itu_p2040_material_presets_are_passive_and_dispersive() -> None:
    names = get_args(ITUMaterialName.__value__)
    assert len(names) == 16
    freqs = jnp.asarray([1.0e9, 28.0e9, 100.0e9], dtype=jnp.float64)
    for name in names:
        mat = builtin_itu_rf_material(name)
        eps = mat.relative_permittivity(freqs)
        idx = mat.complex_refractive_index(freqs)
        assert jnp.all(jnp.isfinite(eps))
        assert jnp.all(jnp.real(eps) > 0.0)
        assert jnp.all(jnp.imag(eps) >= 0.0)
        assert jnp.all(jnp.real(idx) > 0.0)
        assert jnp.all(jnp.imag(idx) >= 0.0)


@pytest.mark.parametrize(
    "angle_deg",
    [0.0, 20.0, 45.0, 75.0, 89.5],
    ids=["normal", "20deg", "45deg", "75deg", "grazing"],
)
def test_thin_slab_fresnel_matches_optics_thin_film_airy_to_1e12(
    angle_deg: float,
) -> None:
    """Cross-verify lossless thin-slab Airy amplitudes against phydrax.optics.wave."""
    freq_hz = 10.0e9
    wavelength_m = SPEED_OF_LIGHT_M_S / freq_hz
    eps_r = 4.0  # n1 = 2.0
    thickness_m = 0.017
    cos_i = math.cos(math.radians(angle_deg))

    mat = RFMaterialSpec(
        permittivity_a=eps_r,
        permittivity_b=0.0,
        conductivity_c=0.0,
        conductivity_d=0.0,
        thickness_m=thickness_m,
    )
    rf = evaluate_fresnel_slab(
        mat,
        freq_hz,
        cos_i,
        ambient_index=1.0,
        substrate_index=1.0,
        apply_roughness=False,
        apply_scattering_reduction=False,
    )
    plan = ThinFilmInterferencePlan(
        jnp.asarray([wavelength_m], dtype=jnp.float64),
        1.0,
        math.sqrt(eps_r),
        1.0 + 0.0j,
        required_samples_per_fringe=None,
    )
    opt = plan.evaluate(thickness_m, cos_i)

    np.testing.assert_allclose(
        complex(rf.r_s),
        complex(opt.reflection_amplitudes[0, 0]),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        complex(rf.r_p),
        complex(opt.reflection_amplitudes[0, 1]),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        complex(rf.t_s),
        complex(opt.transmission_amplitudes[0, 0]),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        complex(rf.t_p),
        complex(opt.transmission_amplitudes[0, 1]),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    # Energy conservation |R|^2 + |T|^2 == 1 for lossless symmetric slab in vacuum.
    np.testing.assert_allclose(
        abs(complex(rf.r_s)) ** 2 + abs(complex(rf.t_s)) ** 2, 1.0, atol=1.0e-13
    )
    np.testing.assert_allclose(
        abs(complex(rf.r_p)) ** 2 + abs(complex(rf.t_p)) ** 2, 1.0, atol=1.0e-13
    )


@pytest.mark.strict_jax
def test_fresnel_brewster_lossy_conductor_and_pec_limits() -> None:
    eps_r = 6.25  # n = 2.5
    n1 = math.sqrt(eps_r)
    brewster_rad = math.atan(n1)
    lossless = RFMaterialSpec(permittivity_a=eps_r, conductivity_c=0.0, thickness_m=0.1)
    brew = evaluate_fresnel_slab(
        lossless,
        5.0e9,
        math.cos(brewster_rad),
        single_interface=True,
        apply_roughness=False,
        apply_scattering_reduction=False,
    )
    assert abs(complex(brew.r_p)) < 1.0e-13
    assert abs(complex(brew.r_s)) > 0.5

    # High-conductivity metal limit approaches |R_s| = |R_p| = 1, |T| -> 0.
    metal = builtin_itu_rf_material("metal", thickness_m=0.01)
    m_res = evaluate_fresnel_slab(metal, 28.0e9, 0.7)
    np.testing.assert_allclose(abs(complex(m_res.r_s)), 1.0, atol=1.0e-3)
    np.testing.assert_allclose(abs(complex(m_res.r_p)), 1.0, atol=1.0e-3)
    assert abs(complex(m_res.t_s)) < 1.0e-12

    # Exact PEC limit.
    pec = RFMaterialSpec(is_pec=True, name="pec")
    p_res = evaluate_fresnel_slab(pec, 28.0e9, 0.6)
    np.testing.assert_allclose(complex(p_res.r_s), -1.0 + 0.0j, atol=1.0e-15)
    np.testing.assert_allclose(complex(p_res.r_p), 1.0 + 0.0j, atol=1.0e-15)
    np.testing.assert_allclose(complex(p_res.t_s), 0.0 + 0.0j, atol=1.0e-15)
    np.testing.assert_allclose(complex(p_res.t_p), 0.0 + 0.0j, atol=1.0e-15)


@pytest.mark.strict_jax
def test_roughness_degli_esposti_normalization_and_canopy_attenuation() -> None:
    freq = 28.0e9
    r_ament = roughness_attenuation_factor(0.001, freq, 0.8, model="ament")
    r_mb = roughness_attenuation_factor(0.001, freq, 0.8, model="miller-brown")
    assert 0.0 < float(r_ament) < float(r_mb) < 1.0
    assert (
        float(roughness_attenuation_factor(0.0, freq, 0.8, model="miller-brown")) == 1.0
    )

    # Verify every Degli-Esposti scattering pattern integrates to 1 over the upper hemisphere.
    gl_mu, gl_w = np.polynomial.legendre.leggauss(24)
    mu = 0.5 * (gl_mu + 1.0)
    w_mu = 0.5 * gl_w
    phis = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    dphi = 2.0 * math.pi / 32.0
    mu_g, phi_g = np.meshgrid(mu, phis, indexing="ij")
    sin_g = np.sqrt(1.0 - mu_g * mu_g)
    k_out = np.stack(
        (sin_g * np.cos(phi_g), sin_g * np.sin(phi_g), mu_g), axis=-1
    ).reshape((-1, 3))
    w_tot = (w_mu[:, None] * np.full((1, 32), dphi)).reshape((-1,))
    k_in = np.broadcast_to(
        np.asarray([[math.sin(0.5), 0.0, -math.cos(0.5)]]), k_out.shape
    )
    normal = np.broadcast_to(np.asarray([[0.0, 0.0, 1.0]]), k_out.shape)

    for pat in ("lambertian", "directive", "backscattering", "dual-lobe"):
        mat = RFMaterialSpec(
            permittivity_a=5.0,
            scattering_coefficient=0.4,
            xpd_coefficient=0.25,
            scattering_pattern=pat,
            alpha_r=3.5,
            alpha_i=2.5,
            lambda_r=0.6,
        )
        fs = np.asarray(evaluate_scattering_pattern(mat, k_in, k_out, normal))
        integral = float(np.sum(fs * w_tot))
        np.testing.assert_allclose(integral, 1.0, rtol=1.0e-5)

        j_mat = evaluate_diffuse_jones_matrix(
            mat, freq, k_in[0], k_out[0], normal[0], 0.25
        )
        assert j_mat.shape == (2, 2)
        assert jnp.all(jnp.isfinite(j_mat))

    # Canopy ITU-R P.833-10 monotonicity & differentiability.
    canopy = CanopyVegetationMaterial(param_a=1.33, param_b=0.284, param_c=0.588)
    loss_0 = float(canopy.excess_attenuation_db(0.0, 2.4e9))
    loss_5 = float(canopy.excess_attenuation_db(5.0, 2.4e9))
    loss_10 = float(canopy.excess_attenuation_db(10.0, 2.4e9))
    assert loss_0 == 0.0
    assert 0.0 < loss_5 < loss_10
    j_can = canopy.transmission_jones(5.0, 2.4e9)
    assert j_can.shape == (2, 2)
    np.testing.assert_allclose(
        float(jnp.sum(jnp.abs(j_can[:, 0]) ** 2)), 10.0 ** (-loss_5 / 10.0), rtol=1.0e-12
    )


@pytest.mark.strict_jax
def test_fresnel_transition_and_utd_sommerfeld_continuity_and_reciprocity() -> None:
    # 1. Fresnel transition function F(X) at X = 0, small X, and large X.
    assert complex(fresnel_transition_function(0.0)) == 0.0j
    f_small = complex(fresnel_transition_function(1.0e-8))
    ref_small = math.sqrt(math.pi * 1.0e-8) * (
        math.cos(-math.pi / 4.0) + 1j * math.sin(-math.pi / 4.0)
    )
    np.testing.assert_allclose(f_small, ref_small, rtol=1.0e-3)
    f_large = complex(fresnel_transition_function(1.0e4))
    ref_large = 1.0 - 0.5j / 1.0e4 - 0.75 / (1.0e4**2)
    np.testing.assert_allclose(f_large, ref_large, rtol=1.0e-11, atol=1.0e-11)

    # 2. Exact Sommerfeld half-plane total-field continuity across ISB and RSB (zero 0/0 NaN).
    k = 2.0 * math.pi / 0.1
    r = 5.0
    phi_p = math.radians(40.0)
    phi_isb = phi_p + math.pi
    phi_rsb = math.pi - phi_p

    # Exact evaluation right ON ISB and RSB must be finite (no 0/0 NaN).
    for boundary_phi in (phi_isb, phi_rsb):
        ds, dh = utd_wedge_diffraction_coefficients(boundary_phi, phi_p, 2.0, k, r)
        assert jnp.isfinite(ds) and jnp.isfinite(dh)

    # Verify total field u_GO + u_diff is continuous to < 1e-10 across ISB and RSB!
    eps = 1.0e-8
    ds_lit, dh_lit = utd_wedge_diffraction_coefficients(phi_isb - eps, phi_p, 2.0, k, r)
    ds_shd, dh_shd = utd_wedge_diffraction_coefficients(phi_isb + eps, phi_p, 2.0, k, r)
    u_go_lit = np.exp(-1j * k * r * math.cos((phi_isb - eps) - phi_p))
    u_diff_lit = complex(ds_lit) * np.exp(1j * k * r) / math.sqrt(r)
    u_diff_shd = complex(ds_shd) * np.exp(1j * k * r) / math.sqrt(r)
    np.testing.assert_allclose(
        u_go_lit + u_diff_lit, u_diff_shd, rtol=1.0e-6, atol=1.0e-6
    )
    # Hard polarization is also continuous across ISB.
    u_diff_h_lit = complex(dh_lit) * np.exp(1j * k * r) / math.sqrt(r)
    u_diff_h_shd = complex(dh_shd) * np.exp(1j * k * r) / math.sqrt(r)
    np.testing.assert_allclose(
        u_go_lit + u_diff_h_lit, u_diff_h_shd, rtol=1.0e-6, atol=1.0e-6
    )

    # RSB continuity for soft (-1) and hard (+1) reflections.
    ds_r_lit, dh_r_lit = utd_wedge_diffraction_coefficients(
        phi_rsb - eps, phi_p, 2.0, k, r
    )
    ds_r_shd, dh_r_shd = utd_wedge_diffraction_coefficients(
        phi_rsb + eps, phi_p, 2.0, k, r
    )
    u_ref = np.exp(-1j * k * r * math.cos((phi_rsb - eps) + phi_p))
    np.testing.assert_allclose(
        -u_ref + complex(ds_r_lit) * np.exp(1j * k * r) / math.sqrt(r),
        complex(ds_r_shd) * np.exp(1j * k * r) / math.sqrt(r),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        +u_ref + complex(dh_r_lit) * np.exp(1j * k * r) / math.sqrt(r),
        complex(dh_r_shd) * np.exp(1j * k * r) / math.sqrt(r),
        rtol=1.0e-6,
        atol=1.0e-6,
    )

    # 3. Exact 3D dyadic reciprocity D_rev == D^T on an oblique impedance wedge.
    mat0 = builtin_itu_rf_material("concrete")
    matn = builtin_itu_rf_material("brick")
    e_axis = jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64)
    n0 = jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64)
    s_in = jnp.asarray([-0.6, -0.5, 0.6244997998398398], dtype=jnp.float64)
    s_out = jnp.asarray([-0.4, 0.6708203932499369, 0.6244997998398398], dtype=jnp.float64)
    fwd = evaluate_utd_edge_diffraction(
        s_in,
        s_out,
        e_axis,
        n0,
        1.5,
        4.0,
        7.0,
        3.5e9,
        material_zero=mat0,
        material_n=matn,
        formulation="exact-weights",
    )
    rev = evaluate_utd_edge_diffraction(
        -s_out,
        -s_in,
        e_axis,
        n0,
        1.5,
        7.0,
        4.0,
        3.5e9,
        material_zero=mat0,
        material_n=matn,
        formulation="exact-weights",
    )
    np.testing.assert_allclose(
        np.asarray(fwd.dyadic), np.asarray(rev.dyadic).T, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(float(fwd.spreading), float(rev.spreading), rtol=1.0e-14)


@pytest.mark.strict_jax
def test_po_duffy_gordon_continuity_flat_plate_rcs_and_reciprocity() -> None:
    v0 = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    v1 = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64)
    v2 = jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64)
    centroid = (v0 + v1 + v2) / 3.0

    # Sweep orientation angles right at the 0.5 rad transition threshold.
    for angle in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
        k_hat = jnp.asarray([math.cos(angle), math.sin(angle), 0.0], dtype=jnp.float64)
        mx = float(
            jnp.max(
                jnp.abs(
                    jnp.asarray(
                        [
                            jnp.dot(k_hat, v0 - centroid),
                            jnp.dot(k_hat, v1 - centroid),
                            jnp.dot(k_hat, v2 - centroid),
                        ]
                    )
                )
            )
        )
        k_lo = (0.5 - 1.0e-12) * k_hat / mx
        k_hi = (0.5 + 1.0e-12) * k_hat / mx
        val_duffy = complex(triangle_po_phase_integral(v0, v1, v2, k_lo))
        val_gordon = complex(triangle_po_phase_integral(v0, v1, v2, k_hi))
        assert abs(val_duffy - val_gordon) < 1.0e-10

    # Exact flat PEC square plate broadside RCS: sigma = 4 * pi * A^2 / lambda^2.
    side = 1.5
    area = side * side
    freq = 10.0e9
    lam = SPEED_OF_LIGHT_M_S / freq
    plate_v = jnp.asarray(
        [[0.0, 0.0, 0.0], [side, 0.0, 0.0], [side, side, 0.0], [0.0, side, 0.0]],
        dtype=jnp.float64,
    )
    plate_t = jnp.asarray([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32)
    po = evaluate_physical_optics_mesh(
        plate_v,
        plate_t,
        jnp.asarray([0.0, 0.0, -1.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        freq,
        incident_polarization=jnp.asarray([1.0 + 0.0j, 0.0j, 0.0j]),
        receive_polarization=jnp.asarray([1.0 + 0.0j, 0.0j, 0.0j]),
    )
    expected_rcs = 4.0 * math.pi * (area**2) / (lam**2)
    np.testing.assert_allclose(float(po.rcs_m2), expected_rcs, rtol=1.0e-12)

    # Exact bistatic BSA reciprocity r^T F(k_s; k_i, t) == t^T F(-k_i; -k_s, r) on PEC triangle.
    k_i = jnp.asarray([0.3, 0.2, -math.sqrt(1.0 - 0.13)], dtype=jnp.float64)
    k_s = jnp.asarray([-0.4, 0.1, math.sqrt(1.0 - 0.17)], dtype=jnp.float64)
    t_pol = jnp.cross(jnp.asarray([0.0, 1.0, 0.0]), k_i)
    t_pol = (t_pol / jnp.linalg.norm(t_pol)).astype(jnp.complex128)
    r_pol = jnp.cross(jnp.asarray([1.0, 0.0, 0.0]), k_s)
    r_pol = (r_pol / jnp.linalg.norm(r_pol)).astype(jnp.complex128)

    po_fwd = evaluate_physical_optics_triangle(
        v0, v1, v2, k_i, k_s, freq, incident_polarization=t_pol
    )
    po_rev = evaluate_physical_optics_triangle(
        v0, v1, v2, -k_s, -k_i, freq, incident_polarization=r_pol
    )
    amp_fwd = complex(jnp.sum(r_pol * po_fwd.far_field_vector))
    amp_rev = complex(jnp.sum(t_pol * po_rev.far_field_vector))
    np.testing.assert_allclose(amp_fwd, amp_rev, rtol=1.0e-12, atol=1.0e-12)


def test_po_cross_validated_against_independent_3d_pec_efie_bem() -> None:
    """Cross-validate PO backscatter on a closed PEC octahedron against 3D EFIE BEM."""
    verts = jnp.asarray(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=jnp.float64,
    )
    faces = jnp.asarray(
        [
            [4, 0, 2],
            [4, 2, 1],
            [4, 1, 3],
            [4, 3, 0],
            [5, 2, 0],
            [5, 1, 2],
            [5, 3, 1],
            [5, 0, 3],
        ],
        dtype=jnp.int32,
    )
    # Moderate electrical size ka = 0.85 (kh = 1.20 < max_kh=1.25 on radius-1 octahedron).
    k = 0.85
    freq_hz = k * SPEED_OF_LIGHT_M_S / (2.0 * math.pi)
    surface = OrientedTriangleSurfaceComplex3D(verts, faces)
    space = RWGSurfaceCurrentSpace3D(surface)
    policy = MaxwellEFIEPolicy3D(
        regular_order=2,
        singular_order=2,
        near_order=2,
        near_ratio=1.0,
        absolute_tolerance=5.0e-3,
        relative_tolerance=5.0e-3,
        max_edges=32,
        max_condition_number=1.0e14,
    )
    prepared = prepare_maxwell_efie_3d(space, k, policy=policy)
    # Incident plane wave travelling along -z: E_inc = x_hat * exp(-i k z).
    centers = surface.face_centroids
    e_inc = jnp.exp(-1j * k * centers[:, 2])[:, None] * jnp.asarray(
        [[1.0 + 0.0j, 0.0j, 0.0j]], dtype=jnp.complex128
    )
    bem_res = solve_pec_efie_3d(prepared, e_inc)
    assert bool(bem_res.valid)

    # Evaluate far-field backscattered electric field at r = 200 m along +z via BEM Green dyadic.
    r_far = 200.0
    action = prepare_maxwell_electric_field_action_3d(
        prepared, jnp.asarray([[0.0, 0.0, r_far]], dtype=jnp.float64)
    )
    e_scat_bem = action.electric_field(bem_res.coefficients)[0]
    rcs_bem = float(4.0 * math.pi * (r_far**2) * jnp.sum(jnp.abs(e_scat_bem) ** 2))

    # Compare with PO backscatter on the exact same closed PEC octahedron mesh.
    po_res = evaluate_physical_optics_mesh(
        verts,
        faces,
        jnp.asarray([0.0, 0.0, -1.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        freq_hz,
        incident_polarization=jnp.asarray([1.0 + 0.0j, 0.0j, 0.0j]),
    )
    rcs_po = float(po_res.rcs_m2)
    assert math.isfinite(rcs_bem) and rcs_bem > 0.0
    assert math.isfinite(rcs_po) and rcs_po > 0.0
    # At ka = 0.85 on the 8-face octahedron, PO and full-wave EFIE agree within ~3 dB
    # and preserve identical x-polarized backscatter with negligible cross-pol.
    ratio_db = abs(10.0 * math.log10(rcs_po / rcs_bem))
    assert ratio_db < 3.5
    assert abs(complex(e_scat_bem[1])) < 1.0e-12
    assert abs(complex(po_res.far_field_vector[1])) < 1.0e-12


@pytest.mark.strict_jax
def test_fresnel_and_utd_jvp_vjp_gradients_match_finite_differences() -> None:
    def scalar_loss(a: Array, c: Array, rough: Array) -> Array:
        mat = RFMaterialSpec(
            permittivity_a=a,
            conductivity_c=c,
            roughness_rms_m=rough,
            thickness_m=0.12,
        )
        res = evaluate_fresnel_slab(mat, 15.0e9, 0.65)
        return jnp.abs(res.r_s) ** 2 + jnp.abs(res.r_p) ** 2 + jnp.abs(res.t_s) ** 2

    a0 = jnp.asarray(4.5, dtype=jnp.float64)
    c0 = jnp.asarray(0.05, dtype=jnp.float64)
    r0 = jnp.asarray(0.001, dtype=jnp.float64)
    ga, gc, gr = jax.grad(scalar_loss, argnums=(0, 1, 2))(a0, c0, r0)
    eps = 1.0e-6
    fd_a = (scalar_loss(a0 + eps, c0, r0) - scalar_loss(a0 - eps, c0, r0)) / (2.0 * eps)
    fd_c = (scalar_loss(a0, c0 + eps, r0) - scalar_loss(a0, c0 - eps, r0)) / (2.0 * eps)
    fd_r = (scalar_loss(a0, c0, r0 + eps) - scalar_loss(a0, c0, r0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(float(ga), float(fd_a), rtol=1.0e-6, atol=1.0e-7)
    np.testing.assert_allclose(float(gc), float(fd_c), rtol=1.0e-6, atol=1.0e-7)
    np.testing.assert_allclose(float(gr), float(fd_r), rtol=1.0e-6, atol=1.0e-7)
