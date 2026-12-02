#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Scientific verification of differentiable acoustic ray tracing and barrier diffraction."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.acoustics import (
    AcousticMedium,
    AcousticRayTracingPlan,
    AcousticSurfaceMaterial,
    AcousticTraceStatus,
    iso9613_air_attenuation_np_m,
    trace_acoustic_impulse_response,
)
from phydrax.geometry import (
    FermatStationPlan,
    PathDiscoveryPlan,
    PathDiscoveryPolicy,
    prepare_triangle_ray_query,
    TriangleRayQueryPlan,
)


def _shoebox_mesh(lx: float, ly: float, lz: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed inward-facing shoebox room [0, lx] x [0, ly] x [0, lz]."""
    verts = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [lx, 0.0, 0.0],
            [lx, ly, 0.0],
            [0.0, ly, 0.0],
            [0.0, 0.0, lz],
            [lx, 0.0, lz],
            [lx, ly, lz],
            [0.0, ly, lz],
        ],
        dtype=np.float64,
    )
    # Inward-pointing normals for room interior.
    tris = np.asarray(
        [
            [0, 1, 2],
            [0, 2, 3],  # z = 0 floor (+z normal)
            [4, 6, 5],
            [4, 7, 6],  # z = lz ceiling (-z normal)
            [0, 5, 1],
            [0, 4, 5],  # y = 0 wall (+y normal)
            [3, 2, 6],
            [3, 6, 7],  # y = ly wall (-y normal)
            [0, 3, 7],
            [0, 7, 4],  # x = 0 wall (+x normal)
            [1, 5, 6],
            [1, 6, 2],  # x = lx wall (-x normal)
        ],
        dtype=np.int32,
    )
    return verts, tris


def test_iso9613_atmospheric_attenuation_matches_standard_values() -> None:
    alpha_1k = float(iso9613_air_attenuation_np_m(1000.0))
    alpha_4k = float(iso9613_air_attenuation_np_m(4000.0))
    # Convert Np/m to dB/km = alpha * (20 / ln 10) * 1000.
    db_per_km_1k = alpha_1k * (20.0 / math.log(10.0)) * 1000.0
    db_per_km_4k = alpha_4k * (20.0 / math.log(10.0)) * 1000.0
    # ISO 9613-1 Table 1 at 20 C, 50% RH, 1 atm: ~4.66 dB/km (1 kHz), ~32.8 dB/km (4 kHz).
    assert 4.0 < db_per_km_1k < 5.5
    assert 29.0 < db_per_km_4k < 37.0
    assert alpha_4k > alpha_1k > 0.0


def test_direct_arrival_uses_delay_once_in_pressure_and_transfer_function() -> None:
    vertices, triangles = _shoebox_mesh(3.0, 2.0, 2.0)
    plan = AcousticRayTracingPlan(
        medium=AcousticMedium(density_kg_m3=1.0, sound_speed_m_s=8.0),
        discovery_plan=PathDiscoveryPlan(
            PathDiscoveryPolicy(
                max_bounces=0,
                max_paths=1,
                num_rays=1,
                include_specular=False,
                include_diffraction=False,
            )
        ),
        reference_frequency_hz=2.0,
        sample_rate_hz=32.0,
        impulse_length=16,
        include_specular=False,
        include_diffraction=False,
    )
    result = trace_acoustic_impulse_response(
        TriangleRayQueryPlan(vertices, triangles),
        (AcousticSurfaceMaterial(),),
        np.zeros(triangles.shape[0], dtype=np.int32),
        np.asarray((1.0, 1.0, 1.0), dtype=np.float64),
        np.asarray((2.0, 1.0, 1.0), dtype=np.float64),
        plan,
    )
    gain = 1.0 / (4.0 * math.pi)
    expected = np.zeros(16, dtype=np.float64)
    expected[4] = gain
    np.testing.assert_allclose(result.impulse_response, expected, atol=1e-14)
    np.testing.assert_allclose(
        result.frequency_response(np.asarray([0.0, 2.0], dtype=np.float64)),
        [gain, 1j * gain],
        atol=1e-14,
    )


def test_shoebox_room_image_sources_eigenfrequencies_and_sabine_rt60() -> None:
    lx, ly, lz = 6.0, 5.0, 3.0
    verts, tris = _shoebox_mesh(lx, ly, lz)
    mesh = prepare_triangle_ray_query(
        TriangleRayQueryPlan(verts, tris, acceleration="bvh")
    )
    c_sound = 343.0
    alpha = 0.25
    wall = AcousticSurfaceMaterial(absorption=alpha, scattering=0.0, name="plaster")
    face_mats = np.zeros((tris.shape[0],), dtype=np.int32)

    policy = PathDiscoveryPolicy(
        max_bounces=2,
        max_paths=64,
        num_rays=512,
        include_los=True,
        include_specular=True,
        include_diffraction=False,
    )
    plan = AcousticRayTracingPlan(
        medium=AcousticMedium(density_kg_m3=1.204, sound_speed_m_s=c_sound),
        discovery_plan=PathDiscoveryPlan(policy),
        fermat_plan=FermatStationPlan(derivative_mode="implicit-fermat"),
        reference_frequency_hz=500.0,
        sample_rate_hz=8000.0,
        impulse_length=2048,
        response_mode="energy",
        include_diffraction=False,
    )
    src = jnp.asarray([1.5, 2.0, 1.2], dtype=jnp.float64)
    rcv = jnp.asarray([4.5, 3.0, 1.5], dtype=jnp.float64)
    res = trace_acoustic_impulse_response(mesh, (wall,), face_mats, src, rcv, plan)
    assert int(res.status) == int(AcousticTraceStatus.SUCCESS)
    valid = np.asarray(res.valid_mask)
    # LoS + all 6 first-order wall mirror reflections must be discovered.
    assert int(np.sum(valid)) >= 7

    # Verify exact analytical LoS and 6 first-order mirror image distances!
    s_np = np.asarray(src)
    r_np = np.asarray(rcv)
    expected_first_order = [
        float(np.linalg.norm(r_np - s_np)),  # LoS
        float(np.linalg.norm(r_np - np.array([-s_np[0], s_np[1], s_np[2]]))),  # x=0
        float(
            np.linalg.norm(r_np - np.array([2 * lx - s_np[0], s_np[1], s_np[2]]))
        ),  # x=lx
        float(np.linalg.norm(r_np - np.array([s_np[0], -s_np[1], s_np[2]]))),  # y=0
        float(
            np.linalg.norm(r_np - np.array([s_np[0], 2 * ly - s_np[1], s_np[2]]))
        ),  # y=ly
        float(np.linalg.norm(r_np - np.array([s_np[0], s_np[1], -s_np[2]]))),  # z=0
        float(
            np.linalg.norm(r_np - np.array([s_np[0], s_np[1], 2 * lz - s_np[2]]))
        ),  # z=lz
    ]
    found_lengths = np.asarray(res.path_lengths_m)[valid]
    for d_exp in expected_first_order:
        assert float(np.min(np.abs(found_lengths - d_exp))) < 1.0e-7

    # EDC starts at 0 dB and decays monotonically; RT60 is finite & physically bounded near Sabine.
    edc = np.asarray(res.energy_decay_curve_db)
    assert abs(edc[0]) < 1.0e-9
    assert np.all(np.diff(edc) <= 1.0e-12)
    volume = lx * ly * lz
    surface_area = 2.0 * (lx * ly + ly * lz + lz * lx)
    sabine_rt60 = 0.161 * volume / (alpha * surface_area)
    assert float(res.estimated_rt60_s) > 0.0
    assert float(res.estimated_rt60_s) < 2.0 * sabine_rt60

    # Coherent frequency response at axial room eigenfrequency f_100 = c / (2 * lx).
    f_axial = c_sound / (2.0 * lx)
    h_vals = res.frequency_response(
        jnp.asarray([f_axial, 1.5 * f_axial, 2.0 * f_axial], dtype=jnp.float64)
    )
    assert jnp.all(jnp.isfinite(h_vals))


def test_acoustic_barrier_insertion_loss_matches_maekawa_pierce_reference() -> None:
    """Thin rigid noise barrier blocking LoS: UTD diffraction matches Maekawa/Pierce IL."""
    # Semi-infinite vertical barrier at x = 0, y in [-20, 20], z in [-50, 2.5].
    verts = np.asarray(
        [
            [0.0, -20.0, -50.0],
            [0.0, 20.0, -50.0],
            [0.0, 20.0, 2.5],
            [0.0, -20.0, 2.5],
        ],
        dtype=np.float64,
    )
    tris = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mesh = prepare_triangle_ray_query(
        TriangleRayQueryPlan(verts, tris, acceleration="bvh")
    )
    barrier = AcousticSurfaceMaterial(absorption=0.0, name="rigid-barrier")
    face_mats = np.zeros((2,), dtype=np.int32)

    src = jnp.asarray([-4.0, 0.0, 1.0], dtype=jnp.float64)
    rcv = jnp.asarray([4.0, 0.0, 1.0], dtype=jnp.float64)
    c_sound = 343.0
    freq_hz = 1000.0
    lam = c_sound / freq_hz
    d_direct = float(jnp.linalg.norm(rcv - src))
    d_top = math.hypot(4.0, 1.5) + math.hypot(4.0, 1.5)
    fresnel_number = 2.0 * (d_top - d_direct) / lam
    # Maekawa / Kurze-Anderson empirical insertion loss reference (dB).
    arg = math.sqrt(2.0 * math.pi * fresnel_number)
    maekawa_il_db = 5.0 + 20.0 * math.log10(arg / math.tanh(arg))

    policy = PathDiscoveryPolicy(
        max_bounces=1,
        max_paths=16,
        num_rays=64,
        include_los=True,
        include_specular=False,
        include_diffraction=True,
    )
    plan = AcousticRayTracingPlan(
        medium=AcousticMedium(density_kg_m3=1.204, sound_speed_m_s=c_sound),
        discovery_plan=PathDiscoveryPlan(policy),
        fermat_plan=FermatStationPlan(derivative_mode="detached"),
        reference_frequency_hz=freq_hz,
        sample_rate_hz=8000.0,
        impulse_length=512,
        response_mode="coherent",
        diffraction_boundary="rigid",
        include_specular=False,
        include_diffraction=True,
    )
    res = trace_acoustic_impulse_response(mesh, (barrier,), face_mats, src, rcv, plan)
    assert int(res.status) == int(AcousticTraceStatus.SUCCESS)
    # Only the top diffracted edge contributes cleanly (no LoS since barrier blocks z=1).
    p_total = complex(jnp.sum(res.path_amplitudes))
    p_free = 1.0 / (4.0 * math.pi * d_direct)
    il_db = -20.0 * math.log10(abs(p_total) / p_free)
    # Pierce UTD barrier insertion loss agrees with Maekawa within ~2.5 dB.
    assert abs(il_db - maekawa_il_db) < 2.5


def test_acoustic_ray_tracing_differentiable_wrt_wall_absorption() -> None:
    verts = np.asarray(
        [[-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [5.0, 5.0, 0.0], [-5.0, 5.0, 0.0]],
        dtype=np.float64,
    )
    tris = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    mesh = prepare_triangle_ray_query(
        TriangleRayQueryPlan(verts, tris, acceleration="bvh")
    )
    face_mats = np.zeros((2,), dtype=np.int32)
    policy = PathDiscoveryPolicy(
        max_bounces=1, max_paths=8, num_rays=128, include_diffraction=False
    )
    plan = AcousticRayTracingPlan(
        discovery_plan=PathDiscoveryPlan(policy),
        fermat_plan=FermatStationPlan(derivative_mode="detached"),
        impulse_length=512,
        include_diffraction=False,
    )
    src = jnp.asarray([-2.0, 0.0, 2.0], dtype=jnp.float64)
    rcv = jnp.asarray([2.0, 0.0, 2.0], dtype=jnp.float64)
    # Pre-discover refined paths so trace_acoustic_impulse_response runs pure JAX AD.
    from phydrax.geometry import discover_wave_paths, refine_fermat_paths

    cands = discover_wave_paths(mesh, src, rcv, plan.discovery_plan)
    refined = refine_fermat_paths(cands, mesh, src, rcv, plan.fermat_plan)

    def energy_fn(alpha: Array) -> Array:
        mat = AcousticSurfaceMaterial(absorption=alpha)
        res = trace_acoustic_impulse_response(
            mesh, (mat,), face_mats, src, rcv, plan, refined_paths=refined
        )
        return jnp.sum(jnp.abs(res.path_amplitudes) ** 2)

    a0 = jnp.asarray(0.3, dtype=jnp.float64)
    grad_a = jax.grad(energy_fn)(a0)
    eps = 1.0e-6
    fd_a = (energy_fn(a0 + eps) - energy_fn(a0 - eps)) / (2.0 * eps)
    assert float(grad_a) < 0.0  # More absorption strictly reduces reflected energy.
    np.testing.assert_allclose(float(grad_a), float(fd_a), rtol=1.0e-6, atol=1.0e-8)
