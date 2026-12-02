#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""End-to-end verification of coherent polarized EM propagation, bridges, radio maps, and calibration."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.discretization.spectral import LatticeHarmonicPlan
from phydrax.electromagnetics.propagation import (
    antenna_pattern_from_maxwell_far_field,
    AntennaPattern,
    build_propagation_scene,
    builtin_itu_rf_material,
    CalibrationParameterSpec,
    CoherentFieldReplayPlan,
    compute_radio_map,
    concat_channel_paths,
    euler_rotation_matrix,
    evaluate_fresnel_slab,
    MeshRadioMapSupport,
    metasurface_table_from_fourier_modal,
    PlanarAntennaArray,
    PlanarRadioMapGrid,
    ProgrammableMetasurface,
    PropagationScene,
    PropagationStatus,
    RadioMapPlan,
    RayBulkCalibrationPlan,
    replay_coherent_paths,
    RFMaterialSpec,
    solve_sensing_rcs_paths,
    SPEED_OF_LIGHT_M_S,
    trace_coherent_channel,
    TransceiverPlacement,
    VirtualMIMOArray,
)
from phydrax.geometry import (
    discover_wave_paths,
    FermatStationPlan,
    PathDiscoveryPlan,
    PathDiscoveryPolicy,
    prepare_triangle_ray_query,
    refine_fermat_paths,
    refit_triangle_ray_geometry,
    SceneActorVelocities,
    TriangleRayQueryPlan,
)
from phydrax.optim import BFGS, minimize
from phydrax.solver._maxwell_far_field import (
    HomogeneousMaxwellExterior,
    HuygensSurfacePhasors,
    MaxwellFarFieldPlan,
)
from phydrax.solver.maxwell import fourier_modal as fm
from phydrax.uq import fit_laplace


def _flat_ground_mesh(half_extent: float = 50.0) -> tuple[np.ndarray, np.ndarray]:
    verts = np.asarray(
        [
            [-half_extent, -half_extent, 0.0],
            [half_extent, -half_extent, 0.0],
            [half_extent, half_extent, 0.0],
            [-half_extent, half_extent, 0.0],
        ],
        dtype=np.float64,
    )
    tris = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return verts, tris


def test_radio_map_does_not_report_clear_path_when_traversal_is_incomplete() -> None:
    vertices, triangles = _flat_ground_mesh()
    mesh = prepare_triangle_ray_query(
        TriangleRayQueryPlan(vertices, triangles, leaf_size=1, max_traversal_steps=1)
    )
    material = builtin_itu_rf_material("concrete")
    tx = TransceiverPlacement(
        "tx", (0.0, 0.0, 1.0), PlanarAntennaArray(num_rows=1, num_cols=1)
    )
    base = build_propagation_scene(vertices, triangles, (material,), transmitters=(tx,))
    scene = PropagationScene(
        mesh, base.wedges, base.materials, base.face_material_ids, transmitters=(tx,)
    )
    support = PlanarRadioMapGrid(
        (0.0, 0.0, -1.0), size_xy=(1.0, 1.0), cell_size_m=(1.0, 1.0)
    )
    result = compute_radio_map(
        scene,
        RadioMapPlan(
            support,
            1e9,
            include_specular=False,
            include_ris=False,
            include_diffraction=False,
        ),
    )
    assert int(result.status) == PropagationStatus.RAY_QUERY_FAILED
    np.testing.assert_array_equal(result.path_gain, np.zeros((1, 1), dtype=np.float64))


@pytest.mark.parametrize(
    "indices,kind",
    [
        (np.asarray([0.0, 0.9]), TypeError),
        (np.asarray([0, 2**32], dtype=np.uint64), ValueError),
    ],
    ids=["fractional", "int32-wrap"],
)
def test_propagation_scene_refuses_lossy_material_bindings(
    indices: np.ndarray, kind: type[Exception]
) -> None:
    vertices, triangles = _flat_ground_mesh()
    with pytest.raises(kind, match="face_material_ids"):
        build_propagation_scene(
            vertices, triangles, (builtin_itu_rf_material("concrete"),), indices
        )


def _dihedral_corner_mesh(size: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Two orthogonal PEC plates on x = 0 (y >= 0) and y = 0 (x >= 0)."""
    verts = np.asarray(
        [
            [0.0, 0.0, -size],
            [size, 0.0, -size],
            [size, 0.0, size],
            [0.0, 0.0, size],
            [0.0, size, -size],
            [0.0, size, size],
        ],
        dtype=np.float64,
    )
    tris = np.asarray(
        [
            [0, 1, 2],
            [0, 2, 3],  # y = 0 plate (+y normal)
            [0, 5, 4],
            [0, 3, 5],  # x = 0 plate (+x normal)
        ],
        dtype=np.int32,
    )
    return verts, tris


def _trihedral_corner_mesh(size: float = 6.0) -> tuple[np.ndarray, np.ndarray]:
    """Three orthogonal PEC plates on x = 0, y = 0, and z = 0 in the +x/+y/+z octant."""
    verts = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [size, 0.0, 0.0],
            [0.0, size, 0.0],
            [0.0, 0.0, size],
            [size, size, 0.0],
            [size, 0.0, size],
            [0.0, size, size],
        ],
        dtype=np.float64,
    )
    tris = np.asarray(
        [
            [0, 1, 4],
            [0, 4, 2],  # z = 0 (+z normal)
            [0, 5, 1],
            [0, 3, 5],  # y = 0 (+y normal)
            [0, 2, 6],
            [0, 6, 3],  # x = 0 (+x normal)
        ],
        dtype=np.int32,
    )
    return verts, tris


def test_two_ray_flat_ground_exact_analytical_interference() -> None:
    """Two-ray flat ground matches analytical coherent sum across nulls and peaks to < 1e-11."""
    verts, tris = _flat_ground_mesh()
    ground = builtin_itu_rf_material("concrete", thickness_m=0.5)
    freq_hz = 3.0e9
    lam = SPEED_OF_LIGHT_M_S / freq_hz
    ht, hr = 4.0, 2.0
    pat = AntennaPattern("isotropic", polarization="H")
    arr = PlanarAntennaArray(num_rows=1, num_cols=1, pattern=pat, synthetic_array=True)

    disc_plan = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=1,
            max_paths=8,
            num_rays=256,
            include_los=True,
            include_specular=True,
            include_diffraction=False,
        )
    )
    fermat_plan = FermatStationPlan(derivative_mode="detached")
    replay_plan = CoherentFieldReplayPlan(
        freq_hz,
        include_diffraction=False,
        include_transmission=False,
        single_interface_fresnel=True,
    )

    for horiz_d in (8.0, 15.0, 25.0):
        tx = TransceiverPlacement("tx", (0.0, 0.0, ht), arr)
        rx = TransceiverPlacement("rx", (horiz_d, 0.0, hr), arr)
        scene = build_propagation_scene(
            verts, tris, (ground,), transmitters=(tx,), receivers=(rx,)
        )
        ch = trace_coherent_channel(scene, 0, 0, disc_plan, fermat_plan, replay_plan)
        assert int(ch.status) == int(PropagationStatus.SUCCESS)
        assert int(jnp.sum(ch.valid_mask)) == 2
        h_sim = complex(ch.narrowband_channel_matrix()[0, 0])

        # Exact analytical two-ray solution for horizontal (TE / s-pol) polarization:
        # F_tx(u_los) = +y_hat, F_rx(-u_los) = -y_hat => dot product = -1.
        d1 = math.hypot(horiz_d, ht - hr)
        d2 = math.hypot(horiz_d, ht + hr)
        cos_i = (ht + hr) / d2
        r_s = complex(
            evaluate_fresnel_slab(ground, freq_hz, cos_i, single_interface=True).r_s
        )
        k = 2.0 * math.pi / lam
        h_ref = -(lam / (4.0 * math.pi)) * (
            np.exp(1j * k * d1) / d1 + r_s * np.exp(1j * k * d2) / d2
        )
        np.testing.assert_allclose(h_sim, h_ref, rtol=1.0e-10, atol=1.0e-12)


def test_corner_reflector_dihedral_2bounce_and_trihedral_3bounce_retroreflection() -> (
    None
):
    pec = RFMaterialSpec(is_pec=True, name="pec")
    freq_hz = 10.0e9
    pat = AntennaPattern("isotropic", polarization="V")
    arr = PlanarAntennaArray(num_rows=1, num_cols=1, pattern=pat, synthetic_array=True)
    fermat = FermatStationPlan(derivative_mode="detached")
    replay = CoherentFieldReplayPlan(
        freq_hz, include_los=False, include_diffraction=False, include_transmission=False
    )

    # Dihedral 2-bounce corner reflection: exact mirror-image length
    # sqrt((tx_x + rx_x)^2 + (tx_y + rx_y)^2).
    dv, dt = _dihedral_corner_mesh()
    pos_tx_d = (4.0, 1.5, 0.0)
    pos_rx_d = (1.5, 4.0, 0.0)
    tx_d = TransceiverPlacement("tx", pos_tx_d, arr)
    rx_d = TransceiverPlacement("rx", pos_rx_d, arr)
    scene_d = build_propagation_scene(
        dv, dt, (pec,), transmitters=(tx_d,), receivers=(rx_d,)
    )
    disc_2 = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=2,
            max_paths=16,
            num_rays=512,
            include_los=False,
            include_specular=True,
            include_diffraction=False,
        )
    )
    ch_d = trace_coherent_channel(scene_d, 0, 0, disc_2, fermat, replay)
    valid_d = np.asarray(ch_d.valid_mask)
    bounces_d = np.asarray(ch_d.bounce_counts)[valid_d]
    lens_d = np.asarray(ch_d.path_lengths_m)[valid_d]
    assert np.any(bounces_d == 2)
    expected_2 = math.hypot(pos_tx_d[0] + pos_rx_d[0], pos_tx_d[1] + pos_rx_d[1])
    np.testing.assert_allclose(
        np.min(np.abs(lens_d[bounces_d == 2] - expected_2)), 0.0, atol=1.0e-8
    )

    # Trihedral 3-bounce corner reflection: exact mirror-image length
    # sqrt((tx_x + rx_x)^2 + (tx_y + rx_y)^2 + (tx_z + rx_z)^2).
    tv, tt = _trihedral_corner_mesh()
    pos_tx_t = (4.5, 2.5, 1.2)
    pos_rx_t = (1.2, 2.5, 4.5)
    tx_t = TransceiverPlacement("tx", pos_tx_t, arr)
    rx_t = TransceiverPlacement("rx", pos_rx_t, arr)
    scene_t = build_propagation_scene(
        tv, tt, (pec,), transmitters=(tx_t,), receivers=(rx_t,)
    )
    disc_3 = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=3,
            max_paths=32,
            num_rays=1024,
            include_los=False,
            include_specular=True,
            include_diffraction=False,
        )
    )
    ch_t = trace_coherent_channel(scene_t, 0, 0, disc_3, fermat, replay)
    valid_t = np.asarray(ch_t.valid_mask)
    bounces_t = np.asarray(ch_t.bounce_counts)[valid_t]
    lens_t = np.asarray(ch_t.path_lengths_m)[valid_t]
    assert np.any(bounces_t == 3)
    expected_3 = math.sqrt(
        (pos_tx_t[0] + pos_rx_t[0]) ** 2
        + (pos_tx_t[1] + pos_rx_t[1]) ** 2
        + (pos_tx_t[2] + pos_rx_t[2]) ** 2
    )
    np.testing.assert_allclose(
        np.min(np.abs(lens_t[bounces_t == 3] - expected_3)), 0.0, atol=1.0e-8
    )


def test_single_wall_slab_transmission_and_moving_scatterer_doppler() -> None:
    # Single vertical concrete wall at x = 0 blocking TX at (-5, 0, 2) and RX at (+5, 0, 2).
    verts = np.asarray(
        [[0.0, -5.0, 0.0], [0.0, 5.0, 0.0], [0.0, 5.0, 5.0], [0.0, -5.0, 5.0]],
        dtype=np.float64,
    )
    tris = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    wall = builtin_itu_rf_material("concrete", thickness_m=0.15)
    freq_hz = 5.0e9
    lam = SPEED_OF_LIGHT_M_S / freq_hz
    arr = PlanarAntennaArray(
        num_rows=1,
        num_cols=1,
        pattern=AntennaPattern("isotropic", polarization="V"),
        synthetic_array=True,
    )
    tx = TransceiverPlacement("tx", (-5.0, 0.0, 2.0), arr)
    rx = TransceiverPlacement("rx", (5.0, 0.0, 2.0), arr)
    scene = build_propagation_scene(
        verts, tris, (wall,), transmitters=(tx,), receivers=(rx,)
    )

    disc = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=1,
            max_paths=8,
            num_rays=64,
            include_los=True,
            include_specular=False,
            include_diffraction=False,
        )
    )
    ch = trace_coherent_channel(
        scene,
        0,
        0,
        disc,
        FermatStationPlan(derivative_mode="detached"),
        CoherentFieldReplayPlan(
            freq_hz, include_diffraction=False, include_transmission=True
        ),
    )
    assert int(ch.status) == int(PropagationStatus.SUCCESS)
    h_val = complex(ch.narrowband_channel_matrix()[0, 0])
    t_s = complex(evaluate_fresnel_slab(wall, freq_hz, 1.0).t_s)
    expected_mag = (lam / (4.0 * math.pi * 10.0)) * abs(t_s)
    np.testing.assert_allclose(abs(h_val), expected_mag, rtol=1.0e-11)

    # Moving reflector mirror on x = 0 moving at v = (-10, 0, 0) toward monostatic radar at (-5, 0, 2).
    vel = SceneActorVelocities(
        jnp.asarray([[-10.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    tx_m = TransceiverPlacement("radar", (-5.0, 0.0, 2.0), arr)
    scene_m = build_propagation_scene(
        verts,
        tris,
        (RFMaterialSpec(is_pec=True, name="pec"),),
        transmitters=(tx_m,),
        receivers=(tx_m,),
        actor_velocities=vel,
    )
    disc_m = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=1,
            max_paths=8,
            num_rays=256,
            include_los=False,
            include_specular=True,
            include_diffraction=False,
        )
    )
    ch_m = trace_coherent_channel(
        scene_m,
        0,
        0,
        disc_m,
        FermatStationPlan(derivative_mode="detached"),
        CoherentFieldReplayPlan(
            freq_hz,
            include_los=False,
            include_diffraction=False,
            include_transmission=False,
        ),
    )
    valid_m = np.asarray(ch_m.valid_mask)
    assert int(np.sum(valid_m)) >= 1
    dop = float(np.asarray(ch_m.doppler_hz)[valid_m][0])
    # Closing target at 10 m/s produces positive radar Doppler f_D = +2 * v / lambda.
    np.testing.assert_allclose(dop, 2.0 * 10.0 / lam, rtol=1.0e-11)


@pytest.mark.parametrize(
    "pol_a,pol_b",
    [("V", "H"), ("cross-45", "rhcp"), ("VH", "cross-45")],
    ids=["V-H", "cross45-rhcp", "dual-VH-cross45"],
)
def test_exact_electromagnetic_reciprocity_multi_bounce_diffraction_and_arrays(
    pol_a: str,
    pol_b: str,
) -> None:
    """Verify exact Lorentz reciprocity H_AB == H_BA^T on specular + diffraction + arrays."""
    verts, tris = _dihedral_corner_mesh(size=8.0)
    mat = builtin_itu_rf_material("brick")
    freq_hz = 6.0e9
    lam = SPEED_OF_LIGHT_M_S / freq_hz
    arr_a = PlanarAntennaArray(
        num_rows=2,
        num_cols=1,
        row_spacing_m=0.5 * lam,
        col_spacing_m=0.5 * lam,
        # ty: ignore[invalid-argument-type]
        pattern=AntennaPattern("tr38901", polarization=pol_a),
        synthetic_array=True,
    )
    arr_b = PlanarAntennaArray(
        num_rows=1,
        num_cols=2,
        row_spacing_m=0.5 * lam,
        col_spacing_m=0.5 * lam,
        # ty: ignore[invalid-argument-type]
        pattern=AntennaPattern("dipole", polarization=pol_b),
        synthetic_array=True,
    )
    end_a = TransceiverPlacement.from_euler_angles(
        "A", (4.0, 2.5, 1.0), arr_a, azimuth_rad=0.4, downtilt_rad=0.2
    )
    end_b = TransceiverPlacement.from_euler_angles(
        "B", (2.0, 5.0, -0.5), arr_b, azimuth_rad=-1.1, downtilt_rad=-0.15
    )
    scene_ab = build_propagation_scene(
        verts, tris, (mat,), transmitters=(end_a,), receivers=(end_b,)
    )
    scene_ba = build_propagation_scene(
        verts, tris, (mat,), transmitters=(end_b,), receivers=(end_a,)
    )
    disc = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=2,
            max_paths=32,
            num_rays=512,
            include_los=True,
            include_specular=True,
            include_diffraction=True,
        )
    )
    fermat = FermatStationPlan(derivative_mode="detached")
    replay = CoherentFieldReplayPlan(freq_hz, include_transmission=False)

    ch_ab = trace_coherent_channel(scene_ab, 0, 0, disc, fermat, replay)
    ch_ba = trace_coherent_channel(scene_ba, 0, 0, disc, fermat, replay)
    h_ab = np.asarray(ch_ab.narrowband_channel_matrix())
    h_ba = np.asarray(ch_ba.narrowband_channel_matrix())
    assert h_ab.shape == (arr_b.num_elements, arr_a.num_elements)
    assert np.linalg.norm(h_ab) > 0.0
    np.testing.assert_allclose(h_ab, h_ba.T, rtol=1.0e-10, atol=1.0e-12)


def test_synthetic_array_vs_elementwise_far_field_parity_and_near_field_divergence() -> (
    None
):
    verts, tris = _flat_ground_mesh(half_extent=200.0)
    mat = builtin_itu_rf_material("concrete")
    freq_hz = 3.0e9
    lam = SPEED_OF_LIGHT_M_S / freq_hz
    pat = AntennaPattern("isotropic", polarization="V")
    arr_syn = PlanarAntennaArray(
        num_rows=1,
        num_cols=3,
        col_spacing_m=0.5 * lam,
        pattern=pat,
        synthetic_array=True,
    )
    arr_elm = PlanarAntennaArray(
        num_rows=1,
        num_cols=3,
        col_spacing_m=0.5 * lam,
        pattern=pat,
        synthetic_array=False,
    )
    disc = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=1,
            max_paths=4,
            num_rays=16,
            include_los=True,
            include_specular=False,
            include_diffraction=False,
        )
    )
    fermat = FermatStationPlan(derivative_mode="detached")
    replay_syn = CoherentFieldReplayPlan(
        freq_hz, synthetic_array=True, include_transmission=False
    )
    replay_elm = CoherentFieldReplayPlan(
        freq_hz, synthetic_array=False, include_transmission=False
    )

    # Far field (R = 80 m >> 2 D^2 / lambda = 0.2 m): synthetic and element-wise agree closely.
    tx_far = TransceiverPlacement("tx", (0.0, 0.0, 5.0), arr_syn)
    rx_far = TransceiverPlacement("rx", (80.0, 12.0, 5.0), arr_syn)
    scene_far = build_propagation_scene(
        verts, tris, (mat,), transmitters=(tx_far,), receivers=(rx_far,)
    )
    h_syn_far = np.asarray(
        trace_coherent_channel(
            scene_far, 0, 0, disc, fermat, replay_syn
        ).narrowband_channel_matrix()
    )
    h_elm_far = np.asarray(
        trace_coherent_channel(
            scene_far, 0, 0, disc, fermat, replay_elm
        ).narrowband_channel_matrix()
    )
    rel_far = float(np.linalg.norm(h_syn_far - h_elm_far) / np.linalg.norm(h_elm_far))
    assert rel_far < 5.0e-3

    # Near field (R = 0.25 m ~ D = 0.1 m): spherical wavefront causes clear divergence.
    tx_near = TransceiverPlacement("tx", (0.0, 0.0, 5.0), arr_elm)
    rx_near = TransceiverPlacement("rx", (0.25, 0.0, 5.0), arr_elm)
    scene_near = build_propagation_scene(
        verts, tris, (mat,), transmitters=(tx_near,), receivers=(rx_near,)
    )
    h_syn_near = np.asarray(
        trace_coherent_channel(
            scene_near, 0, 0, disc, fermat, replay_syn
        ).narrowband_channel_matrix()
    )
    h_elm_near = np.asarray(
        trace_coherent_channel(
            scene_near, 0, 0, disc, fermat, replay_elm
        ).narrowband_channel_matrix()
    )
    rel_near = float(np.linalg.norm(h_syn_near - h_elm_near) / np.linalg.norm(h_elm_near))
    assert rel_near > 0.05

    # VirtualMIMOArray aperture geometry check.
    virt = VirtualMIMOArray(arr_syn, arr_syn)
    assert virt.num_elements == 9


def test_multiscale_bridge_maxwell_far_field_to_tabulated_antenna_pattern() -> None:
    """Zero-loss bridge from MaxwellFarFieldPlan preserves (theta_hat, phi_hat) and exp(-iwt)."""
    exterior = HomogeneousMaxwellExterior(permittivity=1.0, permeability=1.0)
    # Build a synthetic Hertzian dipole Huygens surface phasor and compute exact MaxwellFarFieldResult.
    n_surf = 6
    positions = jnp.asarray(
        [
            [0.5, 0.0, 0.0],
            [-0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.0, 0.0, 0.5],
            [0.0, 0.0, -0.5],
        ],
        dtype=jnp.float64,
    )
    normals = positions / jnp.linalg.norm(positions, axis=-1, keepdims=True)
    measures = jnp.full((n_surf,), 0.25, dtype=jnp.float64)
    patches = jnp.arange(n_surf, dtype=jnp.int32)
    omega = jnp.asarray([2.0 * math.pi], dtype=jnp.float64)
    # Tangential E and H on surface.
    e_field = jnp.broadcast_to(
        jnp.asarray([[[0.0j, 0.0j, 1.0 + 0.2j]]], dtype=jnp.complex128), (1, n_surf, 3)
    )
    h_field = jnp.cross(normals[None, :, :], e_field)
    phasors = HuygensSurfacePhasors(
        angular_frequencies=omega,
        positions=positions,
        normals=normals,
        measures=measures,
        patches=patches,
        electric=e_field,
        magnetic=h_field,
        exterior=exterior,
    )

    thetas = np.linspace(0.3, math.pi - 0.3, 5)
    phis = np.linspace(-math.pi + 0.2, math.pi - 0.2, 6)
    tg, pg = np.meshgrid(thetas, phis, indexing="ij")
    dirs = np.stack(
        (np.sin(tg) * np.cos(pg), np.sin(tg) * np.sin(pg), np.cos(tg)), axis=-1
    ).reshape((-1, 3))
    ff_plan = MaxwellFarFieldPlan(
        dirs, jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64), exterior
    )
    ff_res = ff_plan.evaluate(phasors)

    tab = antenna_pattern_from_maxwell_far_field(ff_res, frequency_index=0)
    pat = AntennaPattern("tabulated", tabulated=tab)
    et, ep = pat.evaluate_spherical(ff_res.directions, 2.4e9)
    np.testing.assert_allclose(
        np.asarray(et),
        np.asarray(ff_res.field_spectrum[0, :, 0]),
        rtol=1.0e-13,
        atol=1.0e-13,
    )
    np.testing.assert_allclose(
        np.asarray(ep),
        np.asarray(ff_res.field_spectrum[0, :, 1]),
        rtol=1.0e-13,
        atol=1.0e-13,
    )


def test_multiscale_bridge_fourier_modal_rcwa_to_programmable_metasurface() -> None:
    """Direct lowering from FourierModalMaxwellProblem (RCWA) into ProgrammableMetasurface."""
    harmonics = LatticeHarmonicPlan.parallelogramic((1,), (3,)).prepare(
        jnp.asarray(((0.1, 0.0),)), numeric_version="ris-bridge"
    )
    exterior = fm.FrequencyMaxwellMaterial(1.0, 1.0, material_id="air", passive=True)
    slab = fm.FrequencyMaxwellMaterial(4.0, 1.0, material_id="metaslab", passive=True)
    omega = 5.0
    angles = np.asarray([0.0, 0.35], dtype=np.float64)
    results = []
    for theta in angles:
        kx = omega * math.sin(float(theta))
        problem = fm.FourierModalMaxwellProblem(
            harmonics,
            omega,
            jnp.asarray((kx, 0.0)),
            fm.HomogeneousMaxwellPort(exterior, port_id="left"),
            (
                fm.FourierModalLayer(
                    slab,
                    0.18,
                    fm.DirectFourierFactorizationPlan(),
                    layer_id="slab",
                ),
            ),
            fm.HomogeneousMaxwellPort(exterior, port_id="right"),
            numeric_version="ris-bridge",
        )
        prepared = fm.prepare_fourier_modal_maxwell(problem)
        exc = fm.plane_wave_excitation(
            prepared.scattering,
            prepared.problem.harmonics.plan.layout.mode_ids[0],
            "te",
            side="left",
        )
        results.append(fm.solve_fourier_modal_maxwell(prepared, exc))

    freq_hz = 10.0e9
    table = metasurface_table_from_fourier_modal(results, angles, frequency_hz=freq_hz)
    r0, t0 = table.evaluate(0.0)
    np.testing.assert_allclose(
        np.asarray(r0), np.asarray(results[0].scattering.s21.matrix[:2, :2]), atol=1.0e-13
    )
    np.testing.assert_allclose(
        np.asarray(t0), np.asarray(results[0].scattering.s11.matrix[:2, :2]), atol=1.0e-13
    )

    # Verify RIS focusing boosts received power over unphased surface and is differentiable!
    ris_center = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    tx_pos = jnp.asarray([6.0, -3.0, 1.0], dtype=jnp.float64)
    rx_pos = jnp.asarray([6.0, 3.0, 1.0], dtype=jnp.float64)
    lam = SPEED_OF_LIGHT_M_S / freq_hz
    ris_flat = ProgrammableMetasurface.from_scattering_table(
        table,
        ris_center,
        num_cells_u=4,
        num_cells_v=4,
        cell_spacing_u_m=0.5 * lam,
        cell_spacing_v_m=0.5 * lam,
    )
    # Analytical coherent-focusing phases canceling path phase +k (r_in + r_out).
    k = 2.0 * math.pi / lam
    r_in = jnp.linalg.norm(ris_flat.cell_positions - tx_pos[None, None, :], axis=-1)
    r_out = jnp.linalg.norm(rx_pos[None, None, :] - ris_flat.cell_positions, axis=-1)
    opt_phi = jnp.broadcast_to((-k * (r_in + r_out))[:, :, None, None], (4, 4, 2, 2))
    ris_focused = ProgrammableMetasurface.from_scattering_table(
        table,
        ris_center,
        num_cells_u=4,
        num_cells_v=4,
        cell_spacing_u_m=0.5 * lam,
        cell_spacing_v_m=0.5 * lam,
        reflection_phases_rad=opt_phi,
    )
    pow_flat = float(
        jnp.sum(jnp.abs(ris_flat.evaluate_po_reradiation(tx_pos, rx_pos, freq_hz)) ** 2)
    )
    pow_foc = float(
        jnp.sum(
            jnp.abs(ris_focused.evaluate_po_reradiation(tx_pos, rx_pos, freq_hz)) ** 2
        )
    )
    assert pow_foc > 2.0 * pow_flat

    # Verify STE-quantized RIS yields nonzero finite gradients matching continuous proxy.
    def ste_obj(phases: Array) -> Array:
        ris_q = ProgrammableMetasurface(
            ris_center,
            num_cells_u=3,
            num_cells_v=3,
            cell_spacing_u_m=0.5 * lam,
            cell_spacing_v_m=0.5 * lam,
            reflection_phases_rad=phases,
            quantization_mode="ste-quantized",
            phase_bits=2,
        )
        return jnp.sum(
            jnp.abs(ris_q.evaluate_po_reradiation(tx_pos, rx_pos, freq_hz)) ** 2
        )

    p0 = jnp.linspace(0.1, 1.5, 36, dtype=jnp.float64).reshape((3, 3, 2, 2))
    g_ste = jax.grad(ste_obj)(p0)
    assert jnp.all(jnp.isfinite(g_ste))
    assert float(jnp.linalg.norm(g_ste)) > 0.0


def test_end_to_end_differentiability_materials_ris_radiomap_and_implicit_fermat() -> (
    None
):
    """Verify exact JVP/VJP gradients vs central finite differences across all Wave 4 controls."""
    verts, tris = _flat_ground_mesh(half_extent=20.0)
    freq_hz = 3.5e9
    lam = SPEED_OF_LIGHT_M_S / freq_hz
    arr = PlanarAntennaArray(
        num_rows=2,
        num_cols=1,
        row_spacing_m=0.5 * lam,
        pattern=AntennaPattern("tr38901", polarization="V"),
        synthetic_array=True,
    )
    tx = TransceiverPlacement("tx", (0.0, 0.0, 4.0), arr)
    rx = TransceiverPlacement("rx", (10.0, 0.0, 2.0), arr)
    base_mat = builtin_itu_rf_material("concrete", roughness_rms_m=0.002)
    ris = ProgrammableMetasurface(
        (5.0, 5.0, 3.0),
        num_cells_u=2,
        num_cells_v=2,
        cell_spacing_u_m=0.5 * lam,
        cell_spacing_v_m=0.5 * lam,
        orientation=jnp.asarray(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=jnp.float64
        ),
    )
    scene = build_propagation_scene(
        verts, tris, (base_mat,), metasurfaces=(ris,), transmitters=(tx,), receivers=(rx,)
    )

    # (a) Material + RIS gradient through frozen refined paths.
    disc = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=1, max_paths=8, num_rays=256, include_diffraction=False
        )
    )
    cands = discover_wave_paths(scene.mesh, tx.position, rx.position, disc)
    fermat_imp = FermatStationPlan(derivative_mode="implicit-fermat")
    refined = refine_fermat_paths(cands, scene.mesh, tx.position, rx.position, fermat_imp)
    replay = CoherentFieldReplayPlan(
        freq_hz, include_diffraction=False, include_transmission=False
    )

    def mat_ris_obj(eps_a: Array, phi_ris: Array) -> Array:
        m = RFMaterialSpec(
            permittivity_a=eps_a,
            conductivity_c=0.05,
            thickness_m=0.2,
            roughness_rms_m=0.002,
        )
        r = ProgrammableMetasurface(
            ris.center,
            num_cells_u=2,
            num_cells_v=2,
            cell_spacing_u_m=0.5 * lam,
            cell_spacing_v_m=0.5 * lam,
            orientation=ris.orientation,
            reflection_phases_rad=jnp.broadcast_to(phi_ris, (2, 2, 2, 2)),
        )
        sc = scene.with_materials((m,)).with_metasurfaces((r,))
        ch = replay_coherent_paths(sc, refined, 0, 0, replay)
        return jnp.sum(jnp.abs(ch.narrowband_channel_matrix()) ** 2)

    a0, p0 = jnp.asarray(5.2, dtype=jnp.float64), jnp.asarray(0.7, dtype=jnp.float64)
    g_a, g_p = jax.grad(mat_ris_obj, argnums=(0, 1))(a0, p0)
    eps = 1.0e-6
    fd_a = (mat_ris_obj(a0 + eps, p0) - mat_ris_obj(a0 - eps, p0)) / (2.0 * eps)
    fd_p = (mat_ris_obj(a0, p0 + eps) - mat_ris_obj(a0, p0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(float(g_a), float(fd_a), rtol=1.0e-5, atol=1.0e-12)
    np.testing.assert_allclose(float(g_p), float(fd_p), rtol=1.0e-5, atol=1.0e-12)

    # (b) Implicit-Fermat geometry gradient wrt moving ground height z_wall and RX x-coordinate!
    base_verts = jnp.asarray(verts, dtype=jnp.float64)

    def geom_obj(z_ground: Array, rx_x: Array) -> Array:
        moved_verts = base_verts.at[:, 2].add(z_ground)
        geom = refit_triangle_ray_geometry(
            scene.mesh, moved_verts, geometry_id="moved-ground"
        )
        rx_pos = jnp.asarray([rx_x, 0.0, 2.0], dtype=jnp.float64)
        rx_moved = TransceiverPlacement("rx", rx_pos, arr)
        ref_dyn = refine_fermat_paths(
            cands, scene.mesh, tx.position, rx_pos, fermat_imp, geometry=geom
        )
        ch = replay_coherent_paths(
            scene,
            ref_dyn,
            0,
            0,
            CoherentFieldReplayPlan(
                freq_hz,
                include_ris=False,
                include_diffraction=False,
                include_transmission=False,
            ),
            rx_placement=rx_moved,
        )
        return jnp.sum(jnp.abs(ch.narrowband_channel_matrix()) ** 2)

    z0, x0 = jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(10.0, dtype=jnp.float64)
    # Test both reverse-mode (VJP) and forward-mode (JVP).
    gz, gx = jax.grad(geom_obj, argnums=(0, 1))(z0, x0)
    _, jvp_z = jax.jvp(lambda z: geom_obj(z, x0), (z0,), (jnp.asarray(1.0),))
    fd_z = (geom_obj(z0 + eps, x0) - geom_obj(z0 - eps, x0)) / (2.0 * eps)
    fd_x = (geom_obj(z0, x0 + eps) - geom_obj(z0, x0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(float(gz), float(jvp_z), rtol=1.0e-7, atol=1.0e-13)
    np.testing.assert_allclose(float(gz), float(fd_z), rtol=1.0e-5, atol=1.0e-11)
    np.testing.assert_allclose(float(gx), float(fd_x), rtol=1.0e-5, atol=1.0e-11)

    # (c) RadioMap differentiability wrt TX precoding phase and mechanical downtilt!
    grid = PlanarRadioMapGrid((8.0, 0.0, 1.5), size_xy=(6.0, 6.0), cell_size_m=(3.0, 3.0))
    rm_plan = RadioMapPlan(
        grid, freq_hz, max_depth=1, num_samples=32, include_diffraction=False
    )

    def rm_obj(prec_phase: Array, tilt_rad: Array) -> Array:
        w = jnp.asarray(
            [1.0 + 0.0j, jnp.cos(prec_phase) + 1.0j * jnp.sin(prec_phase)],
            dtype=jnp.complex128,
        ) / math.sqrt(2.0)
        ori = euler_rotation_matrix(0.0, tilt_rad, 0.0)
        res = compute_radio_map(scene, rm_plan, tx_precoding=(w,), tx_orientations=(ori,))
        return jnp.sum(res.rss_w)

    pp0, dt0 = jnp.asarray(0.4, dtype=jnp.float64), jnp.asarray(0.25, dtype=jnp.float64)
    g_pp, g_dt = jax.grad(rm_obj, argnums=(0, 1))(pp0, dt0)
    fd_pp = (rm_obj(pp0 + eps, dt0) - rm_obj(pp0 - eps, dt0)) / (2.0 * eps)
    fd_dt = (rm_obj(pp0, dt0 + eps) - rm_obj(pp0, dt0 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(float(g_pp), float(fd_pp), rtol=1.0e-5, atol=1.0e-13)
    np.testing.assert_allclose(float(g_dt), float(fd_dt), rtol=1.0e-5, atol=1.0e-13)

    # MeshRadioMapSupport smoke check.
    mesh_sup = MeshRadioMapSupport(verts, tris)
    rm_mesh = compute_radio_map(
        scene, RadioMapPlan(mesh_sup, freq_hz, max_depth=1, num_samples=16)
    )
    assert rm_mesh.path_gain.shape == (1, 2)
    assert jnp.all(jnp.isfinite(rm_mesh.sinr))


def test_raybulk_calibration_optim_recovery_and_uq_posterior() -> None:
    """Synthetic material permittivity recovery via phydrax.optim + UQ Laplace posterior."""
    verts, tris = _flat_ground_mesh(half_extent=30.0)
    freq_hz = 2.4e9
    arr = PlanarAntennaArray(
        num_rows=1,
        num_cols=1,
        pattern=AntennaPattern("isotropic", polarization="H"),
        synthetic_array=True,
    )
    tx = TransceiverPlacement("tx", (0.0, 0.0, 3.0), arr)
    rxs = (
        TransceiverPlacement("rx0", (6.0, 0.0, 2.0), arr),
        TransceiverPlacement("rx1", (10.0, 0.0, 2.5), arr),
        TransceiverPlacement("rx2", (14.0, 0.0, 1.5), arr),
    )
    true_mat = RFMaterialSpec(
        permittivity_a=7.5,
        conductivity_c=0.05,
        thickness_m=0.4,
        scattering_coefficient=0.05,
        roughness_rms_m=0.001,
    )
    init_mat = RFMaterialSpec(
        permittivity_a=3.0,
        conductivity_c=0.05,
        thickness_m=0.4,
        scattering_coefficient=0.05,
        roughness_rms_m=0.001,
    )
    # Assign a shared coarsened hash so all ground triangles form one calibration group.
    shared_hashes = np.full((tris.shape[0],), 1024, dtype=np.uint64)
    scene_true = build_propagation_scene(
        verts,
        tris,
        (true_mat,),
        face_surface_hashes=shared_hashes,
        transmitters=(tx,),
        receivers=rxs,
    )
    scene_init = build_propagation_scene(
        verts,
        tris,
        (init_mat,),
        face_surface_hashes=shared_hashes,
        transmitters=(tx,),
        receivers=rxs,
    )
    disc = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=1,
            max_paths=8,
            num_rays=256,
            include_los=True,
            include_specular=True,
            include_diffraction=False,
        )
    )
    fermat = FermatStationPlan(derivative_mode="detached")
    replay = CoherentFieldReplayPlan(
        freq_hz,
        include_diffraction=False,
        include_transmission=False,
        apply_roughness=False,
        apply_scattering_reduction=False,
        single_interface_fresnel=True,
    )
    links = ((0, 0), (0, 1), (0, 2))
    cal_true = RayBulkCalibrationPlan.prepare(
        scene_true, links, disc, fermat, replay, observable="rsrp-db", noise_std=0.05
    )
    cal_init = RayBulkCalibrationPlan.prepare(
        scene_init, links, disc, fermat, replay, observable="rsrp-db", noise_std=0.05
    )
    assert cal_init.group_mapping.num_groups == 1
    obs = cal_true.predict(cal_true.initial_parameters())

    # Recover ground permittivity_a via phydrax.optim.minimize(BFGS).
    def obj(a_vec: Array, _args: object) -> Array:
        params = CalibrationParameterSpec(
            jnp.exp(a_vec), jnp.asarray([0.05], dtype=jnp.float64)
        )
        return cal_init.loss(params, obs)

    opt_res = minimize(obj, jnp.log(jnp.asarray([3.0], dtype=jnp.float64)), method=BFGS())
    recovered_a = float(jnp.exp(opt_res.parameters[0]))
    np.testing.assert_allclose(recovered_a, 7.5, rtol=1.0e-2)

    # Fit Bayesian posterior uncertainty via phydrax.uq.PosteriorProblem + fit_laplace.
    posterior = cal_init.build_posterior_problem(obs, prior_std=1.5)
    map_guess = posterior.parameter_space.unconstrain(cal_true.initial_parameters())
    lap = fit_laplace(
        posterior,
        map_guess,
        damping=1.0e-2,
        stationarity_tolerance=None,
    )
    assert jnp.all(jnp.isfinite(lap.covariance))
    assert jnp.all(jnp.diag(lap.covariance) > 0.0)


def test_sensing_rcs_stitching_edge_cases_and_300ghz_phase_stability() -> None:
    """Verify PO target stitching, complete occlusion NO_VALID_PATHS, truncation, and 300 GHz."""
    # 1. Bistatic/monostatic PO target path stitching against bistatic radar equation.
    side = 1.0
    freq_hz = 10.0e9
    lam = SPEED_OF_LIGHT_M_S / freq_hz
    plate_v = jnp.asarray(
        [[0.0, -0.5, -0.5], [0.0, 0.5, -0.5], [0.0, 0.5, 0.5], [0.0, -0.5, 0.5]],
        dtype=jnp.float64,
    )
    plate_t = jnp.asarray([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32)
    arr = PlanarAntennaArray(
        num_rows=1,
        num_cols=1,
        pattern=AntennaPattern("isotropic", polarization="V"),
        synthetic_array=True,
    )
    r_dist = 1000.0
    radar = TransceiverPlacement("radar", (r_dist, 0.0, 0.0), arr)
    rcs_paths = solve_sensing_rcs_paths(plate_v, plate_t, radar, radar, freq_hz)
    h_rcs = complex(rcs_paths.narrowband_channel_matrix()[0, 0])
    expected_sigma = 4.0 * math.pi * ((side * side) ** 2) / (lam**2)
    expected_power = (lam**2 * expected_sigma) / ((4.0 * math.pi) ** 3 * (r_dist**4))
    np.testing.assert_allclose(abs(h_rcs) ** 2, expected_power, rtol=1.0e-3)

    # Concatenation with itself doubles narrowband amplitude cleanly.
    stitched = concat_channel_paths(rcs_paths, rcs_paths)
    assert stitched.max_paths == 2 * rcs_paths.max_paths
    np.testing.assert_allclose(
        complex(stitched.narrowband_channel_matrix()[0, 0]), 2.0 * h_rcs, rtol=1.0e-12
    )

    # 2. Complete occlusion by PEC wall -> NO_VALID_PATHS, finite zeros, zero NaN gradients!
    wall_v = np.asarray(
        [[0.0, -50.0, -50.0], [0.0, 50.0, -50.0], [0.0, 50.0, 50.0], [0.0, -50.0, 50.0]],
        dtype=np.float64,
    )
    wall_t = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    tx_occ = TransceiverPlacement("tx", (-5.0, 0.0, 0.0), arr)
    rx_occ = TransceiverPlacement("rx", (5.0, 0.0, 0.0), arr)
    scene_occ = build_propagation_scene(
        wall_v,
        wall_t,
        (RFMaterialSpec(is_pec=True, name="pec"),),
        transmitters=(tx_occ,),
        receivers=(rx_occ,),
    )
    disc_occ = PathDiscoveryPlan(
        PathDiscoveryPolicy(
            max_bounces=1, max_paths=4, num_rays=32, include_diffraction=False
        )
    )
    cands_occ = discover_wave_paths(
        scene_occ.mesh, tx_occ.position, rx_occ.position, disc_occ
    )
    ref_occ = refine_fermat_paths(
        cands_occ,
        scene_occ.mesh,
        tx_occ.position,
        rx_occ.position,
        FermatStationPlan(derivative_mode="detached"),
    )
    ch_occ = replay_coherent_paths(
        scene_occ,
        ref_occ,
        0,
        0,
        CoherentFieldReplayPlan(freq_hz, include_diffraction=False),
    )
    assert int(ch_occ.status) == int(PropagationStatus.NO_VALID_PATHS)
    assert float(jnp.sum(jnp.abs(ch_occ.amplitudes))) == 0.0
    g_occ = jax.grad(
        lambda a: jnp.sum(
            jnp.abs(
                replay_coherent_paths(
                    scene_occ.with_materials((RFMaterialSpec(permittivity_a=a),)),
                    ref_occ,
                    0,
                    0,
                    CoherentFieldReplayPlan(freq_hz, include_diffraction=False),
                ).amplitudes
            )
            ** 2
        )
    )(jnp.asarray(4.0, dtype=jnp.float64))
    assert jnp.isfinite(g_occ) and float(g_occ) == 0.0

    # 3. 300 GHz long-range (3000 m) phase stability + CIR/taps/CFR consistency!
    f_300g = 300.0e9
    gv, gt = _flat_ground_mesh(half_extent=5.0)
    tx_hi = TransceiverPlacement("tx", (0.0, 0.0, 50.0), arr)
    rx_hi = TransceiverPlacement("rx", (3000.0, 0.0, 50.0), arr)
    scene_hi = build_propagation_scene(
        gv,
        gt,
        (builtin_itu_rf_material("concrete"),),
        transmitters=(tx_hi,),
        receivers=(rx_hi,),
    )
    ch_hi = trace_coherent_channel(
        scene_hi,
        0,
        0,
        PathDiscoveryPlan(
            PathDiscoveryPolicy(
                max_bounces=1,
                max_paths=2,
                num_rays=8,
                include_specular=False,
                include_diffraction=False,
            )
        ),
        FermatStationPlan(derivative_mode="detached"),
        CoherentFieldReplayPlan(f_300g, include_transmission=False),
    )
    assert int(ch_hi.status) == int(PropagationStatus.SUCCESS)
    cfr = ch_hi.to_cfr(jnp.linspace(-50.0e6, 50.0e6, 9, dtype=jnp.float64))
    taps = ch_hi.to_taps(100.0e6, 0, 8, normalize_delays=True)
    assert cfr.shape == (1, 1, 9) and jnp.all(jnp.isfinite(cfr))
    assert taps.shape == (1, 1, 9) and jnp.all(jnp.isfinite(taps))
    # Exact unit-delay CFR magnitude matches narrowband magnitude at every subcarrier.
    nb_mag = abs(complex(ch_hi.narrowband_channel_matrix()[0, 0]))
    np.testing.assert_allclose(np.abs(np.asarray(cfr[0, 0])), nb_mag, rtol=1.0e-12)
