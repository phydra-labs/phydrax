#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._admissibility import AdmissibilityReason, poison_domain_guards
from phydrax._interpolation import PreparedSplineTable
from phydrax.operators.integral.layer_potential._confined_stokes3d import (
    _log_kve_host,
    _precompute_unit_wall_bessel,
    _tube_k_quadrature,
    _verify_unit_tube_solver,
    CircularTubeStokesWall3D,
    FreeSpaceStokesWall3D,
    generate_unit_tube_stokes_table,
    PlaneWallBlakeKernel3D,
    TubeWallTableVerificationReport,
)


def _free_regularized_stokeslet_blocks(
    targets: jax.Array,
    sources: jax.Array,
    viscosity: float,
    blob_radius: float = 0.0,
) -> jax.Array:
    """Reference free-space (regularized or singular) Stokeslet blocks ``(Nt, Ns, 3, 3)``."""
    diff = targets[:, None, :] - sources[None, :, :]
    r2 = jnp.sum(diff * diff, axis=-1)
    eps2 = jnp.asarray(blob_radius * blob_radius, dtype=targets.dtype)
    r_eff = jnp.sqrt(r2 + eps2)
    r_eff3 = (r2 + eps2) * r_eff
    eye3 = jnp.eye(3, dtype=targets.dtype)[None, None, :, :]
    pref = 1.0 / (8.0 * math.pi * viscosity)
    return pref * (
        ((r2 + 2.0 * eps2) / r_eff3)[..., None, None] * eye3
        + diff[..., :, None] * diff[..., None, :] / r_eff3[..., None, None]
    )


@pytest.fixture(scope="module")
def unit_tube_table_and_report() -> tuple[
    PreparedSplineTable, TubeWallTableVerificationReport
]:
    t0 = time.perf_counter()
    rho_knots = np.linspace(0.0, 0.84, 8, dtype=np.float64)
    dphi_knots = np.linspace(0.0, math.pi, 9, dtype=np.float64)
    dz_knots = np.linspace(0.0, 3.0, 10, dtype=np.float64)
    table, report = generate_unit_tube_stokes_table(
        rho_knots=rho_knots,
        dphi_knots=dphi_knots,
        dz_knots=dz_knots,
        n_max=10,
        n_k=32,
        scheme="cubic-natural",
        store_float32_values=False,
        verify=True,
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, (
        f"Compact unit-tube table generation took {elapsed:.2f}s (> 5s)."
    )
    return table, report


@pytest.mark.strict_jax
def test_free_space_stokes_wall_zero_blocks_and_cell_integration() -> None:
    wall = FreeSpaceStokesWall3D()
    assert wall.is_free_space is True
    targets = jnp.asarray([[0.1, 0.2, 0.3], [-0.4, 0.5, 0.6]], dtype=jnp.float64)
    sources = jnp.asarray(
        [[0.2, -0.1, 0.4], [0.0, 0.3, 0.9], [-0.2, -0.2, 0.1]], dtype=jnp.float64
    )
    blocks, adm = wall.image_blocks(targets, sources, 1.3)
    assert blocks.shape == (2, 3, 3, 3)
    np.testing.assert_array_equal(np.asarray(blocks), np.zeros((2, 3, 3, 3)))
    assert bool(adm.globally_eligible)

    quad_weights = jnp.asarray([0.2, 0.3, 0.5], dtype=jnp.float64)
    chunk_pts = jnp.asarray([[0, 1], [2, -1]], dtype=jnp.int32)
    chunk_slots = jnp.asarray([[0, 0], [1, -1]], dtype=jnp.int32)
    chunk_starts = jnp.asarray([0, 2], dtype=jnp.int32)
    cell_blocks, cell_adm = wall.cell_integrated_image(
        targets, sources, quad_weights, chunk_pts, chunk_slots, chunk_starts, 2, 1.3
    )
    assert cell_blocks.shape == (2, 2, 3, 3)
    np.testing.assert_array_equal(np.asarray(cell_blocks), np.zeros((2, 2, 3, 3)))
    assert bool(cell_adm.globally_eligible)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    "blob_radius", [0.0, 0.15], ids=["singular-blake", "ainley-regularized"]
)
def test_plane_wall_blake_noslip_reciprocity_divergence_and_lorentz_faxen(
    blob_radius: float,
) -> None:
    # Tilted plane with arbitrary origin and non-unit input normal
    plane_point = jnp.asarray([0.3, -0.2, 0.5], dtype=jnp.float64)
    plane_normal = jnp.asarray([1.0, -2.0, 2.0], dtype=jnp.float64)
    n_hat = plane_normal / jnp.linalg.norm(plane_normal)
    t1 = jnp.asarray([2.0, 1.0, 0.0], dtype=jnp.float64)
    t1 = t1 / jnp.linalg.norm(t1)
    t2 = jnp.cross(n_hat, t1)

    wall = PlaneWallBlakeKernel3D(plane_point, plane_normal, blob_radius=blob_radius)
    assert wall.is_free_space is False
    mu = 1.7

    # 1. Exact no-slip S_free + G_blake == 0 on the wall h_t = 0 for all 3 force directions
    wall_targets = jnp.stack(
        (
            plane_point + 0.4 * t1 - 0.3 * t2,
            plane_point - 0.8 * t1 + 0.6 * t2,
            plane_point + 0.1 * t1 + 0.9 * t2,
        ),
        axis=0,
    )
    interior_sources = jnp.stack(
        (
            plane_point + 0.2 * t1 + 0.1 * t2 + 0.6 * n_hat,
            plane_point - 0.5 * t1 + 0.4 * t2 + 1.1 * n_hat,
        ),
        axis=0,
    )
    g_free = _free_regularized_stokeslet_blocks(
        wall_targets, interior_sources, mu, blob_radius=blob_radius
    )
    g_img, wall_adm = wall.image_blocks(wall_targets, interior_sources, mu)
    assert not bool(wall_adm.globally_eligible)
    assert bool(
        jnp.all((wall_adm.reason_bits & int(AdmissibilityReason.OUTSIDE_SUPPORT)) != 0)
    )
    np.testing.assert_allclose(
        np.asarray(g_free + g_img),
        0.0,
        atol=1.0e-13,
    )

    # 2. Exact reciprocity G_blake(x, y) == G_blake(y, x)^T for strictly interior points
    pts_a = jnp.stack(
        (
            plane_point + 0.3 * t1 - 0.2 * t2 + 0.5 * n_hat,
            plane_point - 0.4 * t1 + 0.7 * t2 + 1.3 * n_hat,
        ),
        axis=0,
    )
    pts_b = jnp.stack(
        (
            plane_point - 0.1 * t1 - 0.6 * t2 + 0.8 * n_hat,
            plane_point + 0.9 * t1 + 0.2 * t2 + 0.4 * n_hat,
            plane_point + 0.0 * t1 + 0.5 * t2 + 1.7 * n_hat,
        ),
        axis=0,
    )
    with poison_domain_guards():
        g_ab, adm_ab = wall.image_blocks(pts_a, pts_b, mu)
        g_ba, adm_ba = wall.image_blocks(pts_b, pts_a, mu)
    assert bool(adm_ab.globally_eligible)
    assert bool(adm_ba.globally_eligible)
    np.testing.assert_allclose(
        np.asarray(g_ab),
        np.asarray(jnp.transpose(g_ba, (1, 0, 3, 2))),
        atol=1.0e-13,
        rtol=1.0e-13,
    )

    # 3. Exact divergence-free div_x G_blake(x, y) == 0 via jax.jacfwd
    src_single = pts_b[0:1]

    def _eval_single(x: jax.Array) -> jax.Array:
        blk, _ = wall.image_blocks(x[None, :], src_single, mu)
        return blk[0, 0]

    jac = jax.jacfwd(_eval_single)(pts_a[0])  # (3, 3, 3): dG_{ij}/dx_k
    div_g = jnp.trace(jac, axis1=0, axis2=2)  # sum_i dG_{ij}/dx_i
    np.testing.assert_allclose(np.asarray(div_g), 0.0, atol=1.0e-10)

    # 4. Exact Lorentz (-9/8) & Faxen (-9/16) self-image constants for singular Blake
    if blob_radius == 0.0:
        h = 0.75
        pt_h = (plane_point + h * n_hat)[None, :]
        g_self, adm_self = wall.image_blocks(pt_h, pt_h, mu)
        assert bool(adm_self.globally_eligible)
        g_nn = float(n_hat @ g_self[0, 0] @ n_hat)
        g_tt = float(t1 @ g_self[0, 0] @ t1)
        expected_nn = -(9.0 / 8.0) / (6.0 * math.pi * mu * h)
        expected_tt = -(9.0 / 16.0) / (6.0 * math.pi * mu * h)
        np.testing.assert_allclose(g_nn, expected_nn, rtol=1.0e-13)
        np.testing.assert_allclose(g_tt, expected_tt, rtol=1.0e-13)


@pytest.mark.strict_jax
def test_plane_wall_blake_smooth_ad_out_of_domain_and_planted_sign_control() -> None:
    wall = PlaneWallBlakeKernel3D(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        blob_radius=0.0,
    )
    mu = 1.2
    sources = jnp.asarray([[0.2, -0.3, 0.7], [-0.4, 0.5, 1.1]], dtype=jnp.float64)
    # Mix valid interior targets with h <= 0 targets including exact image singularity y*!
    targets = jnp.asarray(
        [
            [0.5, 0.1, 0.9],  # valid
            [0.2, -0.3, -0.7],  # exact image point y* of sources[0] -> R == 0!
            [-0.1, 0.2, 0.0],  # on wall h == 0
        ],
        dtype=jnp.float64,
    )
    blocks, adm = wall.image_blocks(targets, sources, mu)
    assert bool(jnp.all(jnp.isfinite(blocks)))
    assert bool(jnp.all(adm.eligible[0]))
    assert not bool(jnp.any(adm.eligible[1]))
    assert not bool(jnp.any(adm.eligible[2]))
    assert bool(
        jnp.all((adm.reason_bits[1:] & int(AdmissibilityReason.OUTSIDE_SUPPORT)) != 0)
    )

    # Reverse-mode gradient on valid target must be completely free of NaNs even when
    # out-of-domain and singular targets coexist in the same batch!
    def _valid_loss(t_arr: jax.Array) -> jax.Array:
        blk, _ = wall.image_blocks(t_arr, sources, mu)
        return jnp.sum(blk[0] ** 2)

    grad_t = jax.grad(_valid_loss)(targets)
    assert bool(jnp.all(jnp.isfinite(grad_t)))
    assert float(jnp.linalg.norm(grad_t[0])) > 0.0
    np.testing.assert_allclose(np.asarray(grad_t[1:]), 0.0, atol=1.0e-15)

    # JVP matches central finite differences on valid points
    valid_t = jnp.asarray([[0.5, 0.1, 0.9]], dtype=jnp.float64)
    tangent = jnp.asarray([[0.3, -0.2, 0.4]], dtype=jnp.float64)
    _, jvp_out = jax.jvp(
        lambda t_val: wall.image_blocks(t_val, sources, mu)[0],
        (valid_t,),
        (tangent,),
    )
    eps = 1.0e-6
    fd_out = (
        wall.image_blocks(valid_t + eps * tangent, sources, mu)[0]
        - wall.image_blocks(valid_t - eps * tangent, sources, mu)[0]
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        np.asarray(jvp_out), np.asarray(fd_out), rtol=1.0e-7, atol=1.0e-10
    )

    # Planted sign-error control: flipping normal component sign breaks wall no-slip!
    wall_t = jnp.asarray([[0.4, -0.2, 0.0]], dtype=jnp.float64)
    src = jnp.asarray([[0.1, 0.3, 0.8]], dtype=jnp.float64)
    g_free = _free_regularized_stokeslet_blocks(wall_t, src, mu, blob_radius=0.0)
    g_img, _ = wall.image_blocks(wall_t, src, mu)
    planted = g_img.at[:, :, :, 2].multiply(-1.0)
    assert float(jnp.max(jnp.abs(g_free + planted))) > 1.0e-2


@pytest.mark.strict_jax
def test_unit_tube_table_verification_and_planted_azimuthal_fault(
    unit_tube_table_and_report: tuple[
        PreparedSplineTable, TubeWallTableVerificationReport
    ],
) -> None:
    table, report = unit_tube_table_and_report
    assert isinstance(table, PreparedSplineTable)
    assert report.passed is True
    assert report.max_wall_noslip_residual < report.tolerance_noslip
    assert report.wall_noslip_residual_azimuthal < report.tolerance_noslip
    assert report.reciprocity_residual < report.tolerance_reciprocity
    assert report.max_divergence_residual < report.tolerance_divergence
    assert report.divergence_residual_azimuthal < report.tolerance_divergence
    assert report.max_momentum_residual < report.tolerance_momentum
    assert report.momentum_residual_azimuthal < report.tolerance_momentum

    # Planted azimuthal sign-flip MUST be caught 100% by the verifier!
    ks, dks = _tube_k_quadrature(32)
    log_i1, log_k1 = _precompute_unit_wall_bessel(ks, 10)
    with pytest.raises(ValueError, match="verification failed"):
        _verify_unit_tube_solver(
            ks, dks, log_i1, log_k1, n_max=10, n_k=32, azimuthal_sign=-1.0
        )


@pytest.mark.strict_jax
def test_circular_tube_wall_physics_reciprocity_axis_smoothness_and_bounds(
    unit_tube_table_and_report: tuple[
        PreparedSplineTable, TubeWallTableVerificationReport
    ],
) -> None:
    table, _ = unit_tube_table_and_report
    # Test both canonical unit tube and shifted/tilted scaled tube
    unit_wall = CircularTubeStokesWall3D(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        1.0,
        table=table,
    )
    assert unit_wall.is_free_space is False

    # 1. Exact Bohlin (2.10444) and Happel-Brenner (1.80436) centerline drag constants
    origin = jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64)
    g0, adm0 = unit_wall.image_blocks(origin, origin, 1.0)
    assert bool(adm0.globally_eligible)
    np.testing.assert_allclose(
        -6.0 * math.pi * float(g0[0, 0, 2, 2]), 2.10444, rtol=1.0e-3
    )
    np.testing.assert_allclose(
        -6.0 * math.pi * float(g0[0, 0, 0, 0]), 1.80436, rtol=1.0e-3
    )
    np.testing.assert_allclose(
        -6.0 * math.pi * float(g0[0, 0, 1, 1]), 1.80436, rtol=1.0e-3
    )

    # 2. Exact reciprocity on shifted, tilted, scaled tube (including on-axis & off-axis!)
    tube_center = jnp.asarray([0.5, -0.3, 0.2], dtype=jnp.float64)
    tube_axis = jnp.asarray([1.0, 2.0, 2.0], dtype=jnp.float64)
    tube_radius = 2.4
    mu = 1.8
    wall = CircularTubeStokesWall3D(tube_center, tube_axis, tube_radius, table=table)
    e1, e2, e3 = wall.tube_e1, wall.tube_e2, wall.tube_axis

    pts_a = jnp.stack(
        (
            tube_center + 0.0 * e1 + 0.0 * e2 + 0.4 * e3,  # strictly on axis
            tube_center + 0.7 * e1 - 0.5 * e2 - 0.6 * e3,  # off axis
            tube_center - 0.9 * e1 + 0.8 * e2 + 1.1 * e3,  # off axis
        ),
        axis=0,
    )
    pts_b = jnp.stack(
        (
            tube_center + 0.4 * e1 + 0.9 * e2 + 0.2 * e3,
            tube_center + 0.0 * e1 + 0.0 * e2 - 0.5 * e3,  # strictly on axis
            tube_center - 0.6 * e1 - 0.7 * e2 + 0.8 * e3,
        ),
        axis=0,
    )
    g_ab, adm_ab = wall.image_blocks(pts_a, pts_b, mu)
    g_ba, adm_ba = wall.image_blocks(pts_b, pts_a, mu)
    assert bool(adm_ab.globally_eligible)
    assert bool(adm_ba.globally_eligible)
    np.testing.assert_allclose(
        np.asarray(g_ab),
        np.asarray(jnp.transpose(g_ba, (1, 0, 3, 2))),
        atol=1.0e-13,
        rtol=1.0e-13,
    )

    # 3. Smooth continuity and JVP/grad across the rho = 0 axis!
    src_off = jnp.asarray([[0.35, -0.18, 0.22]], dtype=jnp.float64)
    xs = jnp.asarray([-1.0e-3, -1.0e-5, 0.0, 1.0e-5, 1.0e-3], dtype=jnp.float64)
    sweep_pts = jnp.stack((xs, jnp.zeros_like(xs), jnp.full_like(xs, 0.45)), axis=-1)
    sweep_vals, sweep_adm = unit_wall.image_blocks(sweep_pts, src_off, 1.0)
    assert bool(sweep_adm.globally_eligible)
    # Continuity across axis: values at +-1e-5 agree closely with value at 0.0
    np.testing.assert_allclose(
        np.asarray(sweep_vals[1, 0]), np.asarray(sweep_vals[2, 0]), atol=1.0e-5
    )
    np.testing.assert_allclose(
        np.asarray(sweep_vals[3, 0]), np.asarray(sweep_vals[2, 0]), atol=1.0e-5
    )

    # JVP at the exact on-axis point (0, 0, 0.45) matches central FD across axis!
    t_axis = jnp.asarray([[0.0, 0.0, 0.45]], dtype=jnp.float64)
    tangent_xy = jnp.asarray([[0.6, -0.8, 0.3]], dtype=jnp.float64)
    _, jvp_axis = jax.jvp(
        lambda pt: unit_wall.image_blocks(pt, src_off, 1.0)[0],
        (t_axis,),
        (tangent_xy,),
    )
    eps = 1.0e-5
    fd_axis = (
        unit_wall.image_blocks(t_axis + eps * tangent_xy, src_off, 1.0)[0]
        - unit_wall.image_blocks(t_axis - eps * tangent_xy, src_off, 1.0)[0]
    ) / (2.0 * eps)
    assert bool(jnp.all(jnp.isfinite(jvp_axis)))
    np.testing.assert_allclose(
        np.asarray(jvp_axis), np.asarray(fd_axis), rtol=2.0e-2, atol=2.0e-4
    )

    # Reverse-mode grad at on-axis point is finite and matches JVP projection
    grad_axis = jax.grad(lambda pt: jnp.sum(unit_wall.image_blocks(pt, src_off, 1.0)[0]))(
        t_axis
    )
    assert bool(jnp.all(jnp.isfinite(grad_axis)))
    np.testing.assert_allclose(
        float(jnp.sum(grad_axis * tangent_xy)),
        float(jnp.sum(jvp_axis)),
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    # 4. Out-of-bounds radial & axial queries flagged cleanly without NaN gradients
    mixed_targets = jnp.asarray(
        [
            [0.2, 0.1, 0.3],  # valid
            [0.95, 0.0, 0.3],  # rho > rho_max (0.84)
            [0.2, 0.1, 5.0],  # |dz| > dz_max (3.0)
        ],
        dtype=jnp.float64,
    )
    mixed_blocks, mixed_adm = unit_wall.image_blocks(mixed_targets, src_off, 1.0)
    assert bool(jnp.all(jnp.isfinite(mixed_blocks)))
    assert bool(mixed_adm.eligible[0, 0])
    assert not bool(mixed_adm.eligible[1, 0])
    assert not bool(mixed_adm.eligible[2, 0])
    assert bool(
        (mixed_adm.reason_bits[1, 0] & int(AdmissibilityReason.OUTSIDE_SUPPORT)) != 0
    )
    assert bool(
        (mixed_adm.reason_bits[2, 0] & int(AdmissibilityReason.OUTSIDE_SUPPORT)) != 0
    )
    grad_mixed = jax.grad(
        lambda pt: jnp.sum(unit_wall.image_blocks(pt, src_off, 1.0)[0][0] ** 2)
    )(mixed_targets)
    assert bool(jnp.all(jnp.isfinite(grad_mixed)))


@pytest.mark.strict_jax
def test_wall_refinement_cell_integrated_image_and_near_wall_spd(
    unit_tube_table_and_report: tuple[
        PreparedSplineTable, TubeWallTableVerificationReport
    ],
) -> None:
    table, _ = unit_tube_table_and_report
    # 1. Verify cell_integrated_image against real PreparedSurfaceDiscretization chunks
    #    (using HelicalScrew which compiles cleanly under strict_jax rank promotion)
    screw = phx.geometry.HelicalScrew(
        0.18, 0.55, 0.4, 0.05, 3, feature_id="cell-int-screw"
    ).compile()
    plan = phx.geometry.SurfaceQuadraturePlan(
        spacing=0.22,
        mode="separated-quadrature",
        quadrature_refinement=2,
        cap_separation_ratio=0.3,
        chunk_size=32,
        contact_group_count=8,
    )
    prepared = plan.prepare(screw)
    evaluated = prepared.evaluate(screw)

    # Shift screw cleanly above plane z = 0
    shift = jnp.asarray([0.0, 0.0, 0.5], dtype=jnp.float64)
    force_pts = evaluated.force_points + shift[None, :]
    quad_pts = evaluated.quad_points + shift[None, :]
    chunk_pts_3d = evaluated.chunk_points + shift[None, None, :]

    plane_wall = PlaneWallBlakeKernel3D(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        blob_radius=0.04,
    )
    mu = 1.0

    # Test with 3-D EvaluatedSurfaceDiscretization.chunk_points
    cell_img, adm = plane_wall.cell_integrated_image(
        force_pts,
        quad_pts,
        evaluated.quad_weights,
        chunk_pts_3d,
        prepared.chunk_slots,
        prepared.chunk_starts,
        prepared.num_force_nodes,
        mu,
    )
    assert cell_img.shape == (prepared.num_force_nodes, prepared.num_force_nodes, 3, 3)
    assert bool(adm.globally_eligible)

    # Also test with 2-D integer chunk_quad_indices -> must match bit-for-bit!
    cell_img_idx, adm_idx = plane_wall.cell_integrated_image(
        force_pts,
        quad_pts,
        evaluated.quad_weights,
        prepared.chunk_quad_indices,
        prepared.chunk_slots,
        prepared.chunk_starts,
        prepared.num_force_nodes,
        mu,
    )
    assert bool(adm_idx.globally_eligible)
    np.testing.assert_allclose(
        np.asarray(cell_img), np.asarray(cell_img_idx), rtol=1.0e-14, atol=1.0e-14
    )

    # Direct unchunked reference sum over quadrature points matches to machine precision
    direct_blocks, _ = plane_wall.image_blocks(force_pts, quad_pts, mu)
    ref = np.zeros_like(np.asarray(cell_img))
    node_ids = np.asarray(prepared.quad_node_indices)
    q_wts = np.asarray(evaluated.quad_weights)
    direct_np = np.asarray(direct_blocks)
    for q in range(q_wts.size):
        ref[:, node_ids[q], :, :] += q_wts[q] * direct_np[:, q, :, :]
    np.testing.assert_allclose(np.asarray(cell_img), ref, rtol=1.0e-13, atol=1.0e-13)

    # Verify CircularTubeStokesWall3D inherits exact cell_integrated_image too!
    tube_wall = CircularTubeStokesWall3D(
        jnp.asarray([0.0, 0.0, 0.5], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        1.5,
        table=table,
    )
    tube_cell_img, tube_adm = tube_wall.cell_integrated_image(
        force_pts,
        quad_pts,
        evaluated.quad_weights,
        chunk_pts_3d,
        prepared.chunk_slots,
        prepared.chunk_starts,
        prepared.num_force_nodes,
        mu,
    )
    assert bool(tube_adm.globally_eligible)
    tube_direct, _ = tube_wall.image_blocks(force_pts, quad_pts, mu)
    tube_ref = np.zeros_like(np.asarray(tube_cell_img))
    tube_direct_np = np.asarray(tube_direct)
    for q in range(q_wts.size):
        tube_ref[:, node_ids[q], :, :] += q_wts[q] * tube_direct_np[:, q, :, :]
    np.testing.assert_allclose(
        np.asarray(tube_cell_img), tube_ref, rtol=1.0e-13, atol=1.0e-13
    )

    # 2. Near-wall positive definiteness check (MIME-ANO-130) on a Voronoi-discretized
    #    sphere at small wall clearance (h - R = 0.07 < R):
    n_quad = 192
    golden = math.pi * (3.0 - math.sqrt(5.0))
    idx_q = np.arange(n_quad, dtype=np.float64)
    z_u = 1.0 - 2.0 * (idx_q + 0.5) / float(n_quad)
    rad_u = np.sqrt(np.maximum(1.0 - z_u * z_u, 0.0))
    theta_u = golden * idx_q
    sphere_r = 0.25
    sphere_z = 0.32  # clearance 0.07 above plane z = 0
    sph_quad = np.stack(
        (
            sphere_r * rad_u * np.cos(theta_u),
            sphere_r * rad_u * np.sin(theta_u),
            sphere_z + sphere_r * z_u,
        ),
        axis=-1,
    )
    sph_w = np.full(
        (n_quad,), 4.0 * math.pi * sphere_r * sphere_r / float(n_quad), dtype=np.float64
    )
    n_cells = 32
    node_idx, cell_ids = phx.geometry.farthest_point_lloyd_nodes(sph_quad, sph_w, n_cells)
    sph_force = sph_quad[node_idx]
    cell_areas = np.bincount(cell_ids, weights=sph_w, minlength=n_cells)
    norm_w = sph_w / cell_areas[cell_ids]

    # Pack into fixed-width chunks (chunk_size=32)
    chunk_size = 32
    n_chunks = (n_quad + chunk_size - 1) // chunk_size
    padded = n_chunks * chunk_size
    c_idx = np.full((padded,), -1, dtype=np.int32)
    c_idx[:n_quad] = np.arange(n_quad, dtype=np.int32)
    c_slots = np.full((padded,), -1, dtype=np.int32)
    c_slots[:n_quad] = cell_ids
    c_starts = np.arange(n_chunks, dtype=np.int32) * chunk_size

    sph_force_j = jnp.asarray(sph_force, dtype=jnp.float64)
    sph_quad_j = jnp.asarray(sph_quad, dtype=jnp.float64)
    norm_w_j = jnp.asarray(norm_w, dtype=jnp.float64)
    cell_img_avg, sph_adm = plane_wall.cell_integrated_image(
        sph_force_j,
        sph_quad_j,
        norm_w_j,
        jnp.asarray(c_idx.reshape((n_chunks, chunk_size)), dtype=jnp.int32),
        jnp.asarray(c_slots.reshape((n_chunks, chunk_size)), dtype=jnp.int32),
        jnp.asarray(c_starts, dtype=jnp.int32),
        n_cells,
        mu,
    )
    assert bool(sph_adm.globally_eligible)
    s_free_q = _free_regularized_stokeslet_blocks(
        sph_force_j, sph_quad_j, mu, blob_radius=0.04
    )
    cell_ids_j = jnp.asarray(cell_ids, dtype=jnp.int32)
    cell_free_avg = (
        jnp.zeros_like(cell_img_avg)
        .at[:, cell_ids_j, :, :]
        .add(s_free_q * norm_w_j[None, :, None, None])
    )
    m_total = jnp.transpose(cell_free_avg + cell_img_avg, (0, 2, 1, 3)).reshape(
        (3 * n_cells, 3 * n_cells)
    )
    m_sym = 0.5 * (m_total + m_total.T)
    eigs = jnp.linalg.eigvalsh(m_sym)
    assert float(jnp.min(eigs)) > 0.0


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("target_pt", "source_pt", "rtol", "atol"),
    [
        ([0.0, 0.0, 0.5], [0.0, 0.0, 0.0], 1.0e-4, 1.0e-6),
        ([0.0, 0.0, 0.45], [0.35, 0.0, 0.22], 1.0e-4, 1.0e-6),
        ([0.0, 0.0, 0.45], [0.35, -0.18, 0.22], 2.0e-2, 2.0e-4),
        ([0.0, 0.0, 0.25], [0.0, 0.0, 0.25], 1.0e-4, 1.0e-6),
    ],
    ids=[
        "both-on-axis-dz-nonzero",
        "target-on-axis-source-off-aligned",
        "target-on-axis-source-off-oblique",
        "both-on-axis-dz-zero",
    ],
)
def test_circular_tube_on_axis_jacfwd_jacrev_match_central_fd(
    unit_tube_table_and_report: tuple[
        PreparedSplineTable, TubeWallTableVerificationReport
    ],
    target_pt: list[float],
    source_pt: list[float],
    rtol: float,
    atol: float,
) -> None:
    table, _ = unit_tube_table_and_report
    wall = CircularTubeStokesWall3D(
        jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64),
        jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
        1.0,
        table=table,
    )
    t0 = jnp.asarray([target_pt], dtype=jnp.float64)
    s0 = jnp.asarray([source_pt], dtype=jnp.float64)

    def _eval_pair(pair: jax.Array) -> jax.Array:
        blk, _ = wall.image_blocks(pair[0:1], pair[1:2], 1.0)
        return blk[0, 0]

    pair0 = jnp.concatenate((t0, s0), axis=0)
    jac_fwd = jax.jacfwd(_eval_pair)(pair0)
    jac_rev = jax.jacrev(_eval_pair)(pair0)
    assert bool(jnp.all(jnp.isfinite(jac_fwd)))
    assert bool(jnp.all(jnp.isfinite(jac_rev)))
    np.testing.assert_allclose(
        np.asarray(jac_fwd), np.asarray(jac_rev), rtol=1.0e-12, atol=1.0e-12
    )

    eps = 1.0e-6
    fd = np.zeros((3, 3, 2, 3), dtype=np.float64)
    for idx in range(2):
        for axis in range(3):
            delta = jnp.zeros((2, 3), dtype=jnp.float64).at[idx, axis].set(eps)
            fd[:, :, idx, axis] = np.asarray(
                (_eval_pair(pair0 + delta) - _eval_pair(pair0 - delta)) / (2.0 * eps)
            )

    np.testing.assert_allclose(np.asarray(jac_fwd), fd, rtol=rtol, atol=atol)
    np.testing.assert_allclose(np.asarray(jac_rev), fd, rtol=rtol, atol=atol)


def test_log_kve_host_order_zero_extreme_inputs() -> None:
    vals = _log_kve_host(0, np.asarray([1.0e-12, 1.0, 1.0e6], dtype=np.float64))
    assert bool(np.all(np.isfinite(vals)))
    # Verify fallback branch for m == 0 when sp.kve underflows/overflows (tiny subnormal)
    tiny = _log_kve_host(0, np.asarray([1.0e-320], dtype=np.float64))
    assert bool(np.all(np.isfinite(tiny)))
    assert float(tiny[0]) > 0.0
