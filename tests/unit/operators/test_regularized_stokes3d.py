#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for 3D Method of Regularized Stokeslets and BodyFrameMRSCache."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax.geometry as geom
from phydrax.operators.integral import layer_potential as lp
from phydrax.operators.integral.layer_potential._regularized_stokes3d import (
    assemble_mrs_point_force_matrix,
    assemble_mrs_separated_matrix,
    BodyFrameMRSCache,
    force_sums,
    RegularizedStokesKernel3D,
    rigid_velocity_modes,
    rotate_block_matrix,
    rotate_resistance_6x6,
    wrench_projection,
)
from phydrax.operators.integral.layer_potential._stokes3d import StokesLayerKernel3D


def _rotation_matrix_zyx(yaw: float, pitch: float, roll: float) -> Array:
    cz, sz = math.cos(yaw), math.sin(yaw)
    cy, sy = math.cos(pitch), math.sin(pitch)
    cx, sx = math.cos(roll), math.sin(roll)
    rz = np.asarray([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.asarray([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.asarray([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    return jnp.asarray(rz @ ry @ rx, dtype=jnp.float64)


def test_layer_potential_facade_exports_stokes_modules() -> None:
    expected = (
        "RegularizedStokesKernel3D",
        "BodyFrameMRSCache",
        "BodyFrameMRSEvaluation",
        "assemble_mrs_point_force_matrix",
        "assemble_mrs_separated_matrix",
        "rigid_velocity_modes",
        "wrench_projection",
        "force_sums",
        "rotate_block_matrix",
        "rotate_resistance_6x6",
        "AbstractStokesWallKernel3D",
        "FreeSpaceStokesWall3D",
        "PlaneWallBlakeKernel3D",
        "CircularTubeStokesWall3D",
        "generate_unit_tube_stokes_table",
        "StokesCDLPolicy3D",
        "StokesCDLGeometryBinding3D",
        "StokesCDLOperator3D",
        "prepare_stokes_cdl_dp0_3d",
    )
    for name in expected:
        assert name in lp.__all__
        assert getattr(lp, name) is not None


@pytest.mark.strict_jax
def test_regularized_stokes_kernels_symmetry_incompressibility_and_eps_convergence() -> (
    None
):
    mu = 1.7
    targets = jnp.asarray([[0.4, -0.3, 0.8], [-0.5, 0.7, 0.2]], dtype=jnp.float64)
    sources = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.9, 0.1, -0.4], [-0.2, -0.6, 0.5]], dtype=jnp.float64
    )

    kernel = RegularizedStokesKernel3D(mu, 0.12)
    s_ts = kernel.stokeslet(targets, sources)
    s_st = kernel.stokeslet(sources, targets)
    assert s_ts.shape == (2, 3, 3, 3)

    # Symmetry S(x, y) = S(x, y)^T = S(y, x)^T
    np.testing.assert_allclose(
        np.asarray(s_ts), np.asarray(jnp.swapaxes(s_ts, -1, -2)), atol=1.0e-14
    )
    np.testing.assert_allclose(
        np.asarray(s_ts), np.asarray(jnp.transpose(s_st, (1, 0, 3, 2))), atol=1.0e-14
    )

    # Exact finite self-interaction S(x, x) = I / (4 pi mu eps)
    s_self = kernel.stokeslet(sources[:1], sources[:1])[0, 0]
    expected_self = np.eye(3, dtype=np.float64) / (4.0 * math.pi * mu * 0.12)
    np.testing.assert_allclose(np.asarray(s_self), expected_self, rtol=1.0e-13)

    # Rotlet sign: R_ij T_j = (T x r)_i * (r^2 + 2.5 eps^2) / (8 pi mu (r^2 + eps^2)^(5/2))
    r_ts = kernel.rotlet(targets, sources)
    torque = jnp.asarray([0.3, -0.7, 1.1], dtype=jnp.float64)
    for ti in range(2):
        for si in range(3):
            diff = targets[ti] - sources[si]
            r2 = float(jnp.sum(diff * diff))
            eps2 = 0.12 * 0.12
            pref = (r2 + 2.5 * eps2) / (8.0 * math.pi * mu * (r2 + eps2) ** 2.5)
            expected_vel = pref * jnp.cross(torque, diff)
            actual_vel = r_ts[ti, si] @ torque
            np.testing.assert_allclose(
                np.asarray(actual_vel),
                np.asarray(expected_vel),
                rtol=1.0e-13,
                atol=1.0e-14,
            )
            # Skew-symmetry of rotlet tensor
            np.testing.assert_allclose(
                np.asarray(r_ts[ti, si]), np.asarray(-r_ts[ti, si].T), atol=1.0e-14
            )

    # Potential dipole symmetry
    d_ts = kernel.potential_dipole(targets, sources)
    np.testing.assert_allclose(
        np.asarray(d_ts), np.asarray(jnp.swapaxes(d_ts, -1, -2)), atol=1.0e-14
    )

    # Exact incompressibility div_x(u) == 0 for Stokeslet, rotlet, and potential dipole
    vec = jnp.asarray([0.6, -0.4, 0.9], dtype=jnp.float64)
    src = jnp.asarray([[0.15, -0.25, 0.35]], dtype=jnp.float64)
    probe = jnp.asarray([0.8, 0.4, -0.2], dtype=jnp.float64)

    def _div(fn_name: str) -> float:
        def _field(x: Array) -> Array:
            blocks = getattr(kernel, fn_name)(x[None, :], src)[0, 0]
            return blocks @ vec

        jac = jax.jacfwd(_field)(probe)
        return float(jnp.trace(jac))

    assert abs(_div("stokeslet")) < 1.0e-13
    assert abs(_div("rotlet")) < 1.0e-13
    assert abs(_div("potential_dipole")) < 1.0e-13

    # O(eps^2) convergence to singular Stokeslet, rotlet, and dipole as eps -> 0
    singular = StokesLayerKernel3D(mu)
    s_exact = singular.value(probe, src[0])
    diff0 = probe - src[0]
    r0 = float(jnp.linalg.norm(diff0))
    d_exact = (
        r0 * r0 * np.eye(3) - 3.0 * np.outer(np.asarray(diff0), np.asarray(diff0))
    ) / (8.0 * math.pi * mu * (r0**5))
    errs_s: list[float] = []
    errs_d: list[float] = []
    for eps in (0.1, 0.05, 0.025):
        k_eps = RegularizedStokesKernel3D(mu, eps)
        s_val = np.asarray(k_eps.stokeslet(probe[None, :], src)[0, 0])
        d_val = np.asarray(k_eps.potential_dipole(probe[None, :], src)[0, 0])
        errs_s.append(float(np.linalg.norm(s_val - np.asarray(s_exact))))
        errs_d.append(float(np.linalg.norm(d_val - d_exact)))
    assert errs_s[1] < 0.27 * errs_s[0]
    assert errs_s[2] < 0.27 * errs_s[1]
    assert errs_d[1] < 0.27 * errs_d[0]
    assert errs_d[2] < 0.27 * errs_d[1]

    # Exact translating sphere velocity u = (S_0 + a^2/3 D_0) (6 pi mu a U) = U on |r| = a
    a = 0.75
    u_trans = jnp.asarray([0.3, -0.5, 0.8], dtype=jnp.float64)
    f_stokes = jnp.asarray(6.0 * math.pi * mu * a, dtype=jnp.float64) * u_trans
    k_small = RegularizedStokesKernel3D(mu, 1.0e-6)
    surf_pt = jnp.asarray([[a * 0.6, a * 0.8, 0.0]], dtype=jnp.float64)
    origin = jnp.zeros((1, 3), dtype=jnp.float64)
    u_sphere = (
        k_small.stokeslet(surf_pt, origin)[0, 0]
        + (a * a / 3.0) * k_small.potential_dipole(surf_pt, origin)[0, 0]
    ) @ f_stokes
    np.testing.assert_allclose(np.asarray(u_sphere), np.asarray(u_trans), rtol=1.0e-8)

    # Constructor validation
    with pytest.raises(ValueError, match="viscosity"):
        RegularizedStokesKernel3D(-1.0, 0.1)
    with pytest.raises(ValueError, match="blob_radius"):
        RegularizedStokesKernel3D(1.0, 0.0)


@pytest.mark.strict_jax
def test_separated_quadrature_matches_direct_sum_and_point_force_is_spd() -> None:
    # Zero-length Capsule is an exact sphere with a strict-JAX equal-area BoundaryAtlas
    sphere = geom.Capsule((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 0.9).compile()
    prepared = geom.SurfaceQuadraturePlan(
        0.55,
        mode="separated-quadrature",
        quadrature_refinement=3,
        chunk_size=16,
    ).prepare(sphere)
    ev = prepared.evaluate(sphere)

    mu = 1.25
    eps = 0.15
    a_scan_idx = assemble_mrs_separated_matrix(
        ev.force_points,
        ev.quad_points,
        ev.quad_weights,
        prepared.chunk_quad_indices,
        prepared.chunk_slots,
        prepared.chunk_starts,
        prepared.num_force_nodes,
        eps,
        mu,
    )
    a_scan_pts = assemble_mrs_separated_matrix(
        ev.force_points,
        ev.quad_points,
        ev.quad_weights,
        ev.chunk_points,
        prepared.chunk_slots,
        prepared.chunk_starts,
        prepared.num_force_nodes,
        eps,
        mu,
    )

    # Independent direct unchunked reference sum over Voronoi cells
    kernel = RegularizedStokesKernel3D(mu, eps)
    all_blocks = np.asarray(kernel.stokeslet(ev.force_points, ev.quad_points))
    qw = np.asarray(ev.quad_weights)
    qn = np.asarray(prepared.quad_node_indices)
    n_nodes = prepared.num_force_nodes
    ref_blocks = np.zeros((n_nodes, n_nodes, 3, 3), dtype=np.float64)
    for q_idx in range(prepared.num_quad_points):
        ref_blocks[:, qn[q_idx], :, :] += all_blocks[:, q_idx, :, :] * qw[q_idx]
    a_ref = ref_blocks.transpose(0, 2, 1, 3).reshape((3 * n_nodes, 3 * n_nodes))

    np.testing.assert_allclose(np.asarray(a_scan_idx), a_ref, rtol=1.0e-13, atol=1.0e-14)
    np.testing.assert_allclose(np.asarray(a_scan_pts), a_ref, rtol=1.0e-13, atol=1.0e-14)

    # Point-force matrix is exact symmetric SPD
    a_pf = assemble_mrs_point_force_matrix(ev.force_points, eps, mu)
    assert a_pf.shape == (3 * n_nodes, 3 * n_nodes)
    np.testing.assert_allclose(np.asarray(a_pf), np.asarray(a_pf.T), atol=1.0e-14)
    eigs = np.linalg.eigvalsh(np.asarray(a_pf))
    assert float(eigs[0]) > 0.0


@pytest.mark.strict_jax
def test_modes_wrench_projection_deterministic_force_sums_and_rotations() -> None:
    pts = jnp.asarray(
        [[1.0, 0.2, -0.3], [-0.4, 0.8, 0.5], [0.2, -0.7, 0.9], [-0.5, -0.3, -0.6]],
        dtype=jnp.float64,
    )
    areas = jnp.asarray([0.4, 0.6, 0.35, 0.55], dtype=jnp.float64)
    center = jnp.asarray([0.1, -0.2, 0.15], dtype=jnp.float64)

    modes = rigid_velocity_modes(pts, center)
    w_mat = wrench_projection(pts, areas, center)
    assert modes.shape == (12, 6)
    assert w_mat.shape == (12, 6)

    # Check rigid velocity U = (v, omega) produces v + omega x (x - c)
    twist = jnp.asarray([0.5, -0.3, 0.2, 0.4, 0.7, -0.6], dtype=jnp.float64)
    vel = (modes @ twist).reshape((4, 3))
    expected_vel = twist[:3][None, :] + jnp.cross(
        jnp.broadcast_to(twist[3:][None, :], pts.shape), pts - center[None, :]
    )
    np.testing.assert_allclose(np.asarray(vel), np.asarray(expected_vel), atol=1.0e-14)

    # Check wrench projection W^T f gives (sum A_i f_i, sum A_i (x_i - c) x f_i)
    tractions = jnp.asarray(
        [[1.2, -0.5, 0.3], [-0.2, 0.9, -0.4], [0.7, 0.1, 0.8], [-0.6, -0.3, 0.5]],
        dtype=jnp.float64,
    )
    wrench = force_sums(w_mat, tractions.reshape((-1,)), block_depth=5)
    expected_force = jnp.sum(areas[:, None] * tractions, axis=0)
    expected_torque = jnp.sum(
        areas[:, None] * jnp.cross(pts - center[None, :], tractions), axis=0
    )
    np.testing.assert_allclose(
        np.asarray(wrench),
        np.asarray(jnp.concatenate((expected_force, expected_torque))),
        atol=1.0e-13,
    )

    # Deterministic block sum over K > 248 matches direct contraction and rejects > 248
    k_big = 300
    rng = np.random.default_rng(7)
    w_big = jnp.asarray(rng.normal(size=(k_big, 6)), dtype=jnp.float64)
    f_big = jnp.asarray(rng.normal(size=(k_big, 7)), dtype=jnp.float64)
    sum_240 = force_sums(w_big, f_big, block_depth=240)
    sum_64 = force_sums(w_big, f_big, block_depth=64)
    direct = w_big.T @ f_big
    np.testing.assert_allclose(
        np.asarray(sum_240), np.asarray(direct), rtol=1.0e-13, atol=1.0e-12
    )
    np.testing.assert_allclose(
        np.asarray(sum_64), np.asarray(direct), rtol=1.0e-13, atol=1.0e-12
    )
    with pytest.raises(ValueError, match="block_depth"):
        force_sums(w_big, f_big, block_depth=249)

    # Rotational covariance of regularized Stokeslet matrix and 6x6 resistance
    rot = _rotation_matrix_zyx(0.7, -0.4, 1.1)
    a_body = assemble_mrs_point_force_matrix(pts, 0.2, 1.3)
    a_rot_pts = assemble_mrs_point_force_matrix(pts @ rot.T, 0.2, 1.3)
    a_rot_blk = rotate_block_matrix(a_body, rot)
    np.testing.assert_allclose(
        np.asarray(a_rot_blk), np.asarray(a_rot_pts), rtol=1.0e-13, atol=1.0e-14
    )

    r_body = jnp.asarray(
        [
            [6.0, 0.2, -0.1, 0.3, 0.0, 0.1],
            [0.2, 5.5, 0.15, 0.0, 0.2, -0.05],
            [-0.1, 0.15, 7.0, 0.1, -0.05, 1.2],
            [0.3, 0.0, 0.1, 4.0, 0.1, -0.08],
            [0.0, 0.2, -0.05, 0.1, 4.2, 0.06],
            [0.1, -0.05, 1.2, -0.08, 0.06, 5.0],
        ],
        dtype=jnp.float64,
    )
    r_rot = rotate_resistance_6x6(r_body, rot)
    t_mat = np.block(
        [[np.asarray(rot), np.zeros((3, 3))], [np.zeros((3, 3)), np.asarray(rot)]]
    )
    np.testing.assert_allclose(
        np.asarray(r_rot),
        t_mat @ np.asarray(r_body) @ t_mat.T,
        rtol=1.0e-13,
        atol=1.0e-14,
    )


@pytest.mark.strict_jax
def test_body_frame_mrs_cache_fast_path_rebuild_and_sphere_radius_ad() -> None:
    sphere_src = geom.Capsule(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 1.0, feature_id="mrs_sphere"
    )
    sphere = sphere_src.compile()
    prepared = geom.SurfaceQuadraturePlan(
        0.55, mode="separated-quadrature", quadrature_refinement=2, chunk_size=32
    ).prepare(sphere)
    cache = BodyFrameMRSCache(sphere, prepared, viscosity=1.3, blob_ratio=0.25)

    # 1. Fixed geometry takes exact cached fast path
    ev_default = cache.evaluate()
    ev_same = cache.evaluate(sphere)
    np.testing.assert_array_equal(
        np.asarray(ev_default.free_matrix), np.asarray(cache.cached_free_matrix)
    )
    np.testing.assert_array_equal(
        np.asarray(ev_same.free_resistance), np.asarray(cache.cached_free_resistance)
    )

    # 2. Moved geometry recomputes without staleness
    r_param = geom.ParameterId("mrs_sphere", "radius")
    moved = sphere.with_parameters({r_param: 1.35})
    ev_moved = cache.evaluate(moved)
    fresh = BodyFrameMRSCache(moved, prepared, viscosity=1.3, blob_ratio=0.25)
    np.testing.assert_allclose(
        np.asarray(ev_moved.free_resistance),
        np.asarray(fresh.cached_free_resistance),
        rtol=1.0e-13,
        atol=1.0e-14,
    )
    assert float(ev_moved.free_resistance[0, 0]) > 1.25 * float(
        ev_same.free_resistance[0, 0]
    )

    # 3. Exact forward (jvp) and reverse (grad) shape AD at the cached point r0 = 1.0
    def _drag_and_torque(radius_val: Array) -> tuple[Array, Array]:
        live = sphere.with_parameters({r_param: radius_val})
        ev = cache.evaluate(live)
        return ev.free_resistance[0, 0], ev.free_resistance[5, 5]

    r0 = jnp.asarray(1.0, dtype=jnp.float64)
    grad_drag = float(jax.jit(jax.grad(lambda r: _drag_and_torque(r)[0]))(r0))
    grad_torque = float(jax.jit(jax.grad(lambda r: _drag_and_torque(r)[1]))(r0))
    _, jvp_drag = jax.jvp(
        lambda r: _drag_and_torque(r)[0], (r0,), (jnp.asarray(1.0, dtype=jnp.float64),)
    )
    assert abs(float(jvp_drag) - grad_drag) / abs(grad_drag) < 1.0e-12

    eps_fd = 1.0e-5
    f_plus, t_plus = _drag_and_torque(jnp.asarray(1.0 + eps_fd, dtype=jnp.float64))
    f_minus, t_minus = _drag_and_torque(jnp.asarray(1.0 - eps_fd, dtype=jnp.float64))
    fd_drag = float(f_plus - f_minus) / (2.0 * eps_fd)
    fd_torque = float(t_plus - t_minus) / (2.0 * eps_fd)
    assert abs(grad_drag - fd_drag) / abs(fd_drag) < 1.0e-6
    assert abs(grad_torque - fd_torque) / abs(fd_torque) < 1.0e-6
    # Physical scaling: drag ~ R (dR_T/dR ~ R_T / R), torque ~ R^3 (dR_R/dR ~ 3 R_R / R)
    assert abs(grad_drag / float(ev_same.free_resistance[0, 0]) - 1.0) < 1.0e-6
    assert abs(grad_torque / float(ev_same.free_resistance[5, 5]) - 3.0) < 1.0e-6

    # 4. Pose-only differentiation at fixed geometry preserves SymbolicZero fast path
    def _pose_loss(angle: Array) -> Array:
        c, s = jnp.cos(angle), jnp.sin(angle)
        z = jnp.zeros((), dtype=angle.dtype)
        o = jnp.ones((), dtype=angle.dtype)
        rot = jnp.stack(
            (jnp.stack((c, -s, z)), jnp.stack((s, c, z)), jnp.stack((z, z, o)))
        )
        r_world = rotate_resistance_6x6(cache.evaluate().free_resistance, rot)
        return r_world[0, 0] + 0.5 * r_world[0, 1]

    g_pose = jax.grad(_pose_loss)(jnp.asarray(0.4, dtype=jnp.float64))
    assert bool(jnp.isfinite(g_pose))

    # 5. Incompatible geometry schema is refused fail-closed
    other = geom.HelicalScrew(
        radius=0.22,
        length=0.9,
        normalized_wavenumber=1.0,
        modulation=0.25,
        starts=3,
    ).compile()
    with pytest.raises(ValueError, match="schema"):
        cache.evaluate(other)


@pytest.mark.strict_jax
def test_body_frame_mrs_cache_helical_screw_wavenumber_ad() -> None:
    screw_src = geom.HelicalScrew(
        radius=0.22,
        length=0.9,
        normalized_wavenumber=1.1,
        modulation=0.28,
        starts=3,
        feature_id="mrs_screw",
    )
    screw = screw_src.compile()
    prepared = geom.SurfaceQuadraturePlan(
        0.22, mode="separated-quadrature", quadrature_refinement=2, chunk_size=32
    ).prepare(screw)
    cache = BodyFrameMRSCache(screw, prepared, viscosity=1.0, blob_ratio=0.25)

    nu_param = geom.ParameterId("mrs_screw", "normalized_wavenumber")

    def _chiral_coupling(nu_val: Array) -> Array:
        live = screw.with_parameters({nu_param: nu_val})
        return cache.evaluate(live).free_resistance[0, 3]

    nu0 = jnp.asarray(1.1, dtype=jnp.float64)
    val0 = float(_chiral_coupling(nu0))
    assert abs(val0) > 1.0e-3

    grad_nu = float(jax.grad(_chiral_coupling)(nu0))
    eps_fd = 1.0e-5
    fd_nu = float(
        _chiral_coupling(jnp.asarray(1.1 + eps_fd, dtype=jnp.float64))
        - _chiral_coupling(jnp.asarray(1.1 - eps_fd, dtype=jnp.float64))
    ) / (2.0 * eps_fd)
    assert abs(grad_nu - fd_nu) / max(abs(fd_nu), 1.0e-8) < 1.0e-5


@pytest.mark.strict_jax
def test_body_frame_mrs_cache_symbolic_zero_pose_ad_and_bool_leaf() -> None:
    sphere = geom.Capsule(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, 1.0, feature_id="mrs_pose_ad"
    ).compile()
    prepared = geom.SurfaceQuadraturePlan(
        0.55, mode="separated-quadrature", quadrature_refinement=2, chunk_size=32
    ).prepare(sphere)
    cache = BodyFrameMRSCache(sphere, prepared, viscosity=1.2, blob_ratio=0.25)

    # Differentiating w.r.t. position while passing cache as a traced argument
    # enters _held_or_made_mrs_jvp with all-SymbolicZero tangents on (kernel, disc, live)
    # including the bool_ leaf solve_ok.
    def _pose_objective(
        pos: Array,
        angle: Array,
        live_cache: BodyFrameMRSCache,
    ) -> Array:
        ev = live_cache.evaluate()
        c, s = jnp.cos(angle), jnp.sin(angle)
        z = jnp.zeros((), dtype=angle.dtype)
        o = jnp.ones((), dtype=angle.dtype)
        rot = jnp.stack(
            (jnp.stack((c, -s, z)), jnp.stack((s, c, z)), jnp.stack((z, z, o)))
        )
        world_pts = ev.force_points @ rot.T + pos[None, :]
        r_world = rotate_resistance_6x6(ev.free_resistance, rot)
        return jnp.sum(world_pts * world_pts) + r_world[0, 0]

    pos0 = jnp.asarray([0.2, -0.3, 0.4], dtype=jnp.float64)
    ang0 = jnp.asarray(0.5, dtype=jnp.float64)
    g_pos, g_ang = jax.jit(jax.grad(_pose_objective, argnums=(0, 1)))(pos0, ang0, cache)
    assert bool(jnp.all(jnp.isfinite(g_pos)))
    assert bool(jnp.isfinite(g_ang))

    # Forward JVP matches reverse grad to machine precision
    t_pos = jnp.asarray([0.7, -0.4, 0.2], dtype=jnp.float64)
    t_ang = jnp.asarray(0.3, dtype=jnp.float64)
    _, jvp_val = jax.jvp(
        lambda p, a: _pose_objective(p, a, cache),
        (pos0, ang0),
        (t_pos, t_ang),
    )
    expected_dir = jnp.sum(g_pos * t_pos) + g_ang * t_ang
    np.testing.assert_allclose(
        float(jvp_val), float(expected_dir), rtol=1.0e-12, atol=1.0e-12
    )

    # Differentiating w.r.t. PreparedSurfaceDiscretization leaves fails closed
    def _disc_loss(quad_w: Array) -> Array:
        import equinox as eqx

        bad_cache = eqx.tree_at(
            lambda c: c.discretization.quad_reference_weights, cache, quad_w
        )
        return bad_cache.evaluate().free_resistance[0, 0]

    with pytest.raises(ValueError, match="PreparedSurfaceDiscretization"):
        jax.grad(_disc_loss)(cache.discretization.quad_reference_weights)
