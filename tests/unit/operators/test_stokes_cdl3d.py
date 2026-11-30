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
from phydrax.operators.integral.layer_potential._stokes3d import StokesLayerKernel3D
from phydrax.operators.integral.layer_potential._stokes_cdl3d import (
    prepare_stokes_cdl_dp0_3d,
    StokesCDLGeometryBinding3D,
    StokesCDLPolicy3D,
)


def _icosphere_region(
    radius: float,
    subdivisions: int,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    feature_id: str | None = None,
) -> phx.geometry.MeshRegion:
    """Build a watertight outward-oriented icosphere ``MeshRegion``."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.asarray(
        [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )
    verts = verts / np.linalg.norm(verts, axis=1, keepdims=True)
    for _ in range(subdivisions):
        edge_mid: dict[tuple[int, int], int] = {}
        new_verts = list(verts)
        new_faces: list[list[int]] = []

        def _mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in edge_mid:
                m = 0.5 * (new_verts[a] + new_verts[b])
                m = m / float(np.linalg.norm(m))
                edge_mid[key] = len(new_verts)
                new_verts.append(m)
            return edge_mid[key]

        for a, b, c in faces:
            ia, ib, ic = int(a), int(b), int(c)
            ab, bc, ca = _mid(ia, ib), _mid(ib, ic), _mid(ic, ia)
            new_faces.extend([[ia, ab, ca], [ib, bc, ab], [ic, ca, bc], [ab, bc, ca]])
        verts = np.asarray(new_verts, dtype=np.float64)
        faces = np.asarray(new_faces, dtype=np.int32)

    origin = np.asarray(center, dtype=np.float64)[None, :]
    scaled = verts * radius + origin
    return phx.geometry.MeshRegion(
        jnp.asarray(scaled, dtype=jnp.float64),
        jnp.asarray(faces, dtype=jnp.int32),
        feature_id=feature_id,
    )


def _closed_cylinder_region(
    radius: float,
    half_length: float,
    *,
    n_theta: int = 16,
    n_z: int = 4,
    feature_id: str | None = None,
) -> phx.geometry.MeshRegion:
    """Build a watertight outward-oriented closed circular cylinder ``MeshRegion``."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    zs = np.linspace(-half_length, half_length, n_z + 1, dtype=np.float64)

    verts_list: list[list[float]] = []
    for z_val in zs:
        for ang in angles:
            verts_list.append(
                [radius * math.cos(ang), radius * math.sin(ang), float(z_val)]
            )
    bottom_center_idx = len(verts_list)
    verts_list.append([0.0, 0.0, -half_length])
    top_center_idx = len(verts_list)
    verts_list.append([0.0, 0.0, half_length])

    faces_list: list[list[int]] = []
    # Side panels (outward normal)
    for iz in range(n_z):
        row0 = iz * n_theta
        row1 = (iz + 1) * n_theta
        for it in range(n_theta):
            it_next = (it + 1) % n_theta
            a, b = row0 + it, row0 + it_next
            c, d = row1 + it_next, row1 + it
            faces_list.append([a, b, c])
            faces_list.append([a, c, d])
    # Bottom cap (outward normal -e_z)
    for it in range(n_theta):
        it_next = (it + 1) % n_theta
        faces_list.append([bottom_center_idx, it_next, it])
    # Top cap (outward normal +e_z)
    top_row = n_z * n_theta
    for it in range(n_theta):
        it_next = (it + 1) % n_theta
        faces_list.append([top_center_idx, top_row + it, top_row + it_next])

    return phx.geometry.MeshRegion(
        jnp.asarray(verts_list, dtype=jnp.float64),
        jnp.asarray(faces_list, dtype=jnp.int32),
        feature_id=feature_id,
    )


def _brenner_concentric_sphere_factor(lam: float) -> float:
    """Exact Brenner (1961) / Happel & Brenner concentric-sphere drag enhancement."""
    return (1.0 - lam**5) / (1.0 - 2.25 * lam + 2.5 * lam**3 - 2.25 * lam**5 + lam**6)


@pytest.mark.strict_jax
def test_cdl_double_layer_rigid_identity_and_kernel_sign_agreement() -> None:
    sphere = _icosphere_region(1.0, 1, feature_id="sphere-identity")
    policy = StokesCDLPolicy3D(regular_order=4, singular_order=4, max_total_faces=128)
    op = prepare_stokes_cdl_dp0_3d([sphere], viscosity=1.5, policy=policy)

    nf = op.binding.total_face_count
    assert nf == 80
    assert sum(op.pair_counts) == nf * nf
    k_mat = np.asarray(op.double_layer_matrix)

    # 1. Flat-triangle coincident self-interaction blocks are identically zero
    for face in range(nf):
        diag_block = k_mat[3 * face : 3 * face + 3, 3 * face : 3 * face + 3]
        np.testing.assert_array_equal(diag_block, np.zeros((3, 3)))

    # 2. Verify far-pair block sign/value agrees with -StokesLayerKernel3D.source_traction
    kernel = StokesLayerKernel3D(1.5)
    centroids = op.binding.face_centroids
    normals = op.binding.face_normals
    areas = op.binding.face_areas
    # Find antipodal face pair (maximum centroid separation)
    dists = jnp.linalg.norm(centroids[0:1] - centroids, axis=-1)
    far_idx = int(jnp.argmax(dists))
    expected_approx = (
        -kernel.source_traction(centroids[0], centroids[far_idx], normals[far_idx])
        * areas[far_idx]
    )
    actual_block = op.double_layer_matrix[0:3, 3 * far_idx : 3 * far_idx + 3]
    np.testing.assert_allclose(
        np.asarray(actual_block),
        np.asarray(expected_approx),
        rtol=5.0e-2,
        atol=1.0e-4,
    )

    # 3. Exact rigid-body identity:
    #    - Translations are piecewise constant -> exact on DP0 up to quadrature error
    #    - Rotations vary linearly across triangles -> small O(h^2) DP0 residual
    rigid_modes = op.binding.body_nullspaces[0].rigid_velocity_modes
    residual = op.deflated_double_layer_matrix @ rigid_modes
    assert float(jnp.max(jnp.abs(residual[:, :3]))) < 1.0e-4
    assert float(jnp.max(jnp.abs(residual[:, 3:]))) < 3.0e-2


@pytest.mark.strict_jax
def test_cdl_exterior_sphere_drag_and_torque_convergence() -> None:
    mu = 1.4
    radius = 0.85
    exact_drag = 6.0 * math.pi * mu * radius
    exact_torque = 8.0 * math.pi * mu * (radius**3)

    drag_errors: list[float] = []
    torque_errors: list[float] = []
    for subdiv in (1, 2):
        sphere = _icosphere_region(radius, subdiv, feature_id=f"sphere-ext-{subdiv}")
        policy = StokesCDLPolicy3D(
            regular_order=3,
            singular_order=3,
            max_total_faces=400,
        )
        op = prepare_stokes_cdl_dp0_3d([sphere], viscosity=mu, policy=policy)

        # Translation along e_x, e_y, e_z
        for axis in range(3):
            twist = np.zeros((1, 6), dtype=np.float64)
            twist[0, axis] = 1.0
            _, wrenches, solve_res = op.solve_resistance(twist)
            assert bool(solve_res.successful)
            f_vec = np.asarray(wrenches[0, :3])
            t_vec = np.asarray(wrenches[0, 3:])
            if axis == 0:
                drag_errors.append(abs(float(f_vec[0]) - exact_drag) / exact_drag)
            assert abs(float(f_vec[axis]) - exact_drag) / exact_drag < 0.08
            # Off-axis force and cross-coupling torque vanish up to quadrature asymmetry
            off_force = np.delete(f_vec, axis)
            np.testing.assert_allclose(off_force, 0.0, atol=5.0e-4)
            np.testing.assert_allclose(t_vec, 0.0, atol=5.0e-4)

        # Rotation around e_z
        rot_twist = jnp.asarray([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=jnp.float64)
        _, wrenches_r, solve_res_r = op.solve_resistance(rot_twist)
        assert bool(solve_res_r.successful)
        f_rot = np.asarray(wrenches_r[0, :3])
        t_rot = np.asarray(wrenches_r[0, 3:])
        torque_errors.append(abs(float(t_rot[2]) - exact_torque) / exact_torque)
        np.testing.assert_allclose(f_rot, 0.0, atol=5.0e-4)
        np.testing.assert_allclose(t_rot[:2], 0.0, atol=5.0e-4)

    # Clear O(h^2) convergence from 80 faces to 320 faces (~4x error drop)
    assert drag_errors[1] < 0.025
    assert torque_errors[1] < 0.055
    assert drag_errors[1] < 0.35 * drag_errors[0]
    assert torque_errors[1] < 0.35 * torque_errors[0]

    # Regularized cutoff epsilon > 0 matches singular solve smoothly as epsilon -> 0
    sphere_coarse = _icosphere_region(radius, 1, feature_id="sphere-eps")
    op_sing = prepare_stokes_cdl_dp0_3d(
        [sphere_coarse],
        viscosity=mu,
        policy=StokesCDLPolicy3D(regular_order=3, singular_order=3, epsilon=0.0),
    )
    op_reg = prepare_stokes_cdl_dp0_3d(
        [sphere_coarse],
        viscosity=mu,
        policy=StokesCDLPolicy3D(regular_order=3, singular_order=3, epsilon=1.0e-3),
    )
    _, w_sing, _ = op_sing.solve_resistance(jnp.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    _, w_reg, _ = op_reg.solve_resistance(jnp.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
    np.testing.assert_allclose(
        np.asarray(w_reg), np.asarray(w_sing), rtol=2.0e-3, atol=1.0e-6
    )


@pytest.mark.strict_jax
def test_cdl_multi_body_two_spheres_hydrodynamic_shielding() -> None:
    mu = 1.0
    radius = 0.5
    body_a = _icosphere_region(radius, 1, center=(-1.0, 0.0, 0.0), feature_id="sphere-a")
    body_b = _icosphere_region(radius, 1, center=(1.0, 0.0, 0.0), feature_id="sphere-b")
    policy = StokesCDLPolicy3D(regular_order=3, singular_order=3, max_total_faces=256)

    op_single = prepare_stokes_cdl_dp0_3d([body_a], viscosity=mu, policy=policy)
    _, w_single, _ = op_single.solve_resistance(
        jnp.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    )
    f_single = float(w_single[0, 0])

    op_pair = prepare_stokes_cdl_dp0_3d([body_a, body_b], viscosity=mu, policy=policy)
    assert op_pair.binding.body_count == 2
    assert op_pair.binding.body_face_offsets == (0, 80, 160)

    # Assemble full 12x12 grand resistance matrix
    grand_r = np.zeros((12, 12), dtype=np.float64)
    for col in range(12):
        vel = np.zeros((2, 6), dtype=np.float64)
        vel[col // 6, col % 6] = 1.0
        _, wrenches, res = op_pair.solve_resistance(vel)
        assert bool(res.successful)
        grand_r[:, col] = np.asarray(wrenches).reshape(-1)

    # Symmetric positive definite resistance matrix (to discretization tolerance)
    sym_err = float(np.max(np.abs(grand_r - grand_r.T))) / float(np.max(np.abs(grand_r)))
    assert sym_err < 1.0e-2
    eigs = np.linalg.eigvalsh(0.5 * (grand_r + grand_r.T))
    assert float(np.min(eigs)) > 0.0

    # Co-translation along line of centers reduces drag per sphere (hydrodynamic shielding)
    co_vel = jnp.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    _, w_co, res_co = op_pair.solve_resistance(co_vel)
    assert bool(res_co.successful)
    f_a = float(w_co[0, 0])
    f_b = float(w_co[1, 0])
    np.testing.assert_allclose(f_a, f_b, rtol=1.0e-5)
    assert 0.5 * f_single < f_a < f_single


@pytest.mark.strict_jax
def test_cdl_concentric_sphere_in_sphere_matches_brenner_happel() -> None:
    mu = 1.0
    r_cavity = 1.0
    lam = 0.5
    k_exact = _brenner_concentric_sphere_factor(lam)

    # Coarse (80+80=160 faces) vs refined (320+320=640 faces) concentric spheres
    errors: list[float] = []
    for subdiv, max_faces in ((1, 200), (2, 700)):
        inner = _icosphere_region(lam * r_cavity, subdiv, feature_id=f"inner-{subdiv}")
        outer = _icosphere_region(r_cavity, subdiv, feature_id=f"outer-{subdiv}")
        policy = StokesCDLPolicy3D(
            regular_order=3,
            singular_order=3,
            max_total_faces=max_faces,
        )
        op = prepare_stokes_cdl_dp0_3d(
            [inner],
            viscosity=mu,
            cavity_region=outer,
            policy=policy,
        )
        assert op.binding.has_cavity is True
        c_start = op.binding.cavity_face_offset

        # Verify cavity normals explicitly point INWARD into the fluid
        cav_centroids = np.asarray(op.binding.face_centroids[c_start:])
        cav_normals = np.asarray(op.binding.face_normals[c_start:])
        assert np.all(np.sum(cav_centroids * cav_normals, axis=1) < 0.0)

        if subdiv == 1:
            # Verify cavity rigid identity (K_CC @ e_x == +0.5 e_x)
            k_cc = np.asarray(op.double_layer_matrix[3 * c_start :, 3 * c_start :])
            ones_c = np.tile([1.0, 0.0, 0.0], op.binding.cavity_face_count)
            assert float(np.max(np.abs(k_cc @ ones_c - 0.5 * ones_c))) < 1.0e-3

        _, wrenches, res = op.solve_resistance(
            jnp.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=jnp.float64)
        )
        assert bool(res.successful)
        f_drag = float(wrenches[0, 0])
        f_free_analytic = 6.0 * math.pi * mu * (lam * r_cavity)
        k_num = f_drag / f_free_analytic
        assert k_num > 1.0  # confinement strictly increases drag
        errors.append(abs(k_num - k_exact) / k_exact)

    # Monotonic convergence toward exact Brenner/Happel analytical formula (7.2941)
    assert errors[1] < 0.08
    assert errors[1] < 0.35 * errors[0]

    # Also verify a smaller radius ratio lam = 0.3 on coarse mesh
    lam_small = 0.3
    inner_s = _icosphere_region(lam_small, 1, feature_id="inner-03")
    outer_s = _icosphere_region(1.0, 1, feature_id="outer-03")
    op_s = prepare_stokes_cdl_dp0_3d(
        [inner_s],
        viscosity=mu,
        cavity_region=outer_s,
        policy=StokesCDLPolicy3D(regular_order=3, singular_order=3, max_total_faces=200),
    )
    _, w_s, res_s = op_s.solve_resistance(
        jnp.asarray([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64)
    )
    assert bool(res_s.successful)
    k_small_num = float(w_s[0, 2]) / (6.0 * math.pi * mu * lam_small)
    k_small_exact = _brenner_concentric_sphere_factor(lam_small)
    assert k_small_num > 1.5
    assert abs(k_small_num - k_small_exact) / k_small_exact < 0.15


@pytest.mark.strict_jax
def test_cdl_sphere_in_cylinder_cavity_drag_enhancement() -> None:
    mu = 1.0
    a = 0.35
    r_cyl = 1.0
    sphere = _icosphere_region(a, 1, feature_id="cyl-inner-sphere")
    cylinder = _closed_cylinder_region(
        r_cyl, 2.0, n_theta=16, n_z=8, feature_id="outer-cylinder"
    )
    policy = StokesCDLPolicy3D(regular_order=3, singular_order=3, max_total_faces=400)

    op_free = prepare_stokes_cdl_dp0_3d([sphere], viscosity=mu, policy=policy)
    op_cyl = prepare_stokes_cdl_dp0_3d(
        [sphere], viscosity=mu, cavity_region=cylinder, policy=policy
    )

    twist_z = jnp.asarray([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64)
    _, w_free, res_free = op_free.solve_resistance(twist_z)
    _, w_cyl, res_cyl = op_cyl.solve_resistance(twist_z)
    assert bool(res_free.successful)
    assert bool(res_cyl.successful)

    ratio = float(w_cyl[0, 2]) / float(w_free[0, 2])
    # Bohlin (1960) infinite-cylinder drag factor at lam = 0.35 is 2.8880
    assert 2.2 < ratio < 3.2


@pytest.mark.strict_jax
def test_cdl_contract_refusals_and_policy_limits() -> None:
    sphere = _icosphere_region(0.5, 1, feature_id="s-ok")

    with pytest.raises(ValueError, match="at least 2"):
        StokesCDLPolicy3D(regular_order=1)
    with pytest.raises(ValueError, match="nonnegative"):
        StokesCDLPolicy3D(epsilon=-0.1)
    with pytest.raises(ValueError, match="at least one body"):
        StokesCDLGeometryBinding3D([])

    # Overlapping mobile bodies refused
    overlapping = _icosphere_region(
        0.5, 1, center=(0.4, 0.0, 0.0), feature_id="s-overlap"
    )
    with pytest.raises(ValueError, match="intersects"):
        StokesCDLGeometryBinding3D([sphere, overlapping])

    # Body not strictly enclosed in cavity refused
    small_cavity = _icosphere_region(0.4, 1, feature_id="cav-too-small")
    with pytest.raises(ValueError, match="strictly enclosed"):
        StokesCDLGeometryBinding3D([sphere], cavity_region=small_cavity)

    # Policy face-count and matrix-byte refusals
    with pytest.raises(ValueError, match="max_total_faces"):
        prepare_stokes_cdl_dp0_3d(
            [sphere],
            viscosity=1.0,
            policy=StokesCDLPolicy3D(max_total_faces=16),
        )
    with pytest.raises(ValueError, match="max_matrix_bytes"):
        prepare_stokes_cdl_dp0_3d(
            [sphere],
            viscosity=1.0,
            policy=StokesCDLPolicy3D(max_total_faces=128, max_matrix_bytes=1024),
        )


@pytest.mark.strict_jax
@pytest.mark.parametrize("radius", [10.0e-6, 20.0e-6, 1.0], ids=["10um", "20um", "1m"])
def test_cdl_si_microscale_equilibration_conditioning_and_accuracy(
    radius: float,
) -> None:
    mu = 1.0e-3
    sphere = _icosphere_region(radius, 1, feature_id=f"sphere-scale-{radius:.0e}")
    policy = StokesCDLPolicy3D(regular_order=3, singular_order=3, max_total_faces=128)
    op = prepare_stokes_cdl_dp0_3d([sphere], viscosity=mu, policy=policy)

    # Equilibrated bordered system must have O(1) scale-invariant condition number
    cond = float(np.linalg.cond(np.asarray(op.system_matrix)))
    assert math.isfinite(cond)
    assert cond < 200.0

    # Translation drag and rotation torque match Stokes exact formulas across 5 decades
    exact_drag = 6.0 * math.pi * mu * radius
    exact_torque = 8.0 * math.pi * mu * (radius**3)
    _, w_trans, res_t = op.solve_resistance(
        jnp.asarray([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=jnp.float64)
    )
    _, w_rot, res_r = op.solve_resistance(
        jnp.asarray([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=jnp.float64)
    )
    assert bool(res_t.successful)
    assert bool(res_r.successful)
    assert abs(float(w_trans[0, 0]) - exact_drag) / exact_drag < 0.08
    assert abs(float(w_rot[0, 5]) - exact_torque) / exact_torque < 0.16


@pytest.mark.strict_jax
def test_cdl_solve_resistance_jit_and_grad() -> None:
    mu = 1.0e-3
    radius = 10.0e-6
    sphere = _icosphere_region(radius, 1, feature_id="sphere-jit-grad")
    op = prepare_stokes_cdl_dp0_3d(
        [sphere],
        viscosity=mu,
        policy=StokesCDLPolicy3D(regular_order=3, singular_order=3, max_total_faces=128),
    )

    @jax.jit
    def _power(vel: jax.Array) -> jax.Array:
        _, wrenches, _ = op.solve_resistance(vel)
        return jnp.sum(vel * wrenches)

    vel0 = jnp.asarray([[1.0e-3, -0.5e-3, 0.2e-3, 2.0, -1.0, 0.5]], dtype=jnp.float64)
    val = _power(vel0)
    grad_v = jax.jit(jax.grad(_power))(vel0)
    assert bool(jnp.isfinite(val))
    assert bool(jnp.all(jnp.isfinite(grad_v)))

    # Gradient of dissipation power P(v) = v^T R v equals (R + R^T) v ~ 2 * wrenches
    _, wrenches0, res0 = op.solve_resistance(vel0)
    assert bool(res0.successful)
    np.testing.assert_allclose(
        np.asarray(grad_v),
        np.asarray(2.0 * wrenches0),
        rtol=2.0e-2,
        atol=1.0e-18,
    )
