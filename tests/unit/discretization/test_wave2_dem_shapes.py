#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for Wave-2 DEM shapes, symplectic rotation, VLS-DEM, flexible DEM, and clumps."""

from __future__ import annotations

import math
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.discretization.particle import (
    AxisymmetricRevolutionBarrierPlan,
    compute_overlap_corrected_clump_properties,
    DeformableDEMMembranePlan,
    discrete_gradient_normal_force,
    evaluate_vls_dem_contact,
    evaluate_vls_dem_voxel_contact,
    HelicalScrewBarrierPlan,
    knn_surface_node_warm_start,
    LevelSetRigidShapeSetPlan,
    LevelSetShapeTemplatePlan,
    no_squish_rotate,
    NurbsBarrierPlan,
    obb_sat_separated,
    PatchReducedTriangleContactPlan,
    PFacetMembranePlan,
    poly_superellipsoid_curvature,
    poly_superellipsoid_pair_contact,
    PolySuperEllipsoidContactPlan,
    PolySuperEllipsoidSetPlan,
    PotentialBlockShapePlan,
    PotentialParticleShapePlan,
    pullback_deformable_level_set,
    quaternion_rotation_matrix,
    SweptCapsuleChainPlan,
    symplectic_free_rigid_rotation,
)
from phydrax.discretization.particle._rigid_body import (
    cayley_gyroscopic_velocity_update,
    CayleyGyroscopicResult,
)
from phydrax.linalg import SmallLinearSolvePlan


pytestmark = pytest.mark.strict_jax


def _axis_angle_quaternion(axis: np.ndarray, angle: float) -> np.ndarray:
    unit = axis / np.linalg.norm(axis)
    return np.asarray(
        [math.cos(0.5 * angle), *(math.sin(0.5 * angle) * unit)], dtype=np.float64
    )


def _central_fd_gradient(
    fn: Callable[[Array], Array],
    point: Array,
    eps: float = 1.0e-6,
) -> np.ndarray:
    base = np.asarray(point, dtype=np.float64)
    grad = np.zeros_like(base)
    flat_grad = grad.reshape(-1)
    for idx in range(base.size):
        step = np.zeros((base.size,), dtype=np.float64)
        step[idx] = eps
        delta = jnp.asarray(step.reshape(base.shape), dtype=jnp.float64)
        plus = float(fn(point + delta))
        minus = float(fn(point - delta))
        flat_grad[idx] = (plus - minus) / (2.0 * eps)
    return grad


def _cube_planes(half_width: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    offsets = np.full((6,), half_width, dtype=np.float64)
    return normals, offsets


def _octahedron_planes(inradius: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    normals = np.array(
        [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    ) / math.sqrt(3.0)
    offsets = np.full((8,), inradius, dtype=np.float64)
    return normals, offsets


# ---------------------------------------------------------------------------
# 1. Miller-Kamberaj symplectic NO_SQUISH rotation
# ---------------------------------------------------------------------------


def test_no_squish_dzhanibekov_ten_thousand_steps_and_reversibility() -> None:
    principal_inertia = jnp.asarray([1.0, 2.0, 3.5], dtype=jnp.float64)
    q0 = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    # Initial spin almost entirely along unstable intermediate axis (axis 1).
    l0 = jnp.asarray([0.05, 4.0, 0.05], dtype=jnp.float64)
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)

    def scan_step(
        carry: tuple[Array, Array], _: None
    ) -> tuple[tuple[Array, Array], tuple[Array, Array]]:
        q_next, l_next = no_squish_rotate(carry[0], carry[1], principal_inertia, dt)
        return (q_next, l_next), (q_next, l_next)

    (qf, lf), (qs, ls) = jax.jit(
        lambda init: jax.lax.scan(scan_step, init, None, length=10000)
    )((q0, l0))

    e0 = 0.5 * jnp.sum(l0 * l0 / principal_inertia)
    energies = 0.5 * jnp.sum(ls * ls / principal_inertia[None, :], axis=-1)
    rel_energy_drift = float(jnp.max(jnp.abs(energies - e0)) / e0)
    assert rel_energy_drift < 1.0e-6

    l0_norm = jnp.linalg.norm(l0)
    l_norms = jnp.linalg.norm(ls, axis=-1)
    rel_l_norm_drift = float(jnp.max(jnp.abs(l_norms - l0_norm)) / l0_norm)
    assert rel_l_norm_drift < 1.0e-12

    # World angular momentum vector L_world = R(q) L_body is conserved to machine precision.
    l_world_0 = quaternion_rotation_matrix(q0) @ l0
    l_world_f = quaternion_rotation_matrix(qf) @ lf
    assert float(jnp.linalg.norm(l_world_f - l_world_0) / l0_norm) < 1.0e-12

    # Verify Dzhanibekov tennis-racket intermediate-axis flip actually occurred.
    assert float(jnp.min(ls[:, 1])) < -3.0
    assert bool(jnp.all(qs[:, 0] >= 0.0))
    np.testing.assert_allclose(jnp.linalg.norm(qs, axis=-1), 1.0, atol=1.0e-14)

    # Exact time-reversibility: forward(dt) then backward(-dt) == identity.
    q_fwd, l_fwd = no_squish_rotate(q0, l0, principal_inertia, 0.05, substeps=3)
    q_back, l_back = no_squish_rotate(q_fwd, l_fwd, principal_inertia, -0.05, substeps=3)
    np.testing.assert_allclose(q_back, q0, atol=1.0e-13)
    np.testing.assert_allclose(l_back, l0, atol=1.0e-13)

    # Full differentiability through jax.grad matching finite differences.
    def scalar_loss(momentum: Array) -> Array:
        q_out, l_out = no_squish_rotate(q0, momentum, principal_inertia, 0.02, substeps=4)
        return jnp.sum(q_out * jnp.asarray([1.0, 2.0, -1.5, 0.7])) + 0.5 * jnp.sum(
            l_out * l_out
        )

    grad_ad = jax.grad(scalar_loss)(l0)
    grad_fd = _central_fd_gradient(scalar_loss, l0)
    np.testing.assert_allclose(grad_ad, grad_fd, rtol=1.0e-6, atol=1.0e-8)


def test_symplectic_free_rigid_rotation_general_inertia_and_grad() -> None:
    principal = np.array([0.8, 1.7, 3.1], dtype=np.float64)
    q_frame = _axis_angle_quaternion(np.array([0.3, -0.7, 0.5]), 0.9)
    rot_frame = np.asarray(quaternion_rotation_matrix(jnp.asarray(q_frame)))
    inertia_full = jnp.asarray(rot_frame @ np.diag(principal) @ rot_frame.T)

    q0 = jnp.asarray(_axis_angle_quaternion(np.array([0.2, 0.5, -0.4]), 0.6))
    omega0 = jnp.asarray([0.4, 3.2, -0.7], dtype=jnp.float64)
    dt = jnp.asarray(2.0e-3, dtype=jnp.float64)

    def step_fn(carry: tuple[Array, Array], _: None) -> tuple[tuple[Array, Array], None]:
        return symplectic_free_rigid_rotation(
            carry[0], carry[1], inertia_full, dt, substeps=2
        ), None

    (qf, omegaf), _ = jax.jit(lambda init: jax.lax.scan(step_fn, init, None, length=500))(
        (q0, omega0)
    )

    r0 = quaternion_rotation_matrix(q0)
    rf = quaternion_rotation_matrix(qf)
    lw0 = r0 @ inertia_full @ r0.T @ omega0
    lwf = rf @ inertia_full @ rf.T @ omegaf
    e0 = 0.5 * jnp.dot(omega0, lw0)
    ef = 0.5 * jnp.dot(omegaf, lwf)
    assert float(jnp.abs(ef - e0) / e0) < 1.0e-6
    assert float(jnp.linalg.norm(lwf - lw0) / jnp.linalg.norm(lw0)) < 1.0e-11
    assert float(qf[0]) >= 0.0

    # Time reversibility on off-diagonal inertia tensor.
    q1, w1 = symplectic_free_rigid_rotation(q0, omega0, inertia_full, 0.04, substeps=2)
    qb, wb = symplectic_free_rigid_rotation(q1, w1, inertia_full, -0.04, substeps=2)
    np.testing.assert_allclose(qb, q0, atol=1.0e-12)
    np.testing.assert_allclose(wb, omega0, atol=1.0e-12)

    # Differentiability wrt world angular velocity matching FD.
    def omega_loss(w: Array) -> Array:
        q_o, w_o = symplectic_free_rigid_rotation(q0, w, inertia_full, 0.03, substeps=2)
        return jnp.sum(q_o * jnp.asarray([0.5, -1.0, 0.8, 1.2])) + jnp.sum(w_o * w_o)

    g_ad = jax.grad(omega_loss)(omega0)
    g_fd = _central_fd_gradient(omega_loss, omega0)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1.0e-6, atol=1.0e-8)

    with pytest.raises(ValueError, match="substeps"):
        no_squish_rotate(q0, omega0, principal, dt, substeps=0)


# ---------------------------------------------------------------------------
# 2. PotentialParticleShapePlan & PotentialBlockShapePlan
# ---------------------------------------------------------------------------


def test_potential_particle_rotated_cube_octahedron_and_kkt_grad() -> None:
    cube_n, cube_d = _cube_planes(0.5)
    oct_n, oct_d = _octahedron_planes(0.5)

    # Heterogeneous face counts (6 vs 8) in one batched plan using plane_mask.
    normals = np.zeros((2, 8, 3), dtype=np.float64)
    offsets = np.ones((2, 8), dtype=np.float64)
    mask = np.zeros((2, 8), dtype=np.bool_)
    normals[0, :6] = cube_n
    offsets[0, :6] = cube_d
    mask[0, :6] = True
    normals[1, :8] = oct_n
    offsets[1, :8] = oct_d
    mask[1, :8] = True

    plan = PotentialParticleShapePlan(
        normals,
        offsets,
        rounding_radius=np.array([0.05, 0.06], dtype=np.float64),
        sphericality=np.array([0.1, 0.15], dtype=np.float64),
        sphere_radius=np.array([0.85, 0.85], dtype=np.float64),
        plane_mask=mask,
    )
    # Center is strictly inside: f(0) = -1.
    np.testing.assert_allclose(
        plan.local_potential(jnp.zeros((2, 3)), jnp.asarray([0, 1], dtype=jnp.int32)),
        -1.0,
        atol=1.0e-14,
    )

    q_a = _axis_angle_quaternion(np.array([0.0, 0.0, 1.0]), 0.25)
    q_b = _axis_angle_quaternion(np.array([0.3, 0.8, 0.2]), 0.45)
    ori = jnp.asarray(np.stack((q_a, q_b)), dtype=jnp.float64)

    resolve_jit = jax.jit(
        lambda p, q: plan.resolve_contacts(
            p, q, jnp.asarray([0], dtype=jnp.int32), jnp.asarray([1], dtype=jnp.int32)
        )
    )

    # Overlapping configuration.
    pos_ov = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.08, -0.05]], dtype=jnp.float64)
    res_ov = resolve_jit(pos_ov, ori)
    assert bool(res_ov.converged[0])
    assert float(res_ov.overlap[0]) > 0.0
    assert float(res_ov.gap[0]) < 0.0
    assert float(res_ov.normal[0, 0]) < -0.5  # points from right (B) to left (A)
    np.testing.assert_allclose(jnp.linalg.norm(res_ov.normal[0]), 1.0, atol=1.0e-13)

    # Separated configuration.
    pos_sep = jnp.asarray([[0.0, 0.0, 0.0], [1.8, 0.08, -0.05]], dtype=jnp.float64)
    res_sep = resolve_jit(pos_sep, ori)
    assert bool(res_sep.converged[0])
    assert float(res_sep.overlap[0]) == 0.0
    assert float(res_sep.gap[0]) > 0.1

    # Exact KKT IFT jax.grad vs finite differences wrt both positions and orientations.
    grad_pos_ad = jax.jit(jax.grad(lambda p: resolve_jit(p, ori).gap[0]))(pos_ov)
    grad_pos_fd = _central_fd_gradient(lambda p: resolve_jit(p, ori).gap[0], pos_ov)
    np.testing.assert_allclose(grad_pos_ad, grad_pos_fd, rtol=1.0e-6, atol=1.0e-7)

    grad_ori_ad = jax.jit(jax.grad(lambda q: resolve_jit(pos_ov, q).gap[0]))(ori)
    grad_ori_fd = _central_fd_gradient(lambda q: resolve_jit(pos_ov, q).gap[0], ori)
    np.testing.assert_allclose(grad_ori_ad, grad_ori_fd, rtol=1.0e-5, atol=1.0e-6)


def test_potential_block_analytic_center_joint_selection_and_grad() -> None:
    cube_n, cube_d = _cube_planes(0.5)
    # Assign distinct rock-joint parameters to each of the 6 faces.
    cohesion = np.broadcast_to(
        np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0], dtype=np.float64), (2, 6)
    ).copy()
    friction = np.broadcast_to(
        np.array([0.15, 0.25, 0.35, 0.45, 0.55, 0.65], dtype=np.float64), (2, 6)
    ).copy()
    kn = np.broadcast_to(
        np.array([1.0e5, 2.0e5, 3.0e5, 4.0e5, 5.0e5, 6.0e5], dtype=np.float64), (2, 6)
    ).copy()
    ks = 0.5 * kn

    plan = PotentialBlockShapePlan(
        np.stack((cube_n, cube_n)),
        np.stack((cube_d, cube_d)),
        face_cohesion=cohesion,
        face_friction=friction,
        face_normal_stiffness=kn,
        face_shear_stiffness=ks,
    )
    ori_id = jnp.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64)
    resolve_jit = jax.jit(
        lambda p, q: plan.resolve_contacts(
            p, q, jnp.asarray([0], dtype=jnp.int32), jnp.asarray([1], dtype=jnp.int32)
        )
    )

    # Contact along +x face of block 0 (face 0) and -x face of block 1 (face 1).
    pos_x = jnp.asarray([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0]], dtype=jnp.float64)
    rx = resolve_jit(pos_x, ori_id)
    assert bool(rx.converged[0]) and bool(rx.overlapping[0])
    np.testing.assert_allclose(rx.overlap[0], 0.2, atol=1.0e-10)
    np.testing.assert_allclose(rx.gap[0], -0.2, atol=1.0e-10)
    np.testing.assert_allclose(rx.contact_point[0], [0.4, 0.0, 0.0], atol=1.0e-10)
    np.testing.assert_allclose(rx.normal[0], [-1.0, 0.0, 0.0], atol=1.0e-10)
    assert int(rx.left_active_face[0]) == 0
    assert int(rx.right_active_face[0]) == 1
    np.testing.assert_allclose(rx.cohesion[0], 10.0)
    np.testing.assert_allclose(rx.friction[0], 0.15)
    np.testing.assert_allclose(
        rx.normal_stiffness[0], 2.0 * 1.0e5 * 2.0e5 / (1.0e5 + 2.0e5)
    )

    # Contact along +z face of block 0 (face 4) and -z face of block 1 (face 5).
    pos_z = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.85]], dtype=jnp.float64)
    rz = resolve_jit(pos_z, ori_id)
    assert bool(rz.converged[0]) and bool(rz.overlapping[0])
    assert int(rz.left_active_face[0]) == 4
    assert int(rz.right_active_face[0]) == 5
    np.testing.assert_allclose(rz.cohesion[0], 50.0)
    np.testing.assert_allclose(rz.friction[0], 0.55)
    np.testing.assert_allclose(rz.overlap[0], 0.15, atol=1.0e-10)

    # Separated configuration.
    pos_sep = jnp.asarray([[0.0, 0.0, 0.0], [1.3, 0.0, 0.0]], dtype=jnp.float64)
    r_sep = resolve_jit(pos_sep, ori_id)
    assert not bool(r_sep.overlapping[0])
    np.testing.assert_allclose(r_sep.overlap[0], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(r_sep.gap[0], 0.3, atol=1.0e-4)

    # Differentiable analytic-center overlap and normal force wrt rotated block poses.
    q_rot = _axis_angle_quaternion(np.array([0.2, 0.4, 0.9]), 0.3)
    ori_rot = jnp.asarray(
        np.stack((np.array([1.0, 0.0, 0.0, 0.0]), q_rot)), dtype=jnp.float64
    )
    pos_rot = jnp.asarray([[0.0, 0.0, 0.0], [0.85, 0.05, 0.03]], dtype=jnp.float64)
    g_ad = jax.jit(jax.grad(lambda p: resolve_jit(p, ori_rot).overlap[0]))(pos_rot)
    g_fd = _central_fd_gradient(lambda p: resolve_jit(p, ori_rot).overlap[0], pos_rot)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1.0e-4, atol=1.0e-5)


# ---------------------------------------------------------------------------
# 3. PolySuperEllipsoidSetPlan, 15-axis OBB SAT, homotopy (eps=8), Hessian curvature, IFT AD
# ---------------------------------------------------------------------------


def test_poly_superellipsoid_asymmetric_homotopy_curvature_obb_and_ift() -> None:
    # Exact analytical Hessian curvature matches analytic sphere and triaxial ellipsoid.
    km_s, kg_s, kp_s, ok_s = poly_superellipsoid_curvature(
        np.array([2.5, 0.0, 0.0]),
        np.array([2.5, 2.5, 2.5]),
        np.array([2.5, 2.5, 2.5]),
        2.0,
        2.0,
    )
    assert bool(ok_s)
    np.testing.assert_allclose(km_s, 1.0 / 2.5, atol=1.0e-13)
    np.testing.assert_allclose(kg_s, 1.0 / 6.25, atol=1.0e-13)
    np.testing.assert_allclose(kp_s, [1.0 / 2.5, 1.0 / 2.5], atol=1.0e-13)

    a, b, c = 2.0, 3.0, 4.0
    km_e, kg_e, kp_e, ok_e = poly_superellipsoid_curvature(
        np.array([a, 0.0, 0.0]),
        np.array([a, b, c]),
        np.array([a, b, c]),
        2.0,
        2.0,
    )
    assert bool(ok_e)
    np.testing.assert_allclose(km_e, 0.5 * (a / b**2 + a / c**2), atol=1.0e-13)
    np.testing.assert_allclose(kg_e, a**2 / (b**2 * c**2), atol=1.0e-13)
    np.testing.assert_allclose(kp_e, sorted([a / b**2, a / c**2]), atol=1.0e-13)

    # 15-axis OBB SAT test including rotated boxes.
    rot_a = jnp.eye(3, dtype=jnp.float64)
    q_edge = _axis_angle_quaternion(np.array([1.0, 1.0, 0.0]), math.pi / 4.0)
    rot_b = quaternion_rotation_matrix(jnp.asarray(q_edge))
    half = np.array([0.5, 0.5, 0.5], dtype=np.float64)
    sep_far, bound_far = obb_sat_separated(
        np.zeros(3), rot_a, half, np.array([1.5, 0.0, 0.0]), rot_b, half
    )
    assert bool(sep_far) and float(bound_far) > 0.0
    sep_ov, bound_ov = obb_sat_separated(
        np.zeros(3), rot_a, half, np.array([0.8, 0.0, 0.0]), rot_b, half
    )
    assert not bool(sep_ov) and float(bound_ov) < 0.0

    # Asymmetric 6-semi-axis high-blockiness (eps=8) grains with homotopy & warm-start.
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0, 1], dtype=jnp.int64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    a_pos = np.array([[0.65, 0.45, 0.50], [0.50, 0.50, 0.50]], dtype=np.float64)
    a_neg = np.array([[0.30, 0.45, 0.40], [0.40, 0.50, 0.50]], dtype=np.float64)
    contact_plan = PolySuperEllipsoidContactPlan(homotopy_steps=5, iterations=28)
    plan = PolySuperEllipsoidSetPlan(
        a_pos,
        a_neg,
        np.array([8.0, 8.0], dtype=np.float64),
        np.array([8.0, 8.0], dtype=np.float64),
        np.array([0, 0], dtype=np.int32),
        contact_geometry=contact_plan,
    )
    shapes = plan.prepare(particles)
    assert float(shapes.volumes[0]) > 0.0

    q_rot = _axis_angle_quaternion(np.array([0.2, -0.3, 0.9]), 0.35)
    ori = jnp.asarray(
        np.stack((np.array([1.0, 0.0, 0.0, 0.0]), q_rot)), dtype=jnp.float64
    )
    resolve_jit = jax.jit(
        lambda p, q: poly_superellipsoid_pair_contact(
            contact_plan,
            shapes,
            p,
            q,
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([1], dtype=jnp.int32),
        )
    )

    # Verify COM-centered +x lobe vs -x lobe asymmetry and OBB rejection.
    # Body 0 COM shifts toward its larger +x lobe (a_pos=0.65 vs a_neg=0.30);
    # +x reach (a_pos - com_x) exceeds -x reach (a_neg + com_x) for asymmetric lobes.
    ori_id = jnp.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64)
    res_plus = resolve_jit(
        jnp.asarray([[0.0, 0.0, 0.0], [0.88, 0.0, 0.0]], dtype=jnp.float64), ori_id
    )
    res_minus = resolve_jit(
        jnp.asarray([[0.0, 0.0, 0.0], [-1.05, 0.0, 0.0]], dtype=jnp.float64), ori_id
    )
    assert bool(res_plus.valid[0]) and float(res_plus.overlap[0]) > 0.04
    assert bool(res_minus.obb_rejected[0]) and float(res_minus.overlap[0]) == 0.0

    # Rotated eps=8 homotopy convergence + warm-start parity + IFT jax.grad vs FD.
    pos = jnp.asarray([[0.0, 0.0, 0.0], [0.88, 0.07, -0.04]], dtype=jnp.float64)
    res = resolve_jit(pos, ori)
    assert bool(res.valid[0]) and not bool(res.obb_rejected[0])
    assert float(res.residual[0]) < 1.0e-10
    assert float(res.overlap[0]) > 0.0

    res_warm = jax.jit(
        lambda p, w: poly_superellipsoid_pair_contact(
            contact_plan,
            shapes,
            p,
            ori,
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([1], dtype=jnp.int32),
            warm_start=w,
        )
    )(pos, res.kkt_state)
    np.testing.assert_allclose(res_warm.gap, res.gap, atol=1.0e-12)
    np.testing.assert_allclose(res_warm.normal, res.normal, atol=1.0e-12)

    g_pos_ad = jax.jit(jax.grad(lambda p: resolve_jit(p, ori).gap[0]))(pos)
    g_pos_fd = _central_fd_gradient(lambda p: resolve_jit(p, ori).gap[0], pos)
    np.testing.assert_allclose(g_pos_ad, g_pos_fd, rtol=1.0e-6, atol=1.0e-7)

    g_ori_ad = jax.jit(jax.grad(lambda q: resolve_jit(pos, q).gap[0]))(ori)
    g_ori_fd = _central_fd_gradient(lambda q: resolve_jit(pos, q).gap[0], ori)
    np.testing.assert_allclose(g_ori_ad, g_ori_fd, rtol=1.0e-5, atol=1.0e-6)


# ---------------------------------------------------------------------------
# 4. VLS-DEM, k-NN warm-start, Discrete-Gradient energy conservation, Reference-Map pullback
# ---------------------------------------------------------------------------


def test_vls_dem_concave_dimpled_grain_and_voxel_wrapper() -> None:
    # Concave U-shaped / dimpled grain: outer sphere R=0.5 with spherical cavity at x=+0.45.
    def dimpled_grain(x: Array) -> Array:
        outer = jnp.linalg.norm(x) - 0.5
        cavity = jnp.linalg.norm(x - jnp.asarray([0.45, 0.0, 0.0])) - 0.25
        return jnp.maximum(outer, -cavity)

    def probe_sphere(x: Array) -> Array:
        return jnp.linalg.norm(x) - 0.22

    q_id = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    pos_a = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    ext_a = np.array([0.55, 0.55, 0.55], dtype=np.float64)
    ext_b = np.array([0.25, 0.25, 0.25], dtype=np.float64)

    # Probe sitting inside the concave dimple cavity with smaller overlap than rim impact.
    res_cavity = evaluate_vls_dem_contact(
        dimpled_grain,
        probe_sphere,
        pos_a,
        q_id,
        jnp.asarray([0.52, 0.0, 0.0]),
        q_id,
        ext_a,
        ext_b,
        stiffness=100.0,
        smearing_width=0.015,
        quadrature_resolution=14,
    )
    pos_rim = jnp.asarray([0.42, 0.22, 0.0], dtype=jnp.float64)
    res_rim = evaluate_vls_dem_contact(
        dimpled_grain,
        probe_sphere,
        pos_a,
        q_id,
        pos_rim,
        q_id,
        ext_a,
        ext_b,
        stiffness=100.0,
        smearing_width=0.02,
        quadrature_resolution=14,
        energy_exponent=1.5,
    )
    assert bool(res_rim.overlapping) and bool(res_rim.aabe_nonempty)
    assert float(res_rim.overlap_volume) > float(res_cavity.overlap_volume)
    assert float(res_rim.overlap_energy) > 0.0
    np.testing.assert_allclose(jnp.linalg.norm(res_rim.normal), 1.0, atol=1.0e-12)

    # Energy gradient via jax.grad matches FD.
    def vls_energy(pa: Array) -> Array:
        return evaluate_vls_dem_contact(
            dimpled_grain,
            probe_sphere,
            pa,
            q_id,
            pos_rim,
            q_id,
            ext_a,
            ext_b,
            stiffness=100.0,
            smearing_width=0.02,
            quadrature_resolution=12,
            energy_exponent=1.5,
        ).overlap_energy

    g_ad = jax.grad(vls_energy)(pos_a)
    g_fd = _central_fd_gradient(vls_energy, pos_a)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1.0e-5, atol=1.0e-7)

    # Separated AABE returns zero overlap cleanly.
    res_far = evaluate_vls_dem_contact(
        dimpled_grain,
        probe_sphere,
        pos_a,
        q_id,
        jnp.asarray([3.0, 0.0, 0.0]),
        q_id,
        ext_a,
        ext_b,
    )
    assert not bool(res_far.aabe_nonempty)
    assert float(res_far.overlap_volume) == 0.0

    # Voxel PreparedLevelSetRigidShapeSet wrapper smoke test.
    depth = 3
    resolution = 2**depth
    coords = np.stack(
        np.meshgrid(*([np.arange(resolution)] * 3), indexing="ij"), axis=-1
    ).reshape(-1, 3)
    grid = phx.discretization.SparseVoxelGridPlan(
        phx.discretization.MortonAddressPlan((-1.0,) * 3, (1.0,) * 3, depth),
        brick_size=2,
        brick_capacity=(resolution // 2) ** 3,
    ).prepare(coords)
    geom = phx.geometry.Sphere((0.0,) * 3, 0.5, feature_id="vls-sphere").compile()
    samples = phx.geometry.VoxelGeometrySamplingPlan(
        grid,
        enclosure=phx.geometry.ExactSDFEnclosureCertificate(geom.field_certificate),
        enclosure_geometry=geom,
    ).sample_level_set(geom)
    template = LevelSetShapeTemplatePlan(
        samples,
        np.arange(6, dtype=np.int64),
        np.array(
            [
                [0.5, 0, 0],
                [-0.5, 0, 0],
                [0, 0.5, 0],
                [0, -0.5, 0],
                [0, 0, 0.5],
                [0, 0, -0.5],
            ],
            dtype=np.float64,
        ),
        np.full((6,), math.pi / 6.0, dtype=np.float64),
        0,
        exact_volume=4.0 * math.pi * 0.5**3 / 3.0,
        exact_center_of_mass=np.zeros(3),
        exact_inertia_per_mass=0.1 * np.eye(3),
    )
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0, 1], dtype=jnp.int64),
        jnp.ones(2, dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    prepared = LevelSetRigidShapeSetPlan(
        (template,),
        np.zeros(2, dtype=np.int32),
        np.zeros(2, dtype=np.int32),
        maximum_contact_routes=12,
        maximum_candidate_slots=12,
    ).prepare(particles)
    kin = prepared.bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]]),
        jnp.zeros((2, 3)),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]),
        jnp.zeros((2, 3)),
    )
    vox_res = evaluate_vls_dem_voxel_contact(
        prepared,
        kin,
        0,
        1,
        stiffness=50.0,
        smearing_width=0.05,
        quadrature_resolution=10,
    )
    assert bool(vox_res.overlapping) and float(vox_res.overlap_volume) > 0.0


def test_knn_warm_start_discrete_gradient_and_reference_map_pullback() -> None:
    # 1. k-NN surface-node warm-start with active mask.
    nodes = np.array(
        [[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
        dtype=np.float64,
    )
    queries = np.array([[0.05, 0.0, 0.0], [0.9, 0.0, 0.0]], dtype=np.float64)
    knn = knn_surface_node_warm_start(
        nodes,
        queries,
        2,
        node_mask=np.array([False, True, True, True], dtype=np.bool_),
    )
    np.testing.assert_array_equal(knn.indices, [[1, 2], [2, 1]])
    np.testing.assert_allclose(knn.distances, [[0.15, 0.95], [0.1, 0.7]], atol=1.0e-14)
    assert bool(jnp.all(knn.valid))

    # 2. Discrete-gradient exact discrete energy conservation along nonlinear curved 3-D path.
    path = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.12, -0.08, 0.05],
            [0.27, 0.14, -0.09],
            [0.19, 0.25, 0.11],
            [-0.04, 0.07, 0.02],
        ],
        dtype=jnp.float64,
    )

    def gap_fn(x: Array) -> Array:
        r = jnp.linalg.norm(x - jnp.asarray([0.6, -0.4, 0.3]))
        return r + 0.15 * jnp.sin(3.0 * x[0]) * jnp.cos(2.0 * x[1])

    def potential_fn(delta: Array) -> Array:
        return 200.0 * delta**2.5

    total_work = 0.0
    for step in range(path.shape[0] - 1):
        x_old = path[step]
        x_new = path[step + 1]
        d_old = gap_fn(x_old)
        d_new = gap_fn(x_new)
        u_old = potential_fn(d_old)
        u_new = potential_fn(d_new)
        x_mid = 0.5 * (x_old + x_new)
        d_mid = 0.5 * (d_old + d_new)
        grad_g = jax.grad(gap_fn)(x_mid)
        du_dd = jax.grad(potential_fn)(d_mid)
        q_bar = discrete_gradient_normal_force(
            u_old,
            u_new,
            d_old,
            d_new,
            grad_g,
            analytical_derivative=du_dd,
            displacement=x_new - x_old,
        )
        total_work += float(jnp.dot(q_bar, x_new - x_old))

    exact_delta_u = float(potential_fn(gap_fn(path[-1])) - potential_fn(gap_fn(path[0])))
    assert abs(total_work - exact_delta_u) < 1.0e-12

    # Exact analytical limit at delta_new == delta_old.
    d_eq = jnp.asarray(0.4, dtype=jnp.float64)
    grad_eq = jnp.asarray([0.6, -0.8, 0.0], dtype=jnp.float64)
    du_eq = jax.grad(potential_fn)(d_eq)
    q_limit = discrete_gradient_normal_force(
        potential_fn(d_eq),
        potential_fn(d_eq),
        d_eq,
        d_eq,
        grad_eq,
        analytical_derivative=du_eq,
    )
    np.testing.assert_allclose(q_limit, du_eq * grad_eq, atol=1.0e-14)

    # 3. Reference-Map Total SDF Pullback under combined shear + rotation.
    gamma = 0.85
    angle = 0.55
    rot = jnp.asarray(
        [
            [math.cos(angle), -math.sin(angle), 0.0],
            [math.sin(angle), math.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    shear_inv = jnp.asarray(
        [[1.0, -gamma, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
    )
    f_inv = shear_inv @ rot.T

    def ref_map_inv(x: Array) -> Array:
        return f_inv @ x

    def ref_sphere_sdf(ref_x: Array) -> Array:
        return jnp.linalg.norm(ref_x) - 0.5

    pts = jnp.asarray([[0.5, 0.3, -0.2], [-0.4, 0.6, 0.1]], dtype=jnp.float64)
    res_pb = pullback_deformable_level_set(pts, ref_map_inv, ref_sphere_sdf)
    assert bool(jnp.all(res_pb.valid))
    for i in range(2):
        x_ref = f_inv @ pts[i]
        expected_phi = jnp.linalg.norm(x_ref) - 0.5
        expected_g0 = x_ref / jnp.linalg.norm(x_ref)
        expected_gs = f_inv.T @ expected_g0
        expected_n = expected_gs / jnp.linalg.norm(expected_gs)
        np.testing.assert_allclose(res_pb.field_value[i], expected_phi, atol=1.0e-13)
        np.testing.assert_allclose(res_pb.unit_normal[i], expected_n, atol=1.0e-13)


# ---------------------------------------------------------------------------
# 5. Flexible DEM (Capsules, PFacet, Deformable Membrane, Patch Reduction + Wear, Barriers)
# ---------------------------------------------------------------------------


def test_swept_capsule_chain_and_pfacet_membrane_handoff() -> None:
    # SweptCapsuleChainPlan: shared-node handoff + force & moment conservation.
    chain = SweptCapsuleChainPlan(
        np.array([[0, 1], [1, 2]], dtype=np.int32),
        np.array([0.1, 0.1], dtype=np.float64),
        3,
    )
    nodes_x = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    nodes_v = jnp.zeros_like(nodes_x)

    r1 = chain.resolve_sphere_contacts(
        nodes_x,
        nodes_v,
        np.array([[0.75, 0.18, 0.0]]),
        np.array([[1.0, 0.0, 0.0]]),
        np.array([0.1]),
        normal_stiffness=1000.0,
        tangential_stiffness=200.0,
        friction=0.8,
        step_size=0.01,
    )
    assert bool(r1.active[0]) and int(r1.active_segment[0]) == 0
    np.testing.assert_allclose(r1.projection_parameter[0], 0.75, atol=1.0e-14)
    np.testing.assert_allclose(r1.overlap[0], 0.02, atol=1.0e-14)
    np.testing.assert_allclose(
        r1.sphere_force[0] + jnp.sum(r1.node_force, axis=0), 0.0, atol=1.0e-12
    )
    x_virt = 0.25 * nodes_x[0] + 0.75 * nodes_x[1]
    net_moment = jnp.cross(x_virt, r1.sphere_force[0]) + jnp.sum(
        jnp.cross(nodes_x, r1.node_force), axis=0
    )
    np.testing.assert_allclose(net_moment, 0.0, atol=1.0e-12)

    # Slide past shared node 1 onto segment 1 -> continuous tangential handoff!
    r2 = chain.resolve_sphere_contacts(
        nodes_x,
        nodes_v,
        np.array([[1.25, 0.18, 0.0]]),
        np.array([[1.0, 0.0, 0.0]]),
        np.array([0.1]),
        normal_stiffness=1000.0,
        tangential_stiffness=200.0,
        friction=0.8,
        step_size=0.01,
        history=r1.next_history,
    )
    assert int(r2.active_segment[0]) == 1 and bool(r2.handed_off[0])
    np.testing.assert_allclose(
        r2.next_history.tangential_displacement[0], [0.02, 0.0, 0.0], atol=1.0e-14
    )

    # PFacetMembranePlan: barycentric 3-node distribution + shared-edge handoff.
    pfacet = PFacetMembranePlan(
        np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32),
        np.array([0.05, 0.05], dtype=np.float64),
        4,
    )
    pf_x = jnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]]
    )
    pf_v = jnp.zeros_like(pf_x)
    p1 = pfacet.resolve_sphere_contacts(
        pf_x,
        pf_v,
        np.array([[0.25, 0.25, 0.13]]),
        np.array([[1.0, 1.0, 0.0]]),
        np.array([0.1]),
        normal_stiffness=1000.0,
        tangential_stiffness=200.0,
        friction=0.9,
        step_size=0.01,
    )
    assert bool(p1.active[0]) and int(p1.active_triangle[0]) == 0
    np.testing.assert_allclose(p1.barycentric_weights[0], [0.5, 0.25, 0.25], atol=1.0e-14)
    np.testing.assert_allclose(
        p1.sphere_force[0] + jnp.sum(p1.node_force, axis=0), 0.0, atol=1.0e-12
    )
    p2 = pfacet.resolve_sphere_contacts(
        pf_x,
        pf_v,
        np.array([[0.75, 0.75, 0.13]]),
        np.array([[1.0, 1.0, 0.0]]),
        np.array([0.1]),
        normal_stiffness=1000.0,
        tangential_stiffness=200.0,
        friction=0.9,
        step_size=0.01,
        history=p1.next_history,
    )
    assert int(p2.active_triangle[0]) == 1 and bool(p2.handed_off[0])
    np.testing.assert_allclose(
        p2.next_history.tangential_displacement[0], [0.02, 0.02, 0.0], atol=1.0e-14
    )


def test_deformable_membrane_rigid_invariance_bending_and_pressure_balance() -> None:
    oct_v = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.float64,
    )
    oct_t = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.int32,
    )
    membrane = DeformableDEMMembranePlan(
        oct_v, oct_t, stretch_stiffness=400.0, bending_stiffness=30.0
    )

    # Arbitrary rigid rotation + translation produces ZERO stretch/bend forces & energy.
    q_rot = _axis_angle_quaternion(np.array([0.4, -0.5, 0.7]), 1.37)
    rot = np.asarray(quaternion_rotation_matrix(jnp.asarray(q_rot)))
    rigid_v = oct_v @ rot.T + np.array([2.5, -1.7, 0.9])
    ev_rigid = membrane.evaluate(rigid_v, pressure=250.0)
    np.testing.assert_allclose(ev_rigid.stretch_force, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(ev_rigid.bending_force, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(ev_rigid.stretch_energy, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(ev_rigid.bending_energy, 0.0, atol=1.0e-12)
    # Closed-shell pneumatic pressure force balance sum(F_p) == 0 and exact volume 4/3.
    np.testing.assert_allclose(
        jnp.sum(ev_rigid.pressure_force, axis=0), 0.0, atol=1.0e-12
    )
    np.testing.assert_allclose(ev_rigid.enclosed_volume, 4.0 / 3.0, atol=1.0e-13)

    # Hydrostatic pressure buoyancy check: sum(F_p) = +rho * V * g.
    g_vec = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64)
    ev_hydro = membrane.evaluate(
        oct_v, pressure=100.0, fluid_density=1000.0, gravity=g_vec
    )
    np.testing.assert_allclose(
        jnp.sum(ev_hydro.pressure_force, axis=0),
        1000.0 * (4.0 / 3.0) * g_vec,
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    # Deformed mesh: Bridson/Tamstorf bending force == -grad(E_bend), zero net force & torque.
    deformed = jnp.asarray(oct_v).at[0, 2].add(0.18).at[4, 0].add(-0.12)
    ev_def = membrane.evaluate(deformed)
    grad_bend = jax.grad(lambda x: membrane.evaluate(x).bending_energy)(deformed)
    np.testing.assert_allclose(ev_def.bending_force, -grad_bend, atol=1.0e-12)
    np.testing.assert_allclose(jnp.sum(ev_def.bending_force, axis=0), 0.0, atol=1.0e-12)
    np.testing.assert_allclose(
        jnp.sum(jnp.cross(deformed, ev_def.bending_force), axis=0), 0.0, atol=1.0e-12
    )


def test_patch_reduced_triangle_contact_and_archard_wear_conservation() -> None:
    # 1. Flat square split into 4 coplanar triangles meeting at central vertex (0.5, 0.5, 0).
    flat_v = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0.5, 0.5, 0]], dtype=np.float64
    )
    flat_t = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int32)
    flat_plan = PatchReducedTriangleContactPlan(flat_v, flat_t)
    assert flat_plan.patch_count == 1

    red_flat = flat_plan.reduce_contacts(np.array([[0.5, 0.5, 0.08]]), np.array([0.1]))
    assert int(red_flat.raw_contact_count[0]) == 4
    assert int(red_flat.reduced_contact_count[0]) == 1
    np.testing.assert_allclose(red_flat.overlaps[0, 0], 0.02, atol=1.0e-14)
    np.testing.assert_allclose(red_flat.normals[0, 0], [0.0, 0.0, 1.0], atol=1.0e-14)

    # 2. 90-degree V-groove has 2 distinct patches and preserves both independent contacts!
    groove_v = np.array(
        [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 0, 1], [0, 1, 1]],
        dtype=np.float64,
    )
    groove_t = np.array([[0, 2, 1], [2, 3, 1], [0, 1, 4], [1, 5, 4]], dtype=np.int32)
    groove_plan = PatchReducedTriangleContactPlan(groove_v, groove_t)
    assert groove_plan.patch_count == 2
    red_groove = groove_plan.reduce_contacts(
        np.array([[0.08, 0.5, 0.08]]), np.array([0.1])
    )
    assert int(red_groove.reduced_contact_count[0]) == 2

    # 3. Multi-step volume-conserving Archard wear ledger.
    wear = flat_plan.initialize_wear_state()
    k_wear = 2.0e-4
    hardness = 1.0e6
    for _ in range(5):
        wear = flat_plan.apply_archard_wear(
            wear,
            red_flat.triangle_indices,
            red_flat.barycentric_weights,
            jnp.asarray([[80.0]]),
            jnp.asarray([[1.5]]),
            0.02,
            wear_coefficient=k_wear,
            hardness=hardness,
            active_mask=red_flat.active_mask,
        )
    expected_total = 5.0 * (k_wear / hardness) * 80.0 * 1.5 * 0.02
    np.testing.assert_allclose(wear.cumulative_wear_volume, expected_total, rtol=1.0e-14)
    assert float(wear.conservation_error) < 1.0e-20
    swept_volume = float(jnp.sum(flat_plan.vertex_areas * wear.vertex_wear_depth))
    np.testing.assert_allclose(swept_volume, expected_total, rtol=1.0e-14)
    assert float(wear.vertices[4, 2]) < 0.0


def test_analytic_industrial_barriers_axisymmetric_screw_and_nurbs() -> None:
    # 1. Axisymmetric conical hopper r(z) = 0.5 + 0.5 * z + curved parabolic silo.
    hopper = AxisymmetricRevolutionBarrierPlan(
        lambda z: 0.5 + 0.5 * z, 0.0, 2.0, inward_normal=True, plan_id="conical-hopper"
    )
    h_res = hopper.evaluate_sphere_contacts(
        np.array([[0.9, 0.0, 1.0]]), np.array([0.15]), angular_velocity=3.0
    )
    exact_signed = (1.0 - 0.9) / math.sqrt(1.25)
    assert bool(h_res.converged[0]) and bool(h_res.active[0])
    np.testing.assert_allclose(h_res.gap[0], exact_signed - 0.15, atol=1.0e-12)
    np.testing.assert_allclose(
        h_res.normal[0],
        [-1.0 / math.sqrt(1.25), 0.0, 0.5 / math.sqrt(1.25)],
        atol=1.0e-12,
    )
    assert float(h_res.surface_velocity[0, 1]) > 0.0

    # Curved parabolic revolution barrier + AD check.
    nozzle = AxisymmetricRevolutionBarrierPlan(
        lambda z: 0.6 + 0.25 * (z - 1.0) ** 2, 0.0, 2.0, plan_id="curved-nozzle"
    )
    p_noz = jnp.asarray([[0.62, 0.1, 1.3]], dtype=jnp.float64)
    r_noz = np.array([0.1], dtype=np.float64)
    g_ad = jax.grad(lambda p: nozzle.evaluate_sphere_contacts(p, r_noz).gap[0])(p_noz)
    g_fd = _central_fd_gradient(
        lambda p: nozzle.evaluate_sphere_contacts(p, r_noz).gap[0], p_noz
    )
    np.testing.assert_allclose(g_ad, g_fd, rtol=1.0e-6, atol=1.0e-7)

    # 2. Rotating HelicalScrewBarrierPlan (blade + central hub + rotational surface velocity).
    screw = HelicalScrewBarrierPlan(
        0.5,
        0.1,
        0.6,
        0.0,
        2.0,
        blade_half_thickness=0.01,
        angular_velocity=4.0,
    )
    s_blade = screw.evaluate_sphere_contacts(
        np.array([[0.35, 0.0, 0.02]]), np.array([0.05]), 0.0
    )
    assert bool(s_blade.converged[0]) and bool(s_blade.active[0])
    assert float(s_blade.surface_velocity[0, 1]) > 1.0
    s_hub = screw.evaluate_sphere_contacts(
        np.array([[0.12, 0.0, 0.25]]), np.array([0.05]), 0.0
    )
    assert bool(s_hub.active[0])
    np.testing.assert_allclose(s_hub.gap[0], 0.12 - 0.1 - 0.05, atol=1.0e-12)
    np.testing.assert_allclose(s_hub.normal[0], [1.0, 0.0, 0.0], atol=1.0e-12)

    # 3. Direct analytic rational quadratic NURBS quarter-cylinder (exact circle R=1!).
    r_cyl = 1.0
    cp = np.zeros((3, 2, 3), dtype=np.float64)
    cp[0, :, :] = [[r_cyl, 0.0, 0.0], [r_cyl, 0.0, 1.0]]
    cp[1, :, :] = [[r_cyl, r_cyl, 0.0], [r_cyl, r_cyl, 1.0]]
    cp[2, :, :] = [[0.0, r_cyl, 0.0], [0.0, r_cyl, 1.0]]
    weights = np.array(
        [[1.0, 1.0], [math.sqrt(0.5), math.sqrt(0.5)], [1.0, 1.0]], dtype=np.float64
    )
    nurbs = NurbsBarrierPlan(
        cp, weights=weights, degree_u=2, degree_v=1, flip_normal=True
    )
    p_nurbs = jnp.asarray([[0.65, 0.65, 0.5]], dtype=jnp.float64)
    r_nurbs = np.array([0.1], dtype=np.float64)
    n_res = nurbs.evaluate_sphere_contacts(p_nurbs, r_nurbs)
    assert bool(n_res.converged[0]) and bool(n_res.active[0])
    np.testing.assert_allclose(
        jnp.linalg.norm(n_res.contact_point[0, :2]), r_cyl, atol=1.0e-13
    )
    np.testing.assert_allclose(
        n_res.gap[0], r_cyl - math.hypot(0.65, 0.65) - 0.1, atol=1.0e-12
    )
    gn_ad = jax.grad(lambda p: nurbs.evaluate_sphere_contacts(p, r_nurbs).gap[0])(p_nurbs)
    gn_fd = _central_fd_gradient(
        lambda p: nurbs.evaluate_sphere_contacts(p, r_nurbs).gap[0], p_nurbs
    )
    np.testing.assert_allclose(gn_ad, gn_fd, rtol=1.0e-6, atol=1.0e-7)


# ---------------------------------------------------------------------------
# 6. Overlap-corrected QMC multisphere clump properties
# ---------------------------------------------------------------------------


def test_overlap_corrected_clump_properties_exact_lens_formula() -> None:
    radius = 1.0
    density = 2.5
    props = compute_overlap_corrected_clump_properties(
        np.array([[-0.5 * radius, 0.0, 0.0], [0.5 * radius, 0.0, 0.0]]),
        np.array([radius, radius]),
        density,
        sample_count=8192,
    )
    # Exact union volume of two unit spheres separated by d = R:
    # V_union = 2 * V_sphere - V_lens = 2*(4/3 pi R^3) - (5/12 pi R^3) = (9/4) pi R^3.
    v_sphere = (4.0 / 3.0) * math.pi * radius**3
    v_lens = (math.pi / 12.0) * (4.0 * radius + radius) * (2.0 * radius - radius) ** 2
    v_exact = 2.0 * v_sphere - v_lens

    rel_vol_err = abs(float(props.union_volume) - v_exact) / v_exact
    assert rel_vol_err < 0.01  # typically < 0.01%
    np.testing.assert_allclose(
        jnp.sum(props.volume_weights), props.union_volume, rtol=1.0e-14, atol=1.0e-14
    )
    np.testing.assert_allclose(
        props.total_mass, density * float(props.union_volume), rtol=1.0e-14
    )
    np.testing.assert_allclose(props.center_of_mass, [0.0, 0.0, 0.0], atol=2.0e-3)

    # Independent high-order Gauss-Legendre reference for exact 3x3 inertia tensor.
    xi, wi = np.polynomial.legendre.leggauss(64)
    x_half = 0.25 * (xi + 1.0)
    w_half = 0.25 * wi
    rc2 = radius**2 - (x_half + 0.5 * radius) ** 2
    ix_lens = 2.0 * density * float(np.sum(w_half * 0.5 * math.pi * rc2**2))
    iy_lens = (
        2.0
        * density
        * float(np.sum(w_half * (x_half**2 * math.pi * rc2 + 0.25 * math.pi * rc2**2)))
    )
    m_single = density * v_sphere
    ix_exact = 2.0 * (0.4 * m_single * radius**2) - ix_lens
    iy_exact = (
        2.0 * (0.4 * m_single * radius**2 + m_single * (0.5 * radius) ** 2) - iy_lens
    )
    np.testing.assert_allclose(
        props.inertia_com,
        np.diag([ix_exact, iy_exact, iy_exact]),
        rtol=0.01,
        atol=0.02,
    )

    # Disjoint spheres have exact union volume == sum of sphere volumes.
    disjoint = compute_overlap_corrected_clump_properties(
        np.array([[-3.0, 0.0, 0.0], [3.0, 0.0, 0.0]]),
        np.array([1.0, 0.5]),
        1.0,
        sample_count=4096,
    )
    expected_disjoint = (4.0 / 3.0) * math.pi * (1.0**3 + 0.5**3)
    np.testing.assert_allclose(disjoint.union_volume, expected_disjoint, rtol=1.0e-12)

    # 2-D overlapping unit disks separated by d = R: exact lens area = (2*pi/3 - sqrt(3)/2).
    props_2d = compute_overlap_corrected_clump_properties(
        np.array([[-0.5, 0.0], [0.5, 0.0]]),
        np.array([1.0, 1.0]),
        1.0,
        sample_count=8192,
    )
    lens_2d = 2.0 * (math.pi / 3.0) - 0.5 * math.sqrt(3.0)
    area_exact = 2.0 * math.pi - lens_2d
    assert abs(float(props_2d.union_volume) - area_exact) / area_exact < 0.01


def test_poly_superellipsoid_com_offset_obb_and_zero_nan_ad_gradients() -> None:
    # 1. Exact analytical COM offset for pear-shaped p=q=2 poly-superellipsoid:
    #    x_com = (3/8) * (a_pos_x - a_neg_x) in geometric-origin coordinates.
    a_pos_x, a_neg_x = 0.8, 0.2
    expected_com_x = 0.375 * (a_pos_x - a_neg_x)
    plus_reach = a_pos_x - expected_com_x
    minus_reach = a_neg_x + expected_com_x

    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0, 1], dtype=jnp.int64),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    # Body 0: asymmetric pear; Body 1: symmetric sphere R=0.3.
    contact_plan = PolySuperEllipsoidContactPlan(homotopy_steps=1, iterations=24)
    plan = PolySuperEllipsoidSetPlan(
        np.asarray([[a_pos_x, 0.4, 0.4], [0.3, 0.3, 0.3]], dtype=np.float64),
        np.asarray([[a_neg_x, 0.4, 0.4], [0.3, 0.3, 0.3]], dtype=np.float64),
        np.asarray([2.0, 2.0], dtype=np.float64),
        np.asarray([2.0, 2.0], dtype=np.float64),
        np.asarray([0, 0], dtype=np.int32),
        contact_geometry=contact_plan,
    )
    shapes = plan.prepare(particles)
    np.testing.assert_allclose(
        shapes.geometric_center_offsets[0], [expected_com_x, 0.0, 0.0], atol=1.0e-12
    )
    expected_obb_center = 0.5 * (a_pos_x - a_neg_x) - expected_com_x
    np.testing.assert_allclose(
        shapes.obb_local_centers[0], [expected_obb_center, 0.0, 0.0], atol=1.0e-12
    )
    expected_bound = math.sqrt(max(plus_reach, minus_reach) ** 2 + 0.4**2 + 0.4**2)
    np.testing.assert_allclose(shapes.bounding_radii[0], expected_bound, atol=1.0e-12)

    ori_id = jnp.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64)
    left = jnp.asarray([0], dtype=jnp.int32)
    right = jnp.asarray([1], dtype=jnp.int32)

    # Probe +x lobe vs -x lobe at exact COM-centered penetration 0.04 m.
    d_plus = plus_reach + 0.3 - 0.04
    d_minus = minus_reach + 0.3 - 0.04
    res_p = poly_superellipsoid_pair_contact(
        contact_plan,
        shapes,
        jnp.asarray([[0.0, 0.0, 0.0], [d_plus, 0.0, 0.0]], dtype=jnp.float64),
        ori_id,
        left,
        right,
    )
    res_m = poly_superellipsoid_pair_contact(
        contact_plan,
        shapes,
        jnp.asarray([[0.0, 0.0, 0.0], [-d_minus, 0.0, 0.0]], dtype=jnp.float64),
        ori_id,
        left,
        right,
    )
    np.testing.assert_allclose(res_p.overlap[0], 0.04, atol=1.0e-10)
    np.testing.assert_allclose(res_m.overlap[0], 0.04, atol=1.0e-10)

    # 2. Zero-NaN jax.grad through axis-aligned obb_sat_separated wrt quaternion!
    half = jnp.asarray([0.5, 0.4, 0.3], dtype=jnp.float64)

    def sat_bound(q_b: Array) -> Array:
        rot_b = quaternion_rotation_matrix(q_b)
        _, bound = obb_sat_separated(
            jnp.zeros((3,), dtype=jnp.float64),
            jnp.eye(3, dtype=jnp.float64),
            half,
            jnp.asarray([0.8, 0.0, 0.0], dtype=jnp.float64),
            rot_b,
            half,
        )
        return bound

    g_sat = jax.grad(sat_bound)(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(g_sat)))

    # Zero-NaN jax.grad through poly_superellipsoid_pair_contact at identical orientations!
    pos_aligned = jnp.asarray([[0.0, 0.0, 0.0], [d_plus, 0.0, 0.0]], dtype=jnp.float64)
    g_ori_aligned = jax.grad(
        lambda q: poly_superellipsoid_pair_contact(
            contact_plan, shapes, pos_aligned, q, left, right
        ).gap[0]
    )(ori_id)
    assert bool(jnp.all(jnp.isfinite(g_ori_aligned)))

    # 3. Differentiability wrt blockiness exponents (p, q) matches central FD!
    def gap_of_exponents(pq: Array) -> Array:
        modified = eqx.tree_at(
            lambda s: (s.first_blockiness, s.second_blockiness),
            shapes,
            (
                jnp.asarray([pq[0], 2.0], dtype=jnp.float64),
                jnp.asarray([pq[1], 2.0], dtype=jnp.float64),
            ),
        )
        return poly_superellipsoid_pair_contact(
            contact_plan,
            modified,
            jnp.asarray([[0.0, 0.0, 0.0], [0.72, 0.15, 0.12]], dtype=jnp.float64),
            ori_id,
            left,
            right,
        ).gap[0]

    pq0 = jnp.asarray([3.5, 4.0], dtype=jnp.float64)
    g_pq_ad = jax.grad(gap_of_exponents)(pq0)
    g_pq_fd = _central_fd_gradient(gap_of_exponents, pq0)
    assert bool(jnp.all(jnp.isfinite(g_pq_ad)))
    np.testing.assert_allclose(g_pq_ad, g_pq_fd, rtol=1.0e-5, atol=1.0e-6)

    # 4. Zero-NaN jax.grad of poly_superellipsoid_curvature at sphere umbilic (k1 == k2).
    g_curv = jax.grad(
        lambda x: jnp.sum(
            poly_superellipsoid_curvature(
                x,
                jnp.asarray([2.5, 2.5, 2.5], dtype=jnp.float64),
                jnp.asarray([2.5, 2.5, 2.5], dtype=jnp.float64),
                jnp.asarray(2.0, dtype=jnp.float64),
                jnp.asarray(2.0, dtype=jnp.float64),
            )[2]
        )
    )(jnp.asarray([2.5, 0.0, 0.0], dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(g_curv)))


def test_flexible_dem_barriers_no_phantom_contacts_jit_and_ad() -> None:
    # 1. Finite AxisymmetricRevolutionBarrierPlan (cylinder R=1, z in [0, 2]):
    #    no phantom contact outside axial extent; radial separation normal at rim!
    cyl = AxisymmetricRevolutionBarrierPlan(
        lambda z: jnp.ones_like(z), 0.0, 2.0, inward_normal=True, plan_id="finite-cyl"
    )
    eval_cyl_jit = jax.jit(
        lambda p, r, w: cyl.evaluate_sphere_contacts(p, r, angular_velocity=w)
    )
    out_res = eval_cyl_jit(
        jnp.asarray([[0.5, 0.0, 3.0]], dtype=jnp.float64),
        jnp.asarray([0.1], dtype=jnp.float64),
        jnp.asarray(2.0, dtype=jnp.float64),
    )
    assert not bool(out_res.active[0])
    np.testing.assert_allclose(out_res.gap[0], math.hypot(0.5, 1.0) - 0.1, atol=1.0e-12)

    rim_res = eval_cyl_jit(
        jnp.asarray([[0.98, 0.0, 2.04]], dtype=jnp.float64),
        jnp.asarray([0.1], dtype=jnp.float64),
        jnp.asarray(0.0, dtype=jnp.float64),
    )
    assert bool(rim_res.active[0])
    rim_dist = math.hypot(0.02, 0.04)
    np.testing.assert_allclose(rim_res.gap[0], rim_dist - 0.1, atol=1.0e-12)
    np.testing.assert_allclose(
        rim_res.normal[0], [-0.02 / rim_dist, 0.0, 0.04 / rim_dist], atol=1.0e-12
    )

    # 2. Finite NurbsBarrierPlan (flat [0, 1] x [0, 1] patch at z=0):
    #    no phantom contact outside patch; exact corner distance & radial normal!
    cp_flat = np.asarray(
        [[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]],
        dtype=np.float64,
    )
    patch = NurbsBarrierPlan(cp_flat, degree_u=1, degree_v=1)
    eval_nurbs_jit = jax.jit(lambda p, r: patch.evaluate_sphere_contacts(p, r))
    far_patch = eval_nurbs_jit(
        jnp.asarray([[5.0, 0.5, 0.05]], dtype=jnp.float64),
        jnp.asarray([0.1], dtype=jnp.float64),
    )
    assert not bool(far_patch.active[0])
    np.testing.assert_allclose(
        far_patch.gap[0], math.hypot(4.0, 0.05) - 0.1, atol=1.0e-12
    )

    corner_patch = eval_nurbs_jit(
        jnp.asarray([[1.03, 1.04, 0.0]], dtype=jnp.float64),
        jnp.asarray([0.1], dtype=jnp.float64),
    )
    assert bool(corner_patch.active[0])
    np.testing.assert_allclose(corner_patch.gap[0], 0.05 - 0.1, atol=1.0e-12)
    np.testing.assert_allclose(corner_patch.normal[0], [0.6, 0.8, 0.0], atol=1.0e-12)

    # 3. Full jax.jit execution with traced scalars for screw, capsule, pfacet, wear, membrane!
    screw = HelicalScrewBarrierPlan(0.5, 0.1, 0.6, 0.0, 2.0, angular_velocity=3.0)
    theta_t = 3.0 * 0.1
    screw_jit = jax.jit(lambda p, r, t: screw.evaluate_sphere_contacts(p, r, t))(
        jnp.asarray(
            [[0.35 * math.cos(theta_t), 0.35 * math.sin(theta_t), 0.02]],
            dtype=jnp.float64,
        ),
        jnp.asarray([0.05], dtype=jnp.float64),
        jnp.asarray(0.1, dtype=jnp.float64),
    )
    assert bool(screw_jit.active[0])

    chain = SweptCapsuleChainPlan(
        np.asarray([[0, 1]], dtype=np.int32), np.asarray([0.1], dtype=np.float64), 2
    )
    nx = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64)
    nv = jnp.zeros_like(nx)
    sp = jnp.asarray([[0.5, 0.18, 0.0]], dtype=jnp.float64)
    sv = jnp.asarray(
        [[0.0, -0.5, 0.0]], dtype=jnp.float64
    )  # pure normal impact (v_t == 0)!
    sr = jnp.asarray([0.1], dtype=jnp.float64)
    cap_jit = jax.jit(
        lambda p, kn, kt, mu, dt: chain.resolve_sphere_contacts(
            nx,
            nv,
            p,
            sv,
            sr,
            normal_stiffness=kn,
            tangential_stiffness=kt,
            friction=mu,
            step_size=dt,
        )
    )(
        sp,
        jnp.asarray(1000.0, dtype=jnp.float64),
        jnp.asarray(200.0, dtype=jnp.float64),
        jnp.asarray(0.5, dtype=jnp.float64),
        jnp.asarray(0.01, dtype=jnp.float64),
    )
    assert bool(cap_jit.active[0])
    # Pure normal impact (zero tangential velocity/displacement) must produce finite jax.grad!
    g_cap = jax.grad(
        lambda p: jnp.sum(
            chain.resolve_sphere_contacts(
                nx,
                nv,
                p,
                sv,
                sr,
                normal_stiffness=1000.0,
                tangential_stiffness=200.0,
                friction=0.5,
                step_size=0.01,
            ).sphere_force
        )
    )(sp)
    assert bool(jnp.all(jnp.isfinite(g_cap)))

    pfacet = PFacetMembranePlan(
        np.asarray([[0, 1, 2]], dtype=np.int32), np.asarray([0.05], dtype=np.float64), 3
    )
    pf_x = jnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float64
    )
    pf_sp = jnp.asarray([[0.25, 0.25, 0.13]], dtype=jnp.float64)
    pf_sv = jnp.asarray([[0.0, 0.0, -0.4]], dtype=jnp.float64)
    pf_jit = jax.jit(
        lambda p, dt: pfacet.resolve_sphere_contacts(
            pf_x,
            jnp.zeros_like(pf_x),
            p,
            pf_sv,
            jnp.asarray([0.1], dtype=jnp.float64),
            normal_stiffness=1000.0,
            tangential_stiffness=200.0,
            friction=0.5,
            step_size=dt,
        )
    )(pf_sp, jnp.asarray(0.01, dtype=jnp.float64))
    assert bool(pf_jit.active[0])
    g_pf = jax.grad(
        lambda p: jnp.sum(
            pfacet.resolve_sphere_contacts(
                pf_x,
                jnp.zeros_like(pf_x),
                p,
                pf_sv,
                jnp.asarray([0.1], dtype=jnp.float64),
                normal_stiffness=1000.0,
                tangential_stiffness=200.0,
                friction=0.5,
                step_size=0.01,
            ).sphere_force
        )
    )(pf_sp)
    assert bool(jnp.all(jnp.isfinite(g_pf)))

    flat_plan = PatchReducedTriangleContactPlan(
        np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64),
        np.asarray([[0, 1, 2]], dtype=np.int32),
    )
    wear0 = flat_plan.initialize_wear_state()
    red = flat_plan.reduce_contacts(
        jnp.asarray([[0.25, 0.25, 0.08]], dtype=jnp.float64),
        jnp.asarray([0.1], dtype=jnp.float64),
    )
    wear_jit = jax.jit(
        lambda st, dt, k, h: flat_plan.apply_archard_wear(
            st,
            red.triangle_indices,
            red.barycentric_weights,
            jnp.asarray([[50.0]], dtype=jnp.float64),
            jnp.asarray([[1.0]], dtype=jnp.float64),
            dt,
            wear_coefficient=k,
            hardness=h,
            active_mask=red.active_mask,
        )
    )(
        wear0,
        jnp.asarray(0.02, dtype=jnp.float64),
        jnp.asarray(2.0e-4, dtype=jnp.float64),
        jnp.asarray(1.0e6, dtype=jnp.float64),
    )
    assert float(wear_jit.cumulative_wear_volume) > 0.0

    mem = DeformableDEMMembranePlan(
        np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float64),
        np.asarray([[0, 1, 2], [1, 3, 2]], dtype=np.int32),
        stretch_stiffness=100.0,
        bending_stiffness=10.0,
    )
    mem_jit = jax.jit(lambda x: mem.evaluate(x))(
        jnp.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.1]], dtype=jnp.float64)
    )
    assert float(mem_jit.bending_energy) > 0.0


def test_vls_dem_default_accuracy_conservative_grad_and_traced_jit() -> None:
    # 1. Default evaluate_vls_dem_contact accuracy on two unit spheres (R=1, d=1.4, overlap=0.6).
    radius = 1.0
    dist = 1.4
    stiffness = 10.0
    q_id = jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    pos_a = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    pos_b = jnp.asarray([dist, 0.0, 0.0], dtype=jnp.float64)
    ext = jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float64)

    def sphere_sdf(x: Array) -> Array:
        sq = jnp.sum(x * x)
        return (
            jnp.sqrt(jnp.where(sq > 0.0, sq, 1.0)) * jnp.where(sq > 0.0, 1.0, 0.0)
            - radius
        )

    res = evaluate_vls_dem_contact(
        sphere_sdf, sphere_sdf, pos_a, q_id, pos_b, q_id, ext, ext, stiffness=stiffness
    )
    exact_v = (math.pi / 12.0) * (4.0 * radius + dist) * (2.0 * radius - dist) ** 2
    exact_fx = -stiffness * math.pi * (radius**2 - (0.5 * dist) ** 2)
    np.testing.assert_allclose(res.overlap_volume, exact_v, rtol=0.02)
    np.testing.assert_allclose(res.force_left[0], exact_fx, rtol=0.02)

    # Conservative force consistency: force_left == -jax.grad(overlap_energy)(pos_a).
    grad_u = jax.grad(
        lambda pa: (
            evaluate_vls_dem_contact(
                sphere_sdf,
                sphere_sdf,
                pa,
                q_id,
                pos_b,
                q_id,
                ext,
                ext,
                stiffness=stiffness,
            ).overlap_energy
        )
    )(pos_a)
    np.testing.assert_allclose(res.force_left, -grad_u, rtol=0.01, atol=1.0e-3)

    # Zero-NaN grad on separated AABE and coincident knn_surface_node_warm_start!
    grad_sep = jax.grad(
        lambda pa: (
            evaluate_vls_dem_contact(
                sphere_sdf,
                sphere_sdf,
                pa,
                q_id,
                jnp.asarray([5.0, 0.0, 0.0], dtype=jnp.float64),
                q_id,
                ext,
                ext,
            ).overlap_energy
        )
    )(pos_a)
    assert bool(jnp.all(jnp.isfinite(grad_sep)))

    nodes = jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64)
    g_knn = jax.grad(
        lambda q: jnp.sum(knn_surface_node_warm_start(nodes, q, 2).distances)
    )(jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(g_knn)))

    # 2. evaluate_vls_dem_voxel_contact runs under jax.jit with TRACED integer indices!
    depth = 3
    resolution = 2**depth
    coords = np.stack(
        np.meshgrid(*([np.arange(resolution)] * 3), indexing="ij"), axis=-1
    ).reshape(-1, 3)
    grid = phx.discretization.SparseVoxelGridPlan(
        phx.discretization.MortonAddressPlan((-1.0,) * 3, (1.0,) * 3, depth),
        brick_size=2,
        brick_capacity=(resolution // 2) ** 3,
    ).prepare(coords)
    geom = phx.geometry.Sphere((0.0,) * 3, 0.5, feature_id="vls-jit-sphere").compile()
    samples = phx.geometry.VoxelGeometrySamplingPlan(
        grid,
        enclosure=phx.geometry.ExactSDFEnclosureCertificate(geom.field_certificate),
        enclosure_geometry=geom,
    ).sample_level_set(geom)
    template = LevelSetShapeTemplatePlan(
        samples,
        np.arange(6, dtype=np.int64),
        np.asarray(
            [
                [0.5, 0.0, 0.0],
                [-0.5, 0.0, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, -0.5, 0.0],
                [0.0, 0.0, 0.5],
                [0.0, 0.0, -0.5],
            ],
            dtype=np.float64,
        ),
        np.full((6,), math.pi / 6.0, dtype=np.float64),
        0,
        exact_volume=4.0 * math.pi * 0.5**3 / 3.0,
        exact_center_of_mass=np.zeros(3, dtype=np.float64),
        exact_inertia_per_mass=0.1 * np.eye(3, dtype=np.float64),
    )
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0, 1], dtype=jnp.int64),
        jnp.ones(2, dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    prepared = LevelSetRigidShapeSetPlan(
        (template,),
        np.zeros(2, dtype=np.int32),
        np.zeros(2, dtype=np.int32),
        maximum_contact_routes=12,
        maximum_candidate_slots=12,
    ).prepare(particles)
    kin = prepared.bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0], [0.7, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
    )
    vox_jit = eqx.filter_jit(
        lambda i_l, i_r: evaluate_vls_dem_voxel_contact(
            prepared, kin, i_l, i_r, stiffness=50.0, quadrature_resolution=10
        )
    )(jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32))
    assert bool(vox_jit.overlapping) and float(vox_jit.overlap_volume) > 0.0


def test_potential_block_thin_slab_convergence_and_clump_extreme_ratio_samples() -> None:
    # 1. High-aspect-ratio 10x10x0.1 slab at tiny overlap 1e-4 converges via Newton decrement!
    slab_normals = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    slab_offsets = np.asarray([5.0, 5.0, 5.0, 5.0, 0.05, 0.05], dtype=np.float64)
    block_plan = PotentialBlockShapePlan(
        np.stack((slab_normals, slab_normals)),
        np.stack((slab_offsets, slab_offsets)),
    )
    pos_slab = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.1 - 1.0e-4]], dtype=jnp.float64)
    ori_slab = jnp.asarray(
        [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64
    )
    res_slab = jax.jit(
        lambda p: block_plan.resolve_contacts(
            p,
            ori_slab,
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([1], dtype=jnp.int32),
        )
    )(pos_slab)
    assert bool(res_slab.converged[0]) and bool(res_slab.overlapping[0])
    np.testing.assert_allclose(res_slab.overlap[0], 1.0e-4, atol=1.0e-8)
    g_slab = jax.grad(
        lambda p: block_plan.resolve_contacts(
            p,
            ori_slab,
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([1], dtype=jnp.int32),
        ).overlap[0]
    )(pos_slab)
    assert bool(jnp.all(jnp.isfinite(g_slab)))

    # 2. Extreme pebble radius ratio (1 large R=10 + 20 tiny R=0.01) exact sample allocation.
    centers = np.zeros((21, 3), dtype=np.float64)
    radii = np.full((21,), 0.01, dtype=np.float64)
    radii[0] = 10.0
    for idx in range(1, 21):
        centers[idx, 0] = 25.0 + 0.1 * idx
    clump = compute_overlap_corrected_clump_properties(
        centers, radii, 1.0, sample_count=512
    )
    expected_v = (4.0 / 3.0) * math.pi * (10.0**3 + 20.0 * (0.01**3))
    np.testing.assert_allclose(clump.union_volume, expected_v, rtol=1.0e-12)


# ---------------------------------------------------------------------------
# 6. Cayley gyroscopic velocity update
# ---------------------------------------------------------------------------


def _rk4_euler_body_reference(
    omega0: np.ndarray,
    inertia: np.ndarray,
    torque: np.ndarray,
    dt: float,
    substeps: int = 200,
) -> np.ndarray:
    """Independent NumPy RK4 reference for A dw/dt + w x (A w) = torque."""
    h = dt / substeps
    w = np.asarray(omega0, dtype=np.float64).copy()
    inertia_arr = np.asarray(inertia, dtype=np.float64)
    torque_arr = np.asarray(torque, dtype=np.float64)

    def rhs(state: np.ndarray) -> np.ndarray:
        return np.linalg.solve(
            inertia_arr, torque_arr - np.cross(state, inertia_arr @ state)
        )

    for _ in range(substeps):
        k1 = rhs(w)
        k2 = rhs(w + 0.5 * h * k1)
        k3 = rhs(w + 0.5 * h * k2)
        k4 = rhs(w + h * k3)
        w = w + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return w


def test_cayley_gyroscopic_dzhanibekov_energy_and_angular_momentum() -> None:
    inertia = jnp.diag(jnp.asarray([1.0, 2.0, 3.5], dtype=jnp.float64))
    omega0 = jnp.asarray([0.05, 4.0, 0.05], dtype=jnp.float64)
    omega0_norm = float(jnp.linalg.norm(omega0))
    e0 = 0.5 * jnp.dot(omega0, inertia @ omega0)
    l0 = jnp.linalg.norm(inertia @ omega0)

    # Large step h * ||omega|| = 2.0 over 2500 steps: exact kinetic energy even with iterations=1.
    large_dt = jnp.asarray(2.0 / omega0_norm, dtype=jnp.float64)

    def rollout_scan(
        init: Array, dt_step: Array, iterations: int, steps: int
    ) -> tuple[Array, Array, Array, Array]:
        def step(
            omega: Array, _: None
        ) -> tuple[Array, tuple[Array, Array, Array, Array]]:
            res = cayley_gyroscopic_velocity_update(
                omega, inertia, dt_step, iterations=iterations
            )
            return res.angular_velocity, (
                res.angular_velocity,
                res.energy_defect,
                res.angular_momentum_defect,
                res.successful,
            )

        _, (omegas, e_defects, l_defects, ok) = jax.lax.scan(
            step, init, None, length=steps
        )
        return omegas, e_defects, l_defects, ok

    omegas_1, e_def_1, l_def_1, ok_1 = jax.jit(
        lambda w: rollout_scan(w, large_dt, 1, 2500)
    )(omega0)
    assert bool(jnp.all(ok_1))
    energies_1 = 0.5 * jnp.sum(omegas_1 * (omegas_1 @ inertia.T), axis=-1)
    assert float(jnp.max(jnp.abs(energies_1 - e0)) / e0) < 1.0e-12
    assert float(jnp.max(e_def_1) / e0) < 1.0e-12

    omegas_3, e_def_3, l_def_3, ok_3 = jax.jit(
        lambda w: rollout_scan(w, large_dt, 3, 2500)
    )(omega0)
    assert bool(jnp.all(ok_3))
    energies_3 = 0.5 * jnp.sum(omegas_3 * (omegas_3 @ inertia.T), axis=-1)
    assert float(jnp.max(jnp.abs(energies_3 - e0)) / e0) < 1.0e-12
    assert float(jnp.max(e_def_3) / e0) < 1.0e-12
    # Intermediate-axis Dzhanibekov inversion actually occurs.
    assert float(jnp.min(omegas_3[:, 1])) < -3.0
    # Additional fixed-point iterations tighten single-step angular momentum defect.
    assert float(l_def_3[0]) < float(l_def_1[0])

    # Moderate step h * ||omega|| = 0.05 over 2500 steps with iterations=3 conserves both E and ||L||.
    moderate_dt = jnp.asarray(0.05 / omega0_norm, dtype=jnp.float64)
    omegas_mod, e_def_mod, l_def_mod, ok_mod = jax.jit(
        lambda w: rollout_scan(w, moderate_dt, 3, 2500)
    )(omega0)
    assert bool(jnp.all(ok_mod))
    energies_mod = 0.5 * jnp.sum(omegas_mod * (omegas_mod @ inertia.T), axis=-1)
    momenta_mod = jnp.linalg.norm(omegas_mod @ inertia.T, axis=-1)
    assert float(jnp.max(jnp.abs(energies_mod - e0)) / e0) < 1.0e-12
    assert float(jnp.max(e_def_mod) / e0) < 1.0e-12
    assert float(jnp.max(jnp.abs(momenta_mod - l0)) / l0) < 5.0e-4
    assert float(jnp.max(l_def_mod) / l0) < 1.0e-6
    assert float(jnp.min(omegas_mod[:, 1])) < -3.8

    # Fixed-point residual and angular momentum defect decrease monotonically with iterations.
    probe = jnp.asarray([1.1, 2.3, -0.9], dtype=jnp.float64)
    r1 = cayley_gyroscopic_velocity_update(probe, inertia, 0.1, iterations=1)
    r3 = cayley_gyroscopic_velocity_update(probe, inertia, 0.1, iterations=3)
    r6 = cayley_gyroscopic_velocity_update(probe, inertia, 0.1, iterations=6)
    assert isinstance(r3, CayleyGyroscopicResult)
    assert float(r6.fixed_point_residual) < float(r3.fixed_point_residual)
    assert float(r3.fixed_point_residual) < float(r1.fixed_point_residual)
    assert float(r6.angular_momentum_defect) < float(r3.angular_momentum_defect)
    assert float(r3.angular_momentum_defect) < float(r1.angular_momentum_defect)


def test_cayley_gyroscopic_nondiagonal_high_aspect_ratio_inertia() -> None:
    q_frame = _axis_angle_quaternion(np.array([0.4, -0.7, 0.5], dtype=np.float64), 1.1)
    rot = np.asarray(quaternion_rotation_matrix(jnp.asarray(q_frame, dtype=jnp.float64)))
    principal = np.diag(np.array([1.0, 50.0, 1000.0], dtype=np.float64))
    armature = np.diag(np.array([0.1, 0.2, 0.3], dtype=np.float64))
    inertia_host = rot @ principal @ rot.T + armature
    inertia = jnp.asarray(inertia_host, dtype=jnp.float64)
    omega0 = jnp.asarray([1.5, -2.0, 0.8], dtype=jnp.float64)
    e0 = float(0.5 * jnp.dot(omega0, inertia @ omega0))
    l0 = float(jnp.linalg.norm(inertia @ omega0))

    res_1 = cayley_gyroscopic_velocity_update(
        omega0, inertia, jnp.asarray(0.05, dtype=jnp.float64), iterations=1
    )
    res_3 = cayley_gyroscopic_velocity_update(
        omega0, inertia, jnp.asarray(0.05, dtype=jnp.float64), iterations=3
    )
    assert bool(res_1.successful) and bool(res_1.linear_successful) and bool(res_1.finite)
    assert bool(res_3.successful) and bool(res_3.linear_successful) and bool(res_3.finite)
    assert float(res_1.energy_defect) / e0 < 1.0e-12
    assert float(res_3.energy_defect) / e0 < 1.0e-12
    assert float(res_3.angular_momentum_defect) / l0 < 1.0e-4

    # SO(3) frame equivariance: rotating both inertia and omega commutes with Cayley update.
    q_extra = _axis_angle_quaternion(np.array([-0.2, 0.6, 0.7], dtype=np.float64), 0.7)
    r_extra = quaternion_rotation_matrix(jnp.asarray(q_extra, dtype=jnp.float64))
    res_rot = cayley_gyroscopic_velocity_update(
        r_extra @ omega0,
        r_extra @ inertia @ r_extra.T,
        jnp.asarray(0.05, dtype=jnp.float64),
        iterations=3,
    )
    np.testing.assert_allclose(
        res_rot.angular_velocity,
        r_extra @ res_3.angular_velocity,
        rtol=1.0e-11,
        atol=1.0e-11,
    )

    # Torque-driven Strang splitting exhibits second-order convergence vs independent RK4.
    torque_host = np.array([12.0, -7.5, 4.0], dtype=np.float64)
    torque = jnp.asarray(torque_host, dtype=jnp.float64)
    dt_coarse = 2.0e-4
    dt_fine = 1.0e-4
    ref_coarse = _rk4_euler_body_reference(
        np.asarray(omega0), inertia_host, torque_host, dt_coarse
    )
    ref_fine = _rk4_euler_body_reference(
        np.asarray(omega0), inertia_host, torque_host, dt_fine
    )
    out_coarse = cayley_gyroscopic_velocity_update(
        omega0, inertia, jnp.asarray(dt_coarse, dtype=jnp.float64), torque=torque
    )
    out_fine = cayley_gyroscopic_velocity_update(
        omega0, inertia, jnp.asarray(dt_fine, dtype=jnp.float64), torque=torque
    )
    assert bool(out_coarse.successful) and bool(out_fine.successful)
    assert float(out_coarse.energy_defect) / e0 < 1.0e-12
    err_coarse = float(
        np.linalg.norm(np.asarray(out_coarse.angular_velocity) - ref_coarse)
    )
    err_fine = float(np.linalg.norm(np.asarray(out_fine.angular_velocity) - ref_fine))
    assert err_coarse < 1.0e-4
    # Single-step local truncation error of Strang splitting is O(dt^3), so halving dt cuts error ~8x.
    assert err_fine < 0.2 * err_coarse


def test_cayley_gyroscopic_edge_cases_batching_and_validation() -> None:
    inertia = jnp.diag(jnp.asarray([1.0, 2.0, 3.5], dtype=jnp.float64))
    dt = jnp.asarray(0.1, dtype=jnp.float64)

    # 1. Zero angular velocity: exact fixed point, zero defects, finite derivatives (no NaN at norm=0).
    zero_w = jnp.zeros((3,), dtype=jnp.float64)
    res_zero = cayley_gyroscopic_velocity_update(zero_w, inertia, dt)
    assert bool(res_zero.successful) and bool(res_zero.finite)
    np.testing.assert_array_equal(res_zero.angular_velocity, zero_w)
    assert float(res_zero.energy_defect) == 0.0
    assert float(res_zero.angular_momentum_defect) == 0.0
    assert float(res_zero.fixed_point_residual) == 0.0
    grad_zero = jax.grad(
        lambda w: (
            jnp.sum(cayley_gyroscopic_velocity_update(w, inertia, dt).angular_velocity)
            + cayley_gyroscopic_velocity_update(w, inertia, dt).angular_momentum_defect
        )
    )(zero_w)
    assert bool(jnp.all(jnp.isfinite(grad_zero)))

    # 2. Zero step size h = 0: preserves omega cleanly and has exact analytical d(omega_next)/dh at h = 0.
    omega_nz = jnp.asarray([1.2, -0.7, 2.1], dtype=jnp.float64)
    torque_nz = jnp.asarray([0.5, -1.1, 0.3], dtype=jnp.float64)
    res_h0 = cayley_gyroscopic_velocity_update(
        omega_nz, inertia, jnp.asarray(0.0, dtype=jnp.float64), torque=torque_nz
    )
    assert bool(res_h0.successful) and bool(res_h0.finite)
    np.testing.assert_allclose(res_h0.angular_velocity, omega_nz, atol=1.0e-14)
    assert float(res_h0.energy_defect) < 1.0e-14
    assert float(res_h0.angular_momentum_defect) < 1.0e-14
    assert float(res_h0.fixed_point_residual) < 1.0e-14
    _, domega_dh = jax.jvp(
        lambda h: (
            cayley_gyroscopic_velocity_update(
                omega_nz, inertia, h, torque=torque_nz
            ).angular_velocity
        ),
        (jnp.asarray(0.0, dtype=jnp.float64),),
        (jnp.asarray(1.0, dtype=jnp.float64),),
    )
    expected_domega_dh = jnp.linalg.solve(
        inertia, torque_nz - jnp.cross(omega_nz, inertia @ omega_nz)
    )
    np.testing.assert_allclose(domega_dh, expected_domega_dh, rtol=1.0e-12, atol=1.0e-12)

    # 3. Collinear principal-axis spin is an exact fixed point even for iterations=1.
    collinear = jnp.asarray([0.0, 3.0, 0.0], dtype=jnp.float64)
    res_col = cayley_gyroscopic_velocity_update(collinear, inertia, dt, iterations=1)
    assert bool(res_col.successful)
    np.testing.assert_allclose(res_col.angular_velocity, collinear, atol=1.0e-14)
    assert float(res_col.fixed_point_residual) < 1.0e-14
    assert float(res_col.angular_momentum_defect) < 1.0e-14

    # 4. Batched shape (4, 3) with batched inertia, step sizes, and torques matches vmap.
    omegas_b = jnp.asarray(
        [
            [1.0, 0.5, -0.2],
            [0.0, 2.0, 0.0],
            [-0.4, 1.3, 0.9],
            [0.2, -0.8, 1.5],
        ],
        dtype=jnp.float64,
    )
    inertias_b = jnp.stack(
        (
            inertia,
            jnp.diag(jnp.asarray([2.0, 3.0, 4.0], dtype=jnp.float64)),
            inertia
            + jnp.asarray(
                [[0.0, 0.1, -0.05], [0.1, 0.0, 0.08], [-0.05, 0.08, 0.0]],
                dtype=jnp.float64,
            ),
            jnp.diag(jnp.asarray([0.5, 1.5, 5.0], dtype=jnp.float64)),
        ),
        axis=0,
    )
    dts_b = jnp.asarray([0.05, 0.0, 0.12, 0.08], dtype=jnp.float64)
    torques_b = jnp.asarray(
        [
            [0.1, -0.2, 0.3],
            [0.0, 0.0, 0.0],
            [-0.5, 0.4, 0.1],
            [0.2, 0.3, -0.4],
        ],
        dtype=jnp.float64,
    )
    res_batch = jax.jit(
        lambda w, a, h, t: cayley_gyroscopic_velocity_update(w, a, h, torque=t)
    )(omegas_b, inertias_b, dts_b, torques_b)
    assert res_batch.angular_velocity.shape == (4, 3)
    assert res_batch.energy_defect.shape == (4,)
    assert res_batch.angular_momentum_defect.shape == (4,)
    assert res_batch.fixed_point_residual.shape == (4,)
    assert res_batch.linear_successful.shape == (4,)
    assert res_batch.finite.shape == ()
    assert res_batch.successful.shape == ()
    assert bool(res_batch.successful) and bool(jnp.all(res_batch.linear_successful))
    vmap_w = jax.vmap(
        lambda w, a, h, t: (
            cayley_gyroscopic_velocity_update(w, a, h, torque=t).angular_velocity
        )
    )(omegas_b, inertias_b, dts_b, torques_b)
    np.testing.assert_allclose(res_batch.angular_velocity, vmap_w, atol=1.0e-14)

    # 5. Nonfinite inputs, negative step size, and singular inertia fail cleanly.
    res_nan = cayley_gyroscopic_velocity_update(
        jnp.asarray([jnp.nan, 1.0, 0.0], dtype=jnp.float64), inertia, dt
    )
    assert not bool(res_nan.finite) and not bool(res_nan.successful)

    res_inf_torque = cayley_gyroscopic_velocity_update(
        omega_nz,
        inertia,
        dt,
        torque=jnp.asarray([jnp.inf, 0.0, 0.0], dtype=jnp.float64),
    )
    assert not bool(res_inf_torque.finite) and not bool(res_inf_torque.successful)

    res_neg_dt = cayley_gyroscopic_velocity_update(
        omega_nz, inertia, jnp.asarray(-0.05, dtype=jnp.float64)
    )
    assert bool(res_neg_dt.finite) and not bool(res_neg_dt.successful)

    res_singular = cayley_gyroscopic_velocity_update(
        omega_nz, jnp.zeros((3, 3), dtype=jnp.float64), dt
    )
    assert not bool(res_singular.linear_successful) and not bool(res_singular.successful)

    # 6. Control and shape validation.
    with pytest.raises(ValueError, match="iterations"):
        cayley_gyroscopic_velocity_update(omega_nz, inertia, dt, iterations=0)
    with pytest.raises(ValueError, match="iterations"):
        cayley_gyroscopic_velocity_update(omega_nz, inertia, dt, iterations=-3)
    with pytest.raises(ValueError, match="iterations"):
        cayley_gyroscopic_velocity_update(omega_nz, inertia, dt, iterations=True)
    with pytest.raises(ValueError, match="dimension 3"):
        cayley_gyroscopic_velocity_update(
            omega_nz, inertia, dt, solve_plan=SmallLinearSolvePlan(2)
        )
    with pytest.raises(TypeError, match="SmallLinearSolvePlan"):
        cayley_gyroscopic_velocity_update(
            omega_nz,
            inertia,
            dt,
            solve_plan="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="angular_velocity"):
        cayley_gyroscopic_velocity_update(jnp.zeros((2,), dtype=jnp.float64), inertia, dt)
    with pytest.raises(ValueError, match="effective_inertia"):
        cayley_gyroscopic_velocity_update(omega_nz, jnp.eye(2, dtype=jnp.float64), dt)
    with pytest.raises(ValueError, match="torque"):
        cayley_gyroscopic_velocity_update(
            omega_nz, inertia, dt, torque=jnp.zeros((4,), dtype=jnp.float64)
        )


@pytest.mark.parametrize(
    "dtype",
    [jnp.float32, jnp.float64],
    ids=["float32", "float64"],
)
def test_cayley_gyroscopic_jvp_and_vjp_strict_jax(dtype: jnp.dtype) -> None:
    q_frame = _axis_angle_quaternion(np.array([0.2, 0.5, -0.3], dtype=np.float64), 0.65)
    rot = np.asarray(quaternion_rotation_matrix(jnp.asarray(q_frame, dtype=jnp.float64)))
    inertia_np = rot @ np.diag(np.array([1.1, 2.3, 3.8], dtype=np.float64)) @ rot.T
    omega = jnp.asarray([0.9, -1.4, 0.6], dtype=dtype)
    inertia = jnp.asarray(inertia_np, dtype=dtype)
    dt = jnp.asarray(0.08, dtype=dtype)
    torque = jnp.asarray([0.4, -0.3, 0.7], dtype=dtype)
    weights = jnp.asarray([1.3, -0.7, 2.1], dtype=dtype)

    def map_fn(w: Array, a: Array, h: Array, t: Array) -> Array:
        res = cayley_gyroscopic_velocity_update(w, a, h, torque=t, iterations=3)
        assert res.angular_velocity.dtype == dtype
        return res.angular_velocity

    t_w = jnp.asarray([0.3, -0.2, 0.5], dtype=dtype)
    t_a_raw = jnp.asarray(
        [[0.1, 0.04, -0.02], [0.04, -0.08, 0.03], [-0.02, 0.03, 0.12]], dtype=dtype
    )
    t_h = jnp.asarray(0.05, dtype=dtype)
    t_t = jnp.asarray([-0.2, 0.4, 0.1], dtype=dtype)

    primals = (omega, inertia, dt, torque)
    tangents = (t_w, t_a_raw, t_h, t_t)

    out_jvp, tangent_out = jax.jit(lambda p, t: jax.jvp(map_fn, p, t))(primals, tangents)
    out_vjp, pullback = jax.vjp(map_fn, *primals)
    cotangents = pullback(weights)

    np.testing.assert_allclose(out_jvp, out_vjp, rtol=1.0e-6, atol=1.0e-6)
    # Exact JVP-VJP adjoint identity <cotangent, tangent> == <weights, tangent_out>.
    lhs = float(
        jnp.sum(cotangents[0] * t_w)
        + jnp.sum(cotangents[1] * t_a_raw)
        + jnp.sum(cotangents[2] * t_h)
        + jnp.sum(cotangents[3] * t_t)
    )
    rhs = float(jnp.sum(weights * tangent_out))
    adjoint_tol = 1.0e-5 if dtype == jnp.float32 else 1.0e-12
    np.testing.assert_allclose(lhs, rhs, rtol=adjoint_tol, atol=adjoint_tol)

    # Compare JVP directional derivative and VJP gradients against float64 central finite differences.
    eps = 1.0e-6
    p64 = tuple(jnp.asarray(x, dtype=jnp.float64) for x in primals)
    t64 = tuple(jnp.asarray(x, dtype=jnp.float64) for x in tangents)
    fd_plus = cayley_gyroscopic_velocity_update(
        p64[0] + eps * t64[0],
        p64[1] + eps * t64[1],
        p64[2] + eps * t64[2],
        torque=p64[3] + eps * t64[3],
        iterations=3,
    ).angular_velocity
    fd_minus = cayley_gyroscopic_velocity_update(
        p64[0] - eps * t64[0],
        p64[1] - eps * t64[1],
        p64[2] - eps * t64[2],
        torque=p64[3] - eps * t64[3],
        iterations=3,
    ).angular_velocity
    fd_jvp = (fd_plus - fd_minus) / (2.0 * eps)

    rtol = 2.0e-3 if dtype == jnp.float32 else 1.0e-6
    atol = 2.0e-3 if dtype == jnp.float32 else 1.0e-8
    np.testing.assert_allclose(
        np.asarray(tangent_out, dtype=np.float64),
        np.asarray(fd_jvp, dtype=np.float64),
        rtol=rtol,
        atol=atol,
    )

    w64 = jnp.asarray(weights, dtype=jnp.float64)
    grad_w_fd = _central_fd_gradient(
        lambda w: jnp.sum(
            w64
            * cayley_gyroscopic_velocity_update(
                w, p64[1], p64[2], torque=p64[3], iterations=3
            ).angular_velocity
        ),
        p64[0],
    )
    grad_a_fd = _central_fd_gradient(
        lambda a: jnp.sum(
            w64
            * cayley_gyroscopic_velocity_update(
                p64[0], a, p64[2], torque=p64[3], iterations=3
            ).angular_velocity
        ),
        p64[1],
    )
    grad_h_fd = _central_fd_gradient(
        lambda h: jnp.sum(
            w64
            * cayley_gyroscopic_velocity_update(
                p64[0], p64[1], h, torque=p64[3], iterations=3
            ).angular_velocity
        ),
        p64[2],
    )
    grad_t_fd = _central_fd_gradient(
        lambda t: jnp.sum(
            w64
            * cayley_gyroscopic_velocity_update(
                p64[0], p64[1], p64[2], torque=t, iterations=3
            ).angular_velocity
        ),
        p64[3],
    )
    np.testing.assert_allclose(
        np.asarray(cotangents[0], dtype=np.float64), grad_w_fd, rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        np.asarray(cotangents[1], dtype=np.float64), grad_a_fd, rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        np.asarray(cotangents[2], dtype=np.float64), grad_h_fd, rtol=rtol, atol=atol
    )
    np.testing.assert_allclose(
        np.asarray(cotangents[3], dtype=np.float64), grad_t_fd, rtol=rtol, atol=atol
    )


@pytest.mark.strict_jax
def test_cayley_gyroscopic_spd_refusal_and_high_spin_newton_convergence() -> None:
    """Sylvester SPD check refuses indefinite/singular inertia; Newton-Cayley handles high spin."""

    omega = jnp.asarray((1.2, -0.8, 0.5), dtype=jnp.float64)
    bad_inertias = jnp.asarray(
        (
            np.diag((2.0, -1.0, 3.0)),  # indefinite
            np.diag((-2.0, -3.0, -4.0)),  # negative definite
            np.diag((2.0, 0.0, 3.0)),  # singular
            np.asarray(((1.0, 2.0, 0.0), (2.0, 1.0, 0.0), (0.0, 0.0, 3.0))),  # det2 < 0
        ),
        dtype=jnp.float64,
    )
    batched_omega = jnp.broadcast_to(omega[None, :], (4, 3))
    bad_res = jax.jit(
        lambda w, a: cayley_gyroscopic_velocity_update(w, a, 0.05, iterations=6)
    )(batched_omega, bad_inertias)
    assert not bool(bad_res.successful)

    # High-spin regime where fixed-point iteration diverges or stalls: ||h * w|| ~ 134
    a_iso = jnp.diag(jnp.asarray((1.0, 2.0, 3.0), dtype=jnp.float64))
    w_high = jnp.asarray((100.0, 200.0, 150.0), dtype=jnp.float64)
    res_high = cayley_gyroscopic_velocity_update(w_high, a_iso, 0.5, iterations=10)
    assert bool(res_high.successful)
    assert float(res_high.fixed_point_residual) < 1.0e-10
    e0 = 0.5 * float(w_high @ (a_iso @ w_high))
    assert float(res_high.energy_defect) / e0 < 1.0e-12

    # High-anisotropy tensor at large spin: diag(1, 10, 100), w = (10, 20, 15), h = 0.5
    a_aniso = jnp.diag(jnp.asarray((1.0, 10.0, 100.0), dtype=jnp.float64))
    w_aniso = jnp.asarray((10.0, 20.0, 15.0), dtype=jnp.float64)
    res_aniso = cayley_gyroscopic_velocity_update(w_aniso, a_aniso, 0.5, iterations=8)
    assert bool(res_aniso.successful)
    assert float(res_aniso.fixed_point_residual) < 1.0e-10
    e0_aniso = 0.5 * float(w_aniso @ (a_aniso @ w_aniso))
    assert float(res_aniso.energy_defect) / e0_aniso < 1.0e-12

    # Rotated non-diagonal SPD inertia under high spin
    q_rot, _ = np.linalg.qr(
        np.asarray(((1.0, 2.0, -1.0), (0.5, -1.0, 2.0), (-1.5, 0.5, 1.0)))
    )
    a_rot = jnp.asarray(q_rot @ np.diag((1.5, 7.0, 25.0)) @ q_rot.T, dtype=jnp.float64)
    res_rot = jax.jit(
        lambda w, a: cayley_gyroscopic_velocity_update(w, a, 0.25, iterations=8)
    )(jnp.asarray((20.0, -35.0, 15.0), dtype=jnp.float64), a_rot)
    assert bool(res_rot.successful)
    assert float(res_rot.fixed_point_residual) < 1.0e-10
    e0_rot = 0.5 * float(
        np.asarray((20.0, -35.0, 15.0))
        @ (np.asarray(a_rot) @ np.asarray((20.0, -35.0, 15.0)))
    )
    assert float(res_rot.energy_defect) / e0_rot < 1.0e-12
