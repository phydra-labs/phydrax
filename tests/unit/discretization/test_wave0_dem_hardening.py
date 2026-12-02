#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.discretization.particle import (
    evaluate_dem_triangle_wall,
    PolySuperEllipsoidContactPlan,
    PolySuperEllipsoidSetPlan,
    PrescribedTriangleWallMotion,
    quaternion_rotation_matrix,
    sphere_triangle_contact_geometry,
    TriangleWallBroadphasePlan,
    TriangleWallPlan,
    TriangleWallServoState,
)


pytestmark = pytest.mark.strict_jax


def _quaternion_multiply(left: jax.Array, right: jax.Array) -> jax.Array:
    w1, x1, y1, z1 = left[..., 0], left[..., 1], left[..., 2], left[..., 3]
    w2, x2, y2, z2 = right[..., 0], right[..., 1], right[..., 2], right[..., 3]
    return jnp.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


def _quaternion_retract(orientation: jax.Array, delta_angle: jax.Array) -> jax.Array:
    theta_sq = jnp.sum(delta_angle * delta_angle, axis=-1, keepdims=True)
    safe_theta = jnp.sqrt(jnp.where(theta_sq > 0.0, theta_sq, 1.0))
    half = 0.5 * safe_theta
    sinc_half = jnp.where(
        theta_sq > 1.0e-16, jnp.sin(half) / safe_theta, 0.5 - theta_sq / 48.0
    )
    cos_half = jnp.where(theta_sq > 1.0e-16, jnp.cos(half), 1.0 - theta_sq / 8.0)
    delta_q = jnp.concatenate((cos_half, sinc_half * delta_angle), axis=-1)
    updated = _quaternion_multiply(delta_q, orientation)
    norm_sq = jnp.sum(updated * updated, axis=-1, keepdims=True)
    return updated / jnp.sqrt(jnp.where(norm_sq > 0.0, norm_sq, 1.0))


def _axis_angle_quaternion(axis: np.ndarray, angle: float) -> np.ndarray:
    unit = axis / np.linalg.norm(axis)
    return np.asarray(
        [math.cos(0.5 * angle), *(math.sin(0.5 * angle) * unit)], dtype=np.float64
    )


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    return np.asarray(
        quaternion_rotation_matrix(jnp.asarray(_axis_angle_quaternion(axis, angle))),
        dtype=np.float64,
    )


def _rigid_pair_bodies(dimension: int = 3) -> phx.discretization.PreparedRigidBodySet:
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([10, 20], dtype=jnp.int64),
        jnp.asarray([1.5, 2.0], dtype=jnp.float64),
        ambient_dimension=dimension,
    ).prepare()
    inertia = (
        jnp.asarray([0.4, 0.6], dtype=jnp.float64)
        if dimension == 2
        else jnp.stack(
            (
                jnp.diag(jnp.asarray([0.3, 0.4, 0.5], dtype=jnp.float64)),
                jnp.diag(jnp.asarray([0.5, 0.6, 0.7], dtype=jnp.float64)),
            )
        )
    )
    return phx.discretization.RigidBodySetPlan(
        jnp.asarray([0, 0], dtype=jnp.int32), inertia
    ).prepare(particles)


def test_bond_so3_rigid_rotation_and_spin_frame_objectivity() -> None:
    bodies = _rigid_pair_bodies(3)
    anchor_left = np.asarray([[0.2, -0.1, 0.05]], dtype=np.float64)
    anchor_right = np.asarray([[-0.15, 0.12, -0.08]], dtype=np.float64)
    q_rel_rest = _axis_angle_quaternion(np.asarray([0.3, -0.7, 0.5]), 0.42)
    r_rel_rest = _rotation_matrix(np.asarray([0.3, -0.7, 0.5]), 0.42)
    x_left_0 = np.asarray([0.1, -0.2, 0.3], dtype=np.float64)
    x_right_0 = np.asarray([1.2, 0.4, -0.1], dtype=np.float64)
    p_left_0 = x_left_0 + anchor_left[0]
    p_right_0 = x_right_0 + r_rel_rest @ anchor_right[0]
    rest_vector = (p_right_0 - p_left_0)[None, :]

    plan = phx.discretization.FixedBondGraphPlan(
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([20], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        anchor_left,
        anchor_right,
        rest_vector,
        cross_section=jnp.asarray([1.0], dtype=jnp.float64),
        normal_stiffness=jnp.asarray([250.0], dtype=jnp.float64),
        shear_stiffness=jnp.asarray([120.0], dtype=jnp.float64),
        bending_stiffness=jnp.asarray([45.0], dtype=jnp.float64),
        twisting_stiffness=jnp.asarray([30.0], dtype=jnp.float64),
        damping=jnp.asarray([3.5], dtype=jnp.float64),
        angular_damping=jnp.asarray([1.2], dtype=jnp.float64),
        rest_relative_orientation=q_rel_rest[None, :],
    ).prepare(bodies)
    state = plan.initialize_state()

    rotations = (
        (np.asarray([1.0, 0.0, 0.0]), 1.23),
        (np.asarray([0.3, -0.8, 0.5]), 2.41),
        (np.asarray([-0.6, 0.2, 0.9]), -1.87),
    )
    shift = np.asarray([3.7, -2.1, 1.4], dtype=np.float64)
    rigid_omega = np.asarray([1.3, -0.9, 2.2], dtype=np.float64)

    for axis, angle in rotations:
        q_global = _axis_angle_quaternion(axis, angle)
        r_global = _rotation_matrix(axis, angle)
        x_left = r_global @ x_left_0 + shift
        x_right = r_global @ x_right_0 + shift
        q_right = np.asarray(
            _quaternion_multiply(jnp.asarray(q_global), jnp.asarray(q_rel_rest)),
            dtype=np.float64,
        )
        v_left = np.cross(rigid_omega, x_left)
        v_right = np.cross(rigid_omega, x_right)
        kinematics = bodies.kinematics(
            np.stack((x_left, x_right)),
            np.stack((v_left, v_right)),
            np.stack((q_global, q_right)),
            np.stack((rigid_omega, rigid_omega)),
        )
        evaluation = phx.discretization.evaluate_bonds(plan, kinematics, state)
        assert evaluation.successful
        np.testing.assert_allclose(evaluation.body_force, 0.0, atol=1.0e-12)
        np.testing.assert_allclose(evaluation.body_torque, 0.0, atol=1.0e-12)
        np.testing.assert_allclose(evaluation.stored_energy, 0.0, atol=1.0e-12)
        np.testing.assert_allclose(evaluation.net_force, 0.0, atol=1.0e-12)
        np.testing.assert_allclose(evaluation.net_torque, 0.0, atol=1.0e-12)

        # Quaternion sign double-cover invariance: q_left -> -q_left.
        flipped = phx.discretization.RigidBodyKinematics(
            kinematics.position,
            kinematics.velocity,
            kinematics.orientation.at[0].set(-kinematics.orientation[0]),
            kinematics.angular_velocity,
        )
        flipped_eval = phx.discretization.evaluate_bonds(plan, flipped, state)
        np.testing.assert_allclose(flipped_eval.body_force, 0.0, atol=1.0e-12)
        np.testing.assert_allclose(flipped_eval.body_torque, 0.0, atol=1.0e-12)
        np.testing.assert_allclose(flipped_eval.stored_energy, 0.0, atol=1.0e-12)

    # 2-D SO(2) rigid rotation and rigid spin objectivity.
    bodies_2d = _rigid_pair_bodies(2)
    plan_2d = phx.discretization.FixedBondGraphPlan(
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([20], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([[0.2, -0.1]], dtype=jnp.float64),
        jnp.asarray([[-0.1, 0.15]], dtype=jnp.float64),
        jnp.asarray([[0.7, 0.25]], dtype=jnp.float64),
        cross_section=jnp.asarray([1.0], dtype=jnp.float64),
        normal_stiffness=jnp.asarray([200.0], dtype=jnp.float64),
        shear_stiffness=jnp.asarray([80.0], dtype=jnp.float64),
        bending_stiffness=jnp.asarray([30.0], dtype=jnp.float64),
        twisting_stiffness=jnp.asarray([10.0], dtype=jnp.float64),
        damping=jnp.asarray([2.0], dtype=jnp.float64),
        angular_damping=jnp.asarray([0.5], dtype=jnp.float64),
    ).prepare(bodies_2d)
    phi = 1.15
    c_phi, s_phi = math.cos(phi), math.sin(phi)
    rot_2d = np.asarray([[c_phi, -s_phi], [s_phi, c_phi]], dtype=np.float64)
    p0_2d = np.asarray([0.0, 0.0], dtype=np.float64)
    p1_2d = np.asarray([1.0, 0.0], dtype=np.float64)
    x0_2d = rot_2d @ p0_2d + np.asarray([2.0, -1.5])
    x1_2d = rot_2d @ p1_2d + np.asarray([2.0, -1.5])
    omega_2d = 1.7
    v0_2d = np.asarray([-omega_2d * x0_2d[1], omega_2d * x0_2d[0]])
    v1_2d = np.asarray([-omega_2d * x1_2d[1], omega_2d * x1_2d[0]])
    kin_2d = bodies_2d.kinematics(
        np.stack((x0_2d, x1_2d)),
        np.stack((v0_2d, v1_2d)),
        np.asarray([[phi], [phi]], dtype=jnp.float64),
        np.asarray([[omega_2d], [omega_2d]], dtype=jnp.float64),
    )
    eval_2d = phx.discretization.evaluate_bonds(
        plan_2d, kin_2d, plan_2d.initialize_state()
    )
    assert eval_2d.successful
    np.testing.assert_allclose(eval_2d.body_force, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(eval_2d.body_torque, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(eval_2d.stored_energy, 0.0, atol=1.0e-12)


def test_bond_pure_twist_pure_bending_and_anchor_spin_damping() -> None:
    bodies = _rigid_pair_bodies(3)
    kt = 35.0
    kb = 60.0
    plan = phx.discretization.FixedBondGraphPlan(
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([20], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float64),
        cross_section=jnp.asarray([1.0], dtype=jnp.float64),
        normal_stiffness=jnp.asarray([200.0], dtype=jnp.float64),
        shear_stiffness=jnp.asarray([100.0], dtype=jnp.float64),
        bending_stiffness=jnp.asarray([kb], dtype=jnp.float64),
        twisting_stiffness=jnp.asarray([kt], dtype=jnp.float64),
        damping=jnp.asarray([0.0], dtype=jnp.float64),
        angular_damping=jnp.asarray([0.0], dtype=jnp.float64),
    ).prepare(bodies)
    state = plan.initialize_state()

    # Pure axial twist about +x, WITH nonzero angular velocity (must NOT act as stiffness!).
    twist_angle = 0.35
    q_twist = _axis_angle_quaternion(np.asarray([1.0, 0.0, 0.0]), twist_angle)
    kin_twist = bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0], q_twist], dtype=jnp.float64),
        jnp.asarray([[0.0, 5.0, -3.0], [2.0, -4.0, 7.0]], dtype=jnp.float64),
    )
    eval_twist = phx.discretization.evaluate_bonds(plan, kin_twist, state)
    assert eval_twist.successful
    np.testing.assert_allclose(eval_twist.body_force, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(
        eval_twist.stored_energy[0], 0.5 * kt * twist_angle**2, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        eval_twist.body_torque[0],
        np.asarray([kt * twist_angle, 0.0, 0.0]),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        eval_twist.body_torque[1],
        np.asarray([-kt * twist_angle, 0.0, 0.0]),
        atol=1.0e-12,
    )

    # Pure symmetric bending about +z (right rotated +beta/2, left rotated -beta/2 -> bond axis stays +x).
    bend_angle = 0.28
    q_left_b = _axis_angle_quaternion(np.asarray([0.0, 0.0, 1.0]), -0.5 * bend_angle)
    q_right_b = _axis_angle_quaternion(np.asarray([0.0, 0.0, 1.0]), 0.5 * bend_angle)
    kin_bend = bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.asarray([q_left_b, q_right_b], dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
    )
    eval_bend = phx.discretization.evaluate_bonds(plan, kin_bend, state)
    assert eval_bend.successful
    np.testing.assert_allclose(eval_bend.body_force, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(
        eval_bend.stored_energy[0], 0.5 * kb * bend_angle**2, rtol=1.0e-12
    )
    np.testing.assert_allclose(
        eval_bend.body_torque[0],
        np.asarray([0.0, 0.0, kb * bend_angle]),
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        eval_bend.body_torque[1],
        np.asarray([0.0, 0.0, -kb * bend_angle]),
        atol=1.0e-12,
    )

    # Anchor lever-arm spin enters damping force & transfers reaction torques cleanly.
    c_lin = 4.0
    c_ang = 1.5
    anchored = phx.discretization.FixedBondGraphPlan(
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([20], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([[0.3, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[-0.3, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.4, 0.0, 0.0]], dtype=jnp.float64),
        cross_section=jnp.asarray([1.0], dtype=jnp.float64),
        normal_stiffness=jnp.asarray([200.0], dtype=jnp.float64),
        shear_stiffness=jnp.asarray([100.0], dtype=jnp.float64),
        bending_stiffness=jnp.asarray([kb], dtype=jnp.float64),
        twisting_stiffness=jnp.asarray([kt], dtype=jnp.float64),
        damping=jnp.asarray([c_lin], dtype=jnp.float64),
        angular_damping=jnp.asarray([c_ang], dtype=jnp.float64),
    ).prepare(bodies)
    # Counter-spinning bodies: v_com = 0, omega_left = +z, omega_right = -z -> bond_omega = 0,
    # v_anchor_left = (0, +0.3, 0), v_anchor_right = (0, +0.3, 0) -> zero diff;
    # instead spin only left body: omega_left = (0, 0, 2.0), omega_right = 0!
    kin_spin = bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([[0.0, 0.0, 2.0], [0.0, 0.0, 0.0]], dtype=jnp.float64),
    )
    eval_spin = phx.discretization.evaluate_bonds(
        anchored, kin_spin, anchored.initialize_state()
    )
    assert eval_spin.successful
    # v_anchor_left = (0, 0.6, 0), v_anchor_right = 0, bond_omega = (0, 0, 1.0),
    # bond_omega x d_cur = (0, 0.4, 0) -> v_rel = (0, -1.0, 0) -> F_y = -4.0.
    np.testing.assert_allclose(eval_spin.bond_force[0], [0.0, -4.0, 0.0], atol=1.0e-12)
    np.testing.assert_allclose(eval_spin.net_force, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(eval_spin.net_torque, 0.0, atol=1.0e-12)
    # Mechanical power must be strictly dissipative (< 0) with zero elastic energy.
    np.testing.assert_allclose(eval_spin.stored_energy, 0.0, atol=1.0e-12)
    power = float(jnp.sum(eval_spin.body_torque * kin_spin.angular_velocity))
    assert power < 0.0


def test_bond_exact_ad_grad_of_elastic_energy_matches_forces_and_torques() -> None:
    bodies = _rigid_pair_bodies(3)
    q_rel_rest = _axis_angle_quaternion(np.asarray([0.2, 0.5, -0.4]), 0.31)
    plan = phx.discretization.FixedBondGraphPlan(
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([20], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([[0.22, -0.11, 0.07]], dtype=jnp.float64),
        jnp.asarray([[-0.18, 0.09, -0.14]], dtype=jnp.float64),
        jnp.asarray([[0.85, 0.15, -0.2]], dtype=jnp.float64),
        cross_section=jnp.asarray([1.0], dtype=jnp.float64),
        normal_stiffness=jnp.asarray([310.0], dtype=jnp.float64),
        shear_stiffness=jnp.asarray([140.0], dtype=jnp.float64),
        bending_stiffness=jnp.asarray([55.0], dtype=jnp.float64),
        twisting_stiffness=jnp.asarray([27.0], dtype=jnp.float64),
        damping=jnp.asarray([0.0], dtype=jnp.float64),
        angular_damping=jnp.asarray([0.0], dtype=jnp.float64),
        rest_relative_orientation=q_rel_rest[None, :],
    ).prepare(bodies)
    state = plan.initialize_state()

    # Large combined stretch + shear + twist + bending from arbitrary rotated pose.
    q_left = _axis_angle_quaternion(np.asarray([0.4, -0.6, 0.7]), 1.05)
    q_right = _axis_angle_quaternion(np.asarray([-0.3, 0.8, 0.5]), 1.62)
    base_pos = jnp.asarray([[0.15, -0.4, 0.25], [1.35, 0.28, -0.12]], dtype=jnp.float64)
    base_orient = jnp.asarray([q_left, q_right], dtype=jnp.float64)
    kinematics = bodies.kinematics(
        base_pos,
        jnp.zeros((2, 3), dtype=jnp.float64),
        base_orient,
        jnp.zeros((2, 3), dtype=jnp.float64),
    )
    evaluation = phx.discretization.evaluate_bonds(plan, kinematics, state)
    assert evaluation.successful

    def total_energy(dx: jax.Array, dpsi: jax.Array) -> jax.Array:
        perturbed = phx.discretization.RigidBodyKinematics(
            base_pos + dx,
            kinematics.velocity,
            _quaternion_retract(base_orient, dpsi),
            kinematics.angular_velocity,
        )
        return jnp.sum(
            phx.discretization.evaluate_bonds(plan, perturbed, state).stored_energy
        )

    grad_x, grad_psi = jax.grad(total_energy, argnums=(0, 1))(
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
    )
    np.testing.assert_allclose(-grad_x, evaluation.body_force, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(
        -grad_psi, evaluation.body_torque, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(evaluation.net_force, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(evaluation.net_torque, 0.0, atol=1.0e-12)


def _tiled_floor_mesh(
    nx: int, ny: int, *, lx: float = 10.0, ly: float = 10.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, lx, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, ly, ny + 1, dtype=np.float64)
    verts = np.asarray([[x, y, 0.0] for y in ys for x in xs], dtype=np.float64)
    faces: list[list[int]] = []
    stride = nx + 1
    for j in range(ny):
        for i in range(nx):
            v00 = j * stride + i
            v10 = v00 + 1
            v01 = v00 + stride
            v11 = v01 + 1
            faces.append([v00, v10, v01])
            faces.append([v10, v11, v01])
    triangles = np.asarray(faces, dtype=np.int32)
    materials = np.zeros((triangles.shape[0],), dtype=np.int32)
    return verts, triangles, materials


def test_triangle_wall_broadphase_parity_and_overflow_evidence() -> None:
    # 10x10 grid = 200 triangles (> default direct_face_threshold=32).
    verts, tris, mats = _tiled_floor_mesh(10, 10, lx=10.0, ly=10.0)
    # Add a vertical sidewall at x=0 (non-coplanar, 20 triangles) -> 220 faces total.
    zs = np.linspace(0.0, 2.0, 2, dtype=np.float64)
    ys = np.linspace(0.0, 10.0, 11, dtype=np.float64)
    base_v = verts.shape[0]
    side_verts = np.asarray([[0.0, y, z] for z in zs for y in ys], dtype=np.float64)
    side_faces: list[list[int]] = []
    for j in range(10):
        v00 = base_v + j
        v10 = base_v + j + 1
        v01 = base_v + 11 + j
        v11 = base_v + 11 + j + 1
        side_faces.append([v00, v10, v01])
        side_faces.append([v10, v11, v01])
    all_verts = np.concatenate((verts, side_verts), axis=0)
    all_tris = np.concatenate((tris, np.asarray(side_faces, dtype=np.int32)), axis=0)
    all_mats = np.zeros((all_tris.shape[0],), dtype=np.int32)

    wall = TriangleWallPlan(all_verts, all_tris, all_mats).prepare()
    assert wall.uses_broadphase

    count = 8
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(count, dtype=jnp.int64),
        jnp.ones((count,), dtype=jnp.float64),
        ambient_dimension=3,
        active_mask=jnp.asarray([True, True, True, True, True, True, True, False]),
    ).prepare()
    spheres = phx.discretization.RigidSphereSetPlan(
        jnp.full((count,), 0.4, dtype=jnp.float64),
        jnp.zeros((count,), dtype=jnp.int32),
    ).prepare(particles)
    positions = jnp.asarray(
        [
            [0.32, 0.35, 0.32],  # touches both floor and sidewall (concave corner)
            [2.5, 3.5, 0.35],  # exact seam on floor
            [5.25, 4.75, 0.3],  # interior floor
            [9.95, 5.0, 0.35],  # overhangs upper boundary
            [-0.1, 2.5, 0.35],  # overhangs lower x boundary
            [5.0, 5.0, 3.0],  # far above wall
            [15.0, 15.0, 0.2],  # far outside wall x-y
            [1.0, 1.0, 0.2],  # inactive particle
        ],
        dtype=jnp.float64,
    )
    velocities = jnp.asarray(
        [
            [0.5, -0.2, -0.3],
            [1.0, 0.4, -0.1],
            [-0.6, 0.8, -0.2],
            [0.2, 0.0, -0.4],
            [0.1, 0.1, -0.1],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    kinematics = spheres.bodies.kinematics(
        positions,
        velocities,
        jnp.tile(jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64), (count, 1)),
        jnp.zeros((count, 3), dtype=jnp.float64),
    )

    bp_res = sphere_triangle_contact_geometry(
        spheres, kinematics, wall, use_broadphase=True
    )
    dir_res = sphere_triangle_contact_geometry(
        spheres, kinematics, wall, use_broadphase=False
    )
    assert bp_res.geometry.successful
    assert dir_res.geometry.successful
    assert bool(bp_res.broadphase_evidence.used_broadphase)
    assert not bool(dir_res.broadphase_evidence.used_broadphase)
    assert not bool(bp_res.broadphase_evidence.overflow)
    assert bp_res.broadphase_evidence.candidate_capacity < count * wall.face_count

    # Evaluate full DEM contact forces/torques on both and verify exact parity!
    materials = phx.equations.DEMMaterialTable(
        jnp.asarray([2.0e5], dtype=jnp.float64),
        jnp.asarray([0.25], dtype=jnp.float64),
        jnp.asarray([[0.8]], dtype=jnp.float64),
        jnp.asarray([[0.4]], dtype=jnp.float64),
    )
    contact_model = phx.discretization.DEMContactModelPlan(
        phx.discretization.LinearSpringDashpotNormalPlan(1.0e4),
        tangential=phx.discretization.CundallStrackTangentialPlan(2.0e3),
    ).prepare(materials, 3)
    dt = jnp.asarray(1.0e-4, dtype=jnp.float64)
    props = phx.discretization.CompliantDEMBodyProperties(
        phx.discretization.ParticlePopulationPlan(particles).initialize(
            active_mask=particles.active_mask,
            masses=jnp.where(particles.active_mask, particles.safe_masses, 0.0),
        ),
        spheres.bodies.inverse_masses,
        jnp.ones((count,), dtype=jnp.float64),
        spheres.bodies.inertia_com,
        spheres.bodies.inverse_inertia_com,
        spheres.shape_id,
    )
    sq_plan = phx.discretization.SuperquadricTriangleContactPlan()
    bp_resp = evaluate_dem_triangle_wall(
        spheres,
        spheres.bodies,
        kinematics,
        wall,
        contact_model,
        contact_model.empty_history(bp_res.geometry.gap.shape[0], jnp.float64),
        props,
        dt,
        sq_plan,
        use_broadphase=True,
    )
    dir_resp = evaluate_dem_triangle_wall(
        spheres,
        spheres.bodies,
        kinematics,
        wall,
        contact_model,
        contact_model.empty_history(dir_res.geometry.gap.shape[0], jnp.float64),
        props,
        dt,
        sq_plan,
        use_broadphase=False,
    )
    assert bp_resp.successful and dir_resp.successful
    np.testing.assert_allclose(
        bp_resp.particle_force, dir_resp.particle_force, rtol=1.0e-13, atol=1.0e-13
    )
    np.testing.assert_allclose(
        bp_resp.particle_torque, dir_resp.particle_torque, rtol=1.0e-13, atol=1.0e-13
    )
    np.testing.assert_allclose(
        bp_resp.reaction_force, dir_resp.reaction_force, rtol=1.0e-13, atol=1.0e-13
    )
    np.testing.assert_allclose(
        bp_resp.reaction_torque, dir_resp.reaction_torque, rtol=1.0e-13, atol=1.0e-13
    )

    # Explicit overflow evidence checks (fail-closed):
    # 1. Candidate overflow: capacity 1 on corner sphere touching 2+ triangles.
    cand_wall = TriangleWallPlan(
        all_verts,
        all_tris,
        all_mats,
        broadphase=TriangleWallBroadphasePlan(
            direct_face_threshold=0, maximum_candidates_per_particle=1
        ),
    ).prepare()
    cand_out = sphere_triangle_contact_geometry(spheres, kinematics, cand_wall)
    assert bool(cand_out.broadphase_evidence.candidate_overflow)
    assert bool(cand_out.broadphase_evidence.overflow)
    assert not bool(cand_out.broadphase_evidence.successful)
    assert not bool(cand_out.geometry.successful)

    # 2. Stencil overflow: tiny cell_size with large sphere radius.
    stencil_wall = TriangleWallPlan(
        all_verts,
        all_tris,
        all_mats,
        broadphase=TriangleWallBroadphasePlan(
            direct_face_threshold=0, cell_size=0.1, stencil_radius=1
        ),
    ).prepare()
    stencil_out = sphere_triangle_contact_geometry(spheres, kinematics, stencil_wall)
    assert bool(stencil_out.broadphase_evidence.stencil_overflow)
    assert bool(stencil_out.broadphase_evidence.overflow)
    assert not bool(stencil_out.geometry.successful)

    # 3. Cell member overflow: maximum_triangles_per_cell=1 where cells hold multiple triangles.
    cell_wall = TriangleWallPlan(
        all_verts,
        all_tris,
        all_mats,
        broadphase=TriangleWallBroadphasePlan(
            direct_face_threshold=0, maximum_triangles_per_cell=1
        ),
    ).prepare()
    cell_out = sphere_triangle_contact_geometry(spheres, kinematics, cell_wall)
    assert bool(cell_out.broadphase_evidence.cell_overflow)
    assert bool(cell_out.broadphase_evidence.overflow)
    assert not bool(cell_out.geometry.successful)


def test_triangle_wall_two_sided_false_convex_edge_and_vertex_normals() -> None:
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    spheres = phx.discretization.RigidSphereSetPlan(
        jnp.asarray([0.5], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
    ).prepare(particles)

    # One-sided 90-degree convex step: top face z=0, x<=0 (+z normal), side face x=0, z<=0 (+x normal).
    step_wall = TriangleWallPlan(
        jnp.asarray(
            [
                [-1.0, -1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
                [0.0, -1.0, -1.0],
                [0.0, 1.0, -1.0],
            ],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]], dtype=jnp.int32),
        jnp.zeros((4,), dtype=jnp.int32),
        two_sided=False,
    ).prepare()
    kin_edge = spheres.bodies.kinematics(
        jnp.asarray([[0.25, 0.0, 0.25]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    edge_res = sphere_triangle_contact_geometry(spheres, kin_edge, step_wall)
    assert edge_res.geometry.successful
    active = np.asarray(edge_res.geometry.valid) & (
        np.asarray(edge_res.geometry.overlap) > 0.0
    )
    assert int(np.sum(active)) == 1
    idx = int(np.argmax(active))
    assert int(edge_res.geometry.left_feature[idx]) in (1, 2, 3)
    expected_edge_normal = np.asarray([1.0, 0.0, 1.0]) / math.sqrt(2.0)
    np.testing.assert_allclose(
        edge_res.geometry.normal[idx], expected_edge_normal, rtol=1.0e-12, atol=1.0e-12
    )
    np.testing.assert_allclose(
        edge_res.geometry.overlap[idx], 0.5 - math.sqrt(0.125), rtol=1.0e-12
    )

    # One-sided convex vertex contact at origin (0, 0, 0).
    tri_wall = TriangleWallPlan(
        jnp.asarray(
            [[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=jnp.float64
        ),
        jnp.asarray([[0, 1, 2]], dtype=jnp.int32),
        jnp.asarray([0], dtype=jnp.int32),
        two_sided=False,
    ).prepare()
    kin_vertex = spheres.bodies.kinematics(
        jnp.asarray([[0.2, 0.2, 0.2]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    vertex_res = sphere_triangle_contact_geometry(spheres, kin_vertex, tri_wall)
    assert vertex_res.geometry.successful
    assert bool(vertex_res.geometry.valid[0])
    assert int(vertex_res.geometry.left_feature[0]) in (4, 5, 6)
    expected_vertex_normal = np.asarray([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    np.testing.assert_allclose(
        vertex_res.geometry.normal[0],
        expected_vertex_normal,
        rtol=1.0e-12,
        atol=1.0e-12,
    )

    # Exact zero-distance fallback on vertex stays finite with face normal.
    kin_zero = spheres.bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    zero_res = sphere_triangle_contact_geometry(spheres, kin_zero, tri_wall)
    assert bool(jnp.all(jnp.isfinite(zero_res.geometry.normal)))


def test_triangle_wall_coplanar_seam_dedup_and_history_handoff() -> None:
    # Single flat reference triangle vs 2-triangle tiled coplanar square with triangle_ids=[7, 3].
    single_wall = TriangleWallPlan(
        jnp.asarray(
            [[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]], dtype=jnp.float64
        ),
        jnp.asarray([[0, 1, 2]], dtype=jnp.int32),
        jnp.asarray([0], dtype=jnp.int32),
        triangle_ids=jnp.asarray([3], dtype=jnp.int64),
    ).prepare()
    tiled_wall = TriangleWallPlan(
        jnp.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0, 1, 2], [1, 3, 2]], dtype=jnp.int32),
        jnp.asarray([0, 0], dtype=jnp.int32),
        triangle_ids=jnp.asarray([7, 3], dtype=jnp.int64),
    ).prepare()

    # Verify pinned shared-edge owner invariant AND coplanar patch unification.
    shared_edges = set(np.asarray(tiled_wall.edge_ids[0]).tolist()) & set(
        np.asarray(tiled_wall.edge_ids[1]).tolist()
    )
    assert len(shared_edges) == 1
    shared_edge_id = next(iter(shared_edges))
    assert int(tiled_wall.edge_owner_triangle_ids[shared_edge_id]) == 3
    assert bool(tiled_wall.edge_is_coplanar_seam[shared_edge_id])
    np.testing.assert_array_equal(tiled_wall.triangle_patch_ids, np.asarray([3, 3]))

    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([42], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    spheres = phx.discretization.RigidSphereSetPlan(
        jnp.asarray([0.5], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
    ).prepare(particles)
    materials = phx.equations.DEMMaterialTable(
        jnp.asarray([2.0e5], dtype=jnp.float64),
        jnp.asarray([0.25], dtype=jnp.float64),
        jnp.asarray([[0.8]], dtype=jnp.float64),
        jnp.asarray([[0.5]], dtype=jnp.float64),
        rolling_friction=jnp.asarray([[0.2]], dtype=jnp.float64),
    )
    contact_model = phx.discretization.DEMContactModelPlan(
        phx.discretization.LinearSpringDashpotNormalPlan(1.0e4),
        tangential=phx.discretization.CundallStrackTangentialPlan(2.0e3),
        rotational=phx.discretization.ElasticRollingTorsionalResistancePlan(
            80.0, 40.0, rolling_damping=0.1, torsional_damping=0.1, torsional_friction=0.1
        ),
    ).prepare(materials, 3)
    props = phx.discretization.CompliantDEMBodyProperties(
        phx.discretization.ParticlePopulationPlan(particles).initialize(),
        spheres.bodies.inverse_masses,
        jnp.ones((1,), dtype=jnp.float64),
        spheres.bodies.inertia_com,
        spheres.bodies.inverse_inertia_com,
        spheres.shape_id,
    )
    sq_plan = phx.discretization.SuperquadricTriangleContactPlan()
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)

    hist_single = contact_model.empty_history(1, jnp.float64)
    hist_tiled = contact_model.empty_history(2, jnp.float64)
    # Glide & roll right across the shared diagonal edge x + y = 1 at y = 0.5!
    x_positions = (0.3, 0.42, 0.48, 0.5, 0.52, 0.62, 0.72)
    seen_faces: set[int] = set()
    for x_pos in x_positions:
        kin = spheres.bodies.kinematics(
            jnp.asarray([[x_pos, 0.5, 0.45]], dtype=jnp.float64),
            jnp.asarray([[0.5, 0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.3, 0.2]], dtype=jnp.float64),
        )
        resp_single = evaluate_dem_triangle_wall(
            spheres,
            spheres.bodies,
            kin,
            single_wall,
            contact_model,
            hist_single,
            props,
            dt,
            sq_plan,
        )
        resp_tiled = evaluate_dem_triangle_wall(
            spheres,
            spheres.bodies,
            kin,
            tiled_wall,
            contact_model,
            hist_tiled,
            props,
            dt,
            sq_plan,
        )
        assert resp_single.successful and resp_tiled.successful
        # Strictly one deduplicated active contact on the tiled floor at every step!
        assert int(jnp.sum(resp_tiled.geometry.valid)) == 1
        active_slot = int(jnp.argmax(resp_tiled.geometry.valid.astype(jnp.int32)))
        assert isinstance(
            resp_tiled.triangle_witness, phx.discretization.TriangleWallContactResult
        )
        seen_faces.add(int(resp_tiled.triangle_witness.triangle_indices[active_slot]))

        np.testing.assert_allclose(
            resp_tiled.particle_force,
            resp_single.particle_force,
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            resp_tiled.particle_torque,
            resp_single.particle_torque,
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        # Tangential and rolling spring displacements must match seamless reference!
        np.testing.assert_allclose(
            resp_tiled.contact.next_history.tangential.displacement[active_slot],
            resp_single.contact.next_history.tangential.displacement[0],
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            resp_tiled.contact.next_history.rotational.rolling_displacement[active_slot],
            resp_single.contact.next_history.rotational.rolling_displacement[0],
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        hist_single = resp_single.contact.next_history
        hist_tiled = resp_tiled.contact.next_history

    # Confirm the sphere genuinely transitioned from triangle 0 onto triangle 1!
    assert seen_faces == {0, 1}
    assert float(jnp.linalg.norm(hist_tiled.tangential.displacement)) > 0.0
    assert float(jnp.linalg.norm(hist_tiled.rotational.rolling_displacement)) > 0.0


def _flat_triangle_wall() -> phx.discretization.PreparedTriangleWall:
    return TriangleWallPlan(
        jnp.asarray(
            [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32),
        jnp.zeros((2,), dtype=jnp.int32),
    ).prepare()


def _moving_triangle_wall_motion() -> PrescribedTriangleWallMotion:
    return PrescribedTriangleWallMotion.rigid(
        linear_velocity=[0.3, -0.2, 0.5],
        angular_velocity=[0.0, 0.0, 1.4],
        reference_point=[0.2, -0.1, 0.0],
        initial_displacement=[0.1, 0.0, -0.05],
    )


def _single_wall_test_sphere() -> tuple[
    phx.discretization.ParticleDiscretization, phx.discretization.PreparedRigidSphereSet
]:
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    spheres = phx.discretization.RigidSphereSetPlan(
        jnp.asarray([0.5], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
    ).prepare(particles)
    return particles, spheres


def test_rigid_and_fourier_wall_velocities_match_position_derivatives() -> None:
    wall = _flat_triangle_wall()
    rigid_motion = _moving_triangle_wall_motion()
    t_val = jnp.asarray(0.25, dtype=jnp.float64)
    vel_ad = jax.jacfwd(
        lambda t: rigid_motion.evaluate(wall, t).transform_points(wall.plan.vertices)
    )(t_val)
    kin_rigid = rigid_motion.evaluate(wall, t_val)
    moved_pts = kin_rigid.transform_points(wall.plan.vertices)
    moved_ref = kin_rigid.reference_point + kin_rigid.translation
    vel_formula = kin_rigid.linear_velocity[None, :] + jnp.cross(
        kin_rigid.angular_velocity[None, :], moved_pts - moved_ref[None, :]
    )
    np.testing.assert_allclose(vel_ad, vel_formula, rtol=1.0e-12, atol=1.0e-12)

    # 2. Multi-harmonic Fourier oscillation (translational + rotational) exact derivative parity.
    fourier_motion = PrescribedTriangleWallMotion.fourier(
        [[0.05, 0.0, 0.1], [0.0, 0.03, -0.04]],
        [4.0, 9.0],
        phases=[0.2, -0.5],
        angular_amplitudes=[0.15, 0.05],
        angular_phases=[0.1, 0.7],
        rotation_axis=[0.0, 0.0, 1.0],
        reference_point=[0.1, 0.2, 0.0],
    )
    f_vel_ad = jax.jacfwd(
        lambda t: fourier_motion.evaluate(wall, t).transform_points(wall.plan.vertices)
    )(t_val)
    f_kin = fourier_motion.evaluate(wall, t_val)
    f_pts = f_kin.transform_points(wall.plan.vertices)
    f_ref = f_kin.reference_point + f_kin.translation
    f_vel_formula = f_kin.linear_velocity[None, :] + jnp.cross(
        f_kin.angular_velocity[None, :], f_pts - f_ref[None, :]
    )
    np.testing.assert_allclose(f_vel_ad, f_vel_formula, rtol=1.0e-12, atol=1.0e-12)


def test_moving_triangle_wall_broadphase_matches_direct_contact() -> None:
    rigid_motion = _moving_triangle_wall_motion()
    t_val = jnp.asarray(0.25, dtype=jnp.float64)
    verts_bp, tris_bp, mats_bp = _tiled_floor_mesh(6, 6, lx=6.0, ly=6.0)
    moving_bp_wall = TriangleWallPlan(
        verts_bp, tris_bp, mats_bp, motion=rigid_motion
    ).prepare()
    assert moving_bp_wall.uses_broadphase
    _, spheres = _single_wall_test_sphere()
    # Place sphere right above moved wall center.
    center_world = rigid_motion.evaluate(moving_bp_wall, t_val).transform_points(
        jnp.asarray([[3.0, 3.0, 0.42]], dtype=jnp.float64)
    )
    sphere_kin = spheres.bodies.kinematics(
        center_world,
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    bp_mv = sphere_triangle_contact_geometry(
        spheres, sphere_kin, moving_bp_wall, time=t_val, use_broadphase=True
    )
    dir_mv = sphere_triangle_contact_geometry(
        spheres, sphere_kin, moving_bp_wall, time=t_val, use_broadphase=False
    )
    assert bp_mv.geometry.successful and dir_mv.geometry.successful
    idx_bp = int(
        jnp.argmax(
            (bp_mv.geometry.valid & (bp_mv.geometry.overlap > 0.0)).astype(jnp.int32)
        )
    )
    idx_dir = int(
        jnp.argmax(
            (dir_mv.geometry.valid & (dir_mv.geometry.overlap > 0.0)).astype(jnp.int32)
        )
    )
    np.testing.assert_allclose(
        bp_mv.geometry.overlap[idx_bp], dir_mv.geometry.overlap[idx_dir], rtol=1.0e-12
    )
    np.testing.assert_allclose(
        bp_mv.wall_contact_velocity[idx_bp],
        dir_mv.wall_contact_velocity[idx_dir],
        rtol=1.0e-12,
    )


def _sphere_wall_contact(
    particles: phx.discretization.ParticleDiscretization,
    spheres: phx.discretization.PreparedRigidSphereSet,
) -> tuple[
    phx.discretization.PreparedDEMContactModel,
    phx.discretization.CompliantDEMBodyProperties,
    phx.discretization.SuperquadricTriangleContactPlan,
]:
    materials = phx.equations.DEMMaterialTable(
        jnp.asarray([2.0e5], dtype=jnp.float64),
        jnp.asarray([0.25], dtype=jnp.float64),
        jnp.asarray([[0.8]], dtype=jnp.float64),
        jnp.asarray([[0.4]], dtype=jnp.float64),
    )
    contact_model = phx.discretization.DEMContactModelPlan(
        phx.discretization.LinearSpringDashpotNormalPlan(1.0e4),
        tangential=phx.discretization.CundallStrackTangentialPlan(2.0e3),
    ).prepare(materials, 3)
    props = phx.discretization.CompliantDEMBodyProperties(
        phx.discretization.ParticlePopulationPlan(particles).initialize(),
        spheres.bodies.inverse_masses,
        jnp.ones((1,), dtype=jnp.float64),
        spheres.bodies.inertia_com,
        spheres.bodies.inverse_inertia_com,
        spheres.shape_id,
    )
    sq_plan = phx.discretization.SuperquadricTriangleContactPlan()
    return contact_model, props, sq_plan


def test_conveyor_projects_tangential_velocity_and_injects_positive_power() -> None:
    wall = _flat_triangle_wall()
    particles, spheres = _single_wall_test_sphere()
    contact_model, props, sq_plan = _sphere_wall_contact(particles, spheres)
    conveyor_motion = PrescribedTriangleWallMotion.conveyor(
        [2.0, 0.0, 0.7], project_tangential=True
    )
    dt = jnp.asarray(1.0e-3, dtype=jnp.float64)
    rest_kin = spheres.bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.45]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    conv_resp = evaluate_dem_triangle_wall(
        spheres,
        spheres.bodies,
        rest_kin,
        wall,
        contact_model,
        contact_model.empty_history(2, jnp.float64),
        props,
        dt,
        sq_plan,
        wall_motion=conveyor_motion,
    )
    assert conv_resp.successful
    active_c = int(jnp.argmax(conv_resp.geometry.valid.astype(jnp.int32)))
    # Normal velocity is 0 (0.7 z-component projected out), wall velocity is [2, 0, 0].
    np.testing.assert_allclose(
        conv_resp.geometry.normal_velocity[active_c], 0.0, atol=1.0e-12
    )
    np.testing.assert_allclose(
        conv_resp.wall_contact_velocity[active_c], [2.0, 0.0, 0.0], atol=1.0e-12
    )
    # Conveyor belt pulls resting sphere in +x and injects positive mechanical power.
    assert float(conv_resp.particle_force[0, 0]) > 0.0
    assert float(conv_resp.wall_power) > 0.0


def test_triangle_wall_routes_contact_velocity_by_triangle() -> None:
    wall = _flat_triangle_wall()
    per_tri_motion = PrescribedTriangleWallMotion.per_triangle(
        [[1.5, 0.0, 0.0], [-2.5, 0.0, 0.0]]
    )
    p2 = phx.discretization.ParticleSetPlan(
        jnp.asarray([0, 1], dtype=jnp.int64),
        jnp.ones((2,), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    s2 = phx.discretization.RigidSphereSetPlan(
        jnp.full((2,), 0.5, dtype=jnp.float64),
        jnp.zeros((2,), dtype=jnp.int32),
    ).prepare(p2)
    k2 = s2.bodies.kinematics(
        jnp.asarray([[0.5, -0.5, 0.45], [-0.5, 0.5, 0.45]], dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
    )
    pt_geom = sphere_triangle_contact_geometry(s2, k2, wall, wall_motion=per_tri_motion)
    assert pt_geom.geometry.successful
    active_slots = np.nonzero(np.asarray(pt_geom.geometry.valid))[0]
    assert active_slots.size == 2
    np.testing.assert_allclose(
        pt_geom.wall_contact_velocity[active_slots[0]], [1.5, 0.0, 0.0], atol=1.0e-12
    )
    np.testing.assert_allclose(
        pt_geom.wall_contact_velocity[active_slots[1]], [-2.5, 0.0, 0.0], atol=1.0e-12
    )


def test_force_controlled_wall_servo_converges_to_requested_reaction() -> None:
    particles, spheres = _single_wall_test_sphere()
    contact_model, props, sq_plan = _sphere_wall_contact(particles, spheres)
    piston_wall = TriangleWallPlan(
        jnp.asarray(
            [[-1.0, -1.0, 0.52], [-1.0, 1.0, 0.52], [1.0, -1.0, 0.52]], dtype=jnp.float64
        ),
        jnp.asarray([[0, 1, 2]], dtype=jnp.int32),
        jnp.asarray([0], dtype=jnp.int32),
        two_sided=False,
    ).prepare()
    # Normal of [(-1,-1,0.52), (-1,1,0.52), (1,-1,0.52)] is (0, 0, -1) (facing downward toward sphere!).
    np.testing.assert_allclose(piston_wall.normals[0], [0.0, 0.0, -1.0], atol=1.0e-12)
    servo_motion = PrescribedTriangleWallMotion.servo(
        [0.0, 0.0, -1.0],
        50.0,
        proportional_gain=5.0e-3,
        integral_gain=0.0,
        velocity_limit=2.0,
    )
    servo_state = servo_motion.initialize_servo()
    sphere_fixed_kin = spheres.bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    servo_history = contact_model.empty_history(1, jnp.float64)
    servo_dt = jnp.asarray(2.0e-3, dtype=jnp.float64)

    def servo_step(
        carry: tuple[
            phx.discretization.DEMContactHistory,
            TriangleWallServoState,
        ],
        _: jax.Array,
    ) -> tuple[
        tuple[
            phx.discretization.DEMContactHistory,
            TriangleWallServoState,
        ],
        tuple[jax.Array, jax.Array],
    ]:
        hist, s_state = carry
        resp = evaluate_dem_triangle_wall(
            spheres,
            spheres.bodies,
            sphere_fixed_kin,
            piston_wall,
            contact_model,
            hist,
            props,
            servo_dt,
            sq_plan,
            wall_motion=servo_motion,
            motion_args=s_state,
        )
        next_s = servo_motion.update_servo(s_state, resp.reaction_force, servo_dt)
        return (resp.contact.next_history, next_s), (
            resp.successful,
            resp.reaction_force[2],
        )

    (_, servo_state), (step_ok, reaction_z) = jax.lax.scan(
        servo_step, (servo_history, servo_state), jnp.arange(200, dtype=jnp.int32)
    )
    assert bool(jnp.all(step_ok))
    # Target force is 50.0 N downward on sphere -> reaction_force on piston is +50.0 N in +z.
    assert float(servo_state.displacement) > 0.02
    np.testing.assert_allclose(reaction_z[-1], 50.0, rtol=1.0e-4)
    assert abs(float(servo_state.velocity)) < 1.0e-4


@pytest.mark.parametrize("nu", [0.0, 0.25, 0.45], ids=["nu0", "nu025", "nu045"])
def test_brodu_multicontact_directional_sign_reversal_and_exact_limits(nu: float) -> None:
    young = 2.0e5
    radius = 0.5
    force_k = 100.0
    prefactor = 1.125
    plan = phx.discretization.ElasticHalfSpaceMulticontactPlan(
        geometric_prefactor=prefactor, distance_regularization=1.0e-9
    )
    materials = phx.equations.DEMMaterialTable(
        jnp.asarray([young], dtype=jnp.float64),
        jnp.asarray([nu], dtype=jnp.float64),
        jnp.asarray([[0.8]], dtype=jnp.float64),
        jnp.asarray([[0.4]], dtype=jnp.float64),
    )
    material_ids = jnp.zeros((3,), dtype=jnp.int32)

    def probe_at_angle(theta: float) -> float:
        # Grain 0 at origin has contact 0 with grain 1 at +x (force_k) and probe contact 1
        # with grain 2 at angle theta in the xy-plane (zero force).
        n0_out = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
        n1_out = np.asarray([math.cos(theta), math.sin(theta), 0.0], dtype=np.float64)
        # Contact normal points from right -> left, so left outward normal is -contact_normal.
        points = jnp.asarray([radius * n0_out, radius * n1_out], dtype=jnp.float64)
        normals = jnp.asarray([-n0_out, -n1_out], dtype=jnp.float64)
        res = plan.evaluate(
            jnp.asarray([0, 0], dtype=jnp.int32),
            jnp.asarray([1, 2], dtype=jnp.int32),
            points,
            normals,
            jnp.asarray([force_k, 0.0], dtype=jnp.float64),
            material_ids,
            materials,
            jnp.asarray([True, True], dtype=jnp.bool_),
        )
        assert res.successful
        # Endpoint index 1 is left endpoint (grain 0) of edge 1 (probe contact).
        return float(res.endpoint_deformation[1])

    def brodu_sphere_analytic(theta: float) -> float:
        d = 2.0 * radius * math.sin(0.5 * theta)
        s = math.sin(0.5 * theta)
        c = math.cos(theta)
        bracket = (3.0 - 4.0 * nu) * c - s * s - (1.0 - 2.0 * nu) * (1.0 - 2.0 * s)
        return -prefactor * (1.0 + nu) * force_k / (2.0 * math.pi * young * d) * bracket

    for deg in (10.0, 30.0, 60.0, 90.0, 120.0, 180.0):
        theta = math.radians(deg)
        np.testing.assert_allclose(
            probe_at_angle(theta), brodu_sphere_analytic(theta), rtol=1.0e-12
        )

    # Small angle -> negative inward indentation matching Boussinesq limit -(1-nu^2)/(pi E d).
    small_theta = math.radians(5.0)
    small_val = probe_at_angle(small_theta)
    d_small = 2.0 * radius * math.sin(0.5 * small_theta)
    boussinesq_limit = -prefactor * (1.0 - nu**2) * force_k / (math.pi * young * d_small)
    assert small_val < 0.0
    np.testing.assert_allclose(small_val, boussinesq_limit, rtol=0.05)

    # 90 degrees -> sign reversal: positive outward Poisson lateral bulging!
    ortho_val = probe_at_angle(math.pi / 2.0)
    assert ortho_val > 0.0

    # 180 degrees -> positive opposite-pole half-space push.
    diametric_val = probe_at_angle(math.pi)
    expected_diam = (
        prefactor
        * (1.0 + nu)
        * (3.0 - 2.0 * nu)
        * force_k
        / (2.0 * math.pi * young * (2.0 * radius))
    )
    assert diametric_val > 0.0
    np.testing.assert_allclose(diametric_val, expected_diam, rtol=1.0e-12)


def test_brodu_multicontact_fixed_point_convergence_and_poisson_bulging() -> None:
    # Central sphere 0 compressed diametrically by spheres 1, 2 along x,
    # with an equatorial probe sphere 3 at +y touching lightly (90 degrees!).
    particles = phx.discretization.ParticleSetPlan(
        jnp.arange(4, dtype=jnp.int64),
        jnp.ones((4,), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    material = phx.equations.DEMMaterialTable(
        jnp.asarray([5.0e4], dtype=jnp.float64),
        jnp.asarray([0.4], dtype=jnp.float64),
        jnp.asarray([[0.8]], dtype=jnp.float64),
        jnp.asarray([[0.3]], dtype=jnp.float64),
    )
    contact = phx.discretization.DEMContactModelPlan(
        phx.discretization.LinearSpringDashpotNormalPlan(2.0e3)
    )
    positions = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [-0.92, 0.0, 0.0],
            [0.92, 0.0, 0.0],
            [0.0, 0.99, 0.0],
        ],
        dtype=jnp.float64,
    )
    base_compiled = phx.equations.compile_discrete_element_problem(
        phx.equations.DiscreteElementProblemIR(
            "mc-base", material, gravity=jnp.zeros((3,), dtype=jnp.float64)
        ),
        particles,
        phx.discretization.RigidSphereSetPlan(
            jnp.full((4,), 0.5, dtype=jnp.float64),
            jnp.zeros((4,), dtype=jnp.int32),
        ),
        phx.discretization.CompliantDEMMethodPlan(contact, multicontact=None),
        neighborhood=phx.discretization.DenseParticleNeighborhoodPlan(6),
    )
    mc_compiled = phx.equations.compile_discrete_element_problem(
        phx.equations.DiscreteElementProblemIR(
            "mc-brodu", material, gravity=jnp.zeros((3,), dtype=jnp.float64)
        ),
        particles,
        phx.discretization.RigidSphereSetPlan(
            jnp.full((4,), 0.5, dtype=jnp.float64),
            jnp.zeros((4,), dtype=jnp.int32),
        ),
        phx.discretization.CompliantDEMMethodPlan(
            contact,
            multicontact=phx.discretization.ElasticHalfSpaceMulticontactPlan(
                geometric_prefactor=1.125,
                iterations=12,
                convergence_tolerance=1.0e-10,
            ),
        ),
        neighborhood=phx.discretization.DenseParticleNeighborhoodPlan(6),
    )
    base_state = base_compiled.initialize_state(0.0, positions, jnp.zeros((4, 3)))
    mc_state = mc_compiled.initialize_state(0.0, positions, jnp.zeros((4, 3)))
    base_eval = base_compiled.dynamics.evaluate(
        jnp.asarray(0.0), base_state, jnp.asarray(1.0e-4), None
    )
    mc_eval = mc_compiled.dynamics.evaluate(
        jnp.asarray(0.0), mc_state, jnp.asarray(1.0e-4), None
    )
    assert base_eval.successful and mc_eval.successful
    assert mc_eval.multicontact is not None
    assert mc_eval.multicontact.successful
    assert float(mc_eval.multicontact.residual) < 1.0e-10
    # Axial compression along x bulges the equator at +y, increasing the outward force on sphere 3!
    assert float(mc_eval.loads.total.force[3, 1]) > float(
        base_eval.loads.total.force[3, 1]
    )

    # Empty-pair evaluation in 3-D returns zero-length correction cleanly.
    mc_plan = phx.discretization.ElasticHalfSpaceMulticontactPlan()
    empty_res = mc_plan.evaluate(
        jnp.zeros((0,), dtype=jnp.int32),
        jnp.zeros((0,), dtype=jnp.int32),
        jnp.zeros((0, 3), dtype=jnp.float64),
        jnp.zeros((0, 3), dtype=jnp.float64),
        jnp.zeros((0,), dtype=jnp.float64),
        jnp.zeros((1,), dtype=jnp.int32),
        material,
        jnp.zeros((0,), dtype=jnp.bool_),
    )
    assert empty_res.successful
    assert empty_res.gap_correction.shape == (0,)
    assert math.isinf(float(empty_res.regularity_margin))


def test_triangle_wall_coplanar_exterior_edge_no_diagonal_seam() -> None:
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    spheres = phx.discretization.RigidSphereSetPlan(
        jnp.asarray([0.4], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
    ).prepare(particles)

    # 1. Coplanar 2-triangle square [0, 1] x [0, 1] split along diagonal (1,0)-(0,1).
    # Sphere overhangs exterior edge y=0 at x=0.45: must hit exterior edge only, never diagonal.
    square_wall = TriangleWallPlan(
        jnp.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0, 1, 2], [1, 3, 2]], dtype=jnp.int32),
        jnp.zeros((2,), dtype=jnp.int32),
    ).prepare()
    kin_sq = spheres.bodies.kinematics(
        jnp.asarray([[0.45, -0.1, 0.3]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    res_sq = sphere_triangle_contact_geometry(spheres, kin_sq, square_wall)
    assert res_sq.geometry.successful
    active_sq = np.asarray(res_sq.geometry.valid) & (
        np.asarray(res_sq.geometry.overlap) > 0.0
    )
    assert int(np.sum(active_sq)) == 1
    slot_sq = int(np.argmax(active_sq))
    np.testing.assert_allclose(
        res_sq.geometry.contact_point[slot_sq], [0.45, 0.0, 0.0], atol=1.0e-12
    )
    np.testing.assert_allclose(
        res_sq.geometry.overlap[slot_sq], 0.4 - math.hypot(0.1, 0.3), atol=1.0e-12
    )

    # 2. Closed unit cube where side faces (lower IDs) own the top-face perimeter crease edges:
    # overhanging top face near y=0 crease must emit zero diagonal seam contact on top patch.
    cube_verts = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    cube_tris = np.asarray(
        [
            [0, 1, 5],
            [0, 5, 4],  # front y=0 (lower triangle IDs own edge (4, 5))
            [1, 2, 6],
            [1, 6, 5],  # right x=1
            [2, 3, 7],
            [2, 7, 6],  # back y=1
            [3, 0, 4],
            [3, 4, 7],  # left x=0
            [0, 3, 2],
            [0, 2, 1],  # bottom z=0
            [4, 5, 7],
            [5, 6, 7],  # top z=1 split along diagonal (5, 7)
        ],
        dtype=np.int32,
    )
    cube_wall = TriangleWallPlan(
        cube_verts, cube_tris, np.zeros((12,), dtype=np.int32), two_sided=False
    ).prepare()
    kin_cube = spheres.bodies.kinematics(
        jnp.asarray([[0.3, -0.15, 1.2]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    res_cube = sphere_triangle_contact_geometry(spheres, kin_cube, cube_wall)
    assert res_cube.geometry.successful
    active_cube = np.asarray(res_cube.geometry.valid) & (
        np.asarray(res_cube.geometry.overlap) > 0.0
    )
    assert int(np.sum(active_cube)) == 1
    slot_cube = int(np.argmax(active_cube))
    np.testing.assert_allclose(
        res_cube.geometry.contact_point[slot_cube], [0.3, 0.0, 1.0], atol=1.0e-12
    )
    np.testing.assert_allclose(
        res_cube.geometry.overlap[slot_cube], 0.4 - math.hypot(0.15, 0.2), atol=1.0e-12
    )


def test_triangle_wall_acute_convex_edge_and_pyramid_apex_one_sided() -> None:
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    spheres = phx.discretization.RigidSphereSetPlan(
        jnp.asarray([0.3], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
    ).prepare(particles)

    # 1. 45-degree acute convex roof ridge along y-axis at (0, y, 0), two_sided=False.
    half_angle = math.radians(22.5)
    dx = math.sin(half_angle)
    dz = -math.cos(half_angle)
    wedge_wall = TriangleWallPlan(
        jnp.asarray(
            [
                [0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [dx, -1.0, dz],
                [dx, 1.0, dz],
                [-dx, -1.0, dz],
                [-dx, 1.0, dz],
            ],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0, 2, 3], [0, 3, 1], [0, 1, 5], [0, 5, 4]], dtype=jnp.int32),
        jnp.zeros((4,), dtype=jnp.int32),
        two_sided=False,
    ).prepare()
    # Outward normals point (+cos(22.5), 0, +sin(22.5)) and (-cos(22.5), 0, +sin(22.5)).
    assert float(wedge_wall.normals[0, 0]) > 0.0 and float(wedge_wall.normals[0, 2]) > 0.0
    assert float(wedge_wall.normals[2, 0]) < 0.0 and float(wedge_wall.normals[2, 2]) > 0.0

    # Sphere above ridge apex hits the convex edge cleanly with +z normal.
    kin_above = spheres.bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.2]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    res_above = sphere_triangle_contact_geometry(spheres, kin_above, wedge_wall)
    assert res_above.geometry.successful
    active_above = np.asarray(res_above.geometry.valid) & (
        np.asarray(res_above.geometry.overlap) > 0.0
    )
    assert int(np.sum(active_above)) == 1
    slot_a = int(np.argmax(active_above))
    np.testing.assert_allclose(
        res_above.geometry.normal[slot_a], [0.0, 0.0, 1.0], atol=1.0e-12
    )
    np.testing.assert_allclose(res_above.geometry.overlap[slot_a], 0.1, atol=1.0e-12)

    # Sphere inside the acute wedge is rejected by one-sided front check.
    kin_inside = spheres.bodies.kinematics(
        jnp.asarray([[0.0, 0.0, -0.2]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    res_inside = sphere_triangle_contact_geometry(spheres, kin_inside, wedge_wall)
    assert (
        int(jnp.sum(res_inside.geometry.valid & (res_inside.geometry.overlap > 0.0))) == 0
    )

    # 2. 90-degree convex step: sphere hitting side face near crease must NOT emit duplicate edge contact.
    step_wall = TriangleWallPlan(
        jnp.asarray(
            [
                [-1.0, -1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 1.0, 0.0],
                [0.0, -1.0, -1.0],
                [0.0, 1.0, -1.0],
            ],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0, 1, 2], [0, 2, 3], [1, 4, 5], [1, 5, 2]], dtype=jnp.int32),
        jnp.zeros((4,), dtype=jnp.int32),
        two_sided=False,
    ).prepare()
    kin_side = spheres.bodies.kinematics(
        jnp.asarray([[0.22, 0.0, -0.05]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    res_side = sphere_triangle_contact_geometry(spheres, kin_side, step_wall)
    active_side = np.asarray(res_side.geometry.valid) & (
        np.asarray(res_side.geometry.overlap) > 0.0
    )
    assert int(np.sum(active_side)) == 1
    slot_s = int(np.argmax(active_side))
    np.testing.assert_allclose(
        res_side.geometry.normal[slot_s], [1.0, 0.0, 0.0], atol=1.0e-12
    )
    np.testing.assert_allclose(res_side.geometry.overlap[slot_s], 0.08, atol=1.0e-12)

    # 3. Acute square pyramid apex at (0, 0, 0), two_sided=False: sphere above apex gets 1 vertex contact.
    pyr_wall = TriangleWallPlan(
        jnp.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.4, -0.4, -1.0],
                [0.4, 0.4, -1.0],
                [-0.4, 0.4, -1.0],
                [-0.4, -0.4, -1.0],
            ],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]], dtype=jnp.int32),
        jnp.zeros((4,), dtype=jnp.int32),
        two_sided=False,
    ).prepare()
    res_pyr = sphere_triangle_contact_geometry(spheres, kin_above, pyr_wall)
    active_pyr = np.asarray(res_pyr.geometry.valid) & (
        np.asarray(res_pyr.geometry.overlap) > 0.0
    )
    assert int(np.sum(active_pyr)) == 1
    slot_p = int(np.argmax(active_pyr))
    np.testing.assert_allclose(
        res_pyr.geometry.normal[slot_p], [0.0, 0.0, 1.0], atol=1.0e-12
    )
    np.testing.assert_allclose(res_pyr.geometry.overlap[slot_p], 0.1, atol=1.0e-12)


def test_triangle_wall_non_rigid_per_triangle_disables_broadphase_and_runs_under_jit() -> (
    None
):
    # 5x4 grid = 40 triangles (> default direct_face_threshold=32) with vertex-moving per_triangle motion.
    verts, tris, mats = _tiled_floor_mesh(5, 4, lx=5.0, ly=4.0)
    tri_vel = np.zeros((tris.shape[0], 3), dtype=np.float64)
    tri_vel[:, 2] = 0.5  # lift triangles upward at 0.5 m/s
    per_tri_motion = PrescribedTriangleWallMotion.per_triangle(
        tri_vel, move_vertices=True
    )
    wall_plan = TriangleWallPlan(verts, tris, mats, motion=per_tri_motion)
    wall = wall_plan.prepare()
    assert not wall.uses_broadphase

    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    spheres = phx.discretization.RigidSphereSetPlan(
        jnp.asarray([0.4], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
    ).prepare(particles)
    kin = spheres.bodies.kinematics(
        jnp.asarray([[2.5, 2.0, 0.85]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )

    with pytest.raises(ValueError, match="rigid wall motion"):
        sphere_triangle_contact_geometry(
            spheres, kin, wall, time=1.0, use_broadphase=True
        )

    materials = phx.equations.DEMMaterialTable(
        jnp.asarray([2.0e5], dtype=jnp.float64),
        jnp.asarray([0.25], dtype=jnp.float64),
        jnp.asarray([[0.8]], dtype=jnp.float64),
        jnp.asarray([[0.3]], dtype=jnp.float64),
    )
    compiled = phx.equations.compile_discrete_element_problem(
        phx.equations.DiscreteElementProblemIR(
            "moving-per-tri-wall",
            materials,
            walls=(wall_plan,),
            gravity=jnp.zeros((3,), dtype=jnp.float64),
        ),
        particles,
        phx.discretization.RigidSphereSetPlan(
            jnp.asarray([0.4], dtype=jnp.float64),
            jnp.asarray([0], dtype=jnp.int32),
        ),
        phx.discretization.CompliantDEMMethodPlan(
            phx.discretization.DEMContactModelPlan(
                phx.discretization.LinearSpringDashpotNormalPlan(1.0e4)
            )
        ),
        neighborhood=phx.discretization.DenseParticleNeighborhoodPlan(1),
    )
    state = compiled.initialize_state(
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray([[2.5, 2.0, 0.85]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    eval_jit = eqx.filter_jit(compiled.dynamics.evaluate)
    # At t = 1.0 s, floor has moved to z = 0.5 -> sphere at z = 0.85 (r = 0.4) has overlap 0.05!
    ev = eval_jit(
        jnp.asarray(1.0, dtype=jnp.float64),
        state,
        jnp.asarray(1.0e-4, dtype=jnp.float64),
        None,
    )
    assert bool(ev.successful)
    assert float(ev.loads.total.force[0, 2]) > 0.0


def test_wave0_dem_jit_parity_bonds_moving_servo_wall_and_multicontact() -> None:
    # 1. Corotational bond evaluation under eqx.filter_jit matches eager identically.
    bodies = _rigid_pair_bodies(3)
    bond_plan = phx.discretization.FixedBondGraphPlan(
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([20], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([[0.15, -0.05, 0.02]], dtype=jnp.float64),
        jnp.asarray([[-0.12, 0.06, -0.04]], dtype=jnp.float64),
        jnp.asarray([[0.8, 0.1, -0.05]], dtype=jnp.float64),
        cross_section=jnp.asarray([1.0], dtype=jnp.float64),
        normal_stiffness=jnp.asarray([250.0], dtype=jnp.float64),
        shear_stiffness=jnp.asarray([110.0], dtype=jnp.float64),
        bending_stiffness=jnp.asarray([40.0], dtype=jnp.float64),
        twisting_stiffness=jnp.asarray([25.0], dtype=jnp.float64),
        damping=jnp.asarray([2.0], dtype=jnp.float64),
        angular_damping=jnp.asarray([0.8], dtype=jnp.float64),
    ).prepare(bodies)
    bond_kin = bodies.kinematics(
        jnp.asarray([[0.0, 0.0, 0.0], [1.15, 0.12, -0.08]], dtype=jnp.float64),
        jnp.asarray([[0.1, -0.2, 0.05], [-0.15, 0.1, 0.02]], dtype=jnp.float64),
        jnp.asarray(
            [
                _axis_angle_quaternion(np.asarray([0.2, 0.5, -0.3]), 0.4),
                _axis_angle_quaternion(np.asarray([-0.4, 0.3, 0.6]), 0.7),
            ],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0.3, -0.1, 0.2], [-0.2, 0.4, -0.1]], dtype=jnp.float64),
    )
    bond_state = bond_plan.initialize_state()
    bond_eager = phx.discretization.evaluate_bonds(bond_plan, bond_kin, bond_state)
    bond_jit = eqx.filter_jit(phx.discretization.evaluate_bonds)(
        bond_plan, bond_kin, bond_state
    )
    np.testing.assert_allclose(bond_jit.body_force, bond_eager.body_force, atol=1.0e-13)
    np.testing.assert_allclose(bond_jit.body_torque, bond_eager.body_torque, atol=1.0e-13)

    # 2. Moving broadphase triangle wall under eqx.filter_jit matches eager identically.
    verts_bp, tris_bp, mats_bp = _tiled_floor_mesh(6, 6, lx=6.0, ly=6.0)
    rigid_motion = PrescribedTriangleWallMotion.rigid(
        linear_velocity=[0.2, -0.1, 0.3], angular_velocity=[0.0, 0.0, 0.8]
    )
    mv_wall = TriangleWallPlan(verts_bp, tris_bp, mats_bp, motion=rigid_motion).prepare()
    p1 = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    s1 = phx.discretization.RigidSphereSetPlan(
        jnp.asarray([0.5], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int32),
    ).prepare(p1)
    t_val = jnp.asarray(0.2, dtype=jnp.float64)
    c_world = rigid_motion.evaluate(mv_wall, t_val).transform_points(
        jnp.asarray([[3.0, 3.0, 0.42]], dtype=jnp.float64)
    )
    k1 = s1.bodies.kinematics(
        c_world,
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    geom_eager = sphere_triangle_contact_geometry(s1, k1, mv_wall, time=t_val)
    geom_jit = eqx.filter_jit(sphere_triangle_contact_geometry)(
        s1, k1, mv_wall, time=t_val
    )
    np.testing.assert_allclose(
        geom_jit.geometry.overlap, geom_eager.geometry.overlap, atol=1.0e-13
    )
    np.testing.assert_allclose(
        geom_jit.wall_contact_velocity, geom_eager.wall_contact_velocity, atol=1.0e-13
    )

    # 3. Servo wall motion_args forwarded through PreparedCompliantDEMDynamics.evaluate
    #    and step_detailed under eqx.filter_jit!
    servo_motion = PrescribedTriangleWallMotion.servo(
        [0.0, 0.0, -1.0], 50.0, proportional_gain=5.0e-3, velocity_limit=2.0
    )
    piston_plan = TriangleWallPlan(
        jnp.asarray(
            [[-1.0, -1.0, 0.55], [-1.0, 1.0, 0.55], [1.0, -1.0, 0.55]], dtype=jnp.float64
        ),
        jnp.asarray([[0, 1, 2]], dtype=jnp.int32),
        jnp.asarray([0], dtype=jnp.int32),
        two_sided=False,
        motion=servo_motion,
    )
    materials = phx.equations.DEMMaterialTable(
        jnp.asarray([2.0e5], dtype=jnp.float64),
        jnp.asarray([0.25], dtype=jnp.float64),
        jnp.asarray([[0.8]], dtype=jnp.float64),
        jnp.asarray([[0.3]], dtype=jnp.float64),
    )
    servo_compiled = phx.equations.compile_discrete_element_problem(
        phx.equations.DiscreteElementProblemIR(
            "servo-dynamics",
            materials,
            walls=(piston_plan,),
            gravity=jnp.zeros((3,), dtype=jnp.float64),
        ),
        p1,
        phx.discretization.RigidSphereSetPlan(
            jnp.asarray([0.5], dtype=jnp.float64),
            jnp.asarray([0], dtype=jnp.int32),
        ),
        phx.discretization.CompliantDEMMethodPlan(
            phx.discretization.DEMContactModelPlan(
                phx.discretization.LinearSpringDashpotNormalPlan(1.0e4)
            )
        ),
        neighborhood=phx.discretization.DenseParticleNeighborhoodPlan(1),
    )
    servo_dyn_state = servo_compiled.initialize_state(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        args=servo_motion.initialize_servo(),
    )
    # Displace piston downward by 0.08 m (from z=0.55 to z=0.47 -> overlap 0.03 with R=0.5 sphere).
    displaced_servo = eqx.tree_at(
        lambda s: s.displacement,
        servo_motion.initialize_servo(),
        jnp.asarray(0.08, dtype=jnp.float64),
    )
    ev_servo_jit = eqx.filter_jit(servo_compiled.dynamics.evaluate)(
        jnp.asarray(0.0, dtype=jnp.float64),
        servo_dyn_state,
        jnp.asarray(1.0e-4, dtype=jnp.float64),
        {"wall_motion_args": displaced_servo},
    )
    assert bool(ev_servo_jit.successful)
    # Downward compressive force F_z = -k_n * 0.03 = -300.0 N on the sphere.
    np.testing.assert_allclose(
        ev_servo_jit.loads.total.force[0], [0.0, 0.0, -300.0], rtol=1.0e-12, atol=1.0e-12
    )
    # Direct TriangleWallServoState passed as args works identically through step_detailed.
    step_servo = eqx.filter_jit(servo_compiled.dynamics.step_detailed)(
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0.0, dtype=jnp.float64),
        servo_dyn_state,
        jnp.asarray(1.0e-4, dtype=jnp.float64),
        displaced_servo,
    )
    assert bool(step_servo.successful)
    assert float(step_servo.accepted_state.kinematics.velocity[0, 2]) < 0.0

    # 4. Brodu multicontact under eqx.filter_jit matches eager identically.
    p4 = phx.discretization.ParticleSetPlan(
        jnp.arange(4, dtype=jnp.int64),
        jnp.ones((4,), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    mc_compiled = phx.equations.compile_discrete_element_problem(
        phx.equations.DiscreteElementProblemIR(
            "mc-jit", materials, gravity=jnp.zeros((3,), dtype=jnp.float64)
        ),
        p4,
        phx.discretization.RigidSphereSetPlan(
            jnp.full((4,), 0.5, dtype=jnp.float64),
            jnp.zeros((4,), dtype=jnp.int32),
        ),
        phx.discretization.CompliantDEMMethodPlan(
            phx.discretization.DEMContactModelPlan(
                phx.discretization.LinearSpringDashpotNormalPlan(2.0e3)
            ),
            multicontact=phx.discretization.ElasticHalfSpaceMulticontactPlan(
                iterations=10, convergence_tolerance=1.0e-10
            ),
        ),
        neighborhood=phx.discretization.DenseParticleNeighborhoodPlan(6),
    )
    mc_pos = jnp.asarray(
        [[0.0, 0.0, 0.0], [-0.92, 0.0, 0.0], [0.92, 0.0, 0.0], [0.0, 0.99, 0.0]],
        dtype=jnp.float64,
    )
    mc_state = mc_compiled.initialize_state(
        jnp.asarray(0.0, dtype=jnp.float64), mc_pos, jnp.zeros((4, 3), dtype=jnp.float64)
    )
    mc_eager = mc_compiled.dynamics.evaluate(
        jnp.asarray(0.0, dtype=jnp.float64),
        mc_state,
        jnp.asarray(1.0e-4, dtype=jnp.float64),
        None,
    )
    mc_jit = eqx.filter_jit(mc_compiled.dynamics.evaluate)(
        jnp.asarray(0.0, dtype=jnp.float64),
        mc_state,
        jnp.asarray(1.0e-4, dtype=jnp.float64),
        None,
    )
    assert bool(mc_jit.successful)
    np.testing.assert_allclose(
        mc_jit.loads.total.force, mc_eager.loads.total.force, rtol=1.0e-13, atol=1.0e-13
    )


def test_poly_superellipsoid_triangle_wall_support_and_com_offset() -> None:
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    # Asymmetric poly-superellipsoid along z: a_pos_z = 0.6, a_neg_z = 0.2 (non-zero COM shift!).
    pse_plan = PolySuperEllipsoidSetPlan(
        np.asarray([[0.4, 0.4, 0.6]], dtype=np.float64),
        np.asarray([[0.4, 0.4, 0.2]], dtype=np.float64),
        np.asarray([2.0], dtype=np.float64),
        np.asarray([2.0], dtype=np.float64),
        np.asarray([0], dtype=jnp.int32),
        contact_geometry=PolySuperEllipsoidContactPlan(),
    )
    prepared_pse = pse_plan.prepare(particles)
    com_z = float(prepared_pse.geometric_center_offsets[0, 2])
    assert com_z > 0.05  # COM shifted toward larger +z lobe
    lower_reach = 0.2 + com_z

    floor_plan = TriangleWallPlan(
        jnp.asarray(
            [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]],
            dtype=jnp.float64,
        ),
        jnp.asarray([[0, 1, 2], [0, 2, 3]], dtype=jnp.int32),
        jnp.zeros((2,), dtype=jnp.int32),
    )
    materials = phx.equations.DEMMaterialTable(
        jnp.asarray([2.0e5], dtype=jnp.float64),
        jnp.asarray([0.25], dtype=jnp.float64),
        jnp.asarray([[0.8]], dtype=jnp.float64),
        jnp.asarray([[0.3]], dtype=jnp.float64),
    )
    compiled = phx.equations.compile_discrete_element_problem(
        phx.equations.DiscreteElementProblemIR(
            "pse-floor",
            materials,
            walls=(floor_plan,),
            gravity=jnp.zeros((3,), dtype=jnp.float64),
        ),
        particles,
        pse_plan,
        phx.discretization.CompliantDEMMethodPlan(
            phx.discretization.DEMContactModelPlan(
                phx.discretization.LinearSpringDashpotNormalPlan(1.0e4)
            )
        ),
        neighborhood=phx.discretization.DenseParticleNeighborhoodPlan(1),
    )
    eval_jit = eqx.filter_jit(compiled.dynamics.evaluate)

    # Overlapping by 0.03 m below COM-shifted lower lobe reach strictly inside triangle 0
    # ([(-2,-2,0), (2,-2,0), (2,2,0)] -> x > y) -> exact single-face +z contact force!
    id_orient = jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64)
    state_ov = compiled.initialize_state(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray([[0.5, -0.5, lower_reach - 0.03]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        orientation=id_orient,
    )
    ev_ov = eval_jit(
        jnp.asarray(0.0, dtype=jnp.float64),
        state_ov,
        jnp.asarray(1.0e-4, dtype=jnp.float64),
        None,
    )
    assert bool(ev_ov.successful)
    np.testing.assert_allclose(
        ev_ov.loads.total.force[0], [0.0, 0.0, 1.0e4 * 0.03], rtol=1.0e-11, atol=1.0e-11
    )

    # Separated by +0.05 m above lower reach -> zero contact force!
    state_sep = compiled.initialize_state(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray([[0.5, -0.5, lower_reach + 0.05]], dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        orientation=id_orient,
    )
    ev_sep = eval_jit(
        jnp.asarray(0.0, dtype=jnp.float64),
        state_sep,
        jnp.asarray(1.0e-4, dtype=jnp.float64),
        None,
    )
    assert bool(ev_sep.successful)
    np.testing.assert_allclose(ev_sep.loads.total.force[0], 0.0, atol=1.0e-14)


def test_compliant_dem_symplectic_no_squish_rotation_conserves_dzhanibekov_invariants() -> (
    None
):
    particles = phx.discretization.ParticleSetPlan(
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    # Triaxial ellipsoid (a=1.5, b=1.0, c=0.5) => distinct principal inertias I_x < I_y < I_z.
    shapes = PolySuperEllipsoidSetPlan(
        np.asarray([[1.5, 1.0, 0.5]], dtype=np.float64),
        np.asarray([[1.5, 1.0, 0.5]], dtype=np.float64),
        np.asarray([2.0], dtype=np.float64),
        np.asarray([2.0], dtype=np.float64),
        np.asarray([0], dtype=np.int32),
        contact_geometry=PolySuperEllipsoidContactPlan(),
    )
    materials = phx.equations.DEMMaterialTable(
        jnp.asarray([2.0e5], dtype=jnp.float64),
        jnp.asarray([0.25], dtype=jnp.float64),
        jnp.asarray([[0.8]], dtype=jnp.float64),
        jnp.asarray([[0.3]], dtype=jnp.float64),
    )
    method = phx.discretization.CompliantDEMMethodPlan(
        phx.discretization.DEMContactModelPlan(
            phx.discretization.LinearSpringDashpotNormalPlan(1.0e4)
        ),
        symplectic_rotation=True,
        rotation_substeps=4,
    )
    compiled = phx.equations.compile_discrete_element_problem(
        phx.equations.DiscreteElementProblemIR(
            "symplectic-dzhanibekov",
            materials,
            gravity=jnp.zeros((3,), dtype=jnp.float64),
        ),
        particles,
        shapes,
        method,
        neighborhood=phx.discretization.DenseParticleNeighborhoodPlan(1),
    )
    inertia = compiled.dynamics.bodies.inertia_com[0]
    # Spin near the unstable intermediate axis (y-axis).
    omega0 = jnp.asarray([[0.08, 6.0, 0.08]], dtype=jnp.float64)
    state0 = compiled.initialize_state(
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.zeros((1, 3), dtype=jnp.float64),
        omega0,
        orientation=jnp.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float64),
    )
    dt = jnp.asarray(2.0e-3, dtype=jnp.float64)

    def scan_body(
        carry: tuple[jax.Array, phx.discretization.DEMRuntimeState],
        step_idx: jax.Array,
    ) -> tuple[
        tuple[jax.Array, phx.discretization.DEMRuntimeState],
        tuple[jax.Array, jax.Array, jax.Array],
    ]:
        t_cur, st = carry
        res = compiled.dynamics.step_detailed(step_idx, t_cur, st, dt, None)
        q = res.accepted_state.kinematics.orientation[0]
        w = res.accepted_state.kinematics.angular_velocity[0]
        r_mat = quaternion_rotation_matrix(q)
        l_world = r_mat @ inertia @ r_mat.T @ w
        energy = 0.5 * jnp.dot(w, l_world)
        w_body_y = (r_mat.T @ w)[1]
        return (t_cur + dt, res.accepted_state), (l_world, energy, w_body_y)

    (_, state_f), (l_hist, e_hist, wy_hist) = eqx.filter_jit(
        lambda init: jax.lax.scan(scan_body, init, jnp.arange(1500, dtype=jnp.int32))
    )((jnp.asarray(0.0, dtype=jnp.float64), state0))

    l0 = inertia @ omega0[0]
    e0 = 0.5 * jnp.dot(omega0[0], l0)
    l_drift = float(
        jnp.max(jnp.linalg.norm(l_hist - l0[None, :], axis=-1)) / jnp.linalg.norm(l0)
    )
    e_drift = float(jnp.max(jnp.abs(e_hist - e0)) / e0)
    assert l_drift < 1.0e-11
    assert e_drift < 1.0e-6
    # Verify Dzhanibekov intermediate-axis sign flip genuinely occurred!
    assert float(jnp.min(wy_hist)) < -4.0
    np.testing.assert_allclose(
        jnp.linalg.norm(state_f.kinematics.orientation[0]), 1.0, atol=1.0e-13
    )
