#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for multi-DOF joint laws, DC-motor envelope, mimic compliance, and sparse Schur whitening."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.applications.contact._cone import (
    ContactBlockIdentity,
    ContactBlockLaw,
)
from phydrax.applications.contact._cone_pgs import MassWhitenedContactResponse
from phydrax.discretization.particle._articulated_bilateral import (
    prepare_bilateral_constraints,
    prepare_mimic_coupling_rows,
    recover_bilateral_impulses,
    whiten_bilateral_schur_rows,
)
from phydrax.discretization.particle._articulated_mass import (
    prepare_articulated_mass,
    PreparedArticulatedMass,
)
from phydrax.discretization.particle._articulated_multidof_laws import (
    clamp_drive_impulse_envelope,
    D6JointLimitPlan,
    ellipse_clamp,
    JointDrivePerformanceEnvelope,
    MultiDOFJointDampingPlan,
    MultiDOFJointDrivePlan,
    MultiDOFJointFrictionPlan,
    MultiDOFVelocityLimitPlan,
    swing_cone_limit_geometry,
    swing_twist_decomposition,
    swing_twist_velocity_jacobian,
    SwingConeLimitPlan,
    SwingPyramidLimitPlan,
)
from phydrax.discretization.particle._articulated_sparse_mass import (
    prepare_sparse_articulated_mass,
    whiten_constraint_rows,
    whitened_schur_update,
)
from phydrax.discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
)
from phydrax.discretization.particle._rigid_body import _quaternion_multiply
from phydrax.discretization.particle._rigid_joint_laws import ImplicitJointDrivePlan
from phydrax.discretization.particle._rigid_joints import (
    D6JointSetPlan,
    MimicJointCouplingPlan,
)
from phydrax.ein import contract
from phydrax.linalg import SmallLinearSolvePlan, solve_small_linear


pytestmark = pytest.mark.strict_jax


def _dense_inverse_mass(
    articulation: PreparedReducedArticulation,
    mass: PreparedArticulatedMass,
    q: Array,
) -> Array:
    eye = jnp.eye(articulation.nv, dtype=jnp.float64)
    return jax.vmap(
        lambda col: mass.apply_inverse(articulation, q, col).value,
        in_axes=1,
        out_axes=1,
    )(eye)


def _quat_from_axis_angle(axis: Array, angle: Array) -> Array:
    unit = axis / jnp.linalg.norm(axis)
    half = jnp.asarray(0.5, dtype=jnp.float64) * angle
    return jnp.concatenate(
        (jnp.asarray([jnp.cos(half)], dtype=jnp.float64), jnp.sin(half) * unit)
    )


def _multidof_articulation(
    *,
    mass_scale: float = 1.0,
    free_root: bool = False,
) -> tuple[Array, PreparedReducedArticulation]:
    """Build a 4-body articulation: root -> BALL(20) -> D6(30, 3 lin + sph) -> HINGE(40)."""

    body_ids = jnp.asarray([100, 101, 102, 103], dtype=jnp.int64)
    masses = jnp.asarray([2.5, 1.8, 1.3, 0.9], dtype=jnp.float64) * jnp.asarray(
        mass_scale, dtype=jnp.float64
    )
    particles = phx.discretization.ParticleSetPlan(
        body_ids, masses, ambient_dimension=3
    ).prepare()
    inertias = jnp.stack(
        (
            jnp.diag(jnp.asarray([0.4, 0.5, 0.6], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.25, 0.35, 0.3], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.18, 0.22, 0.28], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.12, 0.16, 0.14], dtype=jnp.float64)),
        ),
        axis=0,
    ) * jnp.asarray(mass_scale, dtype=jnp.float64)
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((4,), dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([not free_root, False, False, False], dtype=jnp.bool_),
    ).prepare(particles)
    positions = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.2, 0.0],
            [3.0, 0.2, -0.1],
        ],
        dtype=jnp.float64,
    )
    orientations = jnp.broadcast_to(
        jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (4, 4)
    )
    reference = bodies.kinematics(
        positions, jnp.zeros_like(positions), orientations, jnp.zeros_like(positions)
    )
    graph = phx.discretization.RigidJointGraphPlan(
        ball=phx.discretization.BallJointSetPlan(
            jnp.asarray([20], dtype=jnp.int64),
            body_ids[0:1],
            body_ids[1:2],
            jnp.asarray([[0.5, 0.0, 0.0]], dtype=jnp.float64),
        ),
        d6=D6JointSetPlan(
            jnp.asarray([30], dtype=jnp.int64),
            body_ids[1:2],
            body_ids[2:3],
            jnp.asarray([[1.5, 0.1, 0.0]], dtype=jnp.float64),
            translation_mask=(True, True, True),
            rotation_mode="spherical",
        ),
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([40], dtype=jnp.int64),
            body_ids[2:3],
            body_ids[3:4],
            jnp.asarray([[2.5, 0.2, -0.05]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64),
        ),
    ).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([20, 30, 40], dtype=jnp.int64),
        body_ids[:3],
        body_ids[1:],
        root_motion="free" if free_root else "fixed",
    ).prepare(graph, reference)
    return body_ids, articulation


def _three_hinge_articulation(
    *,
    mass_scale: float = 1.0,
) -> tuple[Array, PreparedReducedArticulation]:
    """Build a 4-body, 3-hinge chain for mimic compliance and scalar drive testing."""

    body_ids = jnp.asarray([10, 11, 12, 13], dtype=jnp.int64)
    masses = jnp.asarray([3.0, 1.7, 1.2, 0.8], dtype=jnp.float64) * jnp.asarray(
        mass_scale, dtype=jnp.float64
    )
    particles = phx.discretization.ParticleSetPlan(
        body_ids, masses, ambient_dimension=3
    ).prepare()
    inertias = jnp.stack(
        tuple(
            jnp.diag(
                jnp.asarray(
                    [0.2 + 0.05 * i, 0.3 + 0.04 * i, 0.25 + 0.03 * i], dtype=jnp.float64
                )
            )
            for i in range(4)
        ),
        axis=0,
    ) * jnp.asarray(mass_scale, dtype=jnp.float64)
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((4,), dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([True, False, False, False], dtype=jnp.bool_),
    ).prepare(particles)
    positions = jnp.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        dtype=jnp.float64,
    )
    orientations = jnp.broadcast_to(
        jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (4, 4)
    )
    reference = bodies.kinematics(
        positions, jnp.zeros_like(positions), orientations, jnp.zeros_like(positions)
    )
    graph = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([101, 102, 103], dtype=jnp.int64),
            body_ids[:3],
            body_ids[1:],
            jnp.asarray(
                [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=jnp.float64
            ),
            jnp.asarray(
                [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
            ),
        )
    ).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([101, 102, 103], dtype=jnp.int64),
        body_ids[:3],
        body_ids[1:],
    ).prepare(graph, reference)
    return body_ids, articulation


def test_dc_motor_envelope_invariants_and_singular_slopes() -> None:
    """Verify closed-form DC-motor impulse clamping across regular, singular, and overspeed regimes."""

    v_0 = jnp.asarray([0.5, 2.0, -1.5, 1.2, 6.0, 0.8, 0.4, -0.3], dtype=jnp.float64)
    i_0 = jnp.asarray([0.0, 0.2, -0.1, 0.3, 0.0, 0.0, 0.1, 0.0], dtype=jnp.float64)
    i_cand = jnp.asarray([0.2, 5.0, -4.0, 3.0, 1.0, 1.5, 2.0, -3.5], dtype=jnp.float64)
    # Include singular slopes: r == g_se (idx 5), c_r * r == 1.0 (idx 6), r == 0 (idx 7).
    r = jnp.asarray([0.4, 0.6, 0.5, 0.8, 0.5, 0.4, 2.0, 0.0], dtype=jnp.float64)
    i_max = jnp.asarray([3.0, 2.5, 2.0, 3.0, 1.0, 2.0, 2.5, 1.2], dtype=jnp.float64)
    v_max = jnp.asarray([5.0, 4.0, 3.5, 2.5, 3.0, 3.0, 4.0, 2.0], dtype=jnp.float64)
    c_r = jnp.asarray([0.2, 0.3, 0.25, 0.1, 0.2, 0.15, 0.5, 0.25], dtype=jnp.float64)
    g_se = jnp.asarray([0.1, 0.2, 0.15, 0.3, 0.2, 0.4, 0.25, 0.3], dtype=jnp.float64)

    result = jax.jit(
        lambda v, i0, ic: clamp_drive_impulse_envelope(
            v,
            i0,
            ic,
            r,
            max_impulse=i_max,
            max_velocity=v_max,
            velocity_dependent_resistance=c_r,
            speed_effort_gradient=g_se,
        )
    )(v_0, i_0, i_cand)

    assert bool(result.finite)
    # Index 4 has v_0 = 6.0 > v_max = 3.0 with max_impulse = 1.0 and r = 0.5 (cannot brake to 3.0).
    assert bool(result.infeasible_overspeed[4])
    assert jnp.allclose(result.impulse[4], jnp.asarray(0.0, dtype=jnp.float64))

    feasible = ~result.infeasible_overspeed
    assert bool(jnp.all(feasible[:4]))
    assert bool(jnp.all(feasible[5:]))

    v_post = v_0 + (result.impulse - i_0) * r
    assert jnp.allclose(result.post_velocity, v_post, atol=1.0e-13)
    # Every feasible operating point must satisfy BOTH implicit DC-motor inequalities.
    effort_lhs = jnp.abs(result.impulse[feasible])
    effort_rhs = i_max[feasible] - c_r[feasible] * jnp.abs(v_post[feasible])
    vel_lhs = jnp.abs(v_post[feasible])
    vel_rhs = v_max[feasible] - g_se[feasible] * jnp.abs(result.impulse[feasible])
    assert bool(jnp.all(effort_lhs <= effort_rhs + 1.0e-12))
    assert bool(jnp.all(vel_lhs <= vel_rhs + 1.0e-12))
    # Index 0 is strictly interior and unsaturated.
    assert jnp.allclose(result.impulse[0], i_cand[0], atol=1.0e-13)
    assert not bool(result.effort_saturated[0])
    assert not bool(result.velocity_saturated[0])
    # Index 7 (r == 0) has fixed post-velocity v_post == v_0, so effort bound tightens accurately.
    expected_idx7 = -(i_max[7] - c_r[7] * jnp.abs(v_0[7]))
    assert jnp.allclose(result.impulse[7], expected_idx7, atol=1.0e-13)
    assert bool(result.effort_saturated[7])
    # Clamped impulse equals clip(i_cand, lower_bound, upper_bound) on feasible entries.
    clipped = jnp.clip(i_cand, result.lower_bound, result.upper_bound)
    assert jnp.allclose(result.impulse[feasible], clipped[feasible], atol=1.0e-13)

    # Differentiability via jax.grad on interior and saturated branches must remain finite.
    def _objective(ic: Array) -> Array:
        out = clamp_drive_impulse_envelope(
            v_0[0],
            i_0[0],
            ic,
            r[0],
            max_impulse=i_max[0],
            max_velocity=v_max[0],
            velocity_dependent_resistance=c_r[0],
            speed_effort_gradient=g_se[0],
        )
        return out.impulse

    grad_interior = jax.grad(_objective)(jnp.asarray(0.2, dtype=jnp.float64))
    grad_saturated = jax.grad(_objective)(jnp.asarray(8.0, dtype=jnp.float64))
    assert bool(jnp.isfinite(grad_interior)) and jnp.allclose(
        grad_interior, 1.0, atol=1.0e-12
    )
    assert bool(jnp.isfinite(grad_saturated)) and jnp.allclose(
        grad_saturated, 0.0, atol=1.0e-12
    )

    # Envelope validation checks.
    with pytest.raises(ValueError, match="nonnegative"):
        JointDrivePerformanceEnvelope(max_effort=-1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        JointDrivePerformanceEnvelope(velocity_dependent_resistance=-0.1)
    with pytest.raises(ValueError, match="nonnegative"):
        JointDrivePerformanceEnvelope(speed_effort_gradient=-0.1)


def test_scalar_implicit_drive_with_performance_envelope() -> None:
    """Verify backward-compatible None envelope and active DC-motor envelope on ImplicitJointDrivePlan."""

    _, articulation = _three_hinge_articulation()
    joint_ids = jnp.asarray([101, 102, 103], dtype=jnp.int64)
    q = jnp.asarray([0.3, -0.4, 0.2], dtype=jnp.float64)
    v = jnp.asarray([1.8, -0.9, 0.5], dtype=jnp.float64)
    q_tgt = jnp.asarray([0.8, 0.2, -0.1], dtype=jnp.float64)
    v_tgt = jnp.asarray([0.0, 0.0, 0.0], dtype=jnp.float64)
    dt = jnp.asarray(0.02, dtype=jnp.float64)
    resp = jnp.asarray([0.7, 0.9, 1.1], dtype=jnp.float64)

    plan_plain = ImplicitJointDrivePlan(
        joint_ids,
        stiffness=jnp.asarray([80.0, 60.0, 50.0], dtype=jnp.float64),
        damping=jnp.asarray([4.0, 3.0, 2.5], dtype=jnp.float64),
        effort_lower=-10.0,
        effort_upper=10.0,
        mode="box-constrained",
    )
    envelope = JointDrivePerformanceEnvelope(
        max_effort=jnp.asarray([8.0, 7.0, 6.0], dtype=jnp.float64),
        max_actuator_velocity=jnp.asarray([3.0, 2.5, 2.0], dtype=jnp.float64),
        velocity_dependent_resistance=jnp.asarray([1.5, 1.2, 1.0], dtype=jnp.float64),
        speed_effort_gradient=jnp.asarray([0.1, 0.15, 0.12], dtype=jnp.float64),
    )
    plan_env = ImplicitJointDrivePlan(
        joint_ids,
        stiffness=jnp.asarray([80.0, 60.0, 50.0], dtype=jnp.float64),
        damping=jnp.asarray([4.0, 3.0, 2.5], dtype=jnp.float64),
        effort_lower=-10.0,
        effort_upper=10.0,
        mode="box-constrained",
        performance_envelope=envelope,
    )
    assert plan_plain.plan_id != plan_env.plan_id

    prep_plain = plan_plain.prepare(articulation)
    prep_env = plan_env.prepare(articulation)
    rows_plain = prep_plain.box_constraint_rows(q, v, q_tgt, v_tgt, dt)
    rows_env = prep_env.box_constraint_rows(
        q, v, q_tgt, v_tgt, dt, effective_response=resp
    )

    # Envelope strictly narrows box impulse bounds compared to plain effort limits.
    assert bool(jnp.all(rows_env.impulse_lower >= rows_plain.impulse_lower - 1.0e-12))
    assert bool(jnp.all(rows_env.impulse_upper <= rows_plain.impulse_upper + 1.0e-12))
    assert bool(jnp.any(rows_env.impulse_upper < rows_plain.impulse_upper - 1.0e-6))

    # Clamping candidate impulse via prepared drive satisfies envelope inequalities.
    cand = jnp.asarray([0.4, -0.35, 0.25], dtype=jnp.float64)
    clamped = prep_env.clamp_impulse(
        v, jnp.zeros((3,), dtype=jnp.float64), cand, resp, dt
    )
    assert bool(clamped.finite)
    assert bool(jnp.all(~clamped.infeasible_overspeed))
    assert bool(jnp.all(clamped.impulse >= rows_env.impulse_lower - 1.0e-12))
    assert bool(jnp.all(clamped.impulse <= rows_env.impulse_upper + 1.0e-12))

    # Implicit-diagonal mode also clamps effective generalized effort via envelope.
    plan_impl = ImplicitJointDrivePlan(
        joint_ids,
        stiffness=jnp.asarray([200.0, 150.0, 120.0], dtype=jnp.float64),
        damping=jnp.asarray([5.0, 4.0, 3.0], dtype=jnp.float64),
        mode="implicit-diagonal",
        performance_envelope=envelope,
    ).prepare(articulation)
    diag_aug, rhs_eff = plan_impl.implicit_terms(
        q, v, q_tgt, v_tgt, dt, effective_response=resp
    )
    assert diag_aug.shape == (3,)
    assert rhs_eff.shape == (3,)
    assert bool(jnp.all(jnp.isfinite(rhs_eff)))


def test_ellipse_clamp_kkt_orthogonality_and_quadrants() -> None:
    """Verify exact ellipse projection residual and KKT normal condition across all quadrants."""

    a = jnp.asarray(0.75, dtype=jnp.float64)
    b = jnp.asarray(1.45, dtype=jnp.float64)
    pts_y = jnp.asarray([1.1, -1.2, -0.9, 1.3, 0.2, 1.5, 0.0, 0.75], dtype=jnp.float64)
    pts_z = jnp.asarray([1.8, 1.9, -2.1, -1.7, 0.3, 0.0, -2.2, 0.0], dtype=jnp.float64)

    p_y, p_z, n_y, n_z = ellipse_clamp(pts_y, pts_z, a, b)
    # Clamped points lie exactly on the ellipse.
    ellipse_val = (p_y / a) ** 2 + (p_z / b) ** 2
    assert jnp.allclose(ellipse_val, jnp.ones_like(ellipse_val), atol=1.0e-12)
    # Normal vector is unit length and parallel to outward gradient (p_y/a^2, p_z/b^2).
    n_norm = jnp.hypot(n_y, n_z)
    assert jnp.allclose(n_norm, jnp.ones_like(n_norm), atol=1.0e-13)
    grad_y = p_y / (a * a)
    grad_z = p_z / (b * b)
    grad_norm = jnp.hypot(grad_y, grad_z)
    assert jnp.allclose(n_y, grad_y / grad_norm, atol=1.0e-12)
    assert jnp.allclose(n_z, grad_z / grad_norm, atol=1.0e-12)
    # Exterior points satisfy KKT orthogonality: (y - p_y, z - p_z) = lambda * (n_y, n_z), lambda >= 0.
    exterior = (pts_y / a) ** 2 + (pts_z / b) ** 2 > 1.0
    diff_y = pts_y[exterior] - p_y[exterior]
    diff_z = pts_z[exterior] - p_z[exterior]
    cross = diff_y * n_z[exterior] - diff_z * n_y[exterior]
    dot = diff_y * n_y[exterior] + diff_z * n_z[exterior]
    assert jnp.allclose(cross, jnp.zeros_like(cross), atol=1.0e-12)
    assert bool(jnp.all(dot >= -1.0e-12))

    # Circular cone case (a == b).
    c_r = jnp.asarray(0.9, dtype=jnp.float64)
    cy, cz, cny, cnz = ellipse_clamp(pts_y, pts_z, c_r, c_r)
    assert jnp.allclose(jnp.hypot(cy, cz), c_r, atol=1.0e-13)
    assert jnp.allclose(cny, cy / c_r, atol=1.0e-13)
    assert jnp.allclose(cnz, cz / c_r, atol=1.0e-13)


def test_swing_twist_decomposition_and_exact_velocity_jacobian() -> None:
    """Verify swing-twist reconstruction, analytical Jacobian vs jax.jvp, and 180-deg antipodal guard."""

    q_test = _quaternion_multiply(
        _quat_from_axis_angle(
            jnp.asarray([0.0, 0.6, -0.8], dtype=jnp.float64),
            jnp.asarray(1.15, dtype=jnp.float64),
        ),
        _quat_from_axis_angle(
            jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64),
            jnp.asarray(-0.73, dtype=jnp.float64),
        ),
    )
    q_swing, q_twist, twist, ay, az, antipodal = swing_twist_decomposition(q_test)
    assert not bool(antipodal)
    assert jnp.allclose(q_swing[1], jnp.asarray(0.0, dtype=jnp.float64), atol=1.0e-14)
    assert jnp.allclose(q_twist[2:], jnp.zeros((2,), dtype=jnp.float64), atol=1.0e-14)
    reconstructed = _quaternion_multiply(q_swing, q_twist)
    sign = jnp.where(jnp.dot(reconstructed, q_test) < 0.0, -1.0, 1.0)
    assert jnp.allclose(sign * reconstructed, q_test, atol=1.0e-14)

    # Exact 3x3 analytical Jacobian must match jax.jvp along q_dot = 0.5 * (0, omega) * q.
    j_analytic, anti_j = swing_twist_velocity_jacobian(q_test)
    assert not bool(anti_j)
    assert j_analytic.shape == (3, 3)

    def _coords(q: Array) -> Array:
        _, _, tw, sy, sz, _ = swing_twist_decomposition(q)
        return jnp.stack((tw, sy, sz), axis=-1)

    omega = jnp.asarray([0.41, -0.83, 1.27], dtype=jnp.float64)
    q_dot = jnp.asarray(0.5, dtype=jnp.float64) * _quaternion_multiply(
        jnp.concatenate((jnp.zeros((1,), dtype=jnp.float64), omega)), q_test
    )
    _, jvp_rate = jax.jvp(_coords, (q_test,), (q_dot,))
    assert jnp.allclose(j_analytic @ omega, jvp_rate, atol=1.0e-12)

    # Antipodal 180-degree swing (w == 0, x == 0): guarded with no NaN.
    q_anti = jnp.asarray([0.0, 0.0, 0.6, 0.8], dtype=jnp.float64)
    qs_a, qt_a, tw_a, ay_a, az_a, flag_a = swing_twist_decomposition(q_anti)
    j_a, flag_ja = swing_twist_velocity_jacobian(q_anti)
    assert bool(flag_a)
    assert bool(flag_ja)
    assert bool(jnp.all(jnp.isfinite(qs_a)))
    assert bool(jnp.all(jnp.isfinite(qt_a)))
    assert bool(jnp.isfinite(tw_a) & jnp.isfinite(ay_a) & jnp.isfinite(az_a))
    assert bool(jnp.all(jnp.isfinite(j_a)))


def test_swing_cone_limits_exact_boundary_jacobian_and_antipodal_guard() -> None:
    """Verify elliptical swing-cone signed gap, exact analytical boundary Jacobian vs jax.jvp, and guards."""

    _, articulation = _multidof_articulation(free_root=True)
    y_lim = jnp.asarray([0.65, 1.9], dtype=jnp.float64)
    z_lim = jnp.asarray([1.25, 1.3], dtype=jnp.float64)
    plan = SwingConeLimitPlan(
        jnp.asarray([20, 30], dtype=jnp.int64), y_lim, z_lim, activation_margin=0.05
    )
    prepared = plan.prepare(articulation)

    # Construct boundary swing quaternions on BOTH elliptical cones WITH nontrivial twist!
    def _boundary_quat(yl: float, zl: float, phi: float, twist_rad: float) -> Array:
        ay = yl * math.cos(phi)
        az = zl * math.sin(phi)
        ry = math.tan(0.25 * ay)
        rz = math.tan(0.25 * az)
        r2 = ry * ry + rz * rz
        inv = 1.0 / (1.0 + r2)
        q_swing = jnp.asarray(
            [(1.0 - r2) * inv, 0.0, 2.0 * ry * inv, 2.0 * rz * inv], dtype=jnp.float64
        )
        q_twist = jnp.asarray(
            [math.cos(0.5 * twist_rad), math.sin(0.5 * twist_rad), 0.0, 0.0],
            dtype=jnp.float64,
        )
        return _quaternion_multiply(q_swing, q_twist)

    q_root_pos = jnp.asarray([0.2, -0.3, 0.5], dtype=jnp.float64)
    q_root_rot = _quat_from_axis_angle(
        jnp.asarray([0.3, -0.5, 0.8], dtype=jnp.float64),
        jnp.asarray(0.7, dtype=jnp.float64),
    )
    q_ball_bdy = _boundary_quat(0.65, 1.25, 0.92, 0.85)
    q_d6_lin = jnp.asarray([0.1, -0.2, 0.15], dtype=jnp.float64)
    q_d6_bdy = _boundary_quat(1.9, 1.3, -2.15, -1.1)
    q_hinge = jnp.asarray([0.4], dtype=jnp.float64)
    q_bdy = jnp.concatenate(
        (q_root_pos, q_root_rot, q_ball_bdy, q_d6_lin, q_d6_bdy, q_hinge)
    )

    rows = jax.jit(lambda q_in: prepared.evaluate(q_in))(q_bdy)
    assert bool(rows.finite)
    assert rows.jacobian.shape == (2, articulation.nv)
    # Exactly on the elliptical cone boundary: signed gap == 0 and active.
    assert jnp.allclose(rows.gap, jnp.zeros((2,), dtype=jnp.float64), atol=1.0e-12)
    assert bool(jnp.all(rows.active_mask))

    # Exact Envelope Theorem check: J_limit @ v == d(gap)/dt along configuration_velocity_map(q, v)!
    v = jnp.linspace(-0.7, 0.9, articulation.nv, dtype=jnp.float64)
    q_dot = articulation.configuration_velocity_map(q_bdy, v)
    _, jvp_gap_rate = jax.jvp(
        lambda q_in: prepared.evaluate(q_in).gap, (q_bdy,), (q_dot,)
    )
    assert jnp.allclose(rows.jacobian @ v, jvp_gap_rate, atol=1.0e-11)

    # Interior vs exterior sign and center guard.
    q_center = articulation.reference_configuration()
    rows_center = prepared.evaluate(q_center)
    assert jnp.allclose(rows_center.gap, jnp.minimum(y_lim, z_lim), atol=1.0e-13)
    assert bool(jnp.all(~rows_center.active_mask))

    # Wide-angle violation past pi/2 must stay strictly negative and accurate (not wrap like sin!).
    q_outside = _quat_from_axis_angle(
        jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64),
        jnp.asarray(2.4, dtype=jnp.float64),
    )
    _, gap_out, anti_out = swing_cone_limit_geometry(
        q_outside,
        jnp.asarray(0.65, dtype=jnp.float64),
        jnp.asarray(1.25, dtype=jnp.float64),
    )
    assert not bool(anti_out)
    assert jnp.allclose(gap_out, jnp.asarray(0.65 - 2.4, dtype=jnp.float64), atol=1.0e-12)

    # 180-degree antipodal swing: guarded, finite, warning set.
    q_anti = jnp.asarray([0.0, 0.0, 0.0, 1.0], dtype=jnp.float64)
    axis_a, gap_a, flag_a = swing_cone_limit_geometry(
        q_anti, jnp.asarray(0.7, dtype=jnp.float64), jnp.asarray(1.1, dtype=jnp.float64)
    )
    assert bool(flag_a)
    assert bool(jnp.all(jnp.isfinite(axis_a)) & jnp.isfinite(gap_a))
    assert float(gap_a) < 0.0


def test_swing_pyramid_and_d6_joint_limits_canonical_rows() -> None:
    """Verify SwingPyramidLimitPlan and D6JointLimitPlan across cone, pyramid, and twist-pair modes."""

    _, articulation = _multidof_articulation(free_root=False)
    q = jnp.concatenate(
        (
            _quat_from_axis_angle(
                jnp.asarray([0.2, 0.8, -0.5], dtype=jnp.float64),
                jnp.asarray(1.05, dtype=jnp.float64),
            ),
            jnp.asarray([0.35, -0.45, 0.1], dtype=jnp.float64),
            _quat_from_axis_angle(
                jnp.asarray([-0.4, 0.5, 0.7], dtype=jnp.float64),
                jnp.asarray(0.95, dtype=jnp.float64),
            ),
            jnp.asarray([0.2], dtype=jnp.float64),
        )
    )
    v = jnp.linspace(-0.5, 0.8, articulation.nv, dtype=jnp.float64)
    q_dot = articulation.configuration_velocity_map(q, v)

    # SwingPyramidLimitPlan with asymmetric finite & infinite bounds.
    pyr_plan = SwingPyramidLimitPlan(
        jnp.asarray([20, 30], dtype=jnp.int64),
        jnp.asarray([-0.4, -jnp.inf], dtype=jnp.float64),
        jnp.asarray([0.5, 0.45], dtype=jnp.float64),
        jnp.asarray([-0.6, -0.35], dtype=jnp.float64),
        jnp.asarray([jnp.inf, 0.55], dtype=jnp.float64),
    )
    pyr_rows = pyr_plan.prepare(articulation).evaluate(q)
    assert bool(pyr_rows.finite)
    assert pyr_rows.jacobian.shape == (8, articulation.nv)
    # Infinite planes are marked invalid (row 3: ball z_upper, row 4: d6 y_lower).
    assert not bool(pyr_rows.valid[3])
    assert not bool(pyr_rows.valid[4])
    _, pyr_jvp = jax.jvp(
        lambda q_in: pyr_plan.prepare(articulation).evaluate(q_in).gap, (q,), (q_dot,)
    )
    valid_pyr = pyr_rows.valid
    assert jnp.allclose(
        (pyr_rows.jacobian @ v)[valid_pyr], pyr_jvp[valid_pyr], atol=1.0e-12
    )

    # D6JointLimitPlan across all three AngularLimitKind modes.
    for kind in ("swing-cone", "swing-pyramid", "twist-pair"):
        d6_plan = D6JointLimitPlan(
            jnp.asarray([30, 20], dtype=jnp.int64),
            linear_lower=jnp.asarray(
                [[-0.3, -0.3, -0.2], [-jnp.inf, -jnp.inf, -jnp.inf]], dtype=jnp.float64
            ),
            linear_upper=jnp.asarray(
                [[0.25, 0.3, 0.2], [jnp.inf, jnp.inf, jnp.inf]], dtype=jnp.float64
            ),
            twist_lower=jnp.asarray([-0.5, -0.4], dtype=jnp.float64),
            twist_upper=jnp.asarray([0.5, 0.4], dtype=jnp.float64),
            angular_limit_kind=kind,
            swing_y_limit=0.6 if kind == "swing-cone" else jnp.inf,
            swing_z_limit=0.8 if kind == "swing-cone" else jnp.inf,
            swing_y_lower=-0.4 if kind == "swing-pyramid" else -jnp.inf,
            swing_y_upper=0.45 if kind == "swing-pyramid" else jnp.inf,
            swing_z_lower=-0.5 if kind == "swing-pyramid" else -jnp.inf,
            swing_z_upper=0.55 if kind == "swing-pyramid" else jnp.inf,
        )
        d6_rows = d6_plan.prepare(articulation).evaluate(q)
        assert bool(d6_rows.finite)
        assert d6_rows.jacobian.shape[1] == articulation.nv
        # Verify sparse DOF representation scatters identically to dense jacobian.
        rebuilt = jnp.zeros_like(d6_rows.jacobian)
        safe_idx = jnp.where(d6_rows.dof_mask, d6_rows.dof_indices, 0)
        weights = jnp.where(d6_rows.dof_mask, d6_rows.dof_weights, 0.0)
        row_ids = jnp.broadcast_to(
            jnp.arange(d6_rows.row_count, dtype=jnp.int32)[:, None], safe_idx.shape
        )
        rebuilt = rebuilt.at[row_ids, safe_idx].add(weights)
        assert jnp.allclose(rebuilt, d6_rows.jacobian, atol=1.0e-14)
        # For linear + twist rows (all modes) and pyramid swing rows, exact J @ v == gap_dot.
        if kind != "swing-cone":
            _, d6_jvp = jax.jvp(
                lambda q_in: d6_plan.prepare(articulation).evaluate(q_in).gap,
                (q,),
                (q_dot,),
            )
            val = d6_rows.valid
            assert jnp.allclose((d6_rows.jacobian @ v)[val], d6_jvp[val], atol=1.0e-12)


def test_multidof_drives_slerp_decoupling_and_envelope() -> None:
    """Verify SLERP 3x3 symmetric decoupling, swing-twist, and axis-independent multi-DOF drives."""

    _, articulation = _multidof_articulation(free_root=False)
    q = jnp.concatenate(
        (
            _quat_from_axis_angle(
                jnp.asarray([0.3, 0.7, -0.5], dtype=jnp.float64),
                jnp.asarray(0.85, dtype=jnp.float64),
            ),
            jnp.asarray([0.2, -0.15, 0.1], dtype=jnp.float64),
            _quat_from_axis_angle(
                jnp.asarray([-0.6, 0.4, 0.7], dtype=jnp.float64),
                jnp.asarray(0.65, dtype=jnp.float64),
            ),
            jnp.asarray([-0.3], dtype=jnp.float64),
        )
    )
    v = jnp.linspace(-0.6, 0.7, articulation.nv, dtype=jnp.float64)
    dt = jnp.asarray(0.015, dtype=jnp.float64)
    q_tgt = jnp.stack(
        (
            _quat_from_axis_angle(
                jnp.asarray([0.0, 1.0, 0.0], dtype=jnp.float64),
                jnp.asarray(0.3, dtype=jnp.float64),
            ),
            _quat_from_axis_angle(
                jnp.asarray([0.0, 0.0, 1.0], dtype=jnp.float64),
                jnp.asarray(-0.25, dtype=jnp.float64),
            ),
        ),
        axis=0,
    )
    w_tgt = jnp.asarray([[0.1, -0.2, 0.05], [-0.15, 0.1, 0.2]], dtype=jnp.float64)
    p_tgt = jnp.asarray([[0.0, 0.0, 0.0], [0.05, 0.02, -0.04]], dtype=jnp.float64)
    v_lin_tgt = jnp.zeros((2, 3), dtype=jnp.float64)

    # Build exact anisotropic SPD 3x3 angular response blocks from the real inverse mass matrix!
    mass = prepare_articulated_mass(articulation, q)
    m_inv = _dense_inverse_mass(articulation, mass, q)
    w3_ball = m_inv[0:3, 0:3]
    w3_d6 = m_inv[6:9, 6:9]
    w3_all = jnp.stack((w3_ball, w3_d6), axis=0)
    w_lin = jnp.stack(
        (jnp.zeros((3,), dtype=jnp.float64), jnp.diag(m_inv[3:6, 3:6])), axis=0
    )

    envelope = JointDrivePerformanceEnvelope(
        max_effort=12.0,
        max_actuator_velocity=4.0,
        velocity_dependent_resistance=0.8,
        speed_effort_gradient=0.05,
    )
    slerp_plan = MultiDOFJointDrivePlan(
        jnp.asarray([20, 30], dtype=jnp.int64),
        angular_stiffness=jnp.asarray([90.0, 75.0], dtype=jnp.float64),
        angular_damping=jnp.asarray([6.0, 5.0], dtype=jnp.float64),
        linear_stiffness=jnp.asarray([0.0, 40.0], dtype=jnp.float64),
        linear_damping=jnp.asarray([0.0, 3.0], dtype=jnp.float64),
        effort_lower=-15.0,
        effort_upper=15.0,
        drive_kind="slerp",
        mode="box-constrained",
        performance_envelope=envelope,
    )
    slerp_prep = slerp_plan.prepare(articulation)
    box_rows = slerp_prep.box_constraint_rows(
        q,
        v,
        dt,
        target_orientation=q_tgt,
        target_angular_velocity=w_tgt,
        target_position=p_tgt,
        target_linear_velocity=v_lin_tgt,
        effective_response_3x3=w3_all,
        effective_linear_response=w_lin,
    )
    assert bool(box_rows.finite)
    assert box_rows.principal_axes.shape == (2, 3, 3)

    # Verify Q_i orthogonalizes W_3x3: Q^T W_3x3 Q is strictly diagonal!
    for idx in range(2):
        q_mat = box_rows.principal_axes[idx]
        assert jnp.allclose(q_mat.T @ q_mat, jnp.eye(3, dtype=jnp.float64), atol=1.0e-12)
        diag_w = q_mat.T @ w3_all[idx] @ q_mat
        off_diag = diag_w - jnp.diag(jnp.diag(diag_w))
        assert jnp.allclose(off_diag, jnp.zeros((3, 3), dtype=jnp.float64), atol=1.0e-12)

    # Verify solve_coupled_slerp_impulse matches exact dense 3x3 coupled solve (W + C) I = -b!
    imp_slerp, ok_slerp = slerp_prep.solve_coupled_slerp_impulse(
        q, v, q_tgt, w_tgt, w3_all, dt
    )
    assert bool(jnp.all(ok_slerp))
    # Compare against unconstrained compliance-regularized 3x3 system for the BALL joint (idx 0).
    slerp_unbounded = MultiDOFJointDrivePlan(
        jnp.asarray([20, 30], dtype=jnp.int64),
        angular_stiffness=jnp.asarray([90.0, 75.0], dtype=jnp.float64),
        angular_damping=jnp.asarray([6.0, 5.0], dtype=jnp.float64),
        drive_kind="slerp",
        mode="box-constrained",
    ).prepare(articulation)
    imp_unb, ok_unb = slerp_unbounded.solve_coupled_slerp_impulse(
        q, v, q_tgt, w_tgt, w3_all, dt
    )
    rows_unb = slerp_unbounded.box_constraint_rows(
        q,
        v,
        dt,
        target_orientation=q_tgt,
        target_angular_velocity=w_tgt,
        effective_response_3x3=w3_all,
    )
    assert bool(jnp.all(ok_unb))
    # In principal-axis coordinates, (Q^T W Q + diag(c)) (Q^T I) + Q^T (W? no: v_proj + free_bias) == 0.
    for idx in range(2):
        r0 = 6 * idx + 3
        j_rot = rows_unb.jacobian[r0 : r0 + 3]
        q_mat = rows_unb.principal_axes[idx]
        c_rot = rows_unb.compliance[r0 : r0 + 3]
        b_rot = rows_unb.free_bias[r0 : r0 + 3]
        v_rot = j_rot @ v
        i_proj = q_mat.T @ imp_unb[idx]
        lhs = (q_mat.T @ w3_all[idx] @ q_mat + jnp.diag(c_rot)) @ i_proj
        assert jnp.allclose(lhs, -(v_rot + b_rot), atol=1.0e-11)

    # Swing-twist and axis-independent modes in both implicit-diagonal and box-constrained modes.
    for kind in ("swing-twist", "axis-independent"):
        for mode in ("implicit-diagonal", "box-constrained"):
            drv = MultiDOFJointDrivePlan(
                jnp.asarray([20, 30], dtype=jnp.int64),
                angular_stiffness=jnp.asarray(
                    [[50.0, 80.0, 70.0], [45.0, 65.0, 60.0]], dtype=jnp.float64
                ),
                angular_damping=jnp.asarray(
                    [[3.0, 4.0, 3.5], [2.5, 3.5, 3.0]], dtype=jnp.float64
                ),
                linear_stiffness=jnp.asarray([0.0, 30.0], dtype=jnp.float64),
                linear_damping=jnp.asarray([0.0, 2.0], dtype=jnp.float64),
                drive_kind=kind,
                mode=mode,
                performance_envelope=envelope,
            ).prepare(articulation)
            diag_aug, rhs = drv.implicit_terms(
                q,
                v,
                dt,
                target_orientation=q_tgt,
                target_angular_velocity=w_tgt,
                target_position=p_tgt,
                target_linear_velocity=v_lin_tgt,
            )
            b_rows = drv.box_constraint_rows(
                q,
                v,
                dt,
                target_orientation=q_tgt,
                target_angular_velocity=w_tgt,
                target_position=p_tgt,
                target_linear_velocity=v_lin_tgt,
                effective_response_3x3=w3_all,
                effective_linear_response=w_lin,
            )
            assert diag_aug.shape == (articulation.nv,)
            assert rhs.shape == (articulation.nv,)
            assert bool(jnp.all(jnp.isfinite(diag_aug)) & jnp.all(jnp.isfinite(rhs)))
            assert bool(b_rows.finite)


def test_multidof_damping_friction_and_velocity_limits() -> None:
    """Verify multi-DOF damping dissipation, load-dependent friction, and per-axis + isotropic velocity limits."""

    _, articulation = _multidof_articulation(free_root=False)
    v = jnp.asarray(
        [1.2, -0.8, 0.9, 0.4, -0.5, 0.3, -0.7, 1.1, -0.6, 0.2], dtype=jnp.float64
    )
    dt = jnp.asarray(0.01, dtype=jnp.float64)

    # Damping: explicit energy dissipation + implicit diagonal augmentation.
    damp_plan = MultiDOFJointDampingPlan(
        jnp.asarray([20, 30], dtype=jnp.int64),
        jnp.asarray([[0.5, 0.8, 0.6], [0.4, 0.7, 0.5]], dtype=jnp.float64),
        linear_damping=jnp.asarray([[0.0, 0.0, 0.0], [1.2, 1.5, 0.9]], dtype=jnp.float64),
        implicit=True,
    )
    damp_prep = damp_plan.prepare(articulation)
    damp_eval = damp_prep.evaluate(v)
    assert bool(damp_eval.successful)
    assert bool(damp_eval.finite)
    assert jnp.allclose(
        jnp.dot(v, damp_eval.generalized_effort),
        -damp_eval.dissipation_rate,
        atol=1.0e-13,
    )
    assert float(damp_eval.dissipation_rate) > 0.0
    diag_aug = damp_prep.diagonal_augmentation(dt)
    assert jnp.allclose(
        diag_aug[:3], dt * jnp.asarray([0.5, 0.8, 0.6], dtype=jnp.float64), atol=1.0e-14
    )
    assert jnp.allclose(
        diag_aug[3:6], dt * jnp.asarray([1.2, 1.5, 0.9], dtype=jnp.float64), atol=1.0e-14
    )
    assert jnp.allclose(diag_aug[9], jnp.asarray(0.0, dtype=jnp.float64), atol=1.0e-14)

    # Friction: dry + load-dependent symmetric impulse bounds.
    fric_plan = MultiDOFJointFrictionPlan(
        jnp.asarray([20, 30], dtype=jnp.int64),
        jnp.asarray([0.5, 0.8], dtype=jnp.float64),
        jnp.asarray([0.1, 0.2], dtype=jnp.float64),
    )
    fric_prep = fric_plan.prepare(articulation)
    wrenches = jnp.ones((articulation.edge_count, 6), dtype=jnp.float64) * jnp.asarray(
        2.0, dtype=jnp.float64
    )
    lo_f, hi_f = fric_prep.impulse_bounds(dt, wrenches)
    assert jnp.allclose(lo_f, -hi_f, atol=1.0e-14)
    w_load = float(jnp.linalg.norm(wrenches[0, :3]) + jnp.linalg.norm(wrenches[0, 3:]))
    assert jnp.allclose(hi_f[:3], dt * (0.5 + 0.1 * w_load), atol=1.0e-13)
    assert jnp.allclose(hi_f[3:9], dt * (0.8 + 0.2 * w_load), atol=1.0e-13)

    # Velocity limits: per-axis linear/angular + isotropic max_angular_speed.
    vlim_plan = MultiDOFVelocityLimitPlan(
        jnp.asarray([20, 30], dtype=jnp.int64),
        angular_lower=jnp.asarray(
            [[-1.0, -1.0, -1.0], [-0.9, -0.9, -0.9]], dtype=jnp.float64
        ),
        angular_upper=jnp.asarray([[1.0, 1.0, 1.0], [0.9, 0.9, 0.9]], dtype=jnp.float64),
        linear_lower=jnp.asarray(
            [[-jnp.inf, -jnp.inf, -jnp.inf], [-0.3, -0.4, -0.5]], dtype=jnp.float64
        ),
        linear_upper=jnp.asarray(
            [[jnp.inf, jnp.inf, jnp.inf], [0.3, 0.4, 0.5]], dtype=jnp.float64
        ),
        max_angular_speed=jnp.asarray([1.4, 1.2], dtype=jnp.float64),
    )
    vlim_prep = vlim_plan.prepare(articulation)
    v_rows = vlim_prep.evaluate_rows(v)
    assert bool(v_rows.finite)
    # Last 2 rows are isotropic angular speed rows: gap == max_speed - ||omega||.
    ball_speed = jnp.linalg.norm(v[0:3])
    d6_speed = jnp.linalg.norm(v[6:9])
    assert jnp.allclose(
        v_rows.gap[-2], jnp.asarray(1.4, dtype=jnp.float64) - ball_speed, atol=1.0e-13
    )
    assert jnp.allclose(
        v_rows.gap[-1], jnp.asarray(1.2, dtype=jnp.float64) - d6_speed, atol=1.0e-13
    )
    # Isotropic row Jacobian satisfies J_iso @ v == -||omega|| (derivative of max_speed - ||omega||).
    assert jnp.allclose(v_rows.jacobian[-2] @ v, -ball_speed, atol=1.0e-13)
    assert jnp.allclose(v_rows.jacobian[-1] @ v, -d6_speed, atol=1.0e-13)
    assert bool(v_rows.active_mask[-2])  # ||[1.2, -0.8, 0.9]|| = 1.7 > 1.4
    assert bool(v_rows.active_mask[-1])  # ||[-0.7, 1.1, -0.6]|| = 1.435 > 1.2


def test_sparse_dof_whitening_and_bilateral_schur_woodbury() -> None:
    """Verify sparse DOF whitening (k=1,2,3,wide) and Woodbury bilateral Schur coupling vs exact dense ops."""

    _, articulation = _multidof_articulation(free_root=True)
    q = articulation.reference_configuration()
    # Perturb configuration to nontrivial multi-DOF pose.
    q = q.at[7:11].set(
        _quat_from_axis_angle(
            jnp.asarray([0.2, 0.9, -0.4], dtype=jnp.float64),
            jnp.asarray(0.6, dtype=jnp.float64),
        )
    )
    q = q.at[14:18].set(
        _quat_from_axis_angle(
            jnp.asarray([-0.5, 0.3, 0.8], dtype=jnp.float64),
            jnp.asarray(0.5, dtype=jnp.float64),
        )
    )
    dense_mass = prepare_articulated_mass(articulation, q)
    sparse_mass = prepare_sparse_articulated_mass(articulation, q)
    nv = articulation.nv
    m_inv = _dense_inverse_mass(articulation, dense_mass, q)

    # Test k=1 (scalar), k=2 (mimic-like), k=3 (multi-DOF), and wide (k * depth > nv) sparse DOF whitening!
    cases = [
        (
            jnp.asarray([[6], [9], [15]], dtype=jnp.int32),
            jnp.asarray([[1.0], [-1.0], [0.75]], dtype=jnp.float64),
            jnp.asarray([[True], [True], [True]], dtype=jnp.bool_),
        ),
        (
            jnp.asarray([[6, 15], [9, 12], [7, 10]], dtype=jnp.int32),
            jnp.asarray([[1.0, -0.5], [0.8, 0.6], [-1.0, 0.25]], dtype=jnp.float64),
            jnp.asarray([[True, True], [True, True], [True, False]], dtype=jnp.bool_),
        ),
        (
            jnp.asarray([[6, 7, 8], [12, 13, 14]], dtype=jnp.int32),
            jnp.asarray([[0.3, -0.7, 0.65], [0.5, 0.4, -0.75]], dtype=jnp.float64),
            jnp.asarray([[True, True, True], [True, True, True]], dtype=jnp.bool_),
        ),
        (
            jnp.broadcast_to(jnp.arange(0, 8, dtype=jnp.int32)[None, :], (2, 8)),
            jnp.asarray(
                [
                    [0.2, -0.1, 0.3, 0.4, -0.2, 0.5, -0.3, 0.6],
                    [-0.4, 0.2, 0.1, -0.5, 0.3, -0.2, 0.7, -0.1],
                ],
                dtype=jnp.float64,
            ),
            jnp.ones((2, 8), dtype=jnp.bool_),
        ),
    ]
    for dof_idx, dof_w, dof_m in cases:
        whitened = whiten_constraint_rows(
            sparse_mass, dof_indices=dof_idx, dof_weights=dof_w, dof_mask=dof_m
        )
        m_rows = dof_idx.shape[0]
        j_dense = jnp.zeros((m_rows, nv), dtype=jnp.float64)
        row_ids = jnp.broadcast_to(
            jnp.arange(m_rows, dtype=jnp.int32)[:, None], dof_idx.shape
        )
        j_dense = j_dense.at[row_ids, dof_idx].add(jnp.where(dof_m, dof_w, 0.0))
        w_exact = j_dense @ m_inv @ j_dense.T
        x = jnp.linspace(0.3, 1.1, m_rows, dtype=jnp.float64)[:, None]
        response = MassWhitenedContactResponse(whitened)
        assert jnp.allclose(response.mv(x)[:, 0], w_exact @ x[:, 0], atol=1.0e-12)
        assert jnp.allclose(
            whitened.diagonal_blocks[:, 0, 0], jnp.diag(w_exact), atol=1.0e-12
        )

    # Test Woodbury low-rank bilateral Schur coupling: W_c = Z Z^T - (Z Z_B^T) S_reg^-1 (Z_B Z^T)!
    # Use a 3x3 block of multi-DOF rows + a 2-row bilateral Jacobian J_B!
    j_blocks = jnp.zeros((2, 3, nv), dtype=jnp.float64)
    j_blocks = j_blocks.at[0, 0, 6:9].set(
        jnp.asarray([1.0, 0.2, -0.3], dtype=jnp.float64)
    )
    j_blocks = j_blocks.at[0, 1, 6:9].set(
        jnp.asarray([-0.1, 0.9, 0.4], dtype=jnp.float64)
    )
    j_blocks = j_blocks.at[0, 2, 15].set(jnp.asarray(1.0, dtype=jnp.float64))
    j_blocks = j_blocks.at[1, 0, 9:12].set(
        jnp.asarray([0.6, -0.5, 0.2], dtype=jnp.float64)
    )
    j_blocks = j_blocks.at[1, 1, 12:15].set(
        jnp.asarray([0.3, 0.8, -0.4], dtype=jnp.float64)
    )
    j_blocks = j_blocks.at[1, 2, 0:3].set(
        jnp.asarray([0.2, -0.3, 0.5], dtype=jnp.float64)
    )

    rows_3 = whiten_constraint_rows(
        sparse_mass,
        jnp.asarray([3, 2], dtype=jnp.int32),
        jnp.asarray([-1, 0], dtype=jnp.int32),
        generalized_jacobians=j_blocks,
    )
    j_bilat = jnp.zeros((2, nv), dtype=jnp.float64)
    j_bilat = j_bilat.at[0, 6].set(1.0).at[0, 15].set(-0.7)
    j_bilat = j_bilat.at[1, 9].set(0.8).at[1, 12].set(0.6)
    s_reg = j_bilat @ m_inv @ j_bilat.T + jnp.diag(
        jnp.asarray([1.0e-3, 2.0e-3], dtype=jnp.float64)
    )
    constrained = whitened_schur_update(rows_3, sparse_mass, j_bilat, schur_matrix=s_reg)
    assert bool(constrained.finite)

    # Exact Schur-constrained inverse mass M_c^-1 = M^-1 - M^-1 J_B^T S_reg^-1 J_B M^-1.
    s_plan = SmallLinearSolvePlan(2)
    jb_minv = j_bilat @ m_inv
    s_inv_jb_minv = jnp.stack(
        tuple(
            solve_small_linear(s_plan, s_reg, jb_minv[:, col]).value for col in range(nv)
        ),
        axis=1,
    )
    mc_inv = m_inv - jb_minv.T @ s_inv_jb_minv
    j_flat = j_blocks.reshape((6, nv))
    wc_exact = j_flat @ mc_inv @ j_flat.T

    impulses = jnp.asarray([[0.4, -0.3, 0.5], [-0.2, 0.7, -0.6]], dtype=jnp.float64)
    resp = constrained.apply_response(impulses)
    assert jnp.allclose(
        resp.reshape((6,)), wc_exact @ impulses.reshape((6,)), atol=1.0e-11
    )
    assert jnp.allclose(constrained.diagonal_blocks[0], wc_exact[0:3, 0:3], atol=1.0e-11)
    assert jnp.allclose(constrained.diagonal_blocks[1], wc_exact[3:6, 3:6], atol=1.0e-11)

    # Verify incremental PGS state updates and batched updates match exact W_c @ impulses!
    idx0 = jnp.asarray(0, dtype=jnp.int32)
    idx1 = jnp.asarray(1, dtype=jnp.int32)
    state = constrained.initial_state(impulses)
    assert jnp.allclose(constrained.block_velocity(state, idx0), resp[0], atol=1.0e-11)
    assert jnp.allclose(constrained.block_velocity(state, idx1), resp[1], atol=1.0e-11)
    delta0 = jnp.asarray([0.15, -0.25, 0.1], dtype=jnp.float64)
    state_1 = constrained.update_state(state, idx0, delta0)
    imp_1 = impulses.at[0].add(delta0)
    resp_1 = constrained.apply_response(imp_1)
    assert jnp.allclose(
        constrained.block_velocity(state_1, idx0), resp_1[0], atol=1.0e-11
    )
    assert jnp.allclose(
        constrained.block_velocity(state_1, idx1), resp_1[1], atol=1.0e-11
    )

    batch_idx = jnp.asarray([0, 1], dtype=jnp.int32)
    batch_vel = constrained.batch_velocities(state_1, batch_idx)
    assert jnp.allclose(batch_vel, resp_1, atol=1.0e-11)
    delta_batch = jnp.asarray([[0.05, 0.1, -0.05], [-0.1, 0.2, 0.15]], dtype=jnp.float64)
    state_2 = constrained.update_state_batch(state_1, batch_idx, delta_batch)
    resp_2 = constrained.apply_response(imp_1 + delta_batch)
    assert jnp.allclose(
        constrained.batch_velocities(state_2, batch_idx), resp_2, atol=1.0e-11
    )


def test_mimic_compliance_inertia_invariance_and_box_rows() -> None:
    """Verify inertia-invariant mimic compliance, Schur coupling, and ContactBlockIdentity.MIMIC_COUPLING rows."""

    _, art_1x = _three_hinge_articulation(mass_scale=1.0)
    _, art_100x = _three_hinge_articulation(mass_scale=100.0)
    q = jnp.asarray([0.35, -0.2, 0.45], dtype=jnp.float64)
    v = jnp.asarray([0.5, -0.3, 0.2], dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)

    # Legacy MimicJointCouplingPlan without optional compliance/bounds retains clean behavior.
    legacy = MimicJointCouplingPlan(
        jnp.asarray([101, 102], dtype=jnp.int64),
        jnp.asarray([102, 103], dtype=jnp.int64),
        jnp.asarray([1.0, 0.5], dtype=jnp.float64),
        jnp.asarray([-0.8, -1.0], dtype=jnp.float64),
    )
    assert not legacy.has_compliance
    assert not legacy.has_effort_bounds

    # Compliant mimic plan with finite bounds on row 0 and unbounded row 1.
    compliant = MimicJointCouplingPlan(
        jnp.asarray([101, 102], dtype=jnp.int64),
        jnp.asarray([102, 103], dtype=jnp.int64),
        jnp.asarray([1.0, 0.5], dtype=jnp.float64),
        jnp.asarray([-0.8, -1.0], dtype=jnp.float64),
        natural_frequency=jnp.asarray([25.0, 40.0], dtype=jnp.float64),
        damping_ratio=jnp.asarray([0.8, 1.0], dtype=jnp.float64),
        effort_bounds=(
            jnp.asarray([-12.0, -jnp.inf], dtype=jnp.float64),
            jnp.asarray([12.0, jnp.inf], dtype=jnp.float64),
        ),
    )
    assert compliant.has_compliance
    assert compliant.has_effort_bounds
    assert compliant.plan_id != legacy.plan_id

    mass_1x = prepare_articulated_mass(art_1x, q)
    mass_100x = prepare_articulated_mass(art_100x, q)
    bilat_1x = prepare_bilateral_constraints(art_1x, mass_1x, q, v, dt, mimics=compliant)
    bilat_100x = prepare_bilateral_constraints(
        art_100x, mass_100x, q, v, dt, mimics=compliant
    )
    assert bool(bilat_1x.successful)
    assert bool(bilat_100x.successful)

    # Check inertia invariance via prepare_mimic_coupling_rows!
    rows_1x = prepare_mimic_coupling_rows(art_1x, mass_1x, compliant, q, dt)
    rows_100x = prepare_mimic_coupling_rows(art_100x, mass_100x, compliant, q, dt)
    assert bool(rows_1x.successful)
    assert bool(rows_100x.successful)
    # Scaling all inertias by 100x reduces r_i by 100x, increases k_p/k_d by 100x,
    # keeping cfm_i / r_i and erp_i = (h * k_p) / (h * k_p + k_d) IDENTICAL!
    assert jnp.allclose(
        rows_100x.effective_inverse_mass,
        rows_1x.effective_inverse_mass / jnp.asarray(100.0, dtype=jnp.float64),
        atol=1.0e-13,
    )
    assert jnp.allclose(
        rows_100x.compliance / rows_100x.effective_inverse_mass,
        rows_1x.compliance / rows_1x.effective_inverse_mass,
        atol=1.0e-13,
    )
    erp_1x = (dt * rows_1x.stiffness) / (dt * rows_1x.stiffness + rows_1x.damping)
    erp_100x = (dt * rows_100x.stiffness) / (dt * rows_100x.stiffness + rows_100x.damping)
    assert jnp.allclose(erp_1x, erp_100x, atol=1.0e-13)
    assert jnp.allclose(rows_1x.bias, rows_100x.bias, atol=1.0e-13)

    # Check block identity and law routing: row 0 -> BOX, row 1 -> BILATERAL, both MIMIC_COUPLING.
    assert np.array_equal(
        np.asarray(rows_1x.block_identity),
        np.asarray(
            [
                int(ContactBlockIdentity.MIMIC_COUPLING),
                int(ContactBlockIdentity.MIMIC_COUPLING),
            ],
            dtype=np.int32,
        ),
    )
    assert np.array_equal(
        np.asarray(rows_1x.block_law),
        np.asarray(
            [int(ContactBlockLaw.BOX), int(ContactBlockLaw.BILATERAL)], dtype=np.int32
        ),
    )
    assert jnp.allclose(
        rows_1x.impulse_lower[0], dt * jnp.asarray(-12.0, dtype=jnp.float64), atol=1.0e-14
    )
    assert jnp.allclose(
        rows_1x.impulse_upper[0], dt * jnp.asarray(12.0, dtype=jnp.float64), atol=1.0e-14
    )
    assert bool(
        jnp.isneginf(rows_1x.impulse_lower[1]) & jnp.isposinf(rows_1x.impulse_upper[1])
    )

    # Check compliant bilateral projection satisfies (J_B M^-1 J_B^T + diag(cfm)) lambda = -(J_B v + b_B).
    recovered = recover_bilateral_impulses(bilat_1x, v, jnp.zeros_like(v))
    assert bool(recovered.successful)
    lam = recovered.impulses
    v_proj = recovered.post_velocity
    s_reg = bilat_1x.schur_matrix + jnp.diag(bilat_1x.regularization)
    assert jnp.allclose(
        s_reg @ lam,
        -(bilat_1x.jacobian @ v + bilat_1x.bias),
        atol=1.0e-11,
    )
    # Check projected velocity equals v + M^-1 J_B^T lam.
    m_inv = _dense_inverse_mass(art_1x, mass_1x, q)
    assert jnp.allclose(v_proj, v + m_inv @ (bilat_1x.jacobian.T @ lam), atol=1.0e-12)

    # Check whiten_bilateral_schur_rows bridge on a sparse-mass articulation!
    sparse_1x = prepare_sparse_articulated_mass(art_1x, q)
    bilat_sparse = prepare_bilateral_constraints(
        art_1x, sparse_1x, q, v, dt, mimics=compliant
    )
    probe_rows = whiten_constraint_rows(
        sparse_1x,
        dof_indices=jnp.asarray([[0], [2]], dtype=jnp.int32),
        dof_weights=jnp.asarray([[1.0], [1.0]], dtype=jnp.float64),
        dof_mask=jnp.asarray([[True], [True]], dtype=jnp.bool_),
    )
    schur_rows = whiten_bilateral_schur_rows(probe_rows, bilat_sparse)
    assert bool(schur_rows.finite)
    # Compare against exact constrained inverse mass operator!
    j_probe = jnp.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=jnp.float64)
    vec = jnp.asarray([[0.7], [-0.4]], dtype=jnp.float64)
    expected = j_probe @ bilat_1x.constrained_inverse_mass_operator.mv(
        contract("ij,i->j", j_probe, vec[:, 0])
    )
    assert jnp.allclose(schur_rows.apply_response(vec)[:, 0], expected, atol=1.0e-11)


def test_ellipse_clamp_eccentric_convergence_and_circular_cone_ad() -> None:
    """Verify eccentric 250:1 ellipse convergence and finite reverse-mode AD on circular cones."""

    # Eccentric 250:1 ellipse near major axis and at the evolute cusp!
    a = jnp.asarray(2.5, dtype=jnp.float64)
    b = jnp.asarray(0.01, dtype=jnp.float64)
    cusp_y = (a * a - b * b) / a
    pts_y = jnp.asarray([1.0, cusp_y, 10.0, 1.0], dtype=jnp.float64)
    pts_z = jnp.asarray([1.0e-8, 1.0e-8, 1.0e-8, 0.0], dtype=jnp.float64)
    p_y, p_z, n_y, n_z = ellipse_clamp(pts_y, pts_z, a, b)
    res = jnp.abs((p_y / a) ** 2 + (p_z / b) ** 2 - jnp.asarray(1.0, dtype=jnp.float64))
    assert float(jnp.max(res)) < 1.0e-12
    # KKT normal alignment: (y - p_y) * n_z - (z - p_z) * n_y == 0
    kkt = jnp.abs((pts_y - p_y) * n_z - (pts_z - p_z) * n_y)
    assert float(jnp.max(kkt)) < 1.0e-12

    # Circular cone (a == b) reverse-mode AD must be 100% finite and match central FD!
    def clamp_loss(vec: Array) -> Array:
        py, pz, ny, nz = ellipse_clamp(vec[0], vec[1], vec[2], vec[3])
        return py + 2.0 * pz + 0.5 * ny - 0.3 * nz

    for pt in (
        jnp.asarray([1.0, 1.0, 1.0, 1.0], dtype=jnp.float64),
        jnp.asarray([1.0, 0.0, 1.0, 1.0], dtype=jnp.float64),
        jnp.asarray([3.0, 0.0, 2.5, 0.01], dtype=jnp.float64),
    ):
        grad_ad = np.asarray(jax.grad(clamp_loss)(pt))
        assert np.all(np.isfinite(grad_ad))
        h = 1.0e-6
        grad_fd = np.zeros(4, dtype=np.float64)
        pt_host = np.asarray(pt)
        for idx in range(4):
            p_hi = pt_host.copy()
            p_lo = pt_host.copy()
            p_hi[idx] += h
            p_lo[idx] -= h
            grad_fd[idx] = (
                float(clamp_loss(jnp.asarray(p_hi, dtype=jnp.float64)))
                - float(clamp_loss(jnp.asarray(p_lo, dtype=jnp.float64)))
            ) / (2.0 * h)
        np.testing.assert_allclose(grad_ad, grad_fd, rtol=1.0e-6, atol=1.0e-7)

    # Circular cone swing_cone_limit_geometry AD at [0, 0, 1, 0] (y1 == 0, a == b): zero NaN!
    def cone_loss(quat: Array) -> Array:
        axis, gap, _ = swing_cone_limit_geometry(
            quat,
            jnp.asarray(1.0, dtype=jnp.float64),
            jnp.asarray(1.0, dtype=jnp.float64),
        )
        return gap + jnp.sum(axis * jnp.asarray([0.2, -0.3, 0.4], dtype=jnp.float64))

    q_circ = jnp.asarray([0.5, 0.0, math.sqrt(0.75), 0.0], dtype=jnp.float64)
    g_cone = np.asarray(jax.grad(cone_loss)(q_circ))
    assert np.all(np.isfinite(g_cone))
    q_flip = jnp.asarray([0.0, 0.0, 1.0, 0.0], dtype=jnp.float64)
    g_flip = np.asarray(jax.grad(cone_loss)(q_flip))
    assert np.all(np.isfinite(g_flip))


def test_axis_independent_drive_virtual_work_and_euler2_zero_self_target() -> None:
    """Verify exact J_st^T (kp * dc) virtual work on axis-independent drives and zero euler-2 self-target error."""

    _, articulation = _multidof_articulation(free_root=False)
    # Build nontrivial spherical pose with coupled swing + twist (so J_st is non-diagonal!).
    q_zero = articulation.zero_configuration()
    # Joint 20 is BALL at q[0:4], v[0:3]; joint 30 is D6(tx + spherical) at q[4:9], v[3:7].
    q_ball = jnp.asarray([0.6, 0.5, 0.4, 0.47958315233127197], dtype=jnp.float64)
    q_ball = q_ball / jnp.linalg.norm(q_ball)
    q = q_zero.at[0:4].set(q_ball)
    v_zero = jnp.zeros((articulation.nv,), dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)

    kp_ball = jnp.asarray([1.0, 100.0, 50.0], dtype=jnp.float64)
    kd_ball = jnp.asarray([0.2, 8.0, 5.0], dtype=jnp.float64)
    drv = MultiDOFJointDrivePlan(
        jnp.asarray([20], dtype=jnp.int64),
        angular_stiffness=kp_ball[None],
        angular_damping=kd_ball[None],
        drive_kind="axis-independent",
        mode="implicit-diagonal",
    ).prepare(articulation)
    q_tgt = jnp.asarray([[0.9, 0.1, -0.25, 0.3427827300200522]], dtype=jnp.float64)
    q_tgt = q_tgt / jnp.linalg.norm(q_tgt, axis=-1, keepdims=True)

    diag_aug, tau_eff = drv.implicit_terms(q, v_zero, dt, target_orientation=q_tgt)
    _, _, tw_c, sy_c, sz_c, _ = swing_twist_decomposition(q_ball)
    _, _, tw_t, sy_t, sz_t, _ = swing_twist_decomposition(q_tgt[0])
    dc = jnp.stack(
        (
            jnp.arctan2(jnp.sin(tw_t - tw_c), jnp.cos(tw_t - tw_c)),
            sy_t - sy_c,
            sz_t - sz_c,
        )
    )
    j_st, _ = swing_twist_velocity_jacobian(q_ball)
    # Exact conservative virtual work: tau = J_st^T @ (kp * dc) (NOT kp * (J_st^T @ dc)!).
    expected_tau = contract("ji,j->i", j_st, kp_ball * dc)
    wrong_tau = kp_ball * contract("ji,j->i", j_st, dc)
    assert float(jnp.linalg.norm(expected_tau - wrong_tau)) > 1.0
    np.testing.assert_allclose(
        np.asarray(tau_eff[:3]), np.asarray(expected_tau), rtol=1.0e-12, atol=1.0e-12
    )

    # Verify exact conservative potential gradient -dV/d(theta) == tau_eff[:3]!
    def potential(delta_theta: Array) -> Array:
        half = jnp.asarray(0.5, dtype=jnp.float64)
        # First-order smooth exponential chart dq = normalize([1, 0.5 * delta_theta])
        # has exact d(dq)/d(delta_theta)|_0 = [0, 0.5 * I_3] with no norm(0) singularity.
        dq_raw = jnp.concatenate(
            (jnp.asarray([1.0], dtype=jnp.float64), half * delta_theta)
        )
        dq = dq_raw / jnp.sqrt(jnp.sum(dq_raw * dq_raw))
        q_cur = _quaternion_multiply(dq, q_ball)
        _, _, tw, sy, sz, _ = swing_twist_decomposition(q_cur)
        err = jnp.stack(
            (
                jnp.arctan2(jnp.sin(tw_t - tw), jnp.cos(tw_t - tw)),
                sy_t - sy,
                sz_t - sz,
            )
        )
        return half * jnp.sum(kp_ball * err * err)

    neg_grad = -jax.grad(potential)(jnp.zeros((3,), dtype=jnp.float64))
    np.testing.assert_allclose(
        np.asarray(tau_eff[:3]), np.asarray(neg_grad), rtol=1.0e-11, atol=1.0e-11
    )
    # Verify exact diagonal augmentation sum_j (dt * kd_j + dt^2 * kp_j) J_st[j, i]^2.
    expected_diag = contract("ji,j,ji->i", j_st, dt * kd_ball + (dt * dt) * kp_ball, j_st)
    np.testing.assert_allclose(
        np.asarray(diag_aug[:3]), np.asarray(expected_diag), rtol=1.0e-12, atol=1.0e-12
    )

    # Verify D6 euler-2 joint achieves EXACT zero torque error when q_tgt == R_x(q0) @ R_y(q1)!
    body_ids = jnp.asarray([100, 101], dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids, jnp.asarray([2.0, 1.0], dtype=jnp.float64), ambient_dimension=3
    ).prepare()
    inertias = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64) * 0.1, (2, 3, 3))
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.asarray([1, 2], dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([True, False], dtype=jnp.bool_),
    ).prepare(particles)
    ref = phx.discretization.RigidBodyKinematics(
        position=jnp.asarray([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=jnp.float64),
        velocity=jnp.zeros((2, 3), dtype=jnp.float64),
        orientation=jnp.broadcast_to(
            jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (2, 4)
        ),
        angular_velocity=jnp.zeros((2, 3), dtype=jnp.float64),
    )
    graph_e2 = phx.discretization.RigidJointGraphPlan(
        d6=D6JointSetPlan(
            jnp.asarray([50], dtype=jnp.int64),
            jnp.asarray([100], dtype=jnp.int64),
            jnp.asarray([101], dtype=jnp.int64),
            jnp.asarray([[0.25, 0.0, 0.0]], dtype=jnp.float64),
            translation_mask=(False, False, False),
            rotation_mode="euler-2",
        ),
    ).prepare(bodies, ref)
    art_e2 = ReducedArticulationPlan(
        100,
        jnp.asarray([50], dtype=jnp.int64),
        jnp.asarray([100], dtype=jnp.int64),
        jnp.asarray([101], dtype=jnp.int64),
        root_motion="fixed",
    ).prepare(graph_e2, ref)
    drv_e2 = MultiDOFJointDrivePlan(
        jnp.asarray([50], dtype=jnp.int64),
        angular_stiffness=jnp.asarray([[80.0, 60.0, 0.0]], dtype=jnp.float64),
        angular_damping=jnp.asarray([[4.0, 3.0, 0.0]], dtype=jnp.float64),
        mode="implicit-diagonal",
    ).prepare(art_e2)
    for alpha, beta in ((0.7, -0.9), (-1.1, 0.8), (0.4, 2.0), (0.6, math.pi / 2.0)):
        q_e2 = jnp.asarray([alpha, beta], dtype=jnp.float64)
        qx = jnp.asarray(
            [math.cos(0.5 * alpha), math.sin(0.5 * alpha), 0.0, 0.0], dtype=jnp.float64
        )
        qy = jnp.asarray(
            [math.cos(0.5 * beta), 0.0, math.sin(0.5 * beta), 0.0], dtype=jnp.float64
        )
        q_tgt_e2 = _quaternion_multiply(qx, qy)[None]
        _, tau_e2 = drv_e2.implicit_terms(
            q_e2,
            jnp.zeros((2,), dtype=jnp.float64),
            dt,
            target_orientation=q_tgt_e2,
        )
        np.testing.assert_allclose(
            np.asarray(tau_e2), np.zeros(2, dtype=jnp.float64), atol=1.0e-12
        )


def test_implicit_drive_envelope_and_effort_bounds_avoid_explicit_overshoot() -> None:
    """Verify stiff implicit drives test saturation on I_impl and enforce effort bounds."""

    # 1-DOF hinge articulation with unit inertia m = 1 -> r = 1.0
    body_ids = jnp.asarray([10, 11], dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids, jnp.asarray([1.0, 1.0], dtype=jnp.float64), ambient_dimension=3
    ).prepare()
    inertias = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (2, 3, 3))
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.asarray([1, 2], dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([True, False], dtype=jnp.bool_),
    ).prepare(particles)
    ref = phx.discretization.RigidBodyKinematics(
        position=jnp.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64),
        velocity=jnp.zeros((2, 3), dtype=jnp.float64),
        orientation=jnp.broadcast_to(
            jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (2, 4)
        ),
        angular_velocity=jnp.zeros((2, 3), dtype=jnp.float64),
    )
    graph_h = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([100], dtype=jnp.int64),
            jnp.asarray([10], dtype=jnp.int64),
            jnp.asarray([11], dtype=jnp.int64),
            jnp.asarray([[0.0, 0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64),
        ),
    ).prepare(bodies, ref)
    art_h = ReducedArticulationPlan(
        10,
        jnp.asarray([100], dtype=jnp.int64),
        jnp.asarray([10], dtype=jnp.int64),
        jnp.asarray([11], dtype=jnp.int64),
        root_motion="fixed",
    ).prepare(graph_h, ref)

    dt = jnp.asarray(0.01, dtype=jnp.float64)
    q0 = jnp.asarray([0.0], dtype=jnp.float64)
    v0 = jnp.asarray([0.0], dtype=jnp.float64)
    q_tgt = jnp.asarray([0.1], dtype=jnp.float64)
    v_tgt = jnp.asarray([0.0], dtype=jnp.float64)
    r_unit = jnp.asarray([1.0], dtype=jnp.float64)

    # Stiff drive: kp = 1e6, kd = 20 -> d_aug = 100.2, explicit tau = 1e5,
    # true implicit torque = 1e5 / 101.2 = 988.14 N*m < 1500 N*m (NOT saturated!).
    env_high = JointDrivePerformanceEnvelope(max_effort=1500.0)
    drv_unsat = ImplicitJointDrivePlan(
        jnp.asarray([100], dtype=jnp.int64),
        stiffness=jnp.asarray([1.0e6], dtype=jnp.float64),
        damping=jnp.asarray([20.0], dtype=jnp.float64),
        effort_lower=jnp.asarray([-1500.0], dtype=jnp.float64),
        effort_upper=jnp.asarray([1500.0], dtype=jnp.float64),
        mode="implicit-diagonal",
        performance_envelope=env_high,
    ).prepare(art_h)
    d_unsat, tau_unsat = drv_unsat.implicit_terms(
        q0, v0, q_tgt, v_tgt, dt, effective_response=r_unit
    )
    assert float(d_unsat[0]) == pytest.approx(100.2, rel=1.0e-12)
    # Implicit step (1 + d_aug) * v1 = dt * tau -> q1 = dt * v1 lands near 0.0988 < 0.1 (zero overshoot!).
    v1 = (dt * tau_unsat[0]) / (1.0 + d_unsat[0])
    q1 = float(q0[0] + dt * v1)
    assert 0.095 < q1 < 0.1

    # Lower envelope (max_effort = 500 < 988.14): genuinely saturates cleanly at 500 N*m.
    env_low = JointDrivePerformanceEnvelope(max_effort=500.0)
    drv_sat = ImplicitJointDrivePlan(
        jnp.asarray([100], dtype=jnp.int64),
        stiffness=jnp.asarray([1.0e6], dtype=jnp.float64),
        damping=jnp.asarray([20.0], dtype=jnp.float64),
        mode="implicit-diagonal",
        performance_envelope=env_low,
    ).prepare(art_h)
    d_sat, tau_sat = drv_sat.implicit_terms(
        q0, v0, q_tgt, v_tgt, dt, effective_response=r_unit
    )
    assert float(d_sat[0]) == pytest.approx(0.0, abs=1.0e-12)
    assert float(tau_sat[0]) == pytest.approx(500.0, rel=1.0e-12)

    # Multi-DOF drive: verifies BOTH non-overshooting implicit envelope AND effort_lower/upper enforcement!
    _, art_md = _multidof_articulation(free_root=False)
    q_md = art_md.zero_configuration()
    v_md = jnp.zeros((art_md.nv,), dtype=jnp.float64)
    p_tgt = jnp.asarray([[0.1, 0.0, 0.0]], dtype=jnp.float64)
    md_unsat = MultiDOFJointDrivePlan(
        jnp.asarray([30], dtype=jnp.int64),
        linear_stiffness=jnp.asarray([1.0e6], dtype=jnp.float64),
        linear_damping=jnp.asarray([20.0], dtype=jnp.float64),
        effort_lower=-1500.0,
        effort_upper=1500.0,
        mode="implicit-diagonal",
        performance_envelope=env_high,
    ).prepare(art_md)
    d_md_u, tau_md_u = md_unsat.implicit_terms(
        q_md,
        v_md,
        dt,
        target_position=p_tgt,
        effective_response=jnp.ones((1, 6), dtype=jnp.float64),
    )
    # D6 tx DOF is index 3: must remain unsaturated (d_aug = 100.2, not falsely zeroed!).
    assert float(d_md_u[3]) == pytest.approx(100.2, rel=1.0e-12)

    # Effort bounds alone (performance_envelope=None) MUST clamp saturated implicit effort!
    md_box = MultiDOFJointDrivePlan(
        jnp.asarray([30], dtype=jnp.int64),
        linear_stiffness=jnp.asarray([1.0e6], dtype=jnp.float64),
        linear_damping=jnp.asarray([20.0], dtype=jnp.float64),
        effort_lower=-400.0,
        effort_upper=400.0,
        mode="implicit-diagonal",
        performance_envelope=None,
    ).prepare(art_md)
    d_md_b, tau_md_b = md_box.implicit_terms(
        q_md,
        v_md,
        dt,
        target_position=p_tgt,
        effective_response=jnp.ones((1, 6), dtype=jnp.float64),
    )
    assert float(d_md_b[3]) == pytest.approx(0.0, abs=1.0e-12)
    assert float(tau_md_b[3]) == pytest.approx(400.0, rel=1.0e-12)


def test_whitened_schur_update_propagates_singular_factorization_failure() -> None:
    """Verify whitened_schur_update reports successful=False for invalid Schur factorizations."""

    from phydrax.linalg import (
        DenseLinearOperator,
        FactorizationPolicy,
        factorize,
        FailurePolicy,
        OperatorProperties,
    )

    _, art = _multidof_articulation(free_root=False)
    q = art.zero_configuration()
    sparse_mass = prepare_sparse_articulated_mass(art, q)
    rows = whiten_constraint_rows(
        sparse_mass,
        dof_indices=jnp.asarray([[0], [3]], dtype=jnp.int32),
        dof_weights=jnp.asarray([[1.0], [1.0]], dtype=jnp.float64),
        dof_mask=jnp.asarray([[True], [True]], dtype=jnp.bool_),
    )
    j_b = jnp.zeros((2, art.nv), dtype=jnp.float64).at[0, 0].set(1.0).at[1, 3].set(1.0)
    singular_s = jnp.asarray([[1.0, 1.0], [1.0, 1.0]], dtype=jnp.float64)
    op = DenseLinearOperator(
        singular_s,
        properties=OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_definite": "construction",
            },
        ),
    )
    bad_factor = factorize(
        op, FactorizationPolicy("cholesky", failure=FailurePolicy("status"))
    )
    res = whitened_schur_update(rows, sparse_mass, j_b, bad_factor)
    assert not bool(res.bilateral_successful)
    assert bool(
        jnp.all(jnp.isfinite(res.schur_coupling))
        & jnp.all(jnp.isfinite(res.schur_solved))
        & jnp.all(jnp.isfinite(res.diagonal_blocks))
    )
    np.testing.assert_allclose(
        np.asarray(res.schur_coupling),
        np.zeros_like(np.asarray(res.schur_coupling)),
        atol=1.0e-14,
    )
    # Also verify rank-deficient QR factorization where solve values stay finite:
    # bilateral_successful must still flip False via factor_ok / solve_res.successful!
    bad_qr = factorize(
        DenseLinearOperator(singular_s),
        FactorizationPolicy("qr", failure=FailurePolicy("status")),
    )
    res_qr = whitened_schur_update(rows, sparse_mass, j_b, bad_qr)
    assert not bool(res_qr.bilateral_successful)
    assert bool(res_qr.finite)
    np.testing.assert_allclose(
        np.asarray(res_qr.schur_coupling),
        np.zeros_like(np.asarray(res_qr.schur_coupling)),
        atol=1.0e-14,
    )
