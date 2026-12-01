#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for fixed/spatial tendons, wrapping, and general nq != nv FixedBodyRoute."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest
from jax import Array

import phydrax as phx
from phydrax.applications.robotics import FixedBodyRoutePlan
from phydrax.discretization.particle._articulated_mass import (
    prepare_articulated_mass,
    PreparedArticulatedMass,
)
from phydrax.discretization.particle._articulated_sparse_mass import (
    prepare_sparse_articulated_mass,
)
from phydrax.discretization.particle._articulated_tendons import (
    FixedTendonPlan,
    SpatialTendonPlan,
    TendonWrapPlan,
)
from phydrax.discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
)
from phydrax.discretization.particle._rigid_body import quaternion_rotation_matrix
from phydrax.discretization.particle._rigid_joints import D6JointSetPlan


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


def _floating_multidof_articulation() -> tuple[Array, PreparedReducedArticulation]:
    """Build a 4-body nq != nv articulation: FREE root -> BALL -> D6(lin+sph) -> HINGE."""

    body_ids = jnp.asarray([200, 201, 202, 203], dtype=jnp.int64)
    masses = jnp.asarray([3.2, 1.9, 1.4, 0.85], dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids, masses, ambient_dimension=3
    ).prepare()
    inertias = jnp.stack(
        (
            jnp.diag(jnp.asarray([0.45, 0.55, 0.50], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.28, 0.34, 0.31], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.20, 0.24, 0.26], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.11, 0.14, 0.13], dtype=jnp.float64)),
        ),
        axis=0,
    )
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.zeros((4,), dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([False, False, False, False], dtype=jnp.bool_),
    ).prepare(particles)
    positions = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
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
            jnp.asarray([21], dtype=jnp.int64),
            body_ids[0:1],
            body_ids[1:2],
            jnp.asarray([[0.5, 0.0, 0.0]], dtype=jnp.float64),
        ),
        d6=D6JointSetPlan(
            jnp.asarray([22], dtype=jnp.int64),
            body_ids[1:2],
            body_ids[2:3],
            jnp.asarray([[1.5, 0.0, 0.0]], dtype=jnp.float64),
            translation_mask=(True, True, True),
            rotation_mode="spherical",
        ),
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([23], dtype=jnp.int64),
            body_ids[2:3],
            body_ids[3:4],
            jnp.asarray([[2.5, 0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64),
        ),
    ).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([21, 22, 23], dtype=jnp.int64),
        body_ids[:3],
        body_ids[1:],
        root_motion="free",
    ).prepare(graph, reference)
    assert articulation.nq != articulation.nv
    return body_ids, articulation


def _nontrivial_floating_configuration() -> Array:
    return jnp.concatenate(
        (
            jnp.asarray([0.15, -0.25, 0.4], dtype=jnp.float64),
            _quat_from_axis_angle(
                jnp.asarray([0.3, -0.5, 0.8], dtype=jnp.float64),
                jnp.asarray(0.45, dtype=jnp.float64),
            ),
            _quat_from_axis_angle(
                jnp.asarray([0.2, 0.7, -0.6], dtype=jnp.float64),
                jnp.asarray(0.55, dtype=jnp.float64),
            ),
            jnp.asarray([0.08, -0.05, 0.06], dtype=jnp.float64),
            _quat_from_axis_angle(
                jnp.asarray([-0.6, 0.4, 0.7], dtype=jnp.float64),
                jnp.asarray(0.5, dtype=jnp.float64),
            ),
            jnp.asarray([0.38], dtype=jnp.float64),
        )
    )


def _three_hinge_chain() -> tuple[Array, PreparedReducedArticulation]:
    body_ids = jnp.asarray([300, 301, 302, 303], dtype=jnp.int64)
    masses = jnp.asarray([4.0, 2.2, 1.5, 0.7], dtype=jnp.float64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids, masses, ambient_dimension=3
    ).prepare()
    inertias = jnp.stack(
        (
            jnp.diag(jnp.asarray([0.5, 0.5, 0.5], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.25, 0.35, 0.42], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.18, 0.22, 0.31], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.09, 0.12, 0.15], dtype=jnp.float64)),
        ),
        axis=0,
    )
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
            jnp.asarray([31, 32, 33], dtype=jnp.int64),
            body_ids[:3],
            body_ids[1:],
            jnp.asarray(
                [[0.5, 0.0, 0.0], [1.5, 0.0, 0.0], [2.5, 0.0, 0.0]], dtype=jnp.float64
            ),
            jnp.asarray(
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=jnp.float64
            ),
        )
    ).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        int(body_ids[0]),
        jnp.asarray([31, 32, 33], dtype=jnp.int64),
        body_ids[:3],
        body_ids[1:],
    ).prepare(graph, reference)
    return body_ids, articulation


def test_fixed_body_route_nq_neq_nv_general_articulation() -> None:
    """Verify FixedBodyRoute.length_jacobian_operator works exactly on nq != nv articulations."""

    body_ids, articulation = _floating_multidof_articulation()
    q = _nontrivial_floating_configuration()
    v = jnp.linspace(-0.6, 0.85, articulation.nv, dtype=jnp.float64)

    route_plan = FixedBodyRoutePlan(
        ("flexor", "extensor"),
        (0, 4, 7),
        (
            int(body_ids[0]),
            int(body_ids[1]),
            int(body_ids[2]),
            int(body_ids[3]),
            int(body_ids[0]),
            int(body_ids[2]),
            int(body_ids[3]),
        ),
    )
    local_pts = jnp.asarray(
        [
            [0.2, 0.18, 0.05],
            [0.0, 0.22, -0.08],
            [0.1, 0.16, 0.12],
            [-0.1, 0.2, -0.05],
            [0.15, -0.2, 0.08],
            [-0.05, -0.18, -0.1],
            [0.2, -0.15, 0.06],
        ],
        dtype=jnp.float64,
    )
    route = route_plan.prepare(articulation, local_pts)
    op = route.length_jacobian_operator(q)
    eval_res = route.evaluate(q, v)
    assert bool(jnp.all(eval_res.successful))

    # Compare operator.mv(v) against exact manifold directional derivative along configuration_velocity_map!
    q_dot = articulation.configuration_velocity_map(q, v)
    _, jvp_rates = jax.jvp(route.lengths, (q,), (q_dot,))
    assert jnp.allclose(op.mv(v), jvp_rates, atol=1.0e-12)
    assert jnp.allclose(eval_res.route_length_rates_m_per_s, jvp_rates, atol=1.0e-12)

    # Verify virtual power identity via tensile_force_pullback on nq != nv!
    tensions = jnp.asarray([85.0, 42.0], dtype=jnp.float64)
    load, evidence = route.tensile_force_pullback(q, v, tensions)
    assert load.shape == (articulation.nv,)
    assert bool(evidence.successful)
    assert jnp.allclose(
        evidence.power_residual_W, jnp.asarray(0.0, dtype=jnp.float64), atol=1.0e-11
    )
    assert jnp.allclose(load, -op.transpose_mv(tensions), atol=1.0e-12)


def test_fixed_tendon_exact_coupled_mass_and_active_limit_damping() -> None:
    """Verify FixedTendon exact coupled r_k = J M^-1 J^T (not 1/N) and active limit velocity damping."""

    _, articulation = _three_hinge_chain()
    q = jnp.asarray([0.45, -0.32, 0.55], dtype=jnp.float64)
    v = jnp.asarray([0.7, -0.5, 0.9], dtype=jnp.float64)
    dt = jnp.asarray(0.02, dtype=jnp.float64)

    # Two tendons with overlapping scalar joints.
    # Tendon 0: u_0 = 0.1 + 1.0*q0 - 0.5*q1 + 0.75*q2  (= 1.1225 > upper_limit 0.95 -> upper limit active!)
    # Tendon 1: u_1 = -0.05 + 0.6*q1 + 0.8*q2          (= 0.198 < lower_limit 0.25 -> lower limit active!)
    plan_damped = FixedTendonPlan(
        (0, 3, 5),
        jnp.asarray([31, 32, 33, 32, 33], dtype=jnp.int64),
        jnp.asarray([1.0, -0.5, 0.75, 0.6, 0.8], dtype=jnp.float64),
        tendon_names=("t0", "t1"),
        offset=jnp.asarray([0.1, -0.05], dtype=jnp.float64),
        rest_length=jnp.asarray([0.5, 0.3], dtype=jnp.float64),
        lower_limit=jnp.asarray([-0.2, 0.25], dtype=jnp.float64),
        upper_limit=jnp.asarray([0.95, 1.5], dtype=jnp.float64),
        stiffness=jnp.asarray([120.0, 80.0], dtype=jnp.float64),
        damping=jnp.asarray([6.0, 4.0], dtype=jnp.float64),
        limit_stiffness=jnp.asarray([500.0, jnp.inf], dtype=jnp.float64),
        limit_damping=jnp.asarray([25.0, 0.0], dtype=jnp.float64),
    )
    plan_undamped_limit = FixedTendonPlan(
        (0, 3, 5),
        jnp.asarray([31, 32, 33, 32, 33], dtype=jnp.int64),
        jnp.asarray([1.0, -0.5, 0.75, 0.6, 0.8], dtype=jnp.float64),
        tendon_names=("t0", "t1"),
        offset=jnp.asarray([0.1, -0.05], dtype=jnp.float64),
        rest_length=jnp.asarray([0.5, 0.3], dtype=jnp.float64),
        lower_limit=jnp.asarray([-0.2, 0.25], dtype=jnp.float64),
        upper_limit=jnp.asarray([0.95, 1.5], dtype=jnp.float64),
        stiffness=jnp.asarray([120.0, 80.0], dtype=jnp.float64),
        damping=jnp.asarray([6.0, 4.0], dtype=jnp.float64),
        limit_stiffness=jnp.asarray([500.0, jnp.inf], dtype=jnp.float64),
        limit_damping=jnp.asarray([0.0, 0.0], dtype=jnp.float64),
    )

    prep_damped = plan_damped.prepare(articulation)
    prep_undamped = plan_undamped_limit.prepare(articulation)
    dense_mass = prepare_articulated_mass(articulation, q)
    sparse_mass = prepare_sparse_articulated_mass(articulation, q)

    # Check exact lengths, rates, and forces.
    u = prep_damped.lengths(q)
    u_dot = prep_damped.length_rates(v)
    j_mat = prep_damped.jacobian(jnp.float64)
    assert jnp.allclose(u, jnp.asarray([1.1225, 0.198], dtype=jnp.float64), atol=1.0e-14)
    assert jnp.allclose(u_dot, j_mat @ v, atol=1.0e-14)

    # Exact coupled effective inverse mass r_k = (J M^-1 J^T)_{kk} via MassWhitenedRows!
    m_inv = _dense_inverse_mass(articulation, dense_mass, q)
    r_exact = jnp.diag(j_mat @ m_inv @ j_mat.T)
    r_sparse, ok_s = prep_damped.effective_inverse_mass(sparse_mass)
    r_dense, ok_d = prep_damped.effective_inverse_mass(
        dense_mass, articulation=articulation, configuration=q
    )
    assert bool(ok_s) and bool(ok_d)
    assert jnp.allclose(r_sparse, r_exact, atol=1.0e-12)
    assert jnp.allclose(r_dense, r_exact, atol=1.0e-12)
    # Confirm exact coupled r_k differs substantially from naive 1/N approximation!
    naive_one_over_n = jnp.asarray([1.0 / 3.0, 1.0 / 2.0], dtype=jnp.float64)
    assert float(jnp.max(jnp.abs(r_exact - naive_one_over_n))) > 5.0e-2

    # Check canonical TendonConstraintRows for both sparse and dense mass paths.
    rows_damped = prep_damped.constraint_rows(q, v, dt, sparse_mass)
    rows_damped_dense = prep_damped.constraint_rows(
        q, v, dt, dense_mass, articulation=articulation
    )
    rows_undamped = prep_undamped.constraint_rows(q, v, dt, sparse_mass)
    assert bool(rows_damped.successful) and bool(rows_damped.finite)
    assert jnp.allclose(
        rows_damped.effective_inverse_mass,
        rows_damped_dense.effective_inverse_mass,
        atol=1.0e-12,
    )

    # Tendon 0 upper limit (row index 1) has finite limit_stiffness=500, limit_damping=25!
    # Check active limit damping changes BOTH compliance and free_bias exactly per backward Euler!
    h = float(dt)
    expected_c_damped = 1.0 / (h * (h * 500.0 + 25.0))
    expected_c_undamped = 1.0 / (h * (h * 500.0))
    assert bool(rows_damped.limit_active[1])
    assert jnp.allclose(
        rows_damped.limit_compliance[1],
        jnp.asarray(expected_c_damped, dtype=jnp.float64),
        atol=1.0e-13,
    )
    assert jnp.allclose(
        rows_undamped.limit_compliance[1],
        jnp.asarray(expected_c_undamped, dtype=jnp.float64),
        atol=1.0e-13,
    )
    assert float(rows_damped.limit_compliance[1]) < float(
        rows_undamped.limit_compliance[1]
    )
    gap_0_upper = 0.95 - 1.1225
    expected_bias_damped = (500.0 / (h * 500.0 + 25.0)) * gap_0_upper
    assert jnp.allclose(
        rows_damped.limit_free_bias[1],
        jnp.asarray(expected_bias_damped, dtype=jnp.float64),
        atol=1.0e-13,
    )
    # Tendon 1 lower limit (row index 2) is HARD (limit_stiffness = inf): compliance == 0, bias == gap / h!
    assert bool(rows_damped.limit_active[2])
    assert jnp.allclose(
        rows_damped.limit_compliance[2], jnp.asarray(0.0, dtype=jnp.float64), atol=1.0e-14
    )
    assert jnp.allclose(
        rows_damped.limit_free_bias[2],
        jnp.asarray((0.198 - 0.25) / h, dtype=jnp.float64),
        atol=1.0e-13,
    )
    # Bilateral spring rows match backward Euler: c = 1 / (h*(h*k + d)), b = (k/(h*k + d))*(u - u_rest).
    for idx, (k_s, d_s, u_val, u_rest) in enumerate(
        [(120.0, 6.0, 1.1225, 0.5), (80.0, 4.0, 0.198, 0.3)]
    ):
        assert jnp.allclose(
            rows_damped.spring_compliance[idx],
            jnp.asarray(1.0 / (h * (h * k_s + d_s)), dtype=jnp.float64),
            atol=1.0e-13,
        )
        assert jnp.allclose(
            rows_damped.spring_free_bias[idx],
            jnp.asarray((k_s / (h * k_s + d_s)) * (u_val - u_rest), dtype=jnp.float64),
            atol=1.0e-13,
        )


def test_spatial_tendon_pulley_forces_and_exact_nq_neq_nv_jacobian() -> None:
    """Verify SpatialTendon exact manifold J_L(q) on nq != nv, intermediate pulley forces, and Newton's 3rd law."""

    body_ids, articulation = _floating_multidof_articulation()
    q = _nontrivial_floating_configuration()
    v = jnp.linspace(-0.5, 0.75, articulation.nv, dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)

    # 4-point tendon passing over TWO intermediate pulley bodies (body 1 and body 2).
    route_plan = FixedBodyRoutePlan(
        ("multi_link_flexor",),
        (0, 4),
        (
            int(body_ids[0]),
            int(body_ids[1]),
            int(body_ids[2]),
            int(body_ids[3]),
        ),
    )
    local_pts = jnp.asarray(
        [
            [0.2, 0.25, 0.05],
            [0.0, 0.35, -0.1],
            [0.05, 0.12, 0.18],
            [-0.1, 0.28, -0.06],
        ],
        dtype=jnp.float64,
    )
    spatial_plan = SpatialTendonPlan(
        route_plan,
        rest_length=2.2,
        lower_limit=1.0,
        upper_limit=3.0,
        stiffness=150.0,
        damping=8.0,
        limit_stiffness=800.0,
        limit_damping=20.0,
        tensile_only=True,
    )
    spatial = spatial_plan.prepare(articulation, local_pts)

    # Exact manifold Jacobian J_L(q) in R^{T x nv} matches jax.jvp along configuration_velocity_map!
    j_l = jax.jit(lambda q_in: spatial.length_jacobian(q_in))(q)
    assert j_l.shape == (1, articulation.nv)
    q_dot = articulation.configuration_velocity_map(q, v)
    _, jvp_rate = jax.jvp(spatial.lengths, (q,), (q_dot,))
    assert jnp.allclose(j_l @ v, jvp_rate, atol=1.0e-11)
    assert jnp.allclose(spatial.length_rates(q, v), jvp_rate, atol=1.0e-11)

    # Exact -J_L^T T pullback forces and virtual power conservation.
    tension = jnp.asarray([95.0], dtype=jnp.float64)
    tau = spatial.pullback_forces(q, tension)
    assert jnp.allclose(tau, -(j_l.T @ tension), atol=1.0e-12)
    assert jnp.allclose(jnp.dot(tau, v), -jnp.dot(tension, jvp_rate), atol=1.0e-11)

    # Intermediate pulley wrenches on ALL links + exact Newton's 3rd law!
    wrenches = spatial.body_wrenches(q, tension)
    assert wrenches.shape == (4, 6)
    # Intermediate pulley links (body 1 and body 2) MUST receive strictly nonzero forces!
    assert float(jnp.linalg.norm(wrenches[1, :3])) > 1.0
    assert float(jnp.linalg.norm(wrenches[2, :3])) > 1.0
    # Newton's 3rd law: sum of world forces == 0 AND sum of world origin torques == 0!
    kin = articulation.forward_kinematics(q, jnp.zeros_like(v))
    forces = wrenches[:, :3]
    torques_com = wrenches[:, 3:]
    total_force = jnp.sum(forces, axis=0)
    total_origin_torque = jnp.sum(
        torques_com + jnp.cross(kin.bodies.position, forces), axis=0
    )
    assert jnp.allclose(total_force, jnp.zeros((3,), dtype=jnp.float64), atol=1.0e-11)
    assert jnp.allclose(
        total_origin_torque, jnp.zeros((3,), dtype=jnp.float64), atol=1.0e-11
    )

    # Canonical TendonConstraintRows with exact coupled effective inverse mass!
    dense_mass = prepare_articulated_mass(articulation, q)
    sparse_mass = prepare_sparse_articulated_mass(articulation, q)
    rows_s = spatial.constraint_rows(q, v, dt, sparse_mass)
    rows_d = spatial.constraint_rows(q, v, dt, dense_mass)
    assert bool(rows_s.successful) and bool(rows_s.finite)
    r_exact = jnp.diag(j_l @ _dense_inverse_mass(articulation, dense_mass, q) @ j_l.T)
    assert jnp.allclose(rows_s.effective_inverse_mass, r_exact, atol=1.0e-12)
    assert jnp.allclose(rows_d.effective_inverse_mass, r_exact, atol=1.0e-12)
    # Tensile-only spring impulse upper bound is 0 (cannot push!).
    assert jnp.allclose(
        rows_s.spring_impulse_upper, jnp.zeros((1,), dtype=jnp.float64), atol=1.0e-14
    )
    assert bool(jnp.all(jnp.isneginf(rows_s.spring_impulse_lower)))


def test_spatial_tendon_sphere_and_helical_cylinder_wraps() -> None:
    """Verify exact sphere & 3D helical cylinder wrap lengths, manifold Jacobians, and Newton's 3rd law."""

    body_ids, articulation = _floating_multidof_articulation()
    q = _nontrivial_floating_configuration()
    v = jnp.linspace(-0.45, 0.65, articulation.nv, dtype=jnp.float64)

    # Two routes:
    # Route 0 (segment 0): body 0 -> body 2 wrapping around a SPHERE attached to intermediate body 1!
    # Route 1 (segment 1): body 1 -> body 3 wrapping around a 3D HELICAL CYLINDER attached to body 2!
    route_plan = FixedBodyRoutePlan(
        ("sphere_wrap_tendon", "cylinder_wrap_tendon"),
        (0, 2, 4),
        (
            int(body_ids[0]),
            int(body_ids[2]),
            int(body_ids[1]),
            int(body_ids[3]),
        ),
    )
    local_pts = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.45],  # axial offset for 3D helix!
            [0.0, 0.0, -0.45],  # opposite axial offset for 3D helix!
        ],
        dtype=jnp.float64,
    )
    wraps = TendonWrapPlan(
        (0, 1),
        (int(body_ids[1]), int(body_ids[2])),
        ("sphere", "cylinder"),
        jnp.asarray([[0.0, 0.05, 0.0], [0.0, 0.04, 0.0]], dtype=jnp.float64),
        jnp.asarray([0.38, 0.35], dtype=jnp.float64),
        local_axes=jnp.asarray([[0.0, 0.0, 1.0], [0.15, 0.2, 0.968]], dtype=jnp.float64),
    )
    spatial = SpatialTendonPlan(
        route_plan, wraps=wraps, stiffness=100.0, damping=5.0
    ).prepare(articulation, local_pts)

    lengths = jax.jit(lambda q_in: spatial.lengths(q_in))(q)
    assert lengths.shape == (2,)
    assert bool(jnp.all(jnp.isfinite(lengths)))

    # Independent closed-form geometric oracle for BOTH sphere wrap AND 3D helical cylinder wrap!
    kin = articulation.forward_kinematics(q, jnp.zeros_like(v))
    pos = kin.bodies.position
    rot = quaternion_rotation_matrix(kin.bodies.orientation)
    p0 = pos[0] + rot[0] @ local_pts[0]
    p2 = pos[2] + rot[2] @ local_pts[1]
    c_sph = pos[1] + rot[1] @ jnp.asarray([0.0, 0.05, 0.0], dtype=jnp.float64)
    r_sph = 0.38
    da_s = float(jnp.linalg.norm(p0 - c_sph))
    db_s = float(jnp.linalg.norm(p2 - c_sph))
    assert da_s > r_sph and db_s > r_sph
    cos_th_s = float(jnp.dot(p0 - c_sph, p2 - c_sph) / (da_s * db_s))
    phi_s = math.acos(cos_th_s) - math.acos(r_sph / da_s) - math.acos(r_sph / db_s)
    assert phi_s > 0.0  # confirm genuine wrapping occurs!
    expected_sph_len = (
        math.sqrt(da_s * da_s - r_sph * r_sph)
        + math.sqrt(db_s * db_s - r_sph * r_sph)
        + r_sph * phi_s
    )
    assert jnp.allclose(
        lengths[0], jnp.asarray(expected_sph_len, dtype=jnp.float64), atol=1.0e-12
    )
    # Wrapped length must strictly exceed straight-line distance!
    assert float(lengths[0]) > float(jnp.linalg.norm(p2 - p0)) + 1.0e-3

    # Independent 3D helical cylinder geodesic oracle!
    p1 = pos[1] + rot[1] @ local_pts[2]
    p3 = pos[3] + rot[3] @ local_pts[3]
    c_cyl = pos[2] + rot[2] @ jnp.asarray([0.0, 0.04, 0.0], dtype=jnp.float64)
    axis_loc = jnp.asarray([0.15, 0.2, 0.968], dtype=jnp.float64)
    axis_w = rot[2] @ (axis_loc / jnp.linalg.norm(axis_loc))
    r_cyl = 0.35
    ra_v = (p1 - c_cyl) - jnp.dot(p1 - c_cyl, axis_w) * axis_w
    rb_v = (p3 - c_cyl) - jnp.dot(p3 - c_cyl, axis_w) * axis_w
    ra = float(jnp.linalg.norm(ra_v))
    rb = float(jnp.linalg.norm(rb_v))
    assert ra > r_cyl and rb > r_cyl
    cos_th_c = float(jnp.dot(ra_v, rb_v) / (ra * rb))
    phi_c = math.acos(cos_th_c) - math.acos(r_cyl / ra) - math.acos(r_cyl / rb)
    assert phi_c > 0.0  # confirm genuine cylinder wrapping occurs!
    l_perp = (
        math.sqrt(ra * ra - r_cyl * r_cyl)
        + math.sqrt(rb * rb - r_cyl * r_cyl)
        + r_cyl * phi_c
    )
    dz = float(jnp.dot(p3 - p1, axis_w))
    assert abs(dz) > 0.1  # confirm genuine 3D helix (nonplanar)!
    expected_cyl_len = math.hypot(l_perp, dz)
    assert jnp.allclose(
        lengths[1], jnp.asarray(expected_cyl_len, dtype=jnp.float64), atol=1.0e-12
    )

    # Exact manifold Jacobian J_L(q) for BOTH sphere & rotating 3D cylinder obstacles!
    j_l = spatial.length_jacobian(q)
    q_dot = articulation.configuration_velocity_map(q, v)
    _, jvp_rate = jax.jvp(spatial.lengths, (q,), (q_dot,))
    assert jnp.allclose(j_l @ v, jvp_rate, atol=1.0e-10)

    # Exact obstacle reaction wrenches + Newton's 3rd law across anchors & wrap bodies!
    tensions = jnp.asarray([60.0, 45.0], dtype=jnp.float64)
    wrenches = spatial.body_wrenches(q, tensions)
    # Wrap-obstacle bodies (body 1 for sphere, body 2 for cylinder) receive strictly nonzero reaction wrenches!
    assert float(jnp.linalg.norm(wrenches[1, :3])) > 1.0
    assert float(jnp.linalg.norm(wrenches[2, :3])) > 1.0
    forces = wrenches[:, :3]
    torques_com = wrenches[:, 3:]
    assert jnp.allclose(
        jnp.sum(forces, axis=0), jnp.zeros((3,), dtype=jnp.float64), atol=1.0e-11
    )
    assert jnp.allclose(
        jnp.sum(torques_com + jnp.cross(pos, forces), axis=0),
        jnp.zeros((3,), dtype=jnp.float64),
        atol=1.0e-11,
    )
    # Virtual power conservation!
    tau = spatial.pullback_forces(q, tensions)
    assert jnp.allclose(jnp.dot(tau, v), -jnp.dot(tensions, jvp_rate), atol=1.0e-10)

    # Side-disambiguated wrap: force tendon 0 onto the +y side (opposite side from segment midpoint).
    wraps_side = TendonWrapPlan(
        (0, 1),
        (int(body_ids[1]), int(body_ids[2])),
        ("sphere", "cylinder"),
        jnp.asarray([[0.0, 0.05, 0.0], [0.0, 0.04, 0.0]], dtype=jnp.float64),
        jnp.asarray([0.38, 0.35], dtype=jnp.float64),
        local_axes=jnp.asarray([[0.0, 0.0, 1.0], [0.15, 0.2, 0.968]], dtype=jnp.float64),
        side_directions=jnp.asarray(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float64
        ),
    )
    spatial_side = SpatialTendonPlan(route_plan, wraps=wraps_side).prepare(
        articulation, local_pts
    )
    side_lengths = spatial_side.lengths(q)
    phi_long = (
        (2.0 * math.pi - math.acos(cos_th_s))
        - math.acos(r_sph / da_s)
        - math.acos(r_sph / db_s)
    )
    expected_long = (
        math.sqrt(da_s * da_s - r_sph * r_sph)
        + math.sqrt(db_s * db_s - r_sph * r_sph)
        + r_sph * phi_long
    )
    assert jnp.allclose(
        side_lengths[0], jnp.asarray(expected_long, dtype=jnp.float64), atol=1.0e-12
    )
    j_l_side = spatial_side.length_jacobian(q)
    _, jvp_side = jax.jvp(spatial_side.lengths, (q,), (q_dot,))
    assert jnp.allclose(j_l_side @ v, jvp_side, atol=1.0e-10)

    # Non-wrapping clearance regime: move obstacles far away so straight line clears both.
    wraps_clear = TendonWrapPlan(
        (0, 1),
        (int(body_ids[1]), int(body_ids[2])),
        ("sphere", "cylinder"),
        jnp.asarray([[0.0, 5.0, 0.0], [0.0, -5.0, 0.0]], dtype=jnp.float64),
        jnp.asarray([0.2, 0.2], dtype=jnp.float64),
    )
    spatial_clear = SpatialTendonPlan(route_plan, wraps=wraps_clear).prepare(
        articulation, local_pts
    )
    clear_lengths = spatial_clear.lengths(q)
    assert jnp.allclose(clear_lengths[0], jnp.linalg.norm(p2 - p0), atol=1.0e-13)
    assert jnp.allclose(clear_lengths[1], jnp.linalg.norm(p3 - p1), atol=1.0e-13)
    # Gradient w.r.t. q is finite in both wrapped and cleared regimes!
    grad_wrapped = jax.grad(lambda q_in: jnp.sum(spatial.lengths(q_in)))(q)
    grad_clear = jax.grad(lambda q_in: jnp.sum(spatial_clear.lengths(q_in)))(q)
    assert bool(jnp.all(jnp.isfinite(grad_wrapped)))
    assert bool(jnp.all(jnp.isfinite(grad_clear)))


def test_spatial_tendon_prepared_id_includes_local_positions() -> None:
    """Changing local_positions_m must produce a distinct PreparedSpatialTendon.prepared_id."""

    body_ids, articulation = _floating_multidof_articulation()
    route_plan = FixedBodyRoutePlan(
        ("finger_tendon",),
        (0, 2),
        (int(body_ids[0]), int(body_ids[2])),
    )
    plan = SpatialTendonPlan(route_plan, stiffness=50.0, damping=2.0)
    pts_a = jnp.asarray([[0.0, 0.05, 0.0], [0.0, 0.05, 0.0]], dtype=jnp.float64)
    pts_b = jnp.asarray([[0.0, 0.12, 0.0], [0.0, 0.05, 0.0]], dtype=jnp.float64)
    prep_a1 = plan.prepare(articulation, pts_a)
    prep_a2 = plan.prepare(articulation, pts_a)
    prep_b = plan.prepare(articulation, pts_b)
    assert prep_a1.prepared_id == prep_a2.prepared_id
    assert prep_a1.prepared_id != prep_b.prepared_id


def test_fixed_tendon_constraint_rows_rejects_stale_sparse_mass() -> None:
    """PreparedFixedTendon.constraint_rows must enforce sparse_mass.is_current(q)."""

    _, articulation = _floating_multidof_articulation()
    hinge_joint_id = int(articulation.joint_ids[-1])
    plan = FixedTendonPlan(
        (0, 1),
        jnp.asarray([hinge_joint_id], dtype=jnp.int64),
        jnp.asarray([1.5], dtype=jnp.float64),
        stiffness=jnp.asarray([40.0], dtype=jnp.float64),
        damping=jnp.asarray([2.0], dtype=jnp.float64),
    )
    prepared = plan.prepare(articulation)
    q_factor = _nontrivial_floating_configuration()
    q_stale = q_factor.at[-1].add(jnp.asarray(0.4, dtype=jnp.float64))
    v = jnp.zeros((articulation.nv,), dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    sparse_mass = prepare_sparse_articulated_mass(articulation, q_factor)

    rows_fresh = prepared.constraint_rows(q_factor, v, dt, sparse_mass)
    rows_stale = prepared.constraint_rows(q_stale, v, dt, sparse_mass)
    assert bool(rows_fresh.successful)
    assert not bool(rows_stale.successful)


def test_spatial_tendon_and_fixed_route_float32_far_origin_duality() -> None:
    """Verify float32 1e5 m forward/transpose duality for spatial tendons and fixed body routes."""

    offset = 1.0e5
    body_ids = jnp.asarray([10, 11, 12], dtype=jnp.int64)
    particles = phx.discretization.ParticleSetPlan(
        body_ids,
        jnp.asarray([5.0, 2.0, 1.5], dtype=jnp.float32),
        ambient_dimension=3,
    ).prepare()
    inertias = jnp.broadcast_to(
        jnp.diag(jnp.asarray([0.1, 0.12, 0.08], dtype=jnp.float32)), (3, 3, 3)
    )
    bodies = phx.discretization.RigidBodySetPlan(
        jnp.asarray([1, 2, 3], dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([True, False, False], dtype=jnp.bool_),
    ).prepare(particles)
    ref = phx.discretization.RigidBodyKinematics(
        position=jnp.asarray(
            [
                [offset, 0.0, 0.0],
                [offset + 0.5, 0.0, 0.0],
                [offset + 1.0, 0.0, 0.0],
            ],
            dtype=jnp.float32,
        ),
        velocity=jnp.zeros((3, 3), dtype=jnp.float32),
        orientation=jnp.broadcast_to(
            jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (3, 4)
        ),
        angular_velocity=jnp.zeros((3, 3), dtype=jnp.float32),
    )
    graph = phx.discretization.RigidJointGraphPlan(
        hinge=phx.discretization.HingeJointSetPlan(
            jnp.asarray([100], dtype=jnp.int64),
            jnp.asarray([10], dtype=jnp.int64),
            jnp.asarray([11], dtype=jnp.int64),
            jnp.asarray([[offset + 0.25, 0.0, 0.0]], dtype=jnp.float32),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float32),
        ),
        prismatic=phx.discretization.PrismaticJointSetPlan(
            jnp.asarray([101], dtype=jnp.int64),
            jnp.asarray([11], dtype=jnp.int64),
            jnp.asarray([12], dtype=jnp.int64),
            jnp.asarray([[offset + 0.75, 0.0, 0.0]], dtype=jnp.float32),
            jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float32),
        ),
    ).prepare(bodies, ref)
    art = ReducedArticulationPlan(
        10,
        jnp.asarray([100, 101], dtype=jnp.int64),
        jnp.asarray([10, 11], dtype=jnp.int64),
        jnp.asarray([11, 12], dtype=jnp.int64),
        root_motion="fixed",
    ).prepare(graph, ref)
    route_plan = FixedBodyRoutePlan(("tendon_far",), (0, 3), (10, 11, 12))
    local_pts = jnp.asarray(
        [[0.0, 0.1, 0.0], [0.0, 0.12, 0.0], [0.1, 0.08, 0.0]], dtype=jnp.float32
    )
    q = jnp.asarray([0.45, 0.2], dtype=jnp.float32)
    v = jnp.asarray([1.3, -0.7], dtype=jnp.float32)
    lam = jnp.asarray([2.5], dtype=jnp.float32)

    spatial = SpatialTendonPlan(route_plan, stiffness=50.0).prepare(art, local_pts)
    op_spatial = spatial.length_jacobian_operator(q)
    lhs_s = float(jnp.dot(op_spatial.mv(v), lam))
    rhs_s = float(jnp.dot(v, op_spatial.transpose_mv(lam)))
    assert abs(lhs_s - rhs_s) <= 1.0e-5 * max(1.0, abs(lhs_s))

    fixed_route = route_plan.prepare(art, local_pts)
    op_route = fixed_route.length_jacobian_operator(q)
    lhs_r = float(jnp.dot(op_route.mv(v), lam))
    rhs_r = float(jnp.dot(v, op_route.transpose_mv(lam)))
    assert abs(lhs_r - rhs_r) <= 1.0e-5 * max(1.0, abs(lhs_r))
