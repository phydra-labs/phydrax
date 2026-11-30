#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.applications.contact._articulated import build_delassus_operator
from phydrax.applications.contact._cone import (
    ContactBlockIdentity,
    ContactBlockLaw,
    ContactBlockLayout,
    ContactCertificatePolicy,
    ContactConeProgram,
)
from phydrax.applications.contact._cone_pgs import solve_contact_pgs
from phydrax.discretization.particle._articulated_bilateral import (
    BilateralSchurPolicy,
    ConstrainedArticulatedInverseMassOperator,
    prepare_bilateral_constraints,
    recover_bilateral_impulses,
)
from phydrax.discretization.particle._articulated_mass import prepare_articulated_mass
from phydrax.discretization.particle._articulated_sparse_mass import (
    prepare_sparse_articulated_mass,
)
from phydrax.discretization.particle._core import ParticleSetPlan
from phydrax.discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
)
from phydrax.discretization.particle._reduced_dynamics import reduced_mass_matrix
from phydrax.discretization.particle._rigid_body import RigidBodySetPlan
from phydrax.discretization.particle._rigid_joints import (
    BallJointSetPlan,
    DistanceJointSetPlan,
    HingeJointSetPlan,
    MimicJointCouplingPlan,
    PreparedRigidJointGraph,
    RigidJointGraphPlan,
)
from phydrax.linalg import ArraySpace, FunctionLinearOperator


def _inertia_tensor(a: float, b: float, c: float, d: float = 0.0) -> np.ndarray:
    return np.asarray([[a, d, 0.0], [d, b, 0.5 * d], [0.0, 0.5 * d, c]], dtype=np.float64)


def _four_bar_loop() -> tuple[PreparedReducedArticulation, PreparedRigidJointGraph]:
    """Spatial 4-bar linkage: 3 tree hinges + 1 closing ball/distance loop joint.

    Bodies: ground 10 (fixed), crank 11, coupler 12, rocker 13.
    Tree edges: hinge 1 (10->11), hinge 2 (11->12), hinge 3 (10->13).
    Loop closure: distance joint 4 connecting coupler 12 to rocker 13.
    """

    body_ids = jnp.asarray([10, 11, 12, 13], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids,
        jnp.asarray([1.0, 1.2, 1.5, 1.1], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    inertias = np.stack(
        [
            _inertia_tensor(0.2, 0.2, 0.2),
            _inertia_tensor(0.1, 0.12, 0.14, 0.01),
            _inertia_tensor(0.15, 0.09, 0.18, -0.01),
            _inertia_tensor(0.11, 0.13, 0.16, 0.005),
        ]
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((4,), dtype=jnp.int32),
        jnp.asarray(inertias),
        fixed_mask=jnp.asarray([True, False, False, False]),
    ).prepare(particles)
    positions = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 1.0, 0.0], [1.0, 0.5, 0.0]],
        dtype=jnp.float64,
    )
    reference = bodies.kinematics(
        positions,
        jnp.zeros((4, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (4, 4)),
        jnp.zeros((4, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        hinge=HingeJointSetPlan(
            jnp.asarray([1, 2, 3], dtype=jnp.int64),
            jnp.asarray([10, 11, 10], dtype=jnp.int64),
            jnp.asarray([11, 12, 13], dtype=jnp.int64),
            jnp.asarray(
                [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                dtype=jnp.float64,
            ),
            jnp.asarray(
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                dtype=jnp.float64,
            ),
        ),
        distance=DistanceJointSetPlan(
            jnp.asarray([4], dtype=jnp.int64),
            jnp.asarray([12], dtype=jnp.int64),
            jnp.asarray([13], dtype=jnp.int64),
            jnp.asarray([[0.7, 1.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[1.0, 0.9, 0.0]], dtype=jnp.float64),
        ),
    ).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        10,
        jnp.asarray([1, 2, 3], dtype=jnp.int64),
        jnp.asarray([10, 11, 10], dtype=jnp.int64),
        jnp.asarray([11, 12, 13], dtype=jnp.int64),
        loop_joint_ids=(4,),
    ).prepare(graph, reference)
    return articulation, graph


def _redundant_ball_loop() -> tuple[PreparedReducedArticulation, PreparedRigidJointGraph]:
    """Planar 4-bar closed by a 3D ball joint whose z-row is identically zero -> rank-deficient."""

    body_ids = jnp.asarray([10, 11, 12, 13], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids,
        jnp.asarray([1.0, 1.2, 1.5, 1.1], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    inertias = np.stack([_inertia_tensor(0.1, 0.12, 0.15) for _ in range(4)])
    bodies = RigidBodySetPlan(
        jnp.zeros((4,), dtype=jnp.int32),
        jnp.asarray(inertias),
        fixed_mask=jnp.asarray([True, False, False, False]),
    ).prepare(particles)
    positions = jnp.asarray(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 1.0, 0.0], [1.0, 0.5, 0.0]],
        dtype=jnp.float64,
    )
    reference = bodies.kinematics(
        positions,
        jnp.zeros((4, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (4, 4)),
        jnp.zeros((4, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        hinge=HingeJointSetPlan(
            jnp.asarray([1, 2, 3], dtype=jnp.int64),
            jnp.asarray([10, 11, 10], dtype=jnp.int64),
            jnp.asarray([11, 12, 13], dtype=jnp.int64),
            jnp.asarray(
                [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                dtype=jnp.float64,
            ),
            jnp.asarray(
                [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
                dtype=jnp.float64,
            ),
        ),
        ball=BallJointSetPlan(
            jnp.asarray([4], dtype=jnp.int64),
            jnp.asarray([12], dtype=jnp.int64),
            jnp.asarray([13], dtype=jnp.int64),
            jnp.asarray([[1.0, 1.0, 0.0]], dtype=jnp.float64),
        ),
    ).prepare(bodies, reference)
    articulation = ReducedArticulationPlan(
        10,
        jnp.asarray([1, 2, 3], dtype=jnp.int64),
        jnp.asarray([10, 11, 10], dtype=jnp.int64),
        jnp.asarray([11, 12, 13], dtype=jnp.int64),
        loop_joint_ids=(4,),
    ).prepare(graph, reference)
    return articulation, graph


def _kkt_saddle_inverse(H: Array, J_B: Array, R: Array) -> Array:
    """Independent full KKT saddle matrix inverse ``[[H, J_B^T], [J_B, -diag(R)]]^{-1}``."""

    kkt = jnp.block([[H, J_B.T], [J_B, -jnp.diag(R)]])
    return jnp.linalg.inv(kkt)


@pytest.mark.strict_jax
def test_four_bar_loop_and_mimic_match_full_kkt_saddle_inverse() -> None:
    articulation, graph = _four_bar_loop()
    q = jnp.asarray([0.12, -0.08, 0.15], dtype=jnp.float64)
    v = jnp.asarray([0.3, -0.2, 0.1], dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    diag = jnp.asarray([0.05, 0.02, 0.04], dtype=jnp.float64)

    # Parallel mimic coupling q_3 = -q_1 (joint 3 follows joint 1 with mult = -1.0).
    mimics = MimicJointCouplingPlan(
        jnp.asarray([3], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([-1.0], dtype=jnp.float64),
    )

    mass_aba = prepare_articulated_mass(articulation, q, diagonal_augmentation=diag)
    mass_sparse = prepare_sparse_articulated_mass(
        articulation, q, diagonal_augmentation=diag
    )
    H = reduced_mass_matrix(articulation, q, diagonal_augmentation=diag).matrix

    policy = BilateralSchurPolicy(baumgarte_stiffness=0.2)
    bilateral_aba = prepare_bilateral_constraints(
        articulation, mass_aba, q, v, dt, loop_graph=graph, mimics=mimics, policy=policy
    )
    bilateral_sparse = prepare_bilateral_constraints(
        articulation,
        mass_sparse,
        q,
        v,
        dt,
        loop_graph=graph,
        mimics=mimics,
        policy=policy,
    )

    assert bilateral_aba.successful and bilateral_sparse.successful
    assert bilateral_aba.row_count == 2
    assert not bilateral_aba.evidence.rank_deficient
    assert not bilateral_aba.evidence.regularization_applied

    # Compare ConstrainedArticulatedInverseMassOperator with full KKT saddle inverse!
    op_aba = bilateral_aba.constrained_inverse_mass_operator
    op_sparse = bilateral_sparse.constrained_inverse_mass_operator
    assert isinstance(op_aba, ConstrainedArticulatedInverseMassOperator)
    nv = articulation.nv
    M_c_inv_aba = jnp.stack(
        [op_aba.mv(jnp.eye(nv, dtype=jnp.float64)[i]) for i in range(nv)], axis=1
    )
    M_c_inv_sparse = jnp.stack(
        [op_sparse.mv(jnp.eye(nv, dtype=jnp.float64)[i]) for i in range(nv)], axis=1
    )
    kkt_inv = _kkt_saddle_inverse(H, bilateral_aba.jacobian, bilateral_aba.regularization)
    assert jnp.allclose(M_c_inv_aba, kkt_inv[:nv, :nv], rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(M_c_inv_sparse, kkt_inv[:nv, :nv], rtol=1.0e-12, atol=1.0e-12)

    # Check exact impulse recovery against direct KKT saddle solve!
    v_free = jnp.asarray([0.4, -0.35, 0.25], dtype=jnp.float64)
    tau_ext = jnp.asarray([0.7, -0.5, 0.9], dtype=jnp.float64)
    rec = recover_bilateral_impulses(bilateral_aba, v_free, tau_ext)
    rec_sparse = recover_bilateral_impulses(bilateral_sparse, v_free, tau_ext)
    assert rec.successful and rec_sparse.successful
    assert rec.constraint_residual < 1.0e-12
    assert jnp.allclose(rec.impulses, rec_sparse.impulses, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(
        rec.post_velocity, rec_sparse.post_velocity, rtol=1.0e-12, atol=1.0e-12
    )

    kkt_rhs = jnp.concatenate(
        (tau_ext, -(bilateral_aba.bias + bilateral_aba.jacobian @ v_free))
    )
    kkt_sol = kkt_inv @ kkt_rhs
    expected_dv = kkt_sol[:nv]
    expected_lambda = -kkt_sol[nv:]
    assert jnp.allclose(
        rec.post_velocity, v_free + expected_dv, rtol=1.0e-12, atol=1.0e-12
    )
    assert jnp.allclose(rec.impulses, expected_lambda, rtol=1.0e-12, atol=1.0e-12)

    # Zero-Baumgarte zero-regularization check: workless ideal bilateral constraint!
    ideal = prepare_bilateral_constraints(
        articulation, mass_aba, q, v, dt, loop_graph=graph, mimics=mimics
    )
    rec_ideal = recover_bilateral_impulses(ideal, v_free, tau_ext)
    assert rec_ideal.successful
    assert rec_ideal.constraint_residual < 1.0e-12
    assert jnp.abs(rec_ideal.bilateral_work) < 1.0e-12


@pytest.mark.strict_jax
def test_redundant_rank_deficient_loop_refuses_unregularized_and_succeeds_regularized() -> (
    None
):
    articulation, graph = _redundant_ball_loop()
    q = jnp.asarray([0.05, -0.05, 0.05], dtype=jnp.float64)
    v = jnp.asarray([0.1, -0.1, 0.1], dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    mass = prepare_articulated_mass(articulation, q)

    # Unregularized: z-row of planar 4-bar ball closure is identically zero -> rank-deficient!
    unreg = prepare_bilateral_constraints(
        articulation,
        mass,
        q,
        v,
        dt,
        loop_graph=graph,
        policy=BilateralSchurPolicy(
            relative_regularization=0.0, floor_regularization=0.0
        ),
    )
    assert not unreg.successful
    assert unreg.evidence.rank_deficient
    assert not unreg.evidence.regularization_applied
    rec_fail = recover_bilateral_impulses(
        unreg, v, jnp.asarray([0.2, 0.3, -0.1], dtype=jnp.float64)
    )
    assert not rec_fail.successful
    assert jnp.all(rec_fail.impulses == 0.0)
    assert jnp.allclose(rec_fail.post_velocity, v)

    # With floor/relative regularization: succeeds with certified regularized residual!
    reg_policy = BilateralSchurPolicy(
        relative_regularization=1.0e-6,
        floor_regularization=1.0e-6,
    )
    reg = prepare_bilateral_constraints(
        articulation, mass, q, v, dt, loop_graph=graph, policy=reg_policy
    )
    assert reg.successful
    assert not reg.evidence.rank_deficient
    assert reg.evidence.regularization_applied

    tau_ext = jnp.asarray([0.5, -0.3, 0.4], dtype=jnp.float64)
    rec_ok = recover_bilateral_impulses(reg, v, tau_ext)
    assert rec_ok.successful
    assert rec_ok.constraint_residual < 1.0e-12
    # Regularized bilateral constraint is strictly dissipative (work <= 0).
    assert rec_ok.bilateral_work <= 1.0e-12

    # Matches regularized KKT saddle inverse to < 1e-12!
    H = reduced_mass_matrix(articulation, q).matrix
    kkt_inv = _kkt_saddle_inverse(H, reg.jacobian, reg.regularization)
    nv = articulation.nv
    op = reg.constrained_inverse_mass_operator
    M_c_inv = jnp.stack(
        [op.mv(jnp.eye(nv, dtype=jnp.float64)[i]) for i in range(nv)], axis=1
    )
    assert jnp.allclose(M_c_inv, kkt_inv[:nv, :nv], rtol=1.0e-11, atol=1.0e-11)


@pytest.mark.strict_jax
def test_bilateral_schur_jvp_vjp_delassus_composition_and_row_budget() -> None:
    articulation, graph = _four_bar_loop()
    q = jnp.asarray([0.1, -0.05, 0.12], dtype=jnp.float64)
    v = jnp.asarray([0.2, -0.15, 0.1], dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    tau_ext = jnp.asarray([0.6, -0.4, 0.3], dtype=jnp.float64)
    mimics = MimicJointCouplingPlan(
        jnp.asarray([3], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([-1.0], dtype=jnp.float64),
    )

    def recovered_velocity(point: Array, effort: Array) -> Array:
        mass = prepare_articulated_mass(articulation, point)
        bil = prepare_bilateral_constraints(
            articulation, mass, point, v, dt, loop_graph=graph, mimics=mimics
        )
        return recover_bilateral_impulses(bil, v, effort).post_velocity

    dq = jnp.asarray([0.05, -0.03, 0.04], dtype=jnp.float64)
    de = jnp.asarray([-0.1, 0.2, 0.15], dtype=jnp.float64)
    cotangent = jnp.asarray([0.3, -0.7, 0.5], dtype=jnp.float64)

    _, tangent = jax.jvp(recovered_velocity, (q, tau_ext), (dq, de))
    _, pullback = jax.vjp(recovered_velocity, q, tau_ext)
    gq, ge = pullback(cotangent)
    eps = 1.0e-6
    fd = (
        recovered_velocity(q + eps * dq, tau_ext + eps * de)
        - recovered_velocity(q - eps * dq, tau_ext - eps * de)
    ) / (2.0 * eps)
    assert jnp.allclose(tangent, fd, rtol=1.0e-6, atol=1.0e-8)
    assert jnp.allclose(
        jnp.dot(cotangent, tangent),
        jnp.dot(gq, dq) + jnp.dot(ge, de),
        rtol=1.0e-11,
        atol=1.0e-12,
    )

    # Direct composition with build_delassus_operator and ContactConeProgram!
    mass = prepare_articulated_mass(articulation, q)
    bil = prepare_bilateral_constraints(
        articulation, mass, q, v, dt, loop_graph=graph, mimics=mimics
    )
    J_contact = jnp.asarray(
        [[[1.0, 0.2, -0.3], [0.0, 1.0, 0.1], [0.1, -0.2, 1.0]]], dtype=jnp.float64
    )
    contact_space = ArraySpace((1, 3), dtype=jnp.float64)
    G_op = FunctionLinearOperator(
        lambda vel: jnp.einsum("cwn,n->cw", J_contact, vel),
        source=articulation.generalized_velocity_space,
        target=contact_space,
        transpose_action=lambda imp: jnp.einsum("cwn,cw->n", J_contact, imp),
        operator_id="test-contact-G",
    )
    W_op = build_delassus_operator(G_op, bil.constrained_inverse_mass_operator)
    layout = ContactBlockLayout(
        jnp.asarray([int(ContactBlockLaw.COULOMB)], dtype=jnp.int8),
        jnp.asarray([int(ContactBlockIdentity.CONTACT_ROUTE)], dtype=jnp.int8),
        jnp.ones((1, 3), dtype=jnp.bool_),
        jnp.zeros((1,), dtype=jnp.int32),
        family_count=1,
    )
    cert = ContactCertificatePolicy(
        ("contact",),
        reference_velocity=1.0,
        impulse_tolerance=1.0e-7,
        law_velocity_tolerance=1.0e-7,
        slip_speed_tolerance=1.0e-7,
        complementarity_work_tolerance=1.0e-7,
        friction_work_tolerance=1.0e-7,
    )
    program = ContactConeProgram(
        W_op,
        jnp.asarray([[-0.5, 0.2, -0.1]], dtype=jnp.float64),
        jnp.full((1, 3), 1.0e-2, dtype=jnp.float64),
        jnp.asarray([0.5], dtype=jnp.float64),
        jnp.asarray([0], dtype=jnp.int64),
        jnp.asarray([True], dtype=jnp.bool_),
        layout,
        cert,
        "bilateral-delassus-program",
    )
    solved = solve_contact_pgs(program)
    assert solved.successful
    # Verify exact constrained Delassus response W_op p == G M_c^{-1} G^T p.
    p_probe = solved.impulse
    tau_contact = jnp.einsum("cwn,cw->n", J_contact, p_probe)
    expected_w_p = jnp.einsum(
        "cwn,n->cw", J_contact, bil.constrained_inverse_mass_operator.mv(tau_contact)
    )
    assert jnp.allclose(W_op.mv(p_probe), expected_w_p, rtol=1.0e-12, atol=1.0e-12)

    # Budget refusal: max_bilateral_rows < row_count raises ValueError.
    with pytest.raises(ValueError, match="max_bilateral_rows"):
        prepare_bilateral_constraints(
            articulation,
            mass,
            q,
            v,
            dt,
            loop_graph=graph,
            mimics=mimics,
            policy=BilateralSchurPolicy(max_bilateral_rows=1),
        )

    # Zero-row case succeeds cleanly.
    empty = prepare_bilateral_constraints(articulation, mass, q, v, dt)
    assert empty.successful and empty.row_count == 0
    rec_empty = recover_bilateral_impulses(empty, v, tau_ext)
    assert rec_empty.successful
    assert jnp.allclose(
        rec_empty.post_velocity,
        v + mass.inverse_mass_operator.mv(tau_ext),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


@pytest.mark.strict_jax
def test_failed_schur_operator_stays_psd_and_distinguishes_ill_conditioned() -> None:
    articulation, graph = _redundant_ball_loop()
    q = jnp.asarray([0.05, -0.05, 0.05], dtype=jnp.float64)
    v = jnp.asarray([0.1, -0.1, 0.1], dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    mass = prepare_articulated_mass(articulation, q)
    unreg = prepare_bilateral_constraints(
        articulation,
        mass,
        q,
        v,
        dt,
        loop_graph=graph,
        policy=BilateralSchurPolicy(
            relative_regularization=0.0, floor_regularization=0.0
        ),
    )
    assert not unreg.successful
    assert unreg.evidence.rank_deficient
    assert not unreg.evidence.ill_conditioned
    # Gated constrained operator falls back to H^{-1} (strictly PSD, never indefinite).
    nv = articulation.nv
    op = unreg.constrained_inverse_mass_operator
    M_c_inv = jnp.stack(
        [op.mv(jnp.eye(nv, dtype=jnp.float64)[i]) for i in range(nv)], axis=1
    )
    H_inv = jnp.stack(
        [
            mass.inverse_mass_operator.mv(jnp.eye(nv, dtype=jnp.float64)[i])
            for i in range(nv)
        ],
        axis=1,
    )
    assert jnp.allclose(M_c_inv, H_inv, rtol=1.0e-13, atol=1.0e-13)
    assert jnp.all(jnp.linalg.eigvalsh(0.5 * (M_c_inv + M_c_inv.T)) > 0.0)

    # Ill-conditioned (but positive-definite) Schur complement reports raw min_eig > 0
    # and sets ill_conditioned=True with rank_deficient=False.
    fb_art, fb_graph = _four_bar_loop()
    fb_q = jnp.asarray([0.12, -0.08, 0.15], dtype=jnp.float64)
    fb_v = jnp.asarray([0.3, -0.2, 0.1], dtype=jnp.float64)
    fb_mass = prepare_sparse_articulated_mass(fb_art, fb_q)
    mimics = MimicJointCouplingPlan(
        jnp.asarray([3], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([-1.0], dtype=jnp.float64),
    )
    well = prepare_bilateral_constraints(
        fb_art, fb_mass, fb_q, fb_v, dt, loop_graph=fb_graph, mimics=mimics
    )
    assert well.successful
    assert float(well.evidence.condition_estimate) > 1.05
    tight = prepare_bilateral_constraints(
        fb_art,
        fb_mass,
        fb_q,
        fb_v,
        dt,
        loop_graph=fb_graph,
        mimics=mimics,
        policy=BilateralSchurPolicy(condition_limit=1.01),
    )
    assert not tight.successful
    assert bool(tight.evidence.ill_conditioned)
    assert not bool(tight.evidence.rank_deficient)
    assert float(tight.evidence.minimum_pivot) > 0.0
    assert jnp.allclose(
        tight.evidence.minimum_pivot, well.evidence.minimum_pivot, rtol=1.0e-12
    )

    # Stale sparse mass at a different configuration is rejected.
    stale_mass = prepare_sparse_articulated_mass(fb_art, fb_q + 0.1)
    stale_bil = prepare_bilateral_constraints(
        fb_art, stale_mass, fb_q, fb_v, dt, loop_graph=fb_graph
    )
    assert not bool(stale_bil.successful)


@pytest.mark.strict_jax
def test_jit_invalid_mimic_ids_and_loop_row_indices_validation() -> None:
    articulation, graph = _four_bar_loop()
    q = jnp.asarray([0.1, -0.05, 0.12], dtype=jnp.float64)
    v = jnp.asarray([0.2, -0.15, 0.1], dtype=jnp.float64)
    dt = jnp.asarray(0.01, dtype=jnp.float64)
    mass = prepare_sparse_articulated_mass(articulation, q)

    # Missing follower joint ID traced under JIT refuses cleanly with successful=False.
    bad_mimics = MimicJointCouplingPlan(
        jnp.asarray([999], dtype=jnp.int64),
        jnp.asarray([1], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
    )

    @jax.jit
    def prepare_jitted(m: MimicJointCouplingPlan) -> tuple[Array, Array, Array]:
        bil = prepare_bilateral_constraints(articulation, mass, q, v, dt, mimics=m)
        return bil.successful, bil.jacobian, bil.evidence.finite

    ok, jac, finite = prepare_jitted(bad_mimics)
    assert not bool(ok)
    assert bool(finite)
    assert jnp.all(jac == 0.0)

    # Non-scalar (BALL) joint ID referenced by mimic under JIT is also refused.
    body_ids = jnp.asarray([10, 11, 12], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids, jnp.asarray([1.0, 1.2, 0.9], dtype=jnp.float64), ambient_dimension=3
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.zeros((3,), dtype=jnp.int32),
        jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (3, 3, 3)),
        fixed_mask=jnp.asarray([True, False, False]),
    ).prepare(particles)
    ref = bodies.kinematics(
        jnp.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float64
        ),
        jnp.zeros((3, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (3, 4)),
        jnp.zeros((3, 3), dtype=jnp.float64),
    )
    ball_graph = RigidJointGraphPlan(
        ball=BallJointSetPlan(
            jnp.asarray([20], dtype=jnp.int64),
            jnp.asarray([10], dtype=jnp.int64),
            jnp.asarray([11], dtype=jnp.int64),
            jnp.asarray([[0.5, 0.0, 0.0]], dtype=jnp.float64),
        ),
        hinge=HingeJointSetPlan(
            jnp.asarray([21], dtype=jnp.int64),
            jnp.asarray([11], dtype=jnp.int64),
            jnp.asarray([12], dtype=jnp.int64),
            jnp.asarray([[1.5, 0.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64),
        ),
    ).prepare(bodies, ref)
    ball_art = ReducedArticulationPlan(
        10,
        jnp.asarray([20, 21], dtype=jnp.int64),
        jnp.asarray([10, 11], dtype=jnp.int64),
        jnp.asarray([11, 12], dtype=jnp.int64),
    ).prepare(ball_graph, ref)
    bq = ball_art.reference_configuration()
    bv = jnp.zeros((ball_art.nv,), dtype=jnp.float64)
    bmass = prepare_sparse_articulated_mass(ball_art, bq)
    ball_mimic = MimicJointCouplingPlan(
        jnp.asarray([20], dtype=jnp.int64),
        jnp.asarray([21], dtype=jnp.int64),
        jnp.asarray([1.0], dtype=jnp.float64),
    )

    @jax.jit
    def prepare_ball_mimic(m: MimicJointCouplingPlan) -> tuple[Array, Array]:
        bil = prepare_bilateral_constraints(ball_art, bmass, bq, bv, dt, mimics=m)
        return bil.successful, bil.jacobian

    ball_ok, ball_jac = prepare_ball_mimic(ball_mimic)
    assert not bool(ball_ok)
    assert jnp.all(ball_jac == 0.0)

    # Validation of loop_graph type, shared bodies, range checks, and bilateral_id.
    with pytest.raises(TypeError, match="PreparedRigidJointGraph"):
        prepare_bilateral_constraints(
            articulation,
            mass,
            q,
            v,
            dt,
            loop_graph="not-a-graph",  # ty: ignore[invalid-argument-type]
            loop_row_indices=(0,),
        )
    with pytest.raises(
        ValueError, match="share the articulation's prepared rigid bodies"
    ):
        prepare_bilateral_constraints(
            articulation,
            mass,
            q,
            v,
            dt,
            loop_graph=ball_graph,
            loop_row_indices=(0,),
        )
    with pytest.raises(ValueError, match="out of range"):
        prepare_bilateral_constraints(
            articulation,
            mass,
            q,
            v,
            dt,
            loop_graph=graph,
            loop_row_indices=(graph.row_layout.row_count,),
        )
    with pytest.raises(ValueError, match="out of range"):
        prepare_bilateral_constraints(
            articulation,
            mass,
            q,
            v,
            dt,
            loop_graph=graph,
            loop_row_indices=(-1,),
        )
    bil_row_last = prepare_bilateral_constraints(
        articulation,
        mass,
        q,
        v,
        dt,
        loop_graph=graph,
        loop_row_indices=(graph.row_layout.row_count - 1,),
    )
    bil_row_empty = prepare_bilateral_constraints(
        articulation, mass, q, v, dt, loop_graph=graph, loop_row_indices=()
    )
    assert bil_row_last.bilateral_id != bil_row_empty.bilateral_id
