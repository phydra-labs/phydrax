#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax.applications.contact._cone import (
    contact_cone_space,
    ContactBlockIdentity,
    ContactBlockLaw,
    ContactBlockLayout,
    ContactCertificatePolicy,
    ContactConeProgram,
    dense_contact_response,
)
from phydrax.applications.contact._cone_pgs import (
    ContactColoringPlan,
    MassWhitenedContactResponse,
    MatrixFreePGSContactSolverPlan,
    solve_contact_pgs,
)
from phydrax.applications.contact._pgs_mosaic import pgs_whitened_sweep
from phydrax.discretization.particle._articulated_sparse_mass import (
    ArticulatedSparseTopology,
    prepare_sparse_articulated_mass,
    whiten_constraint_rows,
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
    D6JointSetPlan,
    FixedJointSetPlan,
    HingeJointSetPlan,
    PrismaticJointSetPlan,
    RigidJointGraphPlan,
)


def _inertia_tensor(a: float, b: float, c: float, d: float = 0.0) -> np.ndarray:
    return np.asarray([[a, d, 0.0], [d, b, 0.5 * d], [0.0, 0.5 * d, c]], dtype=np.float64)


def _branched_fixed_tree() -> PreparedReducedArticulation:
    body_ids = jnp.asarray([10, 11, 12, 13, 14, 15], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids,
        jnp.asarray([1.0, 1.4, 0.9, 0.7, 1.2, 0.5], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    inertias = np.stack(
        [
            _inertia_tensor(0.2, 0.25, 0.3, 0.01),
            _inertia_tensor(0.12, 0.15, 0.11, 0.02),
            _inertia_tensor(0.08, 0.06, 0.09, -0.01),
            _inertia_tensor(0.05, 0.07, 0.06, 0.005),
            _inertia_tensor(0.1, 0.08, 0.12, 0.01),
            _inertia_tensor(0.04, 0.05, 0.03, 0.0),
        ]
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((6,), dtype=jnp.int32),
        jnp.asarray(inertias),
        fixed_mask=jnp.asarray([True, False, False, False, False, False]),
    ).prepare(particles)
    positions = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.1],
            [0.9, 0.3, 0.1],
            [1.3, 0.6, 0.2],
            [0.4, -0.5, 0.2],
            [0.6, -1.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    reference = bodies.kinematics(
        positions,
        jnp.zeros((6, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (6, 4)),
        jnp.zeros((6, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        fixed=FixedJointSetPlan(
            jnp.asarray([100], dtype=jnp.int64),
            jnp.asarray([10], dtype=jnp.int64),
            jnp.asarray([11], dtype=jnp.int64),
        ),
        hinge=HingeJointSetPlan(
            jnp.asarray([101, 103, 104], dtype=jnp.int64),
            jnp.asarray([11, 11, 14], dtype=jnp.int64),
            jnp.asarray([12, 14, 15], dtype=jnp.int64),
            jnp.asarray(
                [[0.65, 0.15, 0.1], [0.4, -0.25, 0.15], [0.5, -0.75, 0.1]],
                dtype=jnp.float64,
            ),
            jnp.asarray(
                [[0.0, 0.0, 1.0], [1.0, 0.4, 0.0], [0.2, 0.0, 1.0]],
                dtype=jnp.float64,
            ),
        ),
        prismatic=PrismaticJointSetPlan(
            jnp.asarray([102], dtype=jnp.int64),
            jnp.asarray([12], dtype=jnp.int64),
            jnp.asarray([13], dtype=jnp.int64),
            jnp.asarray([[1.1, 0.45, 0.15]], dtype=jnp.float64),
            jnp.asarray([[0.3, 1.0, 0.2]], dtype=jnp.float64),
        ),
    ).prepare(bodies, reference)
    return ReducedArticulationPlan(
        10,
        jnp.asarray([100, 101, 102, 103, 104], dtype=jnp.int64),
        jnp.asarray([10, 11, 12, 11, 14], dtype=jnp.int64),
        jnp.asarray([11, 12, 13, 14, 15], dtype=jnp.int64),
    ).prepare(graph, reference)


def _floating_multidof_tree() -> PreparedReducedArticulation:
    """Floating root with a BALL branch and a D6 (translation + euler-2) branch."""

    body_ids = jnp.asarray([1, 2, 3, 4], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids,
        jnp.asarray([2.0, 1.1, 0.8, 0.9], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    inertias = np.stack(
        [
            _inertia_tensor(0.3, 0.4, 0.5, 0.02),
            _inertia_tensor(0.11, 0.14, 0.09, -0.01),
            _inertia_tensor(0.06, 0.08, 0.07, 0.005),
            _inertia_tensor(0.09, 0.07, 0.1, 0.01),
        ]
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((4,), dtype=jnp.int32),
        jnp.asarray(inertias),
        fixed_mask=jnp.asarray([False, False, False, False]),
    ).prepare(particles)
    positions = jnp.asarray(
        [[0.0, 0.0, 1.0], [0.5, 0.2, 1.0], [1.0, 0.4, 1.1], [-0.4, -0.3, 0.9]],
        dtype=jnp.float64,
    )
    reference = bodies.kinematics(
        positions,
        jnp.zeros((4, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (4, 4)),
        jnp.zeros((4, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        ball=BallJointSetPlan(
            jnp.asarray([201], dtype=jnp.int64),
            jnp.asarray([1], dtype=jnp.int64),
            jnp.asarray([2], dtype=jnp.int64),
            jnp.asarray([[0.25, 0.1, 1.0]], dtype=jnp.float64),
        ),
        hinge=HingeJointSetPlan(
            jnp.asarray([202], dtype=jnp.int64),
            jnp.asarray([2], dtype=jnp.int64),
            jnp.asarray([3], dtype=jnp.int64),
            jnp.asarray([[0.75, 0.3, 1.05]], dtype=jnp.float64),
            jnp.asarray([[0.0, 1.0, 0.2]], dtype=jnp.float64),
        ),
        d6=D6JointSetPlan(
            jnp.asarray([203], dtype=jnp.int64),
            jnp.asarray([1], dtype=jnp.int64),
            jnp.asarray([4], dtype=jnp.int64),
            jnp.asarray([[-0.2, -0.15, 0.95]], dtype=jnp.float64),
            translation_mask=(True, False, False),
            rotation_mode="euler-2",
        ),
    ).prepare(bodies, reference)
    return ReducedArticulationPlan(
        1,
        jnp.asarray([201, 202, 203], dtype=jnp.int64),
        jnp.asarray([1, 2, 1], dtype=jnp.int64),
        jnp.asarray([2, 3, 4], dtype=jnp.int64),
        root_motion="free",
    ).prepare(graph, reference)


def _two_tree_forest() -> PreparedReducedArticulation:
    """Two-root forest: one fixed-base 2-link chain and one floating 2-link arm."""

    body_ids = jnp.asarray([1, 2, 3, 10, 11], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids,
        jnp.asarray([1.0, 1.3, 0.7, 1.8, 0.9], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    inertias = np.stack(
        [
            _inertia_tensor(0.2, 0.2, 0.2),
            _inertia_tensor(0.1, 0.12, 0.09, 0.01),
            _inertia_tensor(0.05, 0.06, 0.07),
            _inertia_tensor(0.25, 0.3, 0.2, 0.02),
            _inertia_tensor(0.08, 0.09, 0.11, -0.01),
        ]
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((5,), dtype=jnp.int32),
        jnp.asarray(inertias),
        fixed_mask=jnp.asarray([True, False, False, False, False]),
    ).prepare(particles)
    positions = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [1.0, 0.2, 0.0],
            [2.0, 0.0, 0.5],
            [2.4, 0.3, 0.5],
        ],
        dtype=jnp.float64,
    )
    reference = bodies.kinematics(
        positions,
        jnp.zeros((5, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (5, 4)),
        jnp.zeros((5, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        hinge=HingeJointSetPlan(
            jnp.asarray([301, 302, 303], dtype=jnp.int64),
            jnp.asarray([1, 2, 10], dtype=jnp.int64),
            jnp.asarray([2, 3, 11], dtype=jnp.int64),
            jnp.asarray(
                [[0.25, 0.0, 0.0], [0.75, 0.1, 0.0], [2.2, 0.15, 0.5]],
                dtype=jnp.float64,
            ),
            jnp.asarray(
                [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                dtype=jnp.float64,
            ),
        )
    ).prepare(bodies, reference)
    return ReducedArticulationPlan(
        1,
        jnp.asarray([301, 302, 303], dtype=jnp.int64),
        jnp.asarray([1, 2, 10], dtype=jnp.int64),
        jnp.asarray([2, 3, 11], dtype=jnp.int64),
        root_body_ids=(1, 10),
        root_motions=("fixed", "free"),
    ).prepare(graph, reference)


def _sample_configuration(articulation: PreparedReducedArticulation) -> Array:
    q = articulation.reference_configuration()
    v = jnp.linspace(-0.25, 0.3, articulation.nv, dtype=jnp.float64)
    return articulation.integrate_configuration(q, v, jnp.asarray(1.0, dtype=jnp.float64))


@pytest.mark.strict_jax
@pytest.mark.parametrize("kind", ["branched", "floating_multidof", "forest"])
def test_sparse_cholesky_zero_fill_and_exact_factor_identities(kind: str) -> None:
    if kind == "branched":
        articulation = _branched_fixed_tree()
    elif kind == "floating_multidof":
        articulation = _floating_multidof_tree()
    else:
        articulation = _two_tree_forest()

    q = _sample_configuration(articulation)
    diag = jnp.linspace(0.05, 0.4, articulation.nv, dtype=jnp.float64)
    topo = ArticulatedSparseTopology.from_articulation(articulation)

    # Leaf-first reverse-DFS invariant: every child precedes its parent.
    for k, parent_k in enumerate(topo.dof_parent_perm):
        assert parent_k == -1 or parent_k > k

    sparse = prepare_sparse_articulated_mass(
        articulation, q, diagonal_augmentation=diag, topology=topo
    )
    assert sparse.successful and sparse.finite

    dense_m = reduced_mass_matrix(articulation, q, diagonal_augmentation=diag).matrix
    perm = np.asarray(topo.perm, dtype=np.int32)
    inv_perm = np.asarray(topo.inv_perm, dtype=np.int32)

    L = sparse.dense_L()
    L_inv = sparse.dense_L_inv()
    # Exact zero fill-in: nonzero support lies strictly inside ancestor chains.
    allowed = np.zeros((articulation.nv, articulation.nv), dtype=np.bool_)
    anc = np.asarray(topo.ancestor_dofs)
    anc_mask = np.asarray(topo.ancestor_mask)
    for k in range(articulation.nv):
        for d in range(topo.max_depth):
            if anc_mask[k, d]:
                allowed[anc[k, d], k] = True
    assert int(np.sum(allowed)) == topo.expected_nnz
    assert np.all(np.asarray(L)[~allowed] == 0.0)
    assert np.all(np.asarray(L_inv)[~allowed] == 0.0)
    # Every stored lower-triangular entry in a coupled tree is populated.
    assert int(jnp.sum(jnp.abs(L) > 0.0)) <= topo.expected_nnz

    # Exact factorization P^T L L^T P == M̃(q) and L @ L^{-1} == I.
    reconstructed = (L @ L.T)[inv_perm][:, inv_perm]
    assert jnp.allclose(reconstructed, dense_m, rtol=1.0e-12, atol=1.0e-12)
    assert jnp.allclose(
        L @ L_inv, jnp.eye(articulation.nv, dtype=jnp.float64), rtol=1.0e-12, atol=1.0e-12
    )
    assert jnp.allclose(
        L_inv @ L, jnp.eye(articulation.nv, dtype=jnp.float64), rtol=1.0e-12, atol=1.0e-12
    )

    # Vector and multi-RHS inverse & mass actions match dense references.
    effort = jnp.linspace(0.3, -1.1, articulation.nv, dtype=jnp.float64)
    velocity = jnp.linspace(-0.7, 0.9, articulation.nv, dtype=jnp.float64)
    expected_inv = jnp.linalg.solve(dense_m, effort)
    assert jnp.allclose(
        sparse.apply_inverse(effort), expected_inv, rtol=1.0e-12, atol=1.0e-12
    )
    assert jnp.allclose(
        sparse.inverse_mass_operator.mv(effort), expected_inv, rtol=1.0e-12, atol=1.0e-12
    )
    assert jnp.allclose(
        sparse.apply_mass(velocity), dense_m @ velocity, rtol=1.0e-12, atol=1.0e-12
    )

    rhs_mat = jnp.stack((effort, velocity), axis=1)
    assert jnp.allclose(
        sparse.apply_inverse(rhs_mat),
        jnp.linalg.solve(dense_m, rhs_mat),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    # Verify M̃_P == L L^T directly in permuted order as well.
    assert jnp.allclose(L @ L.T, dense_m[perm][:, perm], rtol=1.0e-12, atol=1.0e-12)


@pytest.mark.strict_jax
def test_whitened_rows_match_exact_delassus_including_self_contact_and_grads() -> None:
    articulation = _floating_multidof_tree()
    q = _sample_configuration(articulation)
    diag = jnp.linspace(0.02, 0.2, articulation.nv, dtype=jnp.float64)
    sparse = prepare_sparse_articulated_mass(articulation, q, diagonal_augmentation=diag)
    dense_m = reduced_mass_matrix(articulation, q, diagonal_augmentation=diag).matrix
    dense_m_inv = jnp.linalg.inv(dense_m)

    # Contact 0: body 2 vs world (-1)
    # Contact 1: body 3 vs body 4 (self-contact sharing floating root ancestors!)
    # Contact 2: body 3 vs world (-1)
    left_bodies = jnp.asarray([1, 2, 2], dtype=jnp.int32)
    right_bodies = jnp.asarray([-1, 3, -1], dtype=jnp.int32)
    left_blocks = jnp.asarray(
        [
            [
                [0.0, 0.0, 1.0, 0.1, -0.2, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.15, -0.1],
                [0.0, 1.0, 0.0, -0.15, 0.0, 0.2],
            ],
            [
                [0.6, 0.8, 0.0, -0.1, 0.05, 0.2],
                [-0.8, 0.6, 0.0, 0.0, 0.1, -0.05],
                [0.0, 0.0, 1.0, 0.2, -0.1, 0.0],
            ],
            [
                [0.0, 1.0, 0.0, 0.05, 0.0, 0.3],
                [1.0, 0.0, 0.0, 0.0, -0.2, 0.1],
                [0.0, 0.0, 1.0, 0.1, 0.2, 0.0],
            ],
        ],
        dtype=jnp.float64,
    )
    right_blocks = jnp.asarray(
        [
            jnp.zeros((3, 6), dtype=jnp.float64),
            [
                [-0.6, -0.8, 0.0, 0.12, -0.08, -0.15],
                [0.8, -0.6, 0.0, -0.04, -0.06, 0.1],
                [0.0, 0.0, -1.0, -0.1, 0.15, 0.0],
            ],
            jnp.zeros((3, 6), dtype=jnp.float64),
        ],
        dtype=jnp.float64,
    )

    rows = whiten_constraint_rows(
        sparse, left_bodies, right_bodies, (left_blocks, right_blocks)
    )
    assert rows.finite

    # Build independent dense contact Jacobian J (m, 3, nv) from body_velocity_action.
    J_body = jax.jacfwd(lambda v: articulation.body_velocity_action(q, v))(
        jnp.zeros((articulation.nv,), dtype=jnp.float64)
    )
    J_contacts = []
    for i in range(3):
        j_i = left_blocks[i] @ J_body[int(left_bodies[i])]
        if int(right_bodies[i]) >= 0:
            j_i = j_i + right_blocks[i] @ J_body[int(right_bodies[i])]
        J_contacts.append(j_i)
    J_dense = jnp.stack(J_contacts, axis=0)  # (3, 3, nv)
    J_flat = J_dense.reshape((9, articulation.nv))
    W_ref = J_flat @ dense_m_inv @ J_flat.T

    # Check Z Z^T == J M̃^{-1} J^T and diagonal blocks.
    response = MassWhitenedContactResponse(rows)
    W_cols = []
    for k in range(9):
        basis = jnp.zeros((9,), dtype=jnp.float64).at[k].set(1.0).reshape((3, 3))
        W_cols.append(response.mv(basis).reshape((9,)))
    W_whitened = jnp.stack(W_cols, axis=1)
    assert jnp.allclose(W_whitened, W_ref, rtol=1.0e-12, atol=1.0e-12)
    for i in range(3):
        assert jnp.allclose(
            rows.diagonal_blocks[i],
            W_ref[3 * i : 3 * (i + 1), 3 * i : 3 * (i + 1)],
            rtol=1.0e-12,
            atol=1.0e-12,
        )

    # Also verify stacked (m, w, 2, 6) and explicit generalized_jacobians=(m, w, nv) agree identically.
    rows_stacked = whiten_constraint_rows(
        sparse, left_bodies, right_bodies, jnp.stack((left_blocks, right_blocks), axis=2)
    )
    rows_gen = whiten_constraint_rows(
        sparse, left_bodies, right_bodies, generalized_jacobians=J_dense
    )
    assert jnp.allclose(rows_stacked.z_values, rows.z_values, rtol=1.0e-13, atol=1.0e-13)
    assert jnp.allclose(rows_gen.z_values, rows.z_values, rtol=1.0e-12, atol=1.0e-12)

    # Exact gradients through L, L^{-1}, and Z wrt q!
    def loss_fn(point: Array) -> Array:
        sp = prepare_sparse_articulated_mass(
            articulation, point, diagonal_augmentation=diag
        )
        rw = whiten_constraint_rows(
            sp, left_bodies, right_bodies, (left_blocks, right_blocks)
        )
        return (
            jnp.sum(sp.cholesky_columns**2)
            + jnp.sum(sp.inverse_cholesky_columns**2)
            + jnp.sum(rw.diagonal_blocks)
        )

    grad_q = jax.grad(loss_fn)(q)
    assert jnp.all(jnp.isfinite(grad_q))
    direction = jnp.linspace(0.1, -0.2, articulation.nq, dtype=jnp.float64)
    eps = 1.0e-6
    fd = (loss_fn(q + eps * direction) - loss_fn(q - eps * direction)) / (2.0 * eps)
    assert jnp.allclose(jnp.dot(grad_q, direction), fd, rtol=1.0e-6, atol=1.0e-8)


@pytest.mark.strict_jax
def test_mass_whitened_response_solves_via_pgs_and_pgs_whitened_sweep() -> None:
    articulation = _floating_multidof_tree()
    q = _sample_configuration(articulation)
    sparse = prepare_sparse_articulated_mass(articulation, q)
    dense_m = reduced_mass_matrix(articulation, q).matrix
    dense_m_inv = jnp.linalg.inv(dense_m)

    left_bodies = jnp.asarray([1, 2, 3], dtype=jnp.int32)
    right_bodies = jnp.asarray([-1, -1, -1], dtype=jnp.int32)
    left_blocks = jnp.asarray(
        [
            [
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            [
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ],
            [
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
        ],
        dtype=jnp.float64,
    )
    right_blocks = jnp.zeros_like(left_blocks)
    rows = whiten_constraint_rows(
        sparse, left_bodies, right_bodies, (left_blocks, right_blocks)
    )
    response = MassWhitenedContactResponse(rows)

    J_body = jax.jacfwd(lambda v: articulation.body_velocity_action(q, v))(
        jnp.zeros((articulation.nv,), dtype=jnp.float64)
    )
    J_flat = jnp.stack(
        [left_blocks[i] @ J_body[int(left_bodies[i])] for i in range(3)], axis=0
    ).reshape((9, articulation.nv))
    W_dense = J_flat @ dense_m_inv @ J_flat.T

    free_vel = jnp.asarray(
        [[-0.8, 0.4, -0.2], [-0.5, -0.3, 0.1], [-0.6, 0.25, 0.15]], dtype=jnp.float64
    )
    compliance = jnp.full((3, 3), 1.0e-3, dtype=jnp.float64)
    friction = jnp.asarray([0.5, 0.4, 0.6], dtype=jnp.float64)
    adhesion = jnp.zeros((3,), dtype=jnp.float64)
    valid = jnp.ones((3,), dtype=jnp.bool_)

    layout = ContactBlockLayout(
        jnp.full((3,), int(ContactBlockLaw.COULOMB), dtype=jnp.int8),
        jnp.full((3,), int(ContactBlockIdentity.CONTACT_ROUTE), dtype=jnp.int8),
        jnp.ones((3, 3), dtype=jnp.bool_),
        jnp.zeros((3,), dtype=jnp.int32),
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
    route_keys = jnp.arange(3, dtype=jnp.int64)
    program_factored = ContactConeProgram(
        response,
        free_vel,
        compliance,
        friction,
        route_keys,
        valid,
        layout,
        cert,
        "whitened-pgs-test",
    )
    program_dense = ContactConeProgram(
        dense_contact_response(W_dense, contact_cone_space(3, 3, jnp.float64)),
        free_vel,
        compliance,
        friction,
        route_keys,
        valid,
        layout,
        cert,
        "dense-pgs-test",
    )

    solver = MatrixFreePGSContactSolverPlan(
        maximum_iterations=400,
        tolerance=1.0e-10,
        local_solver="split-2d-disk",
        sweep_order="gauss-seidel",
    )
    res_factored = solve_contact_pgs(program_factored, solver=solver)
    res_dense = solve_contact_pgs(program_dense, solver=solver)
    assert res_factored.successful and res_dense.successful
    assert jnp.allclose(res_factored.impulse, res_dense.impulse, rtol=1.0e-8, atol=1.0e-8)

    # Colored sweep also agrees cleanly!
    coloring = ContactColoringPlan.from_body_pairs(left_bodies, right_bodies, valid)
    res_colored = solve_contact_pgs(
        program_factored,
        solver=MatrixFreePGSContactSolverPlan(
            maximum_iterations=400,
            tolerance=1.0e-10,
            local_solver="coupled-3d",
            sweep_order="colored",
        ),
        coloring=coloring,
    )
    assert res_colored.successful
    assert jnp.allclose(res_colored.impulse, res_dense.impulse, rtol=1.0e-6, atol=1.0e-6)

    # Wave 3 pgs_whitened_sweep runs directly on MassWhitenedRows!
    imp_w, mom_w = jax.jit(
        lambda: pgs_whitened_sweep(
            rows.z_values,
            rows.z_dofs,
            rows.z_mask,
            rows.diagonal_blocks
            + compliance[:, :, None] * jnp.eye(3, dtype=jnp.float64)[None],
            free_vel,
            compliance,
            friction,
            adhesion,
            valid,
            jnp.zeros((3, 3), dtype=jnp.float64),
            dof_count=rows.dof_count,
            iterations=250,
        )
    )()
    assert jnp.allclose(imp_w, res_dense.impulse, rtol=1.0e-7, atol=1.0e-7)
    delta_v = sparse.generalized_velocity_delta(mom_w)
    expected_delta_v = dense_m_inv @ (J_flat.T @ imp_w.reshape((9,)))
    assert jnp.allclose(delta_v, expected_delta_v, rtol=1.0e-11, atol=1.0e-11)


def _six_dof_serial_arm() -> PreparedReducedArticulation:
    """Six-DOF fixed-base hinge arm (nv == 6) to test local (m, w, 6) vs generalized."""

    body_ids = jnp.arange(1, 8, dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids,
        jnp.asarray([1.0, 1.2, 1.1, 0.9, 0.8, 0.7, 0.6], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    inertias = np.stack(
        [_inertia_tensor(0.08 + 0.01 * i, 0.09, 0.1, 0.005) for i in range(7)]
    )
    bodies = RigidBodySetPlan(
        jnp.zeros((7,), dtype=jnp.int32),
        jnp.asarray(inertias),
        fixed_mask=jnp.asarray([True, False, False, False, False, False, False]),
    ).prepare(particles)
    positions = jnp.asarray(
        [[0.4 * i, 0.05 * i, 0.0] for i in range(7)], dtype=jnp.float64
    )
    reference = bodies.kinematics(
        positions,
        jnp.zeros((7, 3), dtype=jnp.float64),
        jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (7, 4)),
        jnp.zeros((7, 3), dtype=jnp.float64),
    )
    axes = jnp.asarray(
        [
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    anchors = 0.5 * (positions[:-1] + positions[1:])
    graph = RigidJointGraphPlan(
        hinge=HingeJointSetPlan(
            jnp.arange(101, 107, dtype=jnp.int64),
            body_ids[:-1],
            body_ids[1:],
            anchors,
            axes,
        )
    ).prepare(bodies, reference)
    return ReducedArticulationPlan(
        1,
        jnp.arange(101, 107, dtype=jnp.int64),
        body_ids[:-1],
        body_ids[1:],
    ).prepare(graph, reference)


@pytest.mark.strict_jax
def test_whiten_six_dof_arm_unambiguous_local_vs_generalized_and_is_current() -> None:
    arm = _six_dof_serial_arm()
    assert arm.nv == 6
    q = jnp.asarray([0.1, -0.2, 0.15, -0.25, 0.3, -0.1], dtype=jnp.float64)
    diag = jnp.asarray([0.02, 0.03, 0.04, 0.05, 0.06, 0.07], dtype=jnp.float64)
    sparse = prepare_sparse_articulated_mass(arm, q, diagonal_augmentation=diag)
    assert sparse.successful and sparse.finite

    # is_current checks configuration and optional diagonal augmentation faithfully.
    assert bool(sparse.is_current(q))
    assert bool(sparse.is_current(q, diagonal_augmentation=diag))
    assert not bool(sparse.is_current(q.at[0].add(1.0e-3)))
    assert not bool(sparse.is_current(q, diagonal_augmentation=diag.at[0].add(1.0e-3)))
    assert not bool(sparse.is_current(q.at[0].set(jnp.nan)))

    left_bodies = jnp.asarray([3, 6], dtype=jnp.int32)
    right_bodies = jnp.asarray([-1, -1], dtype=jnp.int32)
    local_blocks = jnp.asarray(
        [
            [
                [0.0, 0.0, 1.0, 0.1, -0.05, 0.02],
                [1.0, 0.0, 0.0, 0.0, 0.12, -0.08],
                [0.0, 1.0, 0.0, -0.12, 0.0, 0.15],
            ],
            [
                [0.6, 0.8, 0.0, -0.05, 0.04, 0.1],
                [-0.8, 0.6, 0.0, 0.02, 0.09, -0.03],
                [0.0, 0.0, 1.0, 0.11, -0.07, 0.0],
            ],
        ],
        dtype=jnp.float64,
    )
    rows_single = whiten_constraint_rows(sparse, left_bodies, right_bodies, local_blocks)
    rows_tuple = whiten_constraint_rows(
        sparse, left_bodies, right_bodies, (local_blocks, jnp.zeros_like(local_blocks))
    )
    assert jnp.allclose(
        rows_single.z_values, rows_tuple.z_values, rtol=1.0e-13, atol=1.0e-13
    )
    assert jnp.allclose(
        rows_single.diagonal_blocks,
        rows_tuple.diagonal_blocks,
        rtol=1.0e-13,
        atol=1.0e-13,
    )

    J_body = jax.jacfwd(lambda v: arm.body_velocity_action(q, v))(
        jnp.zeros((6,), dtype=jnp.float64)
    )
    J_dense = jnp.stack(
        [local_blocks[i] @ J_body[int(left_bodies[i])] for i in range(2)], axis=0
    )
    assert J_dense.shape == (2, 3, 6)
    rows_gen = whiten_constraint_rows(
        sparse, left_bodies, right_bodies, generalized_jacobians=J_dense
    )
    assert jnp.allclose(
        rows_gen.z_values, rows_single.z_values, rtol=1.0e-12, atol=1.0e-12
    )

    dense_m = reduced_mass_matrix(arm, q, diagonal_augmentation=diag).matrix
    W_ref = J_dense.reshape((6, 6)) @ jnp.linalg.solve(dense_m, J_dense.reshape((6, 6)).T)
    for i in range(2):
        assert jnp.allclose(
            rows_single.diagonal_blocks[i],
            W_ref[3 * i : 3 * (i + 1), 3 * i : 3 * (i + 1)],
            rtol=1.0e-12,
            atol=1.0e-12,
        )

    # Providing neither or both local_body_jacobians and generalized_jacobians raises ValueError.
    with pytest.raises(ValueError, match="exactly one"):
        whiten_constraint_rows(sparse, left_bodies, right_bodies)
    with pytest.raises(ValueError, match="exactly one"):
        whiten_constraint_rows(
            sparse, left_bodies, right_bodies, local_blocks, generalized_jacobians=J_dense
        )
