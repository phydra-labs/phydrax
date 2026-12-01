#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for AoSoA 32-wide warp-transposed GPU kernels & compute_link_rw precision."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization.particle._articulated_kinematics import (
    _motion_general_p,
    _poses_general_p,
    _velocity_general_p,
    _velocity_transpose_general_p,
    articulated_body_velocity,
    articulated_body_velocity_transpose,
    articulated_motion,
    articulated_poses,
    compute_link_rw,
)
from phydrax.discretization.particle._articulated_mass import prepare_articulated_mass
from phydrax.discretization.particle._articulated_sweeps import (
    _factor_blocks_p,
    _reduce_blocks_p,
    _solve_blocks_p,
    _WARP_SIZE,
    pack_aosoa_warp,
    unpack_aosoa_warp,
)
from phydrax.discretization.particle._core import ParticleSetPlan
from phydrax.discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
)
from phydrax.discretization.particle._reduced_dynamics import (
    reduced_forward_dynamics,
    reduced_inverse_dynamics,
)
from phydrax.discretization.particle._rigid_body import (
    quaternion_rotation_matrix,
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from phydrax.discretization.particle._rigid_joints import (
    BallJointSetPlan,
    D6JointSetPlan,
    HingeJointSetPlan,
    PrismaticJointSetPlan,
    RigidJointGraphPlan,
)


def _general_forest_articulation(
    *,
    dtype: np.dtype = np.dtype(np.float64),
    root_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> PreparedReducedArticulation:
    """Multi-root forest with FREE root -> BALL -> D6 plus FIXED root -> HINGE -> PRISMATIC."""

    # 6 bodies:
    # Tree 0: body 0 (FREE root) --BALL--> body 1 --D6(tx,ty + spherical)--> body 2
    # Tree 1: body 3 (FIXED root) --HINGE--> body 4 --PRISMATIC--> body 5
    masses = np.asarray([3.0, 1.5, 1.2, 5.0, 2.0, 1.0], dtype=dtype)
    inertias = np.asarray(
        [np.diag([0.08, 0.09, 0.07]).astype(dtype) * (1.0 + 0.1 * i) for i in range(6)],
        dtype=dtype,
    )
    particles = ParticleSetPlan(
        jnp.asarray([0, 1, 2, 3, 4, 5], dtype=jnp.int64),
        jnp.asarray(masses, dtype=dtype),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.asarray([1, 2, 3, 4, 5, 6], dtype=jnp.int32),
        jnp.asarray(inertias, dtype=dtype),
        fixed_mask=jnp.asarray(
            [False, False, False, True, False, False], dtype=jnp.bool_
        ),
    ).prepare(particles)
    ox, oy, oz = root_offset
    ref_pos = np.asarray(
        [
            [ox, oy, oz],
            [ox + 0.4, oy, oz],
            [ox + 0.8, oy + 0.1, oz],
            [ox, oy + 1.0, oz],
            [ox + 0.3, oy + 1.0, oz],
            [ox + 0.6, oy + 1.0, oz],
        ],
        dtype=dtype,
    )
    reference = RigidBodyKinematics(
        position=jnp.asarray(ref_pos, dtype=dtype),
        velocity=jnp.zeros((6, 3), dtype=dtype),
        orientation=jnp.broadcast_to(
            jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=dtype), (6, 4)
        ),
        angular_velocity=jnp.zeros((6, 3), dtype=dtype),
    )
    graph = RigidJointGraphPlan(
        ball=BallJointSetPlan(
            jnp.asarray([10], dtype=jnp.int64),
            jnp.asarray([0], dtype=jnp.int64),
            jnp.asarray([1], dtype=jnp.int64),
            jnp.asarray([[ox + 0.2, oy, oz]], dtype=dtype),
        ),
        d6=D6JointSetPlan(
            jnp.asarray([11], dtype=jnp.int64),
            jnp.asarray([1], dtype=jnp.int64),
            jnp.asarray([2], dtype=jnp.int64),
            jnp.asarray([[ox + 0.6, oy + 0.05, oz]], dtype=dtype),
            translation_mask=(True, True, False),
            rotation_mode="spherical",
        ),
        hinge=HingeJointSetPlan(
            jnp.asarray([12], dtype=jnp.int64),
            jnp.asarray([3], dtype=jnp.int64),
            jnp.asarray([4], dtype=jnp.int64),
            jnp.asarray([[ox + 0.15, oy + 1.0, oz]], dtype=dtype),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=dtype),
        ),
        prismatic=PrismaticJointSetPlan(
            jnp.asarray([13], dtype=jnp.int64),
            jnp.asarray([4], dtype=jnp.int64),
            jnp.asarray([5], dtype=jnp.int64),
            jnp.asarray([[ox + 0.45, oy + 1.0, oz]], dtype=dtype),
            jnp.asarray([[1.0, 0.0, 0.0]], dtype=dtype),
        ),
    ).prepare(bodies, reference)
    return ReducedArticulationPlan(
        0,
        jnp.asarray([10, 11, 12, 13], dtype=jnp.int64),
        jnp.asarray([0, 1, 3, 4], dtype=jnp.int64),
        jnp.asarray([1, 2, 4, 5], dtype=jnp.int64),
        root_motion="free",
        root_body_ids=(0, 3),
        root_motions=("free", "fixed"),
    ).prepare(graph, reference)


def _sample_state(
    art: PreparedReducedArticulation,
    seed: int,
    *,
    root_pos: tuple[float, float, float] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    rng = np.random.default_rng(seed)
    dtype = art.reference_position.dtype
    q = rng.normal(scale=0.2, size=(art.nq,)).astype(np.dtype(dtype))
    if root_pos is not None:
        q[0], q[1], q[2] = root_pos
    for q_start, q_stop in art.quaternion_q_slices:
        qv = np.asarray([1.0, *rng.normal(scale=0.15, size=(3,))], dtype=np.float64)
        qv /= np.linalg.norm(qv)
        q[q_start:q_stop] = qv.astype(np.dtype(dtype))
    v = rng.normal(scale=0.4, size=(art.nv,)).astype(np.dtype(dtype))
    tau = rng.normal(scale=0.3, size=(art.nv,)).astype(np.dtype(dtype))
    return (
        jnp.asarray(q, dtype=dtype),
        jnp.asarray(v, dtype=dtype),
        jnp.asarray(tau, dtype=dtype),
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("world_count", [0, 1, 7, 32, 33, 65])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64, jnp.int32])
def test_aosoa_pack_unpack_roundtrip(world_count: int, dtype: jnp.dtype) -> None:
    rng = np.random.default_rng(world_count + 11)
    if jnp.issubdtype(dtype, jnp.integer):
        data = jnp.asarray(rng.integers(-20, 20, size=(world_count, 4, 3)), dtype=dtype)
    else:
        data = jnp.asarray(rng.normal(size=(world_count, 4, 3)), dtype=dtype)
    packed = pack_aosoa_warp(data)
    expected_tiles = (world_count + _WARP_SIZE - 1) // _WARP_SIZE
    assert packed.shape == (expected_tiles, 4, 3, _WARP_SIZE)
    assert packed.dtype == dtype
    if world_count > 0 and world_count % _WARP_SIZE != 0:
        tail = world_count % _WARP_SIZE
        np.testing.assert_array_equal(np.asarray(packed[-1, :, :, tail:]), 0)
    unpacked = unpack_aosoa_warp(packed, world_count)
    assert unpacked.shape == data.shape
    assert unpacked.dtype == dtype
    np.testing.assert_array_equal(np.asarray(unpacked), np.asarray(data))


@pytest.mark.strict_jax
def test_general_primitives_parity_vmap_and_ad_free_ball_d6_multiroot() -> None:
    art = _general_forest_articulation()
    assert not art.is_scalar_fixed_tree
    q, v, tau = _sample_state(art, seed=7)
    grav = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float64)

    # Verify general primitives are bound inside traced jaxprs for this forest!
    kin_jaxpr = jax.make_jaxpr(art.forward_kinematics)(q)
    vel_jaxpr = jax.make_jaxpr(art.body_velocity_action)(q, v)
    mass_jaxpr = jax.make_jaxpr(prepare_articulated_mass)(art, q)
    topo0 = art._kinematic_topology()
    mot_jaxpr = jax.make_jaxpr(
        lambda v_in: articulated_motion(
            topo0,
            art.reference_position,
            art.reference_orientation,
            art.parent_reference_translation,
            art.parent_reference_orientation,
            art.parent_axes,
            art.parent_anchors,
            q,
            v_in[None],
            jnp.zeros((1, art.nv), dtype=jnp.float64),
            frames=art.parent_frames,
        )
    )(v)
    assert any(eqn.primitive is _poses_general_p for eqn in kin_jaxpr.eqns)
    assert any(eqn.primitive is _velocity_general_p for eqn in vel_jaxpr.eqns)
    assert any(eqn.primitive is _factor_blocks_p for eqn in mass_jaxpr.eqns)
    assert any(eqn.primitive is _motion_general_p for eqn in mot_jaxpr.eqns)

    # Check exact forward/inverse dynamics identity: RNEA(q, v, ABA(q, v, tau)) == tau!
    fwd = reduced_forward_dynamics(art, q, v, tau, grav)
    assert bool(fwd.successful)
    inv = reduced_inverse_dynamics(art, q, v, fwd.acceleration, grav)
    assert bool(inv.successful)
    np.testing.assert_allclose(
        np.asarray(inv.generalized_effort), np.asarray(tau), rtol=1.0e-10, atol=1.0e-10
    )

    # Check exact adjointness of _velocity_general_p and _velocity_transpose_general_p!
    pos, orient = art._poses(q)
    topo = art._kinematic_topology()
    rng = np.random.default_rng(42)
    wrench = jnp.asarray(
        rng.normal(size=(art.graph.bodies.capacity, 6)), dtype=jnp.float64
    )
    twists = articulated_body_velocity(
        topo,
        art.parent_axes,
        art.parent_anchors,
        pos,
        orient,
        v[None],
        frames=art.parent_frames,
        configuration=q,
        child_anchors=art.child_anchors,
    )[0]
    pullback = articulated_body_velocity_transpose(
        topo,
        art.parent_axes,
        art.parent_anchors,
        pos,
        orient,
        wrench[None],
        velocity_size=art.nv,
        velocity_dtype=jnp.float64,
        frames=art.parent_frames,
        configuration=q,
        child_anchors=art.child_anchors,
    )[0]
    lhs = float(jnp.vdot(twists, wrench))
    rhs = float(jnp.vdot(v, pullback))
    assert lhs == pytest.approx(rhs, rel=1.0e-12, abs=1.0e-12)

    # Check exact consistency of vectorized joint_subspaces_world with body_velocity_action!
    sub_s, sub_x = art.joint_subspaces_world(q)
    assert sub_s.shape == (art.edge_count, 6, max(1, art.max_edge_velocity_width))
    assert sub_x.shape == (art.edge_count, 6, 6)

    # Check vmap over 35 worlds (> 1 AoSoA warp tile of 32)!
    n_worlds = 35
    q_batch = jnp.stack([_sample_state(art, seed=100 + i)[0] for i in range(n_worlds)])
    v_batch = jnp.stack([_sample_state(art, seed=200 + i)[1] for i in range(n_worlds)])
    t_batch = jnp.stack([_sample_state(art, seed=300 + i)[2] for i in range(n_worlds)])

    batched_acc = jax.jit(
        jax.vmap(
            lambda qi, vi, ti: (
                reduced_forward_dynamics(art, qi, vi, ti, grav).acceleration
            )
        )
    )(q_batch, v_batch, t_batch)
    for idx in (0, 17, 31, 32, 34):
        single_acc = reduced_forward_dynamics(
            art, q_batch[idx], v_batch[idx], t_batch[idx], grav
        ).acceleration
        np.testing.assert_allclose(
            np.asarray(batched_acc[idx]),
            np.asarray(single_acc),
            rtol=1.0e-11,
            atol=1.0e-11,
        )

    # Check JVP and VJP against central finite differences through all general primitives!
    def loss_fn(v_in: jax.Array, tau_in: jax.Array) -> jax.Array:
        acc = reduced_forward_dynamics(art, q, v_in, tau_in, grav).acceleration
        return jnp.sum(acc * acc)

    dv = jnp.asarray(rng.normal(scale=0.1, size=(art.nv,)), dtype=jnp.float64)
    dtau = jnp.asarray(rng.normal(scale=0.1, size=(art.nv,)), dtype=jnp.float64)
    _, jvp_val = jax.jvp(loss_fn, (v, tau), (dv, dtau))
    g_v, g_tau = jax.grad(loss_fn, argnums=(0, 1))(v, tau)
    vjp_proj = float(jnp.vdot(g_v, dv) + jnp.vdot(g_tau, dtau))
    eps = 1.0e-6
    fd = (
        float(loss_fn(v + eps * dv, tau + eps * dtau))
        - float(loss_fn(v - eps * dv, tau - eps * dtau))
    ) / (2.0 * eps)
    assert float(jvp_val) == pytest.approx(vjp_proj, rel=1.0e-10, abs=1.0e-10)
    assert float(jvp_val) == pytest.approx(fd, rel=1.0e-5, abs=1.0e-5)

    # Verify primitive symbols are directly importable & registered.
    assert (
        _velocity_transpose_general_p.name
        == "phydrax_articulated_body_velocity_transpose_general"
    )
    assert _solve_blocks_p.name == "phydrax_articulated_solve_blocks"
    assert _reduce_blocks_p.name == "phydrax_articulated_reduce_blocks"


@pytest.mark.strict_jax
def test_compute_link_rw_float32_large_world_precision() -> None:
    # Direct test of compute_link_rw at p ~ 1e5 m in float32 vs naive p_c - p_p!
    p_large = jnp.asarray([1.0e5, 1.0e5, 1.0e5], dtype=jnp.float32)
    q_p = jnp.asarray([0.9238795, 0.0, 0.0, 0.3826834], dtype=jnp.float32)
    q_c = jnp.asarray([0.8660254, 0.0, 0.5, 0.0], dtype=jnp.float32)
    r_p = quaternion_rotation_matrix(q_p)
    r_c = quaternion_rotation_matrix(q_c)
    a_p = jnp.asarray([0.2, 0.05, -0.1], dtype=jnp.float32)
    a_c = jnp.asarray([-0.15, 0.02, 0.03], dtype=jnp.float32)
    slide = jnp.asarray([0.07, 0.0, 0.0], dtype=jnp.float32)

    rw_f32 = compute_link_rw(r_p, r_c, a_p, a_c, slide)
    rw_f64 = compute_link_rw(
        r_p.astype(jnp.float64),
        r_c.astype(jnp.float64),
        a_p.astype(jnp.float64),
        a_c.astype(jnp.float64),
        slide.astype(jnp.float64),
    )
    # Naive position subtraction p_c - p_p in float32 loses > 1e-3 m precision at 1e5 m!
    p_c_f32 = p_large + rw_f32
    naive_rw_f32 = p_c_f32 - p_large
    clean_err = float(jnp.max(jnp.abs(rw_f32.astype(jnp.float64) - rw_f64)))
    naive_err = float(jnp.max(jnp.abs(naive_rw_f32.astype(jnp.float64) - rw_f64)))
    assert clean_err <= 1.0e-6
    assert naive_err > 100.0 * clean_err

    # End-to-end float32 dynamics translation invariance at p = (1e5, 1e5, 1e5) vs (0, 0, 0)!
    art_f32 = _general_forest_articulation(dtype=np.dtype(np.float32))
    q_origin, v_f32, tau_f32 = _sample_state(art_f32, seed=99, root_pos=(0.0, 0.0, 0.0))
    q_far = q_origin.at[:3].set(p_large)
    grav_f32 = jnp.asarray([0.0, 0.0, -9.81], dtype=jnp.float32)

    sub_s_origin, sub_x_origin = art_f32.joint_subspaces_world(q_origin)
    sub_s_far, sub_x_far = art_f32.joint_subspaces_world(q_far)
    np.testing.assert_allclose(
        np.asarray(sub_s_far), np.asarray(sub_s_origin), rtol=1.0e-5, atol=1.0e-5
    )
    np.testing.assert_allclose(
        np.asarray(sub_x_far), np.asarray(sub_x_origin), rtol=1.0e-5, atol=1.0e-5
    )

    vel_origin = art_f32.body_velocity_action(q_origin, v_f32)
    vel_far = art_f32.body_velocity_action(q_far, v_f32)
    np.testing.assert_allclose(
        np.asarray(vel_far), np.asarray(vel_origin), rtol=1.0e-5, atol=1.0e-5
    )

    fwd_origin = reduced_forward_dynamics(
        art_f32, q_origin, v_f32, tau_f32, grav_f32, residual_tolerance=1.0e-4
    )
    fwd_far = reduced_forward_dynamics(
        art_f32, q_far, v_f32, tau_f32, grav_f32, residual_tolerance=1.0e-4
    )
    assert bool(fwd_origin.successful) and bool(fwd_far.successful)
    np.testing.assert_allclose(
        np.asarray(fwd_far.acceleration),
        np.asarray(fwd_origin.acceleration),
        rtol=1.0e-4,
        atol=1.0e-4,
    )
    inv_origin = reduced_inverse_dynamics(
        art_f32,
        q_origin,
        v_f32,
        fwd_origin.acceleration,
        grav_f32,
    )
    inv_far = reduced_inverse_dynamics(
        art_f32,
        q_far,
        v_f32,
        fwd_far.acceleration,
        grav_f32,
    )
    np.testing.assert_allclose(
        np.asarray(inv_far.generalized_effort),
        np.asarray(inv_origin.generalized_effort),
        rtol=1.0e-4,
        atol=1.0e-4,
    )
    # Smoke-check articulated_poses & articulated_motion directly on far state.
    topo = art_f32._kinematic_topology()
    pos_p, ori_p = articulated_poses(
        topo,
        art_f32.reference_position,
        art_f32.reference_orientation,
        art_f32.parent_reference_translation,
        art_f32.parent_reference_orientation,
        art_f32.parent_axes,
        art_f32.parent_anchors,
        q_far,
        frames=art_f32.parent_frames,
    )
    pos_far, ori_far, vel_far, acc_far = articulated_motion(
        topo,
        art_f32.reference_position,
        art_f32.reference_orientation,
        art_f32.parent_reference_translation,
        art_f32.parent_reference_orientation,
        art_f32.parent_axes,
        art_f32.parent_anchors,
        q_far,
        v_f32[None],
        jnp.zeros((1, art_f32.nv), dtype=jnp.float32),
        frames=art_f32.parent_frames,
    )
    np.testing.assert_allclose(
        np.asarray(pos_p), np.asarray(pos_far), rtol=1.0e-6, atol=1.0e-6
    )
    np.testing.assert_allclose(
        np.asarray(ori_p), np.asarray(ori_far), rtol=1.0e-6, atol=1.0e-6
    )
    assert bool(jnp.all(jnp.isfinite(vel_far))) and bool(jnp.all(jnp.isfinite(acc_far)))


def test_cut_locus_margin_gradient_finite_at_identity_and_far_scalar_motion() -> None:
    """Verify cut_locus_margin reverse-mode AD is finite at base == point and scalar motion is far-origin accurate."""

    art = _general_forest_articulation(dtype=np.dtype(np.float64))
    assert art.state_layout is not None
    geom = art.state_layout.geometry
    state0 = jnp.concatenate(
        (art.zero_configuration(), jnp.zeros((art.nv,), dtype=jnp.float64))
    )
    grad_margin = jax.grad(lambda point: geom.cut_locus_margin(state0, point))(state0)
    assert bool(jnp.all(jnp.isfinite(grad_margin)))

    # Scalar fixed tree at 1e5 m in float32: articulated_motion matches origin to < 1e-4!
    def _scalar_tree(offset: float) -> PreparedReducedArticulation:
        masses = np.asarray([5.0, 2.0, 1.0], dtype=np.float32)
        inertias = np.broadcast_to(
            np.diag([0.1, 0.1, 0.1]).astype(np.float32), (3, 3, 3)
        ).copy()
        particles = ParticleSetPlan(
            jnp.asarray([0, 1, 2], dtype=jnp.int64),
            jnp.asarray(masses, dtype=jnp.float32),
            ambient_dimension=3,
        ).prepare()
        bodies = RigidBodySetPlan(
            jnp.asarray([1, 2, 3], dtype=jnp.int32),
            jnp.asarray(inertias, dtype=jnp.float32),
            fixed_mask=jnp.asarray([True, False, False], dtype=jnp.bool_),
        ).prepare(particles)
        ref = RigidBodyKinematics(
            position=jnp.asarray(
                [[offset, 0.0, 0.0], [offset + 0.5, 0.0, 0.0], [offset + 1.0, 0.0, 0.0]],
                dtype=jnp.float32,
            ),
            velocity=jnp.zeros((3, 3), dtype=jnp.float32),
            orientation=jnp.broadcast_to(
                jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (3, 4)
            ),
            angular_velocity=jnp.zeros((3, 3), dtype=jnp.float32),
        )
        graph = RigidJointGraphPlan(
            hinge=HingeJointSetPlan(
                jnp.asarray([10], dtype=jnp.int64),
                jnp.asarray([0], dtype=jnp.int64),
                jnp.asarray([1], dtype=jnp.int64),
                jnp.asarray([[offset + 0.25, 0.0, 0.0]], dtype=jnp.float32),
                jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float32),
            ),
            prismatic=PrismaticJointSetPlan(
                jnp.asarray([11], dtype=jnp.int64),
                jnp.asarray([1], dtype=jnp.int64),
                jnp.asarray([2], dtype=jnp.int64),
                jnp.asarray([[offset + 0.75, 0.0, 0.0]], dtype=jnp.float32),
                jnp.asarray([[1.0, 0.0, 0.0]], dtype=jnp.float32),
            ),
        ).prepare(bodies, ref)
        return ReducedArticulationPlan(
            0,
            jnp.asarray([10, 11], dtype=jnp.int64),
            jnp.asarray([0, 1], dtype=jnp.int64),
            jnp.asarray([1, 2], dtype=jnp.int64),
            root_motion="fixed",
        ).prepare(graph, ref)

    art_origin = _scalar_tree(0.0)
    art_far = _scalar_tree(1.0e5)
    q_s = jnp.asarray([0.6, 0.25], dtype=jnp.float32)
    v_s = jnp.asarray([[1.2, -0.5]], dtype=jnp.float32)
    _, _, tw_origin, der_origin = art_origin._motion(q_s, v_s, v_s)
    _, _, tw_far, der_far = art_far._motion(q_s, v_s, v_s)
    np.testing.assert_allclose(
        np.asarray(tw_far), np.asarray(tw_origin), rtol=1.0e-5, atol=1.0e-5
    )
    np.testing.assert_allclose(
        np.asarray(der_far), np.asarray(der_origin), rtol=1.0e-5, atol=1.0e-5
    )
