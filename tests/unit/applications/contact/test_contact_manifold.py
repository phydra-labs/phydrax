#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

from phydrax.applications.contact._cone import ContactConeBranch
from phydrax.applications.contact._manifold import (
    ContactFrameTransport,
    ContactManifoldObservation,
    ContactManifoldPolicy,
    ContactManifoldState,
    record_contact_response,
    se3_midpoint_relative_displacement,
    update_contact_manifold,
)


_CATALOGUE = "manifold-test-catalogue"


def _frames(count: int) -> tuple[np.ndarray, np.ndarray]:
    normal = np.tile(np.asarray((0.0, 0.0, 1.0)), (count, 1))
    basis = np.tile(np.asarray(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))), (count, 1, 1))
    return normal, basis


def _observation(
    keys: tuple[int, ...],
    *,
    normal: Any | None = None,
    basis: Any | None = None,
    valid: Any | None = None,
    material: Any = 0,
    geometry: int = 0,
    catalogue: str = _CATALOGUE,
) -> ContactManifoldObservation:
    count = len(keys)
    default_normal, default_basis = _frames(count)
    witness = np.zeros((count, 2, 3))
    witness[:, 0, 0] = np.asarray(keys, dtype=np.float64)
    return ContactManifoldObservation(
        np.asarray(keys, dtype=np.int64),
        np.ones((count,), dtype=np.bool_) if valid is None else np.asarray(valid),
        default_normal if normal is None else np.asarray(normal),
        default_basis if basis is None else np.asarray(basis),
        witness,
        material,
        geometry,
        catalogue_id=catalogue,
    )


def _recorded(
    state: ContactManifoldState, keys: tuple[int, ...], impulses: Any
) -> ContactManifoldState:
    count = len(keys)
    return record_contact_response(
        state,
        np.asarray(keys, dtype=np.int64),
        np.asarray(impulses, dtype=np.float64),
        np.full((count,), int(ContactConeBranch.STICKING), dtype=np.int8),
        np.zeros((count, 2)),
        step_size=0.1,
    )


def _occupied_keys(state: ContactManifoldState) -> np.ndarray:
    return np.asarray(state.route_keys)[np.asarray(state.occupied)]


def test_birth_continuation_retention_death_and_resurrection() -> None:
    policy = ContactManifoldPolicy(retention_steps=2)
    state = ContactManifoldState.empty(4, catalogue_id=_CATALOGUE)
    born = update_contact_manifold(state, _observation((20, 10)), policy=policy)
    stored = _recorded(born.commit(), (10, 20), ((1.0, 0.2, 0.0), (2.0, 0.0, 0.1)))
    continued = update_contact_manifold(stored, _observation((10, 30)), policy=policy)
    retained = continued.commit()
    gone_once = update_contact_manifold(retained, _observation((10,)), policy=policy)
    resurrected = update_contact_manifold(
        gone_once.commit(), _observation((10, 30)), policy=policy
    )

    assert bool(born.successful) and int(born.born_count) == 2
    np.testing.assert_array_equal(_occupied_keys(born.commit()), (10, 20))
    np.testing.assert_allclose(continued.warm_start[0], (1.0, 0.2, 0.0))
    np.testing.assert_allclose(continued.warm_start[1], 0.0)
    np.testing.assert_array_equal(_occupied_keys(retained), (10, 20, 30))
    assert not bool(np.asarray(retained.active)[list(_occupied_keys(retained)).index(20)])
    assert 20 in np.asarray(gone_once.died_keys).tolist()
    assert int(resurrected.resurrected_count) == 1
    assert 30 in np.asarray(resurrected.resurrected_keys).tolist()
    assert (
        int(resurrected.candidate.transaction_revision)
        == int(gone_once.candidate.transaction_revision) + 1
    )


def test_observation_permutation_gives_identical_history() -> None:
    policy = ContactManifoldPolicy()
    state = _recorded(
        update_contact_manifold(
            ContactManifoldState.empty(4, catalogue_id=_CATALOGUE),
            _observation((5, 7, 9)),
            policy=policy,
        ).commit(),
        (5, 7, 9),
        ((1.0, 0.0, 0.0), (2.0, 0.1, 0.0), (3.0, 0.0, 0.2)),
    )
    forward = update_contact_manifold(state, _observation((5, 7, 9)), policy=policy)
    reverse = update_contact_manifold(state, _observation((9, 7, 5)), policy=policy)

    for name in ("route_keys", "occupied", "active", "impulse", "witness", "age"):
        np.testing.assert_array_equal(
            getattr(forward.candidate, name), getattr(reverse.candidate, name)
        )
    np.testing.assert_allclose(reverse.warm_start[0], forward.warm_start[2])


def test_overflow_duplicates_stale_geometry_and_catalogue_refuse() -> None:
    policy = ContactManifoldPolicy()
    state = ContactManifoldState.empty(2, catalogue_id=_CATALOGUE)
    overflow = update_contact_manifold(state, _observation((1, 2, 3)), policy=policy)
    duplicate = update_contact_manifold(state, _observation((4, 4)), policy=policy)
    advanced = update_contact_manifold(
        state, _observation((1,), geometry=3), policy=policy
    ).commit()
    stale = update_contact_manifold(
        advanced, _observation((1,), geometry=2), policy=policy
    )

    assert bool(overflow.active_overflow) and not bool(overflow.successful)
    assert int(duplicate.duplicate_count) == 2 and not bool(duplicate.successful)
    assert bool(stale.stale_geometry) and not bool(stale.successful)
    assert overflow.rollback() is state
    with pytest.raises(ValueError, match="not transferable across catalogues"):
        update_contact_manifold(
            state, _observation((1,), catalogue="other-catalogue"), policy=policy
        )


def test_material_revision_change_resets_warm_start() -> None:
    policy = ContactManifoldPolicy()
    state = _recorded(
        update_contact_manifold(
            ContactManifoldState.empty(2, catalogue_id=_CATALOGUE),
            _observation((1,)),
            policy=policy,
        ).commit(),
        (1,),
        ((1.0, 0.5, 0.0),),
    )
    changed = update_contact_manifold(
        state, _observation((1,), material=4), policy=policy
    )

    assert int(changed.material_changed_count) == 1
    np.testing.assert_array_equal(changed.warm_start, 0.0)
    assert int(changed.candidate.branch[0]) == int(ContactConeBranch.UNCLASSIFIED)


def _rotation_about_x(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.asarray(((1.0, 0.0, 0.0), (0.0, cosine, -sine), (0.0, sine, cosine)))


def _rotation_about_z(angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    return np.asarray(((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)))


def _world(normal: np.ndarray, basis: np.ndarray, impulse: np.ndarray) -> np.ndarray:
    return normal * impulse[0] + basis @ impulse[1:]


def test_normal_parallel_transport_is_basis_independent_and_objective() -> None:
    policy = ContactManifoldPolicy(frame_transport=ContactFrameTransport.NORMAL_PARALLEL)
    impulse = np.asarray((1.0, 0.3, -0.2))
    normal, basis = _frames(1)
    state = _recorded(
        update_contact_manifold(
            ContactManifoldState.empty(2, catalogue_id=_CATALOGUE),
            _observation((1,)),
            policy=policy,
        ).commit(),
        (1,),
        (impulse,),
    )
    old_world = _world(normal[0], basis[0], impulse)

    twisted_basis = _rotation_about_z(0.7) @ basis[0]
    twisted = update_contact_manifold(
        state, _observation((1,), basis=twisted_basis[None]), policy=policy
    )
    np.testing.assert_allclose(
        _world(normal[0], twisted_basis, np.asarray(twisted.warm_start[0])),
        old_world,
        atol=1.0e-12,
    )

    rotation = _rotation_about_x(0.4)
    rotated = update_contact_manifold(
        state,
        _observation(
            (1,),
            normal=(rotation @ normal[0])[None],
            basis=(rotation @ basis[0])[None],
        ),
        policy=policy,
    )
    np.testing.assert_allclose(rotated.warm_start[0], impulse, atol=1.0e-12)

    flipped = update_contact_manifold(
        state, _observation((1,), normal=-normal), policy=policy
    )
    assert int(flipped.frame_reset_count) == 1
    np.testing.assert_array_equal(flipped.warm_start, 0.0)


def test_material_frame_transport_preserves_local_components() -> None:
    policy = ContactManifoldPolicy(frame_transport=ContactFrameTransport.MATERIAL_FRAME)
    impulse = np.asarray((1.0, -0.3, 0.1))
    normal, basis = _frames(1)
    state = _recorded(
        update_contact_manifold(
            ContactManifoldState.empty(2, catalogue_id=_CATALOGUE),
            _observation((1,)),
            policy=policy,
        ).commit(),
        (1,),
        (impulse,),
    )
    rotation = _rotation_about_z(0.9)
    moved = update_contact_manifold(
        state, _observation((1,), basis=(rotation @ basis[0])[None]), policy=policy
    )

    np.testing.assert_allclose(moved.warm_start[0], impulse)
    np.testing.assert_allclose(
        _world(normal[0], rotation @ basis[0], np.asarray(moved.warm_start[0])),
        rotation @ _world(normal[0], basis[0], impulse),
        atol=1.0e-12,
    )


def test_update_and_record_are_jit_compatible() -> None:
    policy = ContactManifoldPolicy()
    state = ContactManifoldState.empty(3, catalogue_id=_CATALOGUE)
    observation = _observation((3, 1))

    def step(value: ContactManifoldState) -> ContactManifoldState:
        candidate = update_contact_manifold(value, observation, policy=policy).commit()
        return record_contact_response(
            candidate,
            observation.route_keys,
            jnp.ones((2, 3)),
            jnp.full((2,), int(ContactConeBranch.SLIDING), dtype=jnp.int8),
            jnp.ones((2, 2)),
            step_size=0.5,
        )

    eager = step(state)
    compiled = eqx.filter_jit(step)(state)

    for name in ("route_keys", "impulse", "slip", "branch", "transaction_revision"):
        np.testing.assert_array_equal(getattr(eager, name), getattr(compiled, name))
    np.testing.assert_allclose(eager.slip[np.asarray(eager.occupied)], 0.5)


def _quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle < 1.0e-12:
        return np.asarray(
            (1.0, 0.5 * rotvec[0], 0.5 * rotvec[1], 0.5 * rotvec[2]), dtype=np.float64
        )
    axis = rotvec / angle
    half = 0.5 * angle
    return np.concatenate(
        (np.asarray((np.cos(half),), dtype=np.float64), np.sin(half) * axis)
    )


def _rotmat_from_quat(quat: np.ndarray) -> np.ndarray:
    q = quat / np.linalg.norm(quat)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.asarray(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _quat_mul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lw, lv = left[0], left[1:]
    rw, rv = right[0], right[1:]
    return np.concatenate(
        (
            np.asarray((lw * rw - float(np.dot(lv, rv)),), dtype=np.float64),
            lw * rv + rw * lv + np.cross(lv, rv),
        )
    )


def _pose(position: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    return np.concatenate(
        (np.asarray(position, dtype=np.float64), _quat_from_rotvec(rotvec))
    )


def _compose_pose(rigid_g: np.ndarray, pose: np.ndarray) -> np.ndarray:
    rot_g = _rotmat_from_quat(rigid_g[3:7])
    pos = rot_g @ pose[:3] + rigid_g[:3]
    quat = _quat_mul(rigid_g[3:7], pose[3:7])
    return np.concatenate((pos, quat))


def test_se3_midpoint_pure_rolling_vanishes_vs_naive_linear_drift() -> None:
    radius = 0.5
    delta_theta = 0.3
    rotvec = np.asarray((0.0, delta_theta, 0.0), dtype=np.float64)
    rot_delta = _rotmat_from_quat(_quat_from_rotvec(rotvec))
    normal = np.asarray(((0.0, 0.0, 1.0),), dtype=np.float64)
    basis = np.asarray((((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),), dtype=np.float64)
    valid = np.asarray((True,), dtype=np.bool_)

    # Case 1: constant-screw rolling/pivoting about instantaneous contact point x_c = 0.
    p_prev = np.asarray((0.0, 0.0, radius), dtype=np.float64)
    p_curr = rot_delta @ p_prev
    x_c = np.asarray(((0.0, 0.0, 0.0),), dtype=np.float64)
    left_prev = _pose(p_prev, np.zeros(3, dtype=np.float64))[None]
    left_curr = _pose(p_curr, rotvec)[None]
    static_right = _pose(np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64))[
        None
    ]
    tangential, normal_disp = se3_midpoint_relative_displacement(
        left_prev, static_right, left_curr, static_right, x_c, normal, basis, valid
    )
    np.testing.assert_allclose(tangential, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(normal_disp, 0.0, atol=1.0e-12)

    # Contrast with naive linearized velocity at t_0: suffers large finite-rotation drift.
    naive_disp = (p_curr - p_prev) + np.cross(rotvec, x_c[0] - p_prev)
    assert abs(float(naive_disp[0])) > 1.0e-3
    assert abs(float(naive_disp[2])) > 2.0e-2

    # Case 2: counter-rotating rolling cylinders/spheres without slip at x_c = 0.
    gear_l_prev = _pose(np.asarray((0.0, 0.0, radius)), np.zeros(3))[None]
    gear_l_curr = _pose(np.asarray((0.0, 0.0, radius)), rotvec)[None]
    gear_r_prev = _pose(np.asarray((0.0, 0.0, -radius)), np.zeros(3))[None]
    gear_r_curr = _pose(np.asarray((0.0, 0.0, -radius)), -rotvec)[None]
    gear_tan, gear_nrm = se3_midpoint_relative_displacement(
        gear_l_prev, gear_r_prev, gear_l_curr, gear_r_curr, x_c, normal, basis, valid
    )
    np.testing.assert_allclose(gear_tan, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(gear_nrm, 0.0, atol=1.0e-12)

    # Case 3: flat straight-line COM rolling has zero normal lift-off (vs > 2e-2 naive)
    # and matches the exact O(theta^3/12) SE(3)-screw geodesic curvature analytically.
    flat_curr = _pose(np.asarray((radius * delta_theta, 0.0, radius)), rotvec)[None]
    flat_xc = np.asarray(((0.5 * radius * delta_theta, 0.0, 0.0),), dtype=np.float64)
    flat_tan, flat_nrm = se3_midpoint_relative_displacement(
        left_prev, static_right, flat_curr, static_right, flat_xc, normal, basis, valid
    )
    expected_curvature = (
        radius * delta_theta * (0.5 * delta_theta / np.tan(0.5 * delta_theta) - 1.0)
    )
    np.testing.assert_allclose(flat_nrm, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(flat_tan[0, 0], expected_curvature, atol=1.0e-14)
    np.testing.assert_allclose(flat_tan[0, 1], 0.0, atol=1.0e-14)


def test_se3_midpoint_comoving_grasped_pair_and_invariances() -> None:
    left_prev = _pose(
        np.asarray((0.35, -0.42, 0.61), dtype=np.float64),
        np.asarray((0.15, -0.25, 0.30), dtype=np.float64),
    )[None]
    right_prev = _pose(
        np.asarray((-0.55, 0.28, 0.88), dtype=np.float64),
        np.asarray((-0.20, 0.45, -0.10), dtype=np.float64),
    )[None]
    rigid_g = _pose(
        np.asarray((1.7, -2.3, 0.9), dtype=np.float64),
        np.asarray((0.55, -0.75, 0.60), dtype=np.float64),
    )
    left_curr = _compose_pose(rigid_g, left_prev[0])[None]
    right_curr = _compose_pose(rigid_g, right_prev[0])[None]
    x_c = np.asarray(((0.12, -0.15, 0.74),), dtype=np.float64)
    normal = np.asarray(((0.0, 0.0, 1.0),), dtype=np.float64)
    basis = np.asarray((((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),), dtype=np.float64)
    valid = np.asarray((True,), dtype=np.bool_)

    tan, nrm = se3_midpoint_relative_displacement(
        left_prev, right_prev, left_curr, right_curr, x_c, normal, basis, valid
    )
    np.testing.assert_allclose(tan, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(nrm, 0.0, atol=1.0e-12)

    # Pure sliding + normal approach plus left-right antisymmetry and origin invariance.
    slide_curr = _pose(
        left_prev[0, :3] + np.asarray((0.04, -0.03, 0.02), dtype=np.float64),
        np.asarray((0.15, -0.25, 0.30), dtype=np.float64),
    )[None]
    tan_s, nrm_s = se3_midpoint_relative_displacement(
        left_prev, right_prev, slide_curr, right_prev, x_c, normal, basis, valid
    )
    np.testing.assert_allclose(tan_s[0], (0.04, -0.03), atol=1.0e-12)
    np.testing.assert_allclose(nrm_s[0], 0.02, atol=1.0e-12)

    # Body-origin gauge invariance and left-right antisymmetry under general motion.
    gen_left_curr = _pose(
        np.asarray((0.48, -0.31, 0.55), dtype=np.float64),
        np.asarray((0.35, -0.10, 0.42), dtype=np.float64),
    )[None]
    gen_right_curr = _pose(
        np.asarray((-0.44, 0.39, 0.95), dtype=np.float64),
        np.asarray((-0.05, 0.62, 0.14), dtype=np.float64),
    )[None]
    t_ab, n_ab = se3_midpoint_relative_displacement(
        left_prev, right_prev, gen_left_curr, gen_right_curr, x_c, normal, basis, valid
    )
    t_ba, n_ba = se3_midpoint_relative_displacement(
        right_prev, left_prev, gen_right_curr, gen_left_curr, x_c, normal, basis, valid
    )
    np.testing.assert_allclose(t_ab, -t_ba, atol=1.0e-12)
    np.testing.assert_allclose(n_ab, -n_ba, atol=1.0e-12)

    offset_l = np.asarray((0.4, -0.7, 0.25), dtype=np.float64)
    shifted_prev = left_prev.copy()
    shifted_curr = gen_left_curr.copy()
    shifted_prev[0, :3] += _rotmat_from_quat(left_prev[0, 3:7]) @ offset_l
    shifted_curr[0, :3] += _rotmat_from_quat(gen_left_curr[0, 3:7]) @ offset_l
    t_sh, n_sh = se3_midpoint_relative_displacement(
        shifted_prev,
        right_prev,
        shifted_curr,
        gen_right_curr,
        x_c,
        normal,
        basis,
        valid,
    )
    np.testing.assert_allclose(t_sh, t_ab, atol=1.0e-12)
    np.testing.assert_allclose(n_sh, n_ab, atol=1.0e-12)


def test_se3_midpoint_near_pi_taylor_continuity_and_invalid_slots() -> None:
    angles = np.asarray((0.0, 1.0e-7, 0.099, 0.101, np.pi - 1.0e-3), dtype=np.float64)
    count = angles.shape[0] + 1  # Last slot is padded invalid with dummy zeros.
    left_prev = np.zeros((count, 7), dtype=np.float64)
    left_curr = np.zeros((count, 7), dtype=np.float64)
    right_pose = np.zeros((count, 7), dtype=np.float64)
    x_c = np.zeros((count, 3), dtype=np.float64)
    normal = np.zeros((count, 3), dtype=np.float64)
    basis = np.zeros((count, 3, 2), dtype=np.float64)
    valid = np.asarray((True,) * angles.shape[0] + (False,), dtype=np.bool_)

    for idx, angle in enumerate(angles):
        p0 = np.asarray((0.0, 0.0, 0.5), dtype=np.float64)
        rotvec = np.asarray((0.0, float(angle), 0.0), dtype=np.float64)
        rot_d = _rotmat_from_quat(_quat_from_rotvec(rotvec))
        # Exact constant-screw rotation about x_c = 0 plus pure x-slide of 0.05.
        left_prev[idx] = _pose(p0, np.zeros(3, dtype=np.float64))
        left_curr[idx] = _pose(
            rot_d @ p0 + np.asarray((0.05, 0.0, 0.0), dtype=np.float64), rotvec
        )
        right_pose[idx] = _pose(
            np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
        )
        normal[idx] = (0.0, 0.0, 1.0)
        basis[idx] = ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0))

    tan, nrm = se3_midpoint_relative_displacement(
        left_prev, right_pose, left_curr, right_pose, x_c, normal, basis, valid
    )
    assert bool(jnp.all(jnp.isfinite(tan))) and bool(jnp.all(jnp.isfinite(nrm)))
    # Padded invalid row with all-zero poses never traps and outputs exact zero.
    np.testing.assert_array_equal(tan[-1], 0.0)
    np.testing.assert_array_equal(nrm[-1], 0.0)
    # Zero rotation recovers exact pure translation (0.05, 0.0).
    np.testing.assert_allclose(tan[0], (0.05, 0.0), atol=1.0e-12)
    np.testing.assert_allclose(nrm[0], 0.0, atol=1.0e-12)
    # Smooth Taylor-to-exact continuity across theta = 0.1 threshold.
    assert abs(float(tan[2, 0] - tan[3, 0])) < 1.0e-4
    assert abs(float(nrm[2] - nrm[3])) < 1.0e-4
    # Near-pi rotation produces exact finite V(omega)^{-1} (0.05, 0, 0).
    theta_pi = float(angles[-1])
    half_cot = 0.5 * theta_pi / np.tan(0.5 * theta_pi)
    expected_near_pi_x = 0.05 * half_cot
    expected_near_pi_z = 0.5 * theta_pi * 0.05
    np.testing.assert_allclose(tan[-2, 0], expected_near_pi_x, atol=1.0e-11)
    np.testing.assert_allclose(nrm[-2], expected_near_pi_z, atol=1.0e-11)


def test_se3_midpoint_jvp_and_vjp_match_finite_differences() -> None:
    left_prev = jnp.asarray(
        (
            _pose(np.asarray((0.1, -0.2, 0.5)), np.asarray((0.05, 0.1, -0.05))),
            _pose(np.asarray((0.0, 0.0, 0.4)), np.zeros(3)),
            np.zeros(7, dtype=np.float64),
        ),
        dtype=jnp.float64,
    )
    right_prev = jnp.asarray(
        (
            _pose(np.asarray((-0.2, 0.1, -0.3)), np.asarray((-0.1, 0.05, 0.08))),
            _pose(np.zeros(3), np.zeros(3)),
            np.zeros(7, dtype=np.float64),
        ),
        dtype=jnp.float64,
    )
    left_curr = jnp.asarray(
        (
            _pose(np.asarray((0.25, -0.12, 0.52)), np.asarray((0.25, -0.18, 0.15))),
            _pose(np.asarray((0.01, 0.0, 0.4)), np.asarray((0.0, 1.0e-5, 0.0))),
            np.zeros(7, dtype=np.float64),
        ),
        dtype=jnp.float64,
    )
    right_curr = jnp.asarray(
        (
            _pose(np.asarray((-0.15, 0.18, -0.27)), np.asarray((0.02, -0.12, 0.22))),
            _pose(np.zeros(3), np.zeros(3)),
            np.zeros(7, dtype=np.float64),
        ),
        dtype=jnp.float64,
    )
    x_c = jnp.asarray(
        ((0.05, 0.0, 0.1), (0.005, 0.0, 0.0), (0.0, 0.0, 0.0)), dtype=jnp.float64
    )
    normal = jnp.asarray(
        ((0.0, 0.0, 1.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)), dtype=jnp.float64
    )
    basis = jnp.asarray(
        (
            ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),
            ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),
            ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        ),
        dtype=jnp.float64,
    )
    valid = jnp.asarray((True, True, False), dtype=jnp.bool_)

    def objective(
        l_curr: jax.Array, r_curr: jax.Array, pt: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return se3_midpoint_relative_displacement(
            left_prev, right_prev, l_curr, r_curr, pt, normal, basis, valid
        )

    rng = np.random.default_rng(7)
    t_l = jnp.asarray(rng.normal(size=left_curr.shape), dtype=jnp.float64)
    t_r = jnp.asarray(rng.normal(size=right_curr.shape), dtype=jnp.float64)
    t_p = jnp.asarray(rng.normal(size=x_c.shape), dtype=jnp.float64)

    (primal_t, primal_n), (jvp_t, jvp_n) = jax.jvp(
        objective, (left_curr, right_curr, x_c), (t_l, t_r, t_p)
    )
    eps = 1.0e-6
    plus_t, plus_n = objective(
        left_curr + eps * t_l, right_curr + eps * t_r, x_c + eps * t_p
    )
    minus_t, minus_n = objective(
        left_curr - eps * t_l, right_curr - eps * t_r, x_c - eps * t_p
    )
    fd_t = (plus_t - minus_t) / (2.0 * eps)
    fd_n = (plus_n - minus_n) / (2.0 * eps)
    assert bool(jnp.all(jnp.isfinite(jvp_t))) and bool(jnp.all(jnp.isfinite(jvp_n)))
    np.testing.assert_allclose(jvp_t, fd_t, rtol=1.0e-6, atol=1.0e-7)
    np.testing.assert_allclose(jvp_n, fd_n, rtol=1.0e-6, atol=1.0e-7)

    cot_t = jnp.asarray(rng.normal(size=primal_t.shape), dtype=jnp.float64)
    cot_n = jnp.asarray(rng.normal(size=primal_n.shape), dtype=jnp.float64)
    _, pullback = jax.vjp(objective, left_curr, right_curr, x_c)
    g_l, g_r, g_p = pullback((cot_t, cot_n))
    assert (
        bool(jnp.all(jnp.isfinite(g_l)))
        and bool(jnp.all(jnp.isfinite(g_r)))
        and bool(jnp.all(jnp.isfinite(g_p)))
    )
    np.testing.assert_array_equal(g_l[-1], 0.0)
    np.testing.assert_array_equal(g_r[-1], 0.0)
    np.testing.assert_array_equal(g_p[-1], 0.0)
    lhs = float(jnp.sum(cot_t * jvp_t) + jnp.sum(cot_n * jvp_n))
    rhs = float(jnp.sum(g_l * t_l) + jnp.sum(g_r * t_r) + jnp.sum(g_p * t_p))
    np.testing.assert_allclose(lhs, rhs, rtol=1.0e-11, atol=1.0e-12)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_se3_midpoint_strict_jax_dtypes(dtype: DTypeLike) -> None:
    left_prev = jnp.asarray(
        (_pose(np.asarray((0.0, 0.0, 0.5)), np.zeros(3)),), dtype=dtype
    )
    left_curr = jnp.asarray(
        (_pose(np.asarray((0.1, 0.0, 0.5)), np.asarray((0.0, 0.2, 0.0))),), dtype=dtype
    )
    right = jnp.asarray((_pose(np.zeros(3), np.zeros(3)),), dtype=dtype)
    x_c = jnp.asarray(((0.05, 0.0, 0.0),), dtype=dtype)
    normal = jnp.asarray(((0.0, 0.0, 1.0),), dtype=dtype)
    basis = jnp.asarray((((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),), dtype=dtype)
    valid = jnp.asarray((True,), dtype=jnp.bool_)

    eager_t, eager_n = se3_midpoint_relative_displacement(
        left_prev, right, left_curr, right, x_c, normal, basis, valid
    )
    jit_t, jit_n = eqx.filter_jit(se3_midpoint_relative_displacement)(
        left_prev, right, left_curr, right, x_c, normal, basis, valid
    )
    assert eager_t.dtype == jnp.dtype(dtype)
    assert eager_n.dtype == jnp.dtype(dtype)
    np.testing.assert_allclose(jit_t, eager_t, atol=1.0e-6)
    np.testing.assert_allclose(jit_n, eager_n, atol=1.0e-6)


def test_se3_anchored_rigid_transport_slip_and_elastic_energy() -> None:
    stiffness = 2.5e3
    policy = ContactManifoldPolicy(
        frame_transport=ContactFrameTransport.SE3_ANCHORED,
        anchor_stiffness=stiffness,
    )
    normal, basis = _frames(1)
    contact_world = np.asarray((0.2, -0.1, 0.0), dtype=np.float64)
    left_p0 = _pose(np.asarray((0.2, -0.1, 0.4)), np.asarray((0.1, -0.2, 0.3)))
    right_p0 = _pose(np.asarray((-0.3, 0.2, -0.2)), np.asarray((-0.15, 0.25, -0.1)))
    left_local = _rotmat_from_quat(left_p0[3:7]).T @ (contact_world - left_p0[:3])
    right_local = _rotmat_from_quat(right_p0[3:7]).T @ (contact_world - right_p0[:3])

    obs0 = ContactManifoldObservation(
        np.asarray((11,), dtype=np.int64),
        np.asarray((True,), dtype=np.bool_),
        normal,
        basis,
        np.zeros((1, 2, 3), dtype=np.float64),
        0,
        0,
        catalogue_id=_CATALOGUE,
        left_local_anchor=left_local[None],
        right_local_anchor=right_local[None],
        left_pose=left_p0[None],
        right_pose=right_p0[None],
    )
    born = update_contact_manifold(
        ContactManifoldState.empty(2, catalogue_id=_CATALOGUE), obs0, policy=policy
    )
    assert bool(born.successful)
    np.testing.assert_allclose(born.anchor_elastic_energy, 0.0, atol=1.0e-12)

    impulse = np.asarray((1.5, 0.4, -0.3), dtype=np.float64)
    stored = _recorded(born.commit(), (11,), (impulse,))

    # Step 1: rigidly co-moving grasped pair under arbitrary 3D rotation + translation,
    # with an extra in-plane tangent basis twist to test carrier-frame objectivity.
    rigid_g = _pose(np.asarray((0.9, -1.2, 0.6)), np.asarray((0.4, -0.5, 0.35)))
    rot_g = _rotmat_from_quat(rigid_g[3:7])
    left_p1 = _compose_pose(rigid_g, left_p0)
    right_p1 = _compose_pose(rigid_g, right_p0)
    rot_normal = (rot_g @ normal[0])[None]
    twist_in_plane = _rotation_about_z(0.65)
    rot_basis = (rot_g @ basis[0] @ twist_in_plane[:2, :2])[None]
    obs1 = ContactManifoldObservation(
        np.asarray((11,), dtype=np.int64),
        np.asarray((True,), dtype=np.bool_),
        rot_normal,
        rot_basis,
        np.zeros((1, 2, 3), dtype=np.float64),
        0,
        1,
        catalogue_id=_CATALOGUE,
        left_local_anchor=np.zeros((1, 3), dtype=np.float64),
        right_local_anchor=np.zeros((1, 3), dtype=np.float64),
        left_pose=left_p1[None],
        right_pose=right_p1[None],
    )
    comoving = update_contact_manifold(stored, obs1, policy=policy)
    assert bool(comoving.successful)
    np.testing.assert_allclose(comoving.candidate.slip[0], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(comoving.anchor_elastic_energy, 0.0, atol=1.0e-12)
    old_world_impulse = _world(normal[0], basis[0], impulse)
    new_world_impulse = _world(
        rot_normal[0], rot_basis[0], np.asarray(comoving.warm_start[0])
    )
    np.testing.assert_allclose(new_world_impulse, rot_g @ old_world_impulse, atol=1.0e-12)

    # Step 2: slide left body tangentially by (0.02, -0.01) along rotated basis.
    delta_t = np.asarray((0.02, -0.01), dtype=np.float64)
    slide_world = rot_basis[0] @ delta_t
    left_p2 = left_p1.copy()
    left_p2[:3] += slide_world
    obs2 = ContactManifoldObservation(
        np.asarray((11,), dtype=np.int64),
        np.asarray((True,), dtype=np.bool_),
        rot_normal,
        rot_basis,
        np.zeros((1, 2, 3), dtype=np.float64),
        0,
        2,
        catalogue_id=_CATALOGUE,
        left_local_anchor=np.zeros((1, 3), dtype=np.float64),
        right_local_anchor=np.zeros((1, 3), dtype=np.float64),
        left_pose=left_p2[None],
        right_pose=right_p1[None],
    )
    slid = update_contact_manifold(comoving.commit(), obs2, policy=policy)
    expected_energy = 0.5 * stiffness * float(np.dot(delta_t, delta_t))
    assert bool(slid.successful)
    np.testing.assert_allclose(slid.candidate.slip[0], delta_t, atol=1.0e-12)
    np.testing.assert_allclose(slid.anchor_elastic_energy, expected_energy, atol=1.0e-12)

    # Without anchor_stiffness, elastic energy defaults to 0.0.
    zero_k_policy = ContactManifoldPolicy(
        frame_transport=ContactFrameTransport.SE3_ANCHORED
    )
    slid_no_k = update_contact_manifold(comoving.commit(), obs2, policy=zero_k_policy)
    np.testing.assert_array_equal(slid_no_k.anchor_elastic_energy, 0.0)


def test_se3_anchored_validation_errors() -> None:
    with pytest.raises(ValueError, match="anchor_stiffness"):
        ContactManifoldPolicy(anchor_stiffness=0.0)
    with pytest.raises(ValueError, match="anchor_stiffness"):
        ContactManifoldPolicy(anchor_stiffness=-10.0)
    with pytest.raises(TypeError, match="anchor_stiffness"):
        ContactManifoldPolicy(anchor_stiffness=True)

    policy = ContactManifoldPolicy(frame_transport=ContactFrameTransport.SE3_ANCHORED)
    state = ContactManifoldState.empty(2, catalogue_id=_CATALOGUE, anchored=True)
    with pytest.raises(ValueError, match="local anchors and body poses"):
        update_contact_manifold(state, _observation((1,)), policy=policy)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_se3_anchored_update_jit_and_strict_jax(dtype: DTypeLike) -> None:
    policy = ContactManifoldPolicy(
        frame_transport=ContactFrameTransport.SE3_ANCHORED,
        anchor_stiffness=1.0e3,
    )
    state = ContactManifoldState.empty(
        3, catalogue_id=_CATALOGUE, dtype=dtype, anchored=True
    )
    normal = jnp.asarray(((0.0, 0.0, 1.0), (0.0, 0.0, 0.0)), dtype=dtype)
    basis = jnp.asarray(
        (
            ((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)),
            ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)),
        ),
        dtype=dtype,
    )
    obs = ContactManifoldObservation(
        jnp.asarray((7, 0), dtype=jnp.int64),
        jnp.asarray((True, False), dtype=jnp.bool_),
        normal,
        basis,
        jnp.zeros((2, 2, 3), dtype=dtype),
        0,
        0,
        catalogue_id=_CATALOGUE,
        left_local_anchor=jnp.asarray(((0.0, 0.0, -0.2), (0.0, 0.0, 0.0)), dtype=dtype),
        right_local_anchor=jnp.asarray(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)), dtype=dtype),
        left_pose=jnp.asarray(
            ((0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            dtype=dtype,
        ),
        right_pose=jnp.asarray(
            ((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
            dtype=dtype,
        ),
    )

    def run_step(value: ContactManifoldState) -> tuple[ContactManifoldState, jax.Array]:
        tr = update_contact_manifold(value, obs, policy=policy)
        recorded = record_contact_response(
            tr.commit(),
            obs.route_keys,
            jnp.asarray(((1.0, 0.1, 0.0), (0.0, 0.0, 0.0)), dtype=dtype),
            jnp.full((2,), int(ContactConeBranch.STICKING), dtype=jnp.int8),
            jnp.zeros((2, 2), dtype=dtype),
            step_size=jnp.asarray(0.01, dtype=dtype),
            valid=obs.valid,
        )
        return recorded, tr.anchor_elastic_energy

    eager_state, eager_energy = run_step(state)
    jit_state, jit_energy = eqx.filter_jit(run_step)(state)
    assert eager_energy.dtype == jnp.dtype(dtype)
    assert jit_state.left_local_anchor is not None
    assert eager_state.left_local_anchor is not None
    np.testing.assert_allclose(jit_energy, eager_energy, atol=1.0e-6)
    np.testing.assert_allclose(
        jit_state.left_local_anchor, eager_state.left_local_anchor, atol=1.0e-6
    )


@pytest.mark.strict_jax
def test_se3_anchored_jit_occupied_nonanchored_and_invalid_quaternions_refuse() -> None:
    anchored_policy = ContactManifoldPolicy(
        frame_transport=ContactFrameTransport.SE3_ANCHORED
    )
    normal, basis = _frames(1)
    unit_pose = jnp.asarray(((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),), dtype=jnp.float64)
    obs_valid = ContactManifoldObservation(
        jnp.asarray((11,), dtype=jnp.int64),
        jnp.asarray((True,), dtype=jnp.bool_),
        jnp.asarray(normal, dtype=jnp.float64),
        jnp.asarray(basis, dtype=jnp.float64),
        jnp.zeros((1, 2, 3), dtype=jnp.float64),
        0,
        1,
        catalogue_id=_CATALOGUE,
        left_local_anchor=jnp.zeros((1, 3), dtype=jnp.float64),
        right_local_anchor=jnp.zeros((1, 3), dtype=jnp.float64),
        left_pose=unit_pose,
        right_pose=unit_pose,
    )

    # 1. Under JIT, an occupied non-anchored state fails closed instead of silently succeeding.
    plain_state = update_contact_manifold(
        ContactManifoldState.empty(2, catalogue_id=_CATALOGUE, anchored=False),
        _observation((11,)),
        policy=ContactManifoldPolicy(),
    ).commit()
    assert bool(jnp.any(plain_state.occupied)) and plain_state.left_pose is None
    jit_refused = eqx.filter_jit(
        lambda st, ob: update_contact_manifold(st, ob, policy=anchored_policy)
    )(plain_state, obs_valid)
    assert not bool(jit_refused.successful)

    # 2. Active SE3_ANCHORED routes with zero or non-unit quaternions fail closed.
    empty_anchored = ContactManifoldState.empty(2, catalogue_id=_CATALOGUE, anchored=True)
    for bad_quat in (
        (0.0, 0.0, 0.0, 0.0),
        (2.0, 0.0, 0.0, 0.0),
    ):
        bad_pose = jnp.asarray(((0.0, 0.0, 0.0, *bad_quat),), dtype=jnp.float64)
        obs_bad_left = ContactManifoldObservation(
            jnp.asarray((11,), dtype=jnp.int64),
            jnp.asarray((True,), dtype=jnp.bool_),
            jnp.asarray(normal, dtype=jnp.float64),
            jnp.asarray(basis, dtype=jnp.float64),
            jnp.zeros((1, 2, 3), dtype=jnp.float64),
            0,
            1,
            catalogue_id=_CATALOGUE,
            left_local_anchor=jnp.zeros((1, 3), dtype=jnp.float64),
            right_local_anchor=jnp.zeros((1, 3), dtype=jnp.float64),
            left_pose=bad_pose,
            right_pose=unit_pose,
        )
        tr_bad = eqx.filter_jit(
            lambda st, ob: update_contact_manifold(st, ob, policy=anchored_policy)
        )(empty_anchored, obs_bad_left)
        assert not bool(tr_bad.successful)
        assert float(tr_bad.frame_residual) >= 1.0 - 1.0e-12
