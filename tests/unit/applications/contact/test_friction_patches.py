#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.typing import DTypeLike

from phydrax.applications.contact._friction_patch import (
    build_coplanar_friction_patches,
    ContactFrictionPatchPolicy,
)


def _orthonormal_frame(axis_z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    normal = axis_z / np.linalg.norm(axis_z)
    ref = (
        np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
        if abs(float(normal[0])) < 0.9
        else np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
    )
    e1 = np.cross(normal, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    return normal, e1, e2


def test_four_corner_rectangle_reduces_to_two_axial_extreme_anchors() -> None:
    normal, e1, e2 = _orthonormal_frame(np.asarray((0.3, -0.4, 0.85), dtype=np.float64))
    center = np.asarray((0.5, -0.2, 0.7), dtype=np.float64)
    half_len, half_wid = 1.0, 0.2
    corners = np.stack(
        (
            center - half_len * e1 - half_wid * e2,
            center - half_len * e1 + half_wid * e2,
            center + half_len * e1 - half_wid * e2,
            center + half_len * e1 + half_wid * e2,
        ),
        axis=0,
    )
    pairs = np.tile(np.asarray((2, 5), dtype=np.int32), (4, 1))
    normals = np.tile(normal, (4, 1))
    weights = np.asarray((1.0, 1.0, 2.0, 2.0), dtype=np.float64)
    valid = np.ones((4,), dtype=np.bool_)

    policy = ContactFrictionPatchPolicy(max_patches=8)
    result = build_coplanar_friction_patches(
        policy, pairs, corners, normals, weights, valid
    )

    assert bool(result.successful) and bool(result.finite) and not bool(result.overflow)
    assert int(jnp.sum(result.patch_valid)) == 1
    np.testing.assert_array_equal(result.patch_body_pairs[0], (2, 5))
    np.testing.assert_array_equal(result.contact_to_patch, (0, 0, 0, 0))
    np.testing.assert_array_equal(result.anchor_valid[0], (True, True))
    np.testing.assert_allclose(result.patch_normal[0], normal, atol=1.0e-12)
    np.testing.assert_allclose(result.patch_span[0], (2.0, 0.4), atol=1.0e-12)
    np.testing.assert_allclose(result.torsional_radius[0], 0.0, atol=1.0e-12)

    # Anchors lie at the two axial extremes with exact total load & 3D center of pressure.
    expected_extremes = np.sort(
        np.stack((center - half_len * e1, center + half_len * e1), axis=0), axis=0
    )
    actual_anchors = np.asarray(result.anchor_positions[0])
    np.testing.assert_allclose(
        np.sort(actual_anchors, axis=0), expected_extremes, atol=1.0e-12
    )
    w_anchors = np.asarray(result.anchor_normal_weights[0])
    np.testing.assert_allclose(np.sum(w_anchors), np.sum(weights), atol=1.0e-12)
    expected_cop = np.sum(weights[:, None] * corners, axis=0) / np.sum(weights)
    actual_cop = (
        w_anchors[0] * actual_anchors[0] + w_anchors[1] * actual_anchors[1]
    ) / np.sum(w_anchors)
    np.testing.assert_allclose(result.patch_centroid[0], expected_cop, atol=1.0e-12)
    np.testing.assert_allclose(actual_cop, expected_cop, atol=1.0e-12)

    # Input permutation produces identical patch geometry.
    perm = np.asarray((3, 0, 2, 1), dtype=np.int64)
    permuted = build_coplanar_friction_patches(
        policy, pairs[perm], corners[perm], normals[perm], weights[perm], valid[perm]
    )
    np.testing.assert_allclose(
        permuted.anchor_positions[0], result.anchor_positions[0], atol=1.0e-12
    )
    np.testing.assert_allclose(
        permuted.anchor_normal_weights[0], result.anchor_normal_weights[0], atol=1.0e-12
    )


def test_trapezoid_support_edge_averaging_preserves_3d_center_of_pressure() -> None:
    positions = np.asarray(
        (
            (-1.0, -0.4, 0.0),
            (-1.0, 0.4, 0.0),
            (1.0, 0.1, 0.0002),
            (1.0, 0.3, 0.0002),
        ),
        dtype=np.float64,
    )
    pairs = np.tile(np.asarray((0, 1), dtype=np.int32), (4, 1))
    normals = np.tile(np.asarray((0.0, 0.0, 1.0), dtype=np.float64), (4, 1))
    weights = np.asarray((1.5, 2.5, 1.0, 3.0), dtype=np.float64)
    valid = np.ones((4,), dtype=np.bool_)

    policy = ContactFrictionPatchPolicy(max_patches=4, coplanarity_tolerance_m=1.0e-3)
    result = build_coplanar_friction_patches(
        policy, pairs, positions, normals, weights, valid
    )
    assert bool(result.successful) and bool(result.anchor_valid[0, 1])
    w_anc = np.asarray(result.anchor_normal_weights[0])
    p_anc = np.asarray(result.anchor_positions[0])
    np.testing.assert_allclose(np.sum(w_anc), np.sum(weights), atol=1.0e-12)
    expected_moment = np.sum(weights[:, None] * positions, axis=0)
    actual_moment = w_anc[0] * p_anc[0] + w_anc[1] * p_anc[1]
    np.testing.assert_allclose(actual_moment, expected_moment, atol=1.0e-12)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_narrow_100_to_1_rectangle_float64_stability(dtype: DTypeLike) -> None:
    normal, e1, e2 = _orthonormal_frame(np.asarray((0.2, 0.3, 0.9), dtype=np.float64))
    phi = 0.63
    axis_long = np.cos(phi) * e1 + np.sin(phi) * e2
    axis_short = -np.sin(phi) * e1 + np.cos(phi) * e2
    center = np.asarray((1.2, -0.8, 0.4), dtype=np.float64)
    half_long, half_short = 0.5, 0.005  # 100:1 aspect ratio
    corners = np.stack(
        (
            center - half_long * axis_long - half_short * axis_short,
            center - half_long * axis_long + half_short * axis_short,
            center + half_long * axis_long - half_short * axis_short,
            center + half_long * axis_long + half_short * axis_short,
        ),
        axis=0,
    )
    pairs = jnp.tile(jnp.asarray((1, 4), dtype=jnp.int32)[None, :], (4, 1))
    positions = jnp.asarray(corners, dtype=dtype)
    normals = jnp.tile(jnp.asarray(normal, dtype=dtype)[None, :], (4, 1))
    weights = jnp.ones((4,), dtype=dtype)
    valid = jnp.ones((4,), dtype=jnp.bool_)

    policy = ContactFrictionPatchPolicy(max_patches=4)
    result = build_coplanar_friction_patches(
        policy, pairs, positions, normals, weights, valid
    )
    assert result.anchor_positions.dtype == jnp.dtype(dtype)
    assert bool(result.successful) and bool(result.anchor_valid[0, 1])
    tol = 1.0e-5 if jnp.dtype(dtype) == jnp.float32 else 1.0e-12
    np.testing.assert_allclose(result.patch_span[0], (1.0, 0.01), atol=tol)
    anchor_dir = np.asarray(result.anchor_positions[0, 1] - result.anchor_positions[0, 0])
    anchor_dir = anchor_dir / np.linalg.norm(anchor_dir)
    np.testing.assert_allclose(abs(float(np.dot(anchor_dir, axis_long))), 1.0, atol=tol)


def test_square_and_point_patches_reduce_to_single_anchor_with_torsional_radius() -> None:
    # Rotated 1m x 1m square has equal tangent eigenvalues -> 1 anchor + torsional radius.
    phi = 0.41
    c, s = np.cos(phi), np.sin(phi)
    e1 = np.asarray((c, s, 0.0), dtype=np.float64)
    e2 = np.asarray((-s, c, 0.0), dtype=np.float64)
    square = np.stack(
        (
            -0.5 * e1 - 0.5 * e2,
            0.5 * e1 - 0.5 * e2,
            0.5 * e1 + 0.5 * e2,
            -0.5 * e1 + 0.5 * e2,
        ),
        axis=0,
    )
    pairs = np.tile(np.asarray((0, 3), dtype=np.int32), (4, 1))
    normals = np.tile(np.asarray((0.0, 0.0, 1.0), dtype=np.float64), (4, 1))
    weights = np.asarray((2.0, 2.0, 2.0, 2.0), dtype=np.float64)
    valid = np.ones((4,), dtype=np.bool_)

    policy = ContactFrictionPatchPolicy(max_patches=4, enable_torsional_budget=True)
    res_sq = build_coplanar_friction_patches(
        policy, pairs, square, normals, weights, valid
    )
    assert bool(res_sq.successful)
    np.testing.assert_array_equal(res_sq.anchor_valid[0], (True, False))
    np.testing.assert_allclose(res_sq.anchor_positions[0, 0], 0.0, atol=1.0e-12)
    np.testing.assert_allclose(res_sq.anchor_normal_weights[0], (8.0, 0.0), atol=1.0e-12)
    assert float(res_sq.torsional_radius[0]) > 0.5

    no_torsion = ContactFrictionPatchPolicy(max_patches=4, enable_torsional_budget=False)
    res_no_t = build_coplanar_friction_patches(
        no_torsion, pairs, square, normals, weights, valid
    )
    np.testing.assert_array_equal(res_no_t.torsional_radius[0], 0.0)

    # Single point contact -> 1 anchor with zero torsional radius.
    res_pt = build_coplanar_friction_patches(
        policy,
        np.asarray(((1, 2),), dtype=np.int32),
        np.asarray(((0.2, -0.3, 0.4),), dtype=np.float64),
        np.asarray(((0.0, 0.0, 1.0),), dtype=np.float64),
        np.asarray((5.0,), dtype=np.float64),
        np.asarray((True,), dtype=np.bool_),
    )
    assert bool(res_pt.successful)
    np.testing.assert_array_equal(res_pt.anchor_valid[0], (True, False))
    np.testing.assert_allclose(
        res_pt.anchor_positions[0, 0], (0.2, -0.3, 0.4), atol=1.0e-12
    )
    np.testing.assert_allclose(res_pt.anchor_normal_weights[0], (5.0, 0.0), atol=1.0e-12)
    np.testing.assert_allclose(res_pt.torsional_radius[0], 0.0, atol=1.0e-12)


def test_tilted_noncoplanar_faces_canonical_pairs_and_untouched_inputs() -> None:
    # Pair (4, 1) and (1, 4) canonicalize to (1, 4); tilted face & offset plane split;
    # distinct pair (1, 5) splits; invalid padded row is ignored; inputs untouched.
    tilt = 0.25  # cos(0.25) ~ 0.9689 < 0.995
    n_z = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
    n_tilted = np.asarray((0.0, np.sin(tilt), np.cos(tilt)), dtype=np.float64)
    pairs = np.asarray(((4, 1), (1, 4), (1, 4), (1, 4), (1, 5), (0, 0)), dtype=np.int32)
    positions = np.asarray(
        (
            (-0.5, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            (0.0, 0.0, 0.05),  # Parallel plane separated by 5 cm > 1 mm
            (0.0, 0.2, 0.0),  # Tilted face
            (0.0, 0.0, 0.0),  # Distinct body pair
            (99.0, 99.0, 99.0),  # Invalid padded row
        ),
        dtype=np.float64,
    )
    normals = np.asarray(
        (-n_z, n_z, n_z, n_tilted, n_z, np.zeros(3, dtype=np.float64)), dtype=np.float64
    )
    normals_snapshot = normals.copy()
    weights = np.asarray((1.0, 1.0, 2.0, 3.0, 4.0, 0.0), dtype=np.float64)
    valid = np.asarray((True, True, True, True, True, False), dtype=np.bool_)

    policy = ContactFrictionPatchPolicy(max_patches=8)
    result = build_coplanar_friction_patches(
        policy, pairs, positions, normals, weights, valid
    )
    assert bool(result.successful) and not bool(result.overflow)
    assert int(jnp.sum(result.patch_valid)) == 4
    assert int(result.contact_to_patch[0]) == int(result.contact_to_patch[1])
    assert int(result.contact_to_patch[2]) != int(result.contact_to_patch[0])
    assert int(result.contact_to_patch[3]) != int(result.contact_to_patch[0])
    assert int(result.contact_to_patch[4]) != int(result.contact_to_patch[0])
    assert int(result.contact_to_patch[5]) == -1
    np.testing.assert_array_equal(normals, normals_snapshot)


def test_max_patches_overflow_fails_closed() -> None:
    pairs = np.asarray(((0, 1), (0, 2), (0, 3)), dtype=np.int32)
    positions = np.zeros((3, 3), dtype=np.float64)
    normals = np.tile(np.asarray((0.0, 0.0, 1.0), dtype=np.float64), (3, 1))
    weights = np.ones((3,), dtype=np.float64)
    valid = np.ones((3,), dtype=np.bool_)

    policy = ContactFrictionPatchPolicy(max_patches=2)
    result = build_coplanar_friction_patches(
        policy, pairs, positions, normals, weights, valid
    )
    assert bool(result.overflow)
    assert not bool(result.successful)
    assert not bool(jnp.any(result.patch_valid))
    assert not bool(jnp.any(result.anchor_valid))
    np.testing.assert_array_equal(result.contact_to_patch, (-1, -1, -1))
    np.testing.assert_array_equal(result.patch_margin, 0.0)


def test_patch_margin_detects_near_reclustering_boundary() -> None:
    policy = ContactFrictionPatchPolicy(
        normal_cosine_threshold=0.995,
        coplanarity_tolerance_m=1.0e-3,
        span_degeneracy_tolerance_m=1.0e-5,
        max_patches=4,
    )
    pairs = np.asarray(((0, 1), (0, 1)), dtype=np.int32)
    normals = np.tile(np.asarray((0.0, 0.0, 1.0), dtype=np.float64), (2, 1))
    weights = np.ones((2,), dtype=np.float64)
    valid = np.ones((2,), dtype=np.bool_)

    # Well inside coplanarity tolerance -> margin == 1e-3.
    pos_clean = np.asarray(((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0)), dtype=np.float64)
    clean = build_coplanar_friction_patches(
        policy, pairs, pos_clean, normals, weights, valid
    )
    assert float(clean.patch_margin) >= 9.9e-4

    # Just outside coplanarity tolerance (1.05 mm > 1.0 mm) -> splits into 2 patches
    # and patch_margin detects the 5e-5 near-reclustering boundary.
    pos_near_split = np.asarray(((-0.5, 0.0, 0.0), (0.5, 0.0, 1.05e-3)), dtype=np.float64)
    near_split = build_coplanar_friction_patches(
        policy, pairs, pos_near_split, normals, weights, valid
    )
    assert int(jnp.sum(near_split.patch_valid)) == 2
    assert 0.0 < float(near_split.patch_margin) < 1.0e-4

    # Just outside normal cosine threshold -> splits into 2 patches with tiny margin.
    near_angle = float(np.arccos(0.9949))
    n_near = np.asarray(
        ((0.0, 0.0, 1.0), (0.0, np.sin(near_angle), np.cos(near_angle))),
        dtype=np.float64,
    )
    near_tilt = build_coplanar_friction_patches(
        policy, pairs, pos_clean, n_near, weights, valid
    )
    assert int(jnp.sum(near_tilt.patch_valid)) == 2
    assert 0.0 < float(near_tilt.patch_margin) < 2.0e-4


@pytest.mark.strict_jax
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_friction_patches_jit_and_fixed_branch_ad(dtype: DTypeLike) -> None:
    policy = ContactFrictionPatchPolicy(max_patches=4)
    pairs = jnp.asarray(((0, 1), (0, 1), (0, 1), (0, 1), (0, 0)), dtype=jnp.int32)
    positions = jnp.asarray(
        (
            (-1.0, -0.2, 0.0),
            (-1.0, 0.2, 0.0),
            (1.0, -0.2, 0.0),
            (1.0, 0.2, 0.0),
            (0.0, 0.0, 0.0),
        ),
        dtype=dtype,
    )
    normals = jnp.asarray(
        (
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0),
        ),
        dtype=dtype,
    )
    weights = jnp.asarray((1.0, 1.5, 2.0, 2.5, 0.0), dtype=dtype)
    valid = jnp.asarray((True, True, True, True, False), dtype=jnp.bool_)

    eager = build_coplanar_friction_patches(
        policy, pairs, positions, normals, weights, valid
    )
    compiled = eqx.filter_jit(build_coplanar_friction_patches)(
        policy, pairs, positions, normals, weights, valid
    )
    assert eager.anchor_positions.dtype == jnp.dtype(dtype)
    np.testing.assert_allclose(
        compiled.anchor_positions, eager.anchor_positions, atol=1.0e-6
    )
    np.testing.assert_allclose(
        compiled.anchor_normal_weights, eager.anchor_normal_weights, atol=1.0e-6
    )

    if jnp.dtype(dtype) == jnp.float64:

        def smooth_outputs(pos: jax.Array, w: jax.Array) -> tuple[jax.Array, jax.Array]:
            res = build_coplanar_friction_patches(policy, pairs, pos, normals, w, valid)
            return res.anchor_positions, res.anchor_normal_weights

        t_pos = jnp.asarray(
            (
                (0.1, -0.05, 0.0),
                (-0.04, 0.08, 0.0),
                (0.07, 0.03, 0.0),
                (-0.02, -0.06, 0.0),
                (1.0, 1.0, 1.0),
            ),
            dtype=jnp.float64,
        )
        t_w = jnp.asarray((0.1, -0.2, 0.15, -0.05, 1.0), dtype=jnp.float64)
        (primal_p, primal_w), (jvp_p, jvp_w) = jax.jvp(
            smooth_outputs, (positions, weights), (t_pos, t_w)
        )
        eps = 1.0e-6
        plus_p, plus_w = smooth_outputs(positions + eps * t_pos, weights + eps * t_w)
        minus_p, minus_w = smooth_outputs(positions - eps * t_pos, weights - eps * t_w)
        np.testing.assert_allclose(
            jvp_p, (plus_p - minus_p) / (2.0 * eps), rtol=1.0e-5, atol=1.0e-6
        )
        np.testing.assert_allclose(
            jvp_w, (plus_w - minus_w) / (2.0 * eps), rtol=1.0e-5, atol=1.0e-6
        )

        cot_p = jnp.ones_like(primal_p)
        cot_w = jnp.ones_like(primal_w)
        _, pullback = jax.vjp(smooth_outputs, positions, weights)
        g_pos, g_w = pullback((cot_p, cot_w))
        assert bool(jnp.all(jnp.isfinite(g_pos))) and bool(jnp.all(jnp.isfinite(g_w)))
        np.testing.assert_array_equal(g_pos[-1], 0.0)
        np.testing.assert_array_equal(g_w[-1], 0.0)


def test_policy_input_validation_and_empty_or_invalid_batches() -> None:
    with pytest.raises(ValueError, match="normal_cosine_threshold"):
        ContactFrictionPatchPolicy(normal_cosine_threshold=0.0)
    with pytest.raises(ValueError, match="coplanarity_tolerance_m"):
        ContactFrictionPatchPolicy(coplanarity_tolerance_m=-1.0e-4)
    with pytest.raises(ValueError, match="span_degeneracy_tolerance_m"):
        ContactFrictionPatchPolicy(span_degeneracy_tolerance_m=0.0)
    with pytest.raises(ValueError, match="max_patches"):
        ContactFrictionPatchPolicy(max_patches=0)
    with pytest.raises(TypeError, match="enable_torsional_budget"):
        ContactFrictionPatchPolicy(enable_torsional_budget=1)  # ty: ignore[invalid-argument-type]

    policy = ContactFrictionPatchPolicy(max_patches=4)
    empty = build_coplanar_friction_patches(
        policy,
        np.zeros((0, 2), dtype=np.int32),
        np.zeros((0, 3), dtype=np.float64),
        np.zeros((0, 3), dtype=np.float64),
        np.zeros((0,), dtype=np.float64),
        np.zeros((0,), dtype=np.bool_),
    )
    assert bool(empty.successful) and bool(empty.finite) and not bool(empty.overflow)
    assert empty.contact_to_patch.shape == (0,)

    # Negative normal weight or zero normal on a valid contact fails finite & successful.
    bad_w = build_coplanar_friction_patches(
        policy,
        np.asarray(((0, 1),), dtype=np.int32),
        np.zeros((1, 3), dtype=np.float64),
        np.asarray(((0.0, 0.0, 1.0),), dtype=np.float64),
        np.asarray((-1.0,), dtype=np.float64),
        np.asarray((True,), dtype=np.bool_),
    )
    assert not bool(bad_w.finite) and not bool(bad_w.successful)


def test_swapped_body_pairs_flip_normal_and_coincident_tie_breaking_invariance() -> None:
    policy = ContactFrictionPatchPolicy(max_patches=8)
    n_pos = np.asarray((0.0, 0.0, 1.0), dtype=np.float64)

    # (2, 5, +n) and (5, 2, -n) represent the same oriented interface -> merge into 1 patch.
    merged = build_coplanar_friction_patches(
        policy,
        np.asarray(((2, 5), (5, 2)), dtype=np.int32),
        np.asarray(((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0)), dtype=np.float64),
        np.asarray((n_pos, -n_pos), dtype=np.float64),
        np.asarray((1.0, 2.0), dtype=np.float64),
        np.asarray((True, True), dtype=np.bool_),
    )
    assert bool(merged.successful)
    assert int(jnp.sum(merged.patch_valid)) == 1
    np.testing.assert_array_equal(merged.patch_body_pairs[0], (2, 5))
    np.testing.assert_allclose(merged.patch_normal[0], n_pos, atol=1.0e-12)
    np.testing.assert_array_equal(merged.contact_to_patch, (0, 0))

    # (2, 5, +n) and (5, 2, +n) have opposite canonical normals -> split into 2 patches.
    split = build_coplanar_friction_patches(
        policy,
        np.asarray(((2, 5), (5, 2)), dtype=np.int32),
        np.asarray(((-0.5, 0.0, 0.0), (0.5, 0.0, 0.0)), dtype=np.float64),
        np.asarray((n_pos, n_pos), dtype=np.float64),
        np.asarray((1.0, 2.0), dtype=np.float64),
        np.asarray((True, True), dtype=np.bool_),
    )
    assert bool(split.successful)
    assert int(jnp.sum(split.patch_valid)) == 2
    assert int(split.contact_to_patch[0]) != int(split.contact_to_patch[1])

    # Coincident contact positions with distinct normals/weights remain permutation-invariant.
    pairs = np.asarray(((1, 3), (1, 3), (1, 3)), dtype=np.int32)
    positions = np.zeros((3, 3), dtype=np.float64)
    normals = np.asarray(
        ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), dtype=np.float64
    )
    weights = np.asarray((3.0, 2.0, 1.0), dtype=np.float64)
    valid = np.ones((3,), dtype=np.bool_)
    base = build_coplanar_friction_patches(
        policy, pairs, positions, normals, weights, valid
    )
    for perm in ((2, 1, 0), (1, 2, 0), (2, 0, 1)):
        idx = np.asarray(perm, dtype=np.int64)
        alt = build_coplanar_friction_patches(
            policy, pairs[idx], positions[idx], normals[idx], weights[idx], valid[idx]
        )
        np.testing.assert_allclose(alt.patch_normal, base.patch_normal, atol=1.0e-12)
        np.testing.assert_allclose(
            alt.anchor_normal_weights, base.anchor_normal_weights, atol=1.0e-12
        )
