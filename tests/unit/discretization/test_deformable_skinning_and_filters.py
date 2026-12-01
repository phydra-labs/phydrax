#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Strict-JAX unit tests for tetrahedral/surface skinning and element filters."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization.contact._element_filter import (
    ANY_BODY_ID,
    DeformableElementFilterPlan,
    ElementExclusionRule,
    pack_element_filter_key,
    pack_element_filter_keys,
    unpack_element_filter_key,
)
from phydrax.discretization.fem._deformable_skinning import (
    compute_area_weighted_vertex_normals,
    evaluate_skinned_positions,
    pullback_skinned_forces,
    skinning_duality_evidence,
    SurfaceSkinningPlan,
    TetrahedralSkinningPlan,
)


pytestmark = pytest.mark.strict_jax


def _unit_cube_6tet() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    tets = np.array(
        [
            [0, 1, 3, 7],
            [0, 3, 2, 7],
            [0, 2, 6, 7],
            [0, 6, 4, 7],
            [0, 4, 5, 7],
            [0, 5, 1, 7],
        ],
        dtype=np.int32,
    )
    return verts, tets


def _rotation_matrix_z(angle: float) -> np.ndarray:
    c, s = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def test_tetrahedral_skinning_interior_affine_and_virtual_work_duality() -> None:
    sim_rest, tets = _unit_cube_6tet()
    skinned_rest = np.array(
        [
            [0.25, 0.25, 0.25],
            [0.7, 0.3, 0.6],
            [0.5, 0.5, 0.5],  # on shared internal diagonal
            [0.0, 0.5, 0.25],  # on boundary face
            [1.0, 1.0, 1.0],  # corner vertex
        ],
        dtype=np.float64,
    )
    prepared = TetrahedralSkinningPlan(sim_rest, tets, skinned_rest).prepare()

    assert prepared.outside_count == 0
    assert prepared.max_extrapolation_distance == pytest.approx(0.0, abs=1e-14)
    assert prepared.max_binding_residual < 1e-12
    assert not bool(jnp.any(prepared.outside_mask))

    # Rest pose exact reproduction under JIT
    reconstructed = jax.jit(lambda x: evaluate_skinned_positions(prepared, x))(
        jnp.asarray(sim_rest, dtype=jnp.float64)
    )
    np.testing.assert_allclose(
        np.asarray(reconstructed), skinned_rest, rtol=1e-12, atol=1e-12
    )

    # Arbitrary affine deformation (rotation + shear + translation) must map identically
    affine = _rotation_matrix_z(0.55) @ np.array(
        [[1.2, 0.15, -0.05], [0.0, 0.9, 0.1], [0.05, -0.08, 1.15]], dtype=np.float64
    )
    shift = np.array([0.4, -0.3, 0.7], dtype=np.float64)
    sim_deformed = jnp.asarray(sim_rest @ affine.T + shift, dtype=jnp.float64)
    expected_skinned = skinned_rest @ affine.T + shift
    actual_skinned = evaluate_skinned_positions(prepared, sim_deformed)
    np.testing.assert_allclose(
        np.asarray(actual_skinned), expected_skinned, rtol=1e-12, atol=1e-12
    )

    # Exact virtual-work duality and force/moment balance
    rng = np.random.default_rng(11)
    sim_var = jnp.asarray(rng.normal(size=sim_rest.shape), dtype=jnp.float64)
    skin_forces = jnp.asarray(rng.normal(size=skinned_rest.shape), dtype=jnp.float64)
    evidence = skinning_duality_evidence(prepared, sim_deformed, sim_var, skin_forces)
    assert bool(evidence.finite)
    assert bool(evidence.valid)
    assert float(evidence.relative_residual) < 1e-13
    assert float(evidence.force_balance_defect) < 1e-13
    assert float(evidence.moment_balance_defect) < 1e-13

    # Reverse-mode AD gradient matches exact pullback_skinned_forces
    grad_pos = jax.grad(
        lambda x: jnp.sum(evaluate_skinned_positions(prepared, x) * skin_forces)
    )(sim_deformed)
    pulled = pullback_skinned_forces(prepared, skin_forces)
    np.testing.assert_allclose(
        np.asarray(grad_pos), np.asarray(pulled), rtol=1e-12, atol=1e-12
    )


def test_tetrahedral_skinning_outside_extrapolation_and_clamp() -> None:
    sim_rest, tets = _unit_cube_6tet()
    skinned_rest = np.array(
        [
            [0.3, 0.4, 0.5],  # inside
            [1.25, 0.5, 0.5],  # outside +x face by 0.25
            [0.5, -0.15, 0.5],  # outside -y face by 0.15
        ],
        dtype=np.float64,
    )
    extrap = TetrahedralSkinningPlan(sim_rest, tets, skinned_rest).prepare()
    assert extrap.outside_count == 2
    np.testing.assert_array_equal(
        np.asarray(extrap.outside_mask), np.array([False, True, True], dtype=np.bool_)
    )
    assert extrap.max_extrapolation_distance == pytest.approx(0.25, rel=1e-12, abs=1e-12)
    assert extrap.max_binding_residual < 1e-12
    np.testing.assert_allclose(
        np.asarray(extrap.evaluate(jnp.asarray(sim_rest, dtype=jnp.float64))),
        skinned_rest,
        rtol=1e-12,
        atol=1e-12,
    )

    clamped = TetrahedralSkinningPlan(
        sim_rest, tets, skinned_rest, clamp_outside_to_surface=True
    ).prepare()
    assert clamped.outside_count == 2
    assert clamped.max_extrapolation_distance == pytest.approx(0.25, rel=1e-12, abs=1e-12)
    bary = np.asarray(clamped.barycentric)
    assert np.all(bary >= -1e-12)
    np.testing.assert_allclose(np.sum(bary, axis=1), 1.0, atol=1e-12)
    clamped_pos = np.asarray(clamped.evaluate(jnp.asarray(sim_rest, dtype=jnp.float64)))
    np.testing.assert_allclose(clamped_pos[1], np.array([1.0, 0.5, 0.5]), atol=1e-12)
    np.testing.assert_allclose(clamped_pos[2], np.array([0.5, 0.0, 0.5]), atol=1e-12)

    with pytest.raises(ValueError, match="allow_extrapolation"):
        TetrahedralSkinningPlan(
            sim_rest, tets, skinned_rest, allow_extrapolation=False
        ).prepare()


def test_surface_skinning_curved_normals_equivariance_and_duality() -> None:
    # 4-triangle pyramid roof so apex normal is area-weighted across 4 non-coplanar faces.
    sim_rest = np.array(
        [
            [0.0, 0.0, 0.3],  # apex
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]],
        dtype=np.int32,
    )
    normals = compute_area_weighted_vertex_normals(
        jnp.asarray(sim_rest, dtype=jnp.float64), jnp.asarray(tris, dtype=jnp.int32)
    )
    # By symmetry, apex normal must point strictly along +z.
    np.testing.assert_allclose(
        np.asarray(normals[0]), np.array([0.0, 0.0, 1.0]), atol=1e-12
    )

    # Create skinned vertices with both zero and nonzero offsets along smooth normals.
    n_np = np.asarray(normals)
    p_on = 0.3 * sim_rest[0] + 0.4 * sim_rest[1] + 0.3 * sim_rest[2]
    n_mid = 0.4 * n_np[0] + 0.3 * n_np[2] + 0.3 * n_np[3]
    n_mid = n_mid / np.linalg.norm(n_mid)
    p_off_pos = 0.4 * sim_rest[0] + 0.3 * sim_rest[2] + 0.3 * sim_rest[3] + 0.08 * n_mid
    n_other = 0.2 * n_np[0] + 0.5 * n_np[3] + 0.3 * n_np[4]
    n_other = n_other / np.linalg.norm(n_other)
    p_off_neg = 0.2 * sim_rest[0] + 0.5 * sim_rest[3] + 0.3 * sim_rest[4] - 0.05 * n_other
    skinned_rest = np.stack((p_on, p_off_pos, p_off_neg), axis=0)

    prepared = SurfaceSkinningPlan(sim_rest, tris, skinned_rest).prepare()
    assert prepared.has_nonzero_normal_offset
    assert prepared.max_binding_residual < 1e-10

    reconstructed = evaluate_skinned_positions(
        prepared, jnp.asarray(sim_rest, dtype=jnp.float64)
    )
    np.testing.assert_allclose(
        np.asarray(reconstructed), skinned_rest, rtol=1e-10, atol=1e-10
    )

    # Rigid rotation + translation equivariance
    rot = _rotation_matrix_z(0.9)
    shift = np.array([-0.5, 0.25, 1.1], dtype=np.float64)
    sim_rot = jnp.asarray(sim_rest @ rot.T + shift, dtype=jnp.float64)
    skin_rot = evaluate_skinned_positions(prepared, sim_rot)
    np.testing.assert_allclose(
        np.asarray(skin_rot), skinned_rest @ rot.T + shift, rtol=1e-10, atol=1e-10
    )

    # Deform mesh non-rigidly and verify exact virtual-work duality & torque equilibrium
    sim_def = jnp.asarray(
        sim_rest
        + np.array(
            [
                [0.05, -0.02, 0.12],
                [0.08, 0.03, -0.04],
                [-0.02, 0.06, 0.02],
                [-0.06, -0.01, 0.05],
                [0.01, -0.05, -0.03],
            ],
            dtype=np.float64,
        ),
        dtype=jnp.float64,
    )
    rng = np.random.default_rng(23)
    sim_var = jnp.asarray(rng.normal(size=sim_rest.shape), dtype=jnp.float64)
    skin_forces = jnp.asarray(rng.normal(size=skinned_rest.shape), dtype=jnp.float64)
    evidence = skinning_duality_evidence(prepared, sim_def, sim_var, skin_forces)
    assert bool(evidence.finite)
    assert bool(evidence.valid)
    assert float(evidence.relative_residual) < 1e-12
    assert float(evidence.force_balance_defect) < 1e-12
    assert float(evidence.moment_balance_defect) < 1e-12

    # Missing sim_positions must fail closed when normal offsets are nonzero
    with pytest.raises(ValueError, match="requires sim_positions"):
        pullback_skinned_forces(prepared, skin_forces)

    # Zero-offset surface skinning pullback succeeds without sim_positions
    zero_off = SurfaceSkinningPlan(sim_rest, tris, p_on[None, :]).prepare()
    assert not zero_off.has_nonzero_normal_offset
    pb_zero = pullback_skinned_forces(zero_off, skin_forces[:1])
    np.testing.assert_allclose(
        np.asarray(jnp.sum(pb_zero, axis=0)),
        np.asarray(skin_forces[0]),
        rtol=1e-12,
        atol=1e-12,
    )


def test_element_filter_tet_tet_expansion_and_jit_binary_search() -> None:
    _, tets_a = _unit_cube_6tet()
    tets_b = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int32)
    rule = ElementExclusionRule(
        10, "tetrahedron", 20, "tetrahedron", left_indices=[0], right_indices=[1]
    )
    prepared = DeformableElementFilterPlan(
        [rule],
        tetrahedral_meshes={10: tets_a, 20: tets_b},
    ).prepare()

    # Deterministic lexicographic sorting of int64 key pairs
    lk = np.asarray(prepared.sorted_left_keys, dtype=np.int64)
    rk = np.asarray(prepared.sorted_right_keys, dtype=np.int64)
    assert lk.dtype == np.int64 and rk.dtype == np.int64
    assert prepared.pair_count == 1 + 4 + 4  # direct + 4 VT (10->20) + 4 VT (20->10)
    for i in range(prepared.pair_count - 1):
        assert (int(lk[i]), int(rk[i])) < (int(lk[i + 1]), int(rk[i + 1]))

    # Verify all 4 vertices of tet 0 (body 10) vs tet 1 (body 20) in both query orders
    tet0_verts = tets_a[0]
    v_keys_10 = pack_element_filter_keys(10, "vertex", tet0_verts)
    t1_key_20 = pack_element_filter_keys(20, "tetrahedron", 1)

    def _query_excluded(left_k: jnp.ndarray, right_k: jnp.ndarray) -> jnp.ndarray:
        return prepared.is_excluded(left_k, right_k)

    jitted_excluded = jax.jit(_query_excluded)
    assert bool(jnp.all(jitted_excluded(v_keys_10, t1_key_20)))
    assert bool(jnp.all(jitted_excluded(t1_key_20, v_keys_10)))

    # Reverse VT direction: all 4 vertices of tet 1 (body 20) vs tet 0 (body 10)
    v_keys_20 = pack_element_filter_keys(20, "vertex", tets_b[1])
    t0_key_10 = pack_element_filter_keys(10, "tetrahedron", 0)
    assert bool(jnp.all(prepared.is_excluded(v_keys_20, t0_key_10)))

    # Unexcluded vertex (vertex 2 is not in tet 0 = [0, 1, 3, 7]) vs tet 1 (body 20)
    unrelated_v = pack_element_filter_keys(10, "vertex", jnp.array([2, 4, 5, 6]))
    assert not bool(jnp.any(prepared.is_excluded(unrelated_v, t1_key_20)))

    # Unexcluded tet 0 on body 20
    t0_key_20 = pack_element_filter_keys(20, "tetrahedron", 0)
    assert not bool(jnp.any(prepared.is_excluded(v_keys_10, t0_key_20)))


def test_element_filter_tri_tri_vt_ee_wildcards_and_roundtrip() -> None:
    tris_a = np.array([[0, 1, 2], [2, 1, 3]], dtype=np.int32)
    tris_b = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)

    tri_rule = ElementExclusionRule(
        1, "triangle", 2, "triangle", left_indices=[0], right_indices=[0]
    )
    body_rule = ElementExclusionRule(1, "triangle", 99, "body", left_indices=[1])
    all_rule = ElementExclusionRule(7, "all", 8, "all")
    global_rule = ElementExclusionRule(50, "vertex", ANY_BODY_ID, "all", left_indices=[3])

    prepared = DeformableElementFilterPlan(
        [tri_rule, body_rule, all_rule, global_rule],
        triangle_meshes={1: tris_a, 2: tris_b},
    ).prepare()

    # Check pack/unpack exact roundtrip
    key = pack_element_filter_key(12345, "triangle", 987654)
    assert unpack_element_filter_key(key) == (12345, "triangle", 987654)

    # Check tri-tri VT expansion (3 verts of tri 0 on body 1 vs tri 0 on body 2)
    v_a = pack_element_filter_keys(1, "vertex", tris_a[0])
    t_b0 = pack_element_filter_keys(2, "triangle", 0)
    assert bool(jnp.all(prepared.is_excluded(v_a, t_b0)))

    # Check tri-tri EE expansion (all 3x3 = 9 edge pairs between tri 0 on body 1 and tri 0 on body 2)
    _, tri_edges_1 = prepared.triangle_edges_for_body(1)
    _, tri_edges_2 = prepared.triangle_edges_for_body(2)
    e1 = pack_element_filter_keys(1, "edge", tri_edges_1[0])
    e2 = pack_element_filter_keys(2, "edge", tri_edges_2[0])
    assert bool(jnp.all(prepared.is_excluded(e1[:, None], e2[None, :])))

    # Non-excluded tri 1 on body 1 vs tri 1 on body 2: vertex 3 is not in tri 0!
    v3_a = pack_element_filter_keys(1, "vertex", 3)
    t_b1 = pack_element_filter_keys(2, "triangle", 1)
    assert not bool(prepared.is_excluded(v3_a, t_b1))

    # Body wildcard: vertex 3 (belongs to tri 1 of body 1) vs any feature on body 99
    assert bool(
        prepared.is_excluded(
            pack_element_filter_keys(1, "vertex", 3),
            pack_element_filter_keys(99, "tetrahedron", 42),
        )
    )
    # Vertex 0 does NOT belong to tri 1 = [2, 1, 3] of body 1 -> not excluded vs body 99
    assert not bool(
        prepared.is_excluded(
            pack_element_filter_keys(1, "vertex", 0),
            pack_element_filter_keys(99, "tetrahedron", 42),
        )
    )

    # All-body wildcard between bodies 7 and 8
    assert bool(
        prepared.is_excluded(
            pack_element_filter_keys(7, "vertex", 12),
            pack_element_filter_keys(8, "triangle", 5),
        )
    )
    # Global wildcard: vertex 3 on body 50 excluded against any body/feature
    assert bool(
        prepared.is_excluded(
            pack_element_filter_keys(50, "vertex", 3),
            pack_element_filter_keys(777, "edge", 4),
        )
    )
    assert not bool(
        prepared.is_excluded(
            pack_element_filter_keys(50, "vertex", 4),
            pack_element_filter_keys(777, "edge", 4),
        )
    )

    # Empty filter returns all False cleanly
    empty = DeformableElementFilterPlan([]).prepare()
    assert empty.pair_count == 0
    assert not bool(
        jnp.any(
            empty.is_excluded(
                pack_element_filter_keys(0, "vertex", jnp.arange(4)),
                pack_element_filter_keys(1, "triangle", jnp.arange(4)),
            )
        )
    )


def test_skinning_and_filter_validation_refusals() -> None:
    sim_rest, tets = _unit_cube_6tet()
    # Inverted rest tet (swap vertices 2 and 3)
    bad_tets = tets.copy()
    bad_tets[0, 2], bad_tets[0, 3] = bad_tets[0, 3], bad_tets[0, 2]
    with pytest.raises(ValueError, match="positive finite volume"):
        TetrahedralSkinningPlan(sim_rest, bad_tets, np.zeros((1, 3), dtype=np.float64))

    # Degenerate rest triangle
    bad_tri_pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="positive finite area"):
        SurfaceSkinningPlan(
            bad_tri_pts,
            np.array([[0, 1, 2]], dtype=np.int32),
            np.zeros((1, 3), dtype=np.float64),
        )

    # Missing mesh topology for tetrahedron rule
    rule = ElementExclusionRule(0, "tetrahedron", 1, "body", left_indices=[0])
    with pytest.raises(ValueError, match="Tetrahedral mesh topology"):
        DeformableElementFilterPlan([rule]).prepare()


def test_skinning_plan_ids_distinguish_float32_and_float64() -> None:
    sim_rest_64, tets = _unit_cube_6tet()
    skin_rest_64 = np.array([[0.25, 0.25, 0.25], [0.6, 0.4, 0.5]], dtype=np.float64)
    sim_rest_32 = sim_rest_64.astype(np.float32)
    skin_rest_32 = skin_rest_64.astype(np.float32)

    tet_plan_64 = TetrahedralSkinningPlan(sim_rest_64, tets, skin_rest_64)
    tet_plan_32 = TetrahedralSkinningPlan(sim_rest_32, tets, skin_rest_32)
    assert tet_plan_64.plan_id != tet_plan_32.plan_id
    assert tet_plan_64.prepare().prepared_id != tet_plan_32.prepare().prepared_id

    surf_sim_64 = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64
    )
    surf_tris = np.array([[0, 1, 2]], dtype=np.int32)
    surf_skin_64 = np.array([[0.25, 0.25, 0.02]], dtype=np.float64)
    surf_plan_64 = SurfaceSkinningPlan(surf_sim_64, surf_tris, surf_skin_64)
    surf_plan_32 = SurfaceSkinningPlan(
        surf_sim_64.astype(np.float32), surf_tris, surf_skin_64.astype(np.float32)
    )
    assert surf_plan_64.plan_id != surf_plan_32.plan_id
    assert surf_plan_64.prepare().prepared_id != surf_plan_32.prepare().prepared_id


def test_pack_element_filter_keys_validates_host_and_masks_traced_sentinels() -> None:
    with pytest.raises(ValueError, match="body_ids"):
        pack_element_filter_keys(-1, "vertex", 0)
    with pytest.raises(ValueError, match="element_indices"):
        pack_element_filter_keys(3, "vertex", -1)

    # ANY_BODY_ID roundtrips identically through scalar and vectorized packers.
    any_scalar = pack_element_filter_key(ANY_BODY_ID, "all", 0)
    any_vec = int(np.asarray(pack_element_filter_keys(ANY_BODY_ID, "all", 0)))
    assert any_vec == any_scalar
    assert unpack_element_filter_key(any_vec) == (ANY_BODY_ID, "all", 0)

    # Under jax.jit, negative sentinels are masked to their bitfield and never
    # clobber the kind or body bitfields or flip the int64 sign bit.
    @jax.jit
    def _pack_traced(body: jnp.ndarray, elem: jnp.ndarray) -> jnp.ndarray:
        return pack_element_filter_keys(body, "triangle", elem)

    key_neg_elem = int(
        np.asarray(
            _pack_traced(
                jnp.asarray(42, dtype=jnp.int64),
                jnp.asarray(-1, dtype=jnp.int64),
            )
        )
    )
    assert key_neg_elem >= 0
    assert unpack_element_filter_key(key_neg_elem) == (42, "triangle", 0xFFFFFFFF)

    key_neg_body = int(
        np.asarray(
            _pack_traced(
                jnp.asarray(-1, dtype=jnp.int64),
                jnp.asarray(7, dtype=jnp.int64),
            )
        )
    )
    assert key_neg_body >= 0
    body_u, kind_u, elem_u = unpack_element_filter_key(key_neg_body)
    assert kind_u == "triangle"
    assert elem_u == 7
    assert body_u == ANY_BODY_ID
