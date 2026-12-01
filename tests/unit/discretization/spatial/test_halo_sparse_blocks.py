#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization import (
    SparseBlockTopologyPlan,
    TensorGridPlan,
    UniformCellAxisSpec,
)
from phydrax.discretization.spatial._halo_sparse_blocks import (
    evaluate_block_activity_summary,
    HaloSparseBlockTopologyPlan,
    sync_block_halos,
)


pytestmark = pytest.mark.strict_jax


def _make_3d_plan(
    *,
    grid_n: int = 16,
    block_n: int = 4,
    capacity: int = 32,
    periodic: bool = False,
    halo_width: int = 1,
    hysteresis_steps: int = 2,
    activity_threshold: float = 0.1,
) -> HaloSparseBlockTopologyPlan:
    grid_plan = TensorGridPlan(
        (
            UniformCellAxisSpec(grid_n, periodic=periodic),
            UniformCellAxisSpec(grid_n, periodic=periodic),
            UniformCellAxisSpec(grid_n, periodic=periodic),
        ),
        axis_names=("x", "y", "z"),
    )
    index_space = grid_plan.prepare_index_space(
        jnp.asarray([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], dtype=jnp.float64)
    )
    topo_plan = SparseBlockTopologyPlan(
        index_space,
        (block_n, block_n, block_n),
        capacity,
        layout=index_space.primary_entity_layout,
    )
    return HaloSparseBlockTopologyPlan(
        topo_plan,
        halo_width=halo_width,
        hysteresis_steps=hysteresis_steps,
        activity_threshold=activity_threshold,
        default_boundary_mode="periodic" if periodic else "ambient",
    )


def test_halo_plan_validation_and_fingerprint_determinism() -> None:
    plan_a = _make_3d_plan(halo_width=1, hysteresis_steps=3)
    plan_b = _make_3d_plan(halo_width=1, hysteresis_steps=3)
    plan_c = _make_3d_plan(halo_width=2, hysteresis_steps=3)
    assert plan_a.plan_id == plan_b.plan_id
    assert plan_a.plan_id != plan_c.plan_id
    assert plan_a.padded_block_shape == (6, 6, 6)
    assert plan_c.padded_block_shape == (8, 8, 8)

    with pytest.raises(ValueError, match="halo_width"):
        HaloSparseBlockTopologyPlan(plan_a.topology_plan, halo_width=5)
    with pytest.raises(ValueError, match="hysteresis_steps"):
        HaloSparseBlockTopologyPlan(plan_a.topology_plan, hysteresis_steps=-1)
    with pytest.raises(ValueError, match="activity_threshold"):
        HaloSparseBlockTopologyPlan(plan_a.topology_plan, activity_threshold=-0.5)
    with pytest.raises(ValueError, match="default_boundary_mode"):
        HaloSparseBlockTopologyPlan(
            plan_a.topology_plan,
            default_boundary_mode="invalid",  # ty: ignore[invalid-argument-type]
        )

    # 2D SparseBlockTopologyPlan is refused
    grid_2d = TensorGridPlan(
        (
            UniformCellAxisSpec(8, periodic=False),
            UniformCellAxisSpec(8, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare_index_space(jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64))
    topo_2d = SparseBlockTopologyPlan(grid_2d, (4, 4), 4)
    with pytest.raises(ValueError, match="3D"):
        HaloSparseBlockTopologyPlan(topo_2d)


def test_neighbor_lut_and_ambient_halo_sync_matches_dense() -> None:
    plan = _make_3d_plan(grid_n=16, block_n=4, capacity=16, periodic=False, halo_width=1)
    # 2x2x2 active cluster at block coords {1, 2}^3 plus an isolated corner block (0, 0, 0)
    coords = jnp.asarray(
        [
            [0, 0, 0],
            [1, 1, 1],
            [1, 1, 2],
            [1, 2, 1],
            [1, 2, 2],
            [2, 1, 1],
            [2, 1, 2],
            [2, 2, 1],
            [2, 2, 2],
        ],
        dtype=jnp.int32,
    )
    state = jax.jit(lambda c: plan.build_from_block_coordinates(c))(coords)
    assert bool(state.successful)
    assert int(state.active_block_count) == 9

    lut = np.asarray(state.neighbor_slots)
    active = np.asarray(state.block_active)
    for slot in np.flatnonzero(active):
        assert lut[slot, 13] == slot  # center offset (0, 0, 0)
    # Block (0, 0, 0) is at slot 0; its (+1, +1, +1) diagonal neighbor is (1, 1, 1) (slot 1),
    # while its (+1, 0, 0) face neighbor (1, 0, 0) is absent -> -1.
    assert lut[0, 26] == 1  # (+1, +1, +1)
    assert lut[0, 22] == -1  # (+1, 0, 0)

    # Populate dense ground truth and extract into sparse interior blocks
    gx, gy, gz = np.meshgrid(
        np.arange(16, dtype=np.float64),
        np.arange(16, dtype=np.float64),
        np.arange(16, dtype=np.float64),
        indexing="ij",
    )
    dense = jnp.asarray(1.0 + 2.0 * gx + 3.0 * gy + 5.0 * gz, dtype=jnp.float64)
    interior = state.extract_from_dense(dense, ambient_value=-7.0)
    padded = jax.jit(
        lambda s, v: sync_block_halos(s, v, ambient_value=-7.0, boundary_mode="ambient")
    )(state, interior)
    assert padded.shape == (16, 6, 6, 6)

    # Compare every halo voxel of every active block against dense support materialized with ambient=-7.0
    dense_sparse = np.asarray(state.materialize_dense(interior, ambient_value=-7.0))
    padded_host = np.asarray(padded)
    b_coords = np.asarray(state.block_coordinates)
    for slot in np.flatnonzero(active):
        bx0, by0, bz0 = 4 * b_coords[slot]
        for lx in range(-1, 5):
            for ly in range(-1, 5):
                for lz in range(-1, 5):
                    ix, iy, iz = bx0 + lx, by0 + ly, bz0 + lz
                    expected = (
                        dense_sparse[ix, iy, iz]
                        if (0 <= ix < 16 and 0 <= iy < 16 and 0 <= iz < 16)
                        else -7.0
                    )
                    assert padded_host[slot, lx + 1, ly + 1, lz + 1] == pytest.approx(
                        expected
                    )

    # Multi-channel (3-vector) halo sync preserves channel axis
    vec_interior = jnp.stack((interior, 2.0 * interior, -interior), axis=-1)
    vec_padded = sync_block_halos(
        state,
        vec_interior,
        ambient_value=jnp.asarray([1.0, 2.0, 3.0], dtype=jnp.float64),
        boundary_mode="ambient",
    )
    assert vec_padded.shape == (16, 6, 6, 6, 3)
    np.testing.assert_allclose(vec_padded[0, 0, 1, 1], np.array([1.0, 2.0, 3.0]))


def test_zero_gradient_and_periodic_halo_boundary_modes() -> None:
    # Zero-gradient Neumann boundary copies own boundary layer when neighbor is missing
    plan_open = _make_3d_plan(
        grid_n=8, block_n=4, capacity=8, periodic=False, halo_width=1
    )
    state_open = plan_open.build_from_block_coordinates(
        jnp.asarray([[0, 0, 0]], dtype=jnp.int32)
    )
    gx, gy, gz = np.meshgrid(
        np.arange(4, dtype=np.float64),
        np.arange(4, dtype=np.float64),
        np.arange(4, dtype=np.float64),
        indexing="ij",
    )
    interior = plan_open.allocate_interior(dtype=jnp.float64)
    interior = interior.at[0].set(jnp.asarray(10.0 + gx + 4.0 * gy + 16.0 * gz))
    padded_ng = sync_block_halos(state_open, interior, boundary_mode="zero-gradient")
    # Outer -X and +X halo faces match interior faces 0 and 3 identically
    np.testing.assert_allclose(padded_ng[0, 0, 1:5, 1:5], interior[0, 0, :, :])
    np.testing.assert_allclose(padded_ng[0, 5, 1:5, 1:5], interior[0, 3, :, :])
    # Outer corner (-1, -1, -1) matches own corner (0, 0, 0)
    np.testing.assert_allclose(padded_ng[0, 0, 0, 0], interior[0, 0, 0, 0])
    np.testing.assert_allclose(padded_ng[0, 5, 5, 5], interior[0, 3, 3, 3])

    # Periodic boundary wraps seamlessly across domain seams
    plan_per = _make_3d_plan(grid_n=8, block_n=4, capacity=8, periodic=True, halo_width=1)
    all_blocks = jnp.asarray(
        [[x, y, z] for x in range(2) for y in range(2) for z in range(2)],
        dtype=jnp.int32,
    )
    state_per = plan_per.build_from_block_coordinates(all_blocks)
    dx, dy, dz = np.meshgrid(
        np.arange(8, dtype=np.float64),
        np.arange(8, dtype=np.float64),
        np.arange(8, dtype=np.float64),
        indexing="ij",
    )
    dense = jnp.asarray(dx * 100.0 + dy * 10.0 + dz, dtype=jnp.float64)
    per_interior = state_per.extract_from_dense(dense)
    per_padded = np.asarray(
        sync_block_halos(state_per, per_interior, boundary_mode="periodic")
    )
    dense_host = np.asarray(dense)
    # Check block (0, 0, 0) at slot 0 wraps -1 halo to index 7
    np.testing.assert_allclose(per_padded[0, 0, 1:5, 1:5], dense_host[7, 0:4, 0:4])
    np.testing.assert_allclose(per_padded[0, 0, 0, 0], dense_host[7, 7, 7])
    np.testing.assert_allclose(per_padded[7, 5, 5, 5], dense_host[0, 0, 0])


def test_activity_summary_hysteresis_lifetimes_and_refresh_remap() -> None:
    plan = _make_3d_plan(
        grid_n=16,
        block_n=4,
        capacity=8,
        hysteresis_steps=2,
        activity_threshold=0.1,
    )
    state0 = plan.build_from_block_coordinates(
        jnp.asarray([[0, 0, 0], [2, 2, 2]], dtype=jnp.int32)
    )
    # Both blocks start with lifetime 2
    np.testing.assert_array_equal(np.asarray(state0.block_lifetimes[:2]), [2, 2])

    # Make block 0 quiet (0.0) and block 1 active (3.5)
    field = plan.allocate_interior(dtype=jnp.float64)
    field = field.at[1].set(jnp.asarray(3.5, dtype=jnp.float64))

    summary1 = evaluate_block_activity_summary(state0, field)
    assert int(summary1.active_block_count) == 1
    assert int(summary1.retained_block_count) == 2
    np.testing.assert_array_equal(np.asarray(summary1.next_lifetimes[:2]), [1, 2])

    # Step 1 refresh (1st inactive step): block 0 retained, lifetime decremented 2 -> 1
    refresh_fn = jax.jit(lambda s, f: plan.refresh_from_activity(s, f))
    trans1 = refresh_fn(state0, field)
    assert bool(trans1.successful)
    state1 = trans1.candidate
    assert int(state1.active_block_count) == 2
    np.testing.assert_array_equal(np.asarray(state1.block_lifetimes[:2]), [1, 2])
    field1 = trans1.remap_interior(field)
    np.testing.assert_allclose(field1[1], 3.5)

    # Step 2 refresh (2nd inactive step): block 0 still retained (h=2), lifetime 1 -> 0
    trans2 = refresh_fn(state1, field1)
    assert bool(trans2.successful)
    state2 = trans2.candidate
    assert int(state2.active_block_count) == 2
    np.testing.assert_array_equal(np.asarray(state2.block_lifetimes[:2]), [0, 2])
    field2 = trans2.remap_interior(field1)

    # Step 3 refresh (3rd inactive step): block 0 prev lifetime is 0 -> evicted; block 1 remaps to slot 0!
    trans3 = refresh_fn(state2, field2)
    assert bool(trans3.successful)
    state3 = trans3.candidate
    assert int(state3.active_block_count) == 1
    assert int(state3.generation) == 1
    np.testing.assert_array_equal(np.asarray(state3.block_coordinates[0]), [2, 2, 2])
    field3 = trans3.remap_interior(field2)
    np.testing.assert_allclose(field3[0], 3.5)
    np.testing.assert_allclose(field3[1], 0.0)


@pytest.mark.parametrize("hysteresis_steps", [0, 1, 2, 3], ids=lambda h: f"h{h}")
def test_hysteresis_exact_inactive_retention_schedule(hysteresis_steps: int) -> None:
    plan = _make_3d_plan(
        grid_n=16,
        block_n=4,
        capacity=8,
        hysteresis_steps=hysteresis_steps,
        activity_threshold=0.1,
    )
    state = plan.build_from_block_coordinates(
        jnp.asarray([[0, 0, 0], [2, 2, 2]], dtype=jnp.int32)
    )
    field = plan.allocate_interior(dtype=jnp.float64).at[1].set(2.0)
    refresh_fn = jax.jit(lambda s, f: plan.refresh_from_activity(s, f))

    # Block 0 must remain retained for exactly `hysteresis_steps` inactive steps.
    for step_idx in range(hysteresis_steps):
        trans = refresh_fn(state, field)
        assert bool(trans.successful)
        state = trans.candidate
        field = trans.remap_interior(field)
        assert int(state.active_block_count) == 2
        assert int(state.block_lifetimes[0]) == hysteresis_steps - 1 - step_idx

    # On inactive step `hysteresis_steps + 1`, block 0 is evicted.
    evict_trans = refresh_fn(state, field)
    assert bool(evict_trans.successful)
    assert int(evict_trans.candidate.active_block_count) == 1
    np.testing.assert_array_equal(
        np.asarray(evict_trans.candidate.block_coordinates[0]), [2, 2, 2]
    )


def test_extra_block_coordinates_resets_decayed_lifetime() -> None:
    plan = _make_3d_plan(
        grid_n=16,
        block_n=4,
        capacity=8,
        hysteresis_steps=2,
        activity_threshold=0.1,
    )
    state0 = plan.build_from_block_coordinates(
        jnp.asarray([[0, 0, 0], [2, 2, 2]], dtype=jnp.int32)
    )
    field = plan.allocate_interior(dtype=jnp.float64).at[1].set(2.0)

    # Decay block 0 over two inactive steps down to lifetime 0.
    t1 = plan.refresh_from_activity(state0, field)
    f1 = t1.remap_interior(field)
    t2 = plan.refresh_from_activity(t1.candidate, f1)
    f2 = t2.remap_interior(f1)
    np.testing.assert_array_equal(np.asarray(t2.candidate.block_lifetimes[:2]), [0, 2])

    # Requesting block [0, 0, 0] via extra_block_coordinates retains it AND resets lifetime to 2.
    extra = jnp.asarray([[0, 0, 0]], dtype=jnp.int32)
    t3 = jax.jit(
        lambda s, f, e: plan.refresh_from_activity(s, f, extra_block_coordinates=e)
    )(t2.candidate, f2, extra)
    assert bool(t3.successful)
    assert int(t3.candidate.active_block_count) == 2
    np.testing.assert_array_equal(np.asarray(t3.candidate.block_lifetimes[:2]), [2, 2])

    # Passing extra_valid=False must NOT reset lifetime on a decayed block.
    f3 = t3.remap_interior(f2)
    t4 = plan.refresh_from_activity(
        t3.candidate,
        f3,
        extra_block_coordinates=extra,
        extra_valid=jnp.asarray([False], dtype=jnp.bool_),
    )
    np.testing.assert_array_equal(np.asarray(t4.candidate.block_lifetimes[:2]), [1, 2])


def test_halo_width_two_and_dense_roundtrip() -> None:
    plan = _make_3d_plan(grid_n=16, block_n=4, capacity=8, halo_width=2)
    state = plan.build_from_block_coordinates(
        jnp.asarray([[0, 0, 0], [1, 0, 0]], dtype=jnp.int32)
    )
    rng = np.random.default_rng(7)
    dense = jnp.asarray(rng.standard_normal((16, 16, 16)), dtype=jnp.float64)
    interior = state.extract_from_dense(dense)
    rebuilt = state.materialize_dense(interior)
    np.testing.assert_allclose(rebuilt[:8, :4, :4], dense[:8, :4, :4])
    np.testing.assert_allclose(rebuilt[8:, :, :], 0.0)

    padded = sync_block_halos(state, interior, boundary_mode="ambient")
    assert padded.shape == (8, 8, 8, 8)
    # Block 0's +X 2-voxel halo (indices 6, 7) matches block 1's first 2 X slices (0, 1)
    np.testing.assert_allclose(padded[0, 6:8, 2:6, 2:6], interior[1, 0:2, :, :])
    # Block 1's -X 2-voxel halo (indices 0, 1) matches block 0's last 2 X slices (2, 3)
    np.testing.assert_allclose(padded[1, 0:2, 2:6, 2:6], interior[0, 2:4, :, :])
