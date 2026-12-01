#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for the hierarchical support-graph island splitter and graph BFS impact."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.discretization.particle._core import ParticleSetPlan
from phydrax.discretization.particle._island_splitter import (
    build_rigid_topology_split_proposal,
    commit_island_split_to_topology_pool,
    compute_graph_impact_damage,
    PreparedSupportGraph,
    split_support_graph_islands,
    SupportGraphHierarchyPlan,
)
from phydrax.discretization.particle._rigid_body import RigidBodySetPlan
from phydrax.discretization.particle._rigid_joints import (
    FixedJointSetPlan,
    RigidJointGraphPlan,
)
from phydrax.discretization.particle._rigid_topology import (
    apply_rigid_topology_transactions,
    BreakableRigidJointLawPlan,
    RigidTopologyPlan,
)
from phydrax.discretization.particle._topology_events import (
    initialize_topology_event_record,
    TopologyEventPlan,
    TopologyPoolState,
)


def _archway_hierarchy() -> PreparedSupportGraph:
    """5-support-chunk grounded archway with 2-level LOD parent hierarchy.

    Tree layout:
      0: root archway (super-support)
        1: left arm (super-support) -> support chunks 3 (left pillar), 4 (left shoulder)
        5: keystone (support chunk, direct child of root)
        2: right arm (super-support) -> support chunks 6 (right shoulder), 7 (right pillar)

    Support node indices:
      0 -> chunk 3 (left pillar, world-bonded)
      1 -> chunk 4 (left shoulder)
      2 -> chunk 5 (keystone)
      3 -> chunk 6 (right shoulder)
      4 -> chunk 7 (right pillar, world-bonded)

    Bonds:
      0: (0, 1)  left pillar <-> left shoulder
      1: (1, 2)  left shoulder <-> keystone
      2: (2, 3)  keystone <-> right shoulder
      3: (3, 4)  right shoulder <-> right pillar
    """
    chunk_ids = np.arange(10, 18, dtype=np.int64)
    parents = np.asarray([-1, 0, 0, 1, 1, 0, 2, 2], dtype=np.int32)
    support_mask = np.asarray(
        [False, False, False, True, True, True, True, True], dtype=np.bool_
    )
    bond_left = np.asarray([0, 1, 2, 3], dtype=np.int32)
    bond_right = np.asarray([1, 2, 3, 4], dtype=np.int32)
    bond_ids = np.asarray([100, 101, 102, 103], dtype=np.int64)
    world_bonded = np.asarray([True, False, False, False, True], dtype=np.bool_)
    bond_distances = np.asarray([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    return SupportGraphHierarchyPlan(
        chunk_ids,
        parents,
        support_mask,
        bond_left,
        bond_right,
        bond_ids,
        world_bonded_mask=world_bonded,
        bond_distances=bond_distances,
    ).prepare()


@pytest.mark.strict_jax
def test_exact_support_coverage_validation() -> None:
    """Reject hierarchies violating exact-support-coverage or acyclicity."""
    # Missing support chunk along root -> leaf 2.
    with pytest.raises(ValueError, match="crosses no support chunk"):
        SupportGraphHierarchyPlan(
            np.asarray([0, 1, 2], dtype=np.int64),
            np.asarray([-1, 0, 0], dtype=np.int32),
            np.asarray([False, True, False], dtype=np.bool_),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int64),
        )

    # Double support chunk along path 0 -> 1 -> 2.
    with pytest.raises(ValueError, match="crosses multiple support chunks"):
        SupportGraphHierarchyPlan(
            np.asarray([0, 1, 2], dtype=np.int64),
            np.asarray([-1, 0, 1], dtype=np.int32),
            np.asarray([False, True, True], dtype=np.bool_),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int64),
        )

    # Cycle in parent pointers.
    with pytest.raises(ValueError, match="cycle"):
        SupportGraphHierarchyPlan(
            np.asarray([0, 1], dtype=np.int64),
            np.asarray([1, 0], dtype=np.int32),
            np.asarray([True, False], dtype=np.bool_),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int64),
        )


@pytest.mark.strict_jax
def test_grounded_archway_stays_supported_until_second_cut() -> None:
    """Grounded archway stays fully world-supported after 1 cut; keystone detaches on 2nd cut."""
    prepared = _archway_hierarchy()
    state0 = prepared.initialize_state()
    assert int(state0.island_count) == 1
    assert bool(jnp.all(state0.world_supported_mask))
    # All intact: only root LOD chunk 0 is visible.
    assert state0.visible_chunk_mask.tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]

    # Cut 1: break bond 1 (left shoulder <-> keystone).
    # Left arm {0,1} connects via pillar 0; {2,3,4} connects via pillar 4 -> ALL stay supported!
    cut1 = split_support_graph_islands(
        prepared,
        state0,
        jnp.asarray([True, False, True, True], dtype=jnp.bool_),
    )
    assert bool(cut1.successful)
    assert int(cut1.island_count) == 1
    assert bool(jnp.all(cut1.world_supported_mask))
    assert not bool(cut1.did_split)
    assert not bool(jnp.any(cut1.newly_unsupported_mask))
    # Root 0 expanded because internal bond (1-2) broke; left arm (1) and right arm (2) stay collapsed!
    assert cut1.visible_chunk_mask.tolist() == [
        False,
        True,
        True,
        False,
        False,
        True,
        False,
        False,
    ]

    # Cut 2: break bond 2 (keystone <-> right shoulder).
    # Keystone (node 2) now loses all paths to world support and detaches as a dynamic island!
    cut2 = split_support_graph_islands(
        prepared,
        cut1.state,
        jnp.asarray([True, False, False, True], dtype=jnp.bool_),
    )
    assert bool(cut2.successful)
    assert int(cut2.island_count) == 2
    assert bool(cut2.did_split)
    assert cut2.world_supported_mask.tolist() == [True, True, False, True, True]
    assert cut2.newly_unsupported_mask.tolist() == [False, False, True, False, False]

    # Cut 3: break bond 0 (left pillar <-> left shoulder).
    # Left shoulder (node 1) detaches and left arm parent (chunk 1) expands to chunks 3 & 4,
    # while right arm parent (chunk 2) remains collapsed!
    cut3 = split_support_graph_islands(
        prepared,
        cut2.state,
        jnp.asarray([False, False, False, True], dtype=jnp.bool_),
    )
    assert bool(cut3.successful)
    assert int(cut3.island_count) == 3
    assert cut3.world_supported_mask.tolist() == [True, False, False, True, True]
    assert cut3.visible_chunk_mask.tolist() == [
        False,
        False,
        True,
        True,
        True,
        True,
        False,
        False,
    ]


@pytest.mark.strict_jax
def test_topological_impact_damage_never_jumps_archway_air_gap() -> None:
    """Graph-BFS impact attenuation propagates along intact bonds and stops at air gaps."""
    prepared = _archway_hierarchy()

    # Intact archway: path from left pillar (0) to right pillar (4) has topological length 4.0.
    # With inner=0.5, outer=2.5, damage reaches nodes 0 (d=0), 1 (d=1), 2 (d=2), and is 0 at 3 & 4!
    intact_all = jnp.ones((4,), dtype=jnp.bool_)
    impact_intact = compute_graph_impact_damage(
        prepared,
        intact_all,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(100.0, dtype=jnp.float64),
        0.5,
        2.5,
    )
    assert jnp.allclose(
        impact_intact.node_distance,
        jnp.asarray([0.0, 1.0, 2.0, 3.0, 4.0], dtype=jnp.float64),
    )
    assert jnp.allclose(
        impact_intact.node_damage,
        jnp.asarray([100.0, 75.0, 25.0, 0.0, 0.0], dtype=jnp.float64),
        rtol=1.0e-12,
    )

    # Break keystone bonds: even with huge outer_radius=100.0, damage NEVER crosses the gap!
    broken_arch = jnp.asarray([True, False, False, True], dtype=jnp.bool_)
    impact_broken = compute_graph_impact_damage(
        prepared,
        broken_arch,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(100.0, dtype=jnp.float64),
        0.5,
        100.0,
    )
    assert impact_broken.reachable_mask.tolist() == [True, True, False, False, False]
    assert float(impact_broken.node_damage[0]) == pytest.approx(100.0)
    assert float(impact_broken.node_damage[1]) > 90.0
    assert jnp.all(impact_broken.node_damage[2:] == 0.0)
    assert jnp.all(impact_broken.bond_damage[1:] == 0.0)


@pytest.mark.strict_jax
def test_lod_sub_support_fracture_expansion() -> None:
    """Sub-support fracture expands a support chunk into its sub-support children."""
    # Root 0 -> support chunks 1, 2; support chunk 1 -> sub-support leaves 3, 4.
    plan = SupportGraphHierarchyPlan(
        np.asarray([0, 1, 2, 3, 4], dtype=np.int64),
        np.asarray([-1, 0, 0, 1, 1], dtype=np.int32),
        np.asarray([False, True, True, False, False], dtype=np.bool_),
        np.asarray([0], dtype=np.int32),
        np.asarray([1], dtype=np.int32),
        np.asarray([10], dtype=np.int64),
    )
    prepared = plan.prepare()
    state = prepared.initialize_state()
    assert state.visible_chunk_mask.tolist() == [True, False, False, False, False]

    # Sub-fracture support chunk 0 (chunk index 1): root 0 & chunk 1 hide, leaves 3 & 4 appear alongside chunk 2.
    sub = split_support_graph_islands(
        prepared,
        state,
        jnp.asarray([True], dtype=jnp.bool_),
        sub_fractured_mask=jnp.asarray([True, False], dtype=jnp.bool_),
    )
    assert sub.visible_chunk_mask.tolist() == [False, False, True, True, True]


@pytest.mark.strict_jax
def test_pointer_jumping_logarithmic_convergence_on_adversarial_sawtooth() -> None:
    """Pure-JAX pointer jumping converges in O(log N) steps even on a sawtooth path."""
    n = 64
    # Interleaved adversarial sawtooth ordering: 0 - 63 - 61 - 62 - 59 - 60 - ...
    order = [0]
    hi = n - 1
    while hi > 1:
        order.append(hi)
        order.append(hi - 2)
        hi -= 1
    # Deduplicate preserving order to build a valid permutation path of all n vertices.
    seen: set[int] = set()
    path: list[int] = []
    for node in order + list(range(n)):
        if node not in seen:
            seen.add(node)
            path.append(node)
    left = np.asarray(path[:-1], dtype=np.int32)
    right = np.asarray(path[1:], dtype=np.int32)
    plan = SupportGraphHierarchyPlan(
        np.arange(n, dtype=np.int64),
        np.full((n,), -1, dtype=np.int32),
        np.ones((n,), dtype=np.bool_),
        left,
        right,
        np.arange(n - 1, dtype=np.int64),
    )
    prepared = plan.prepare()
    state = prepared.initialize_state()

    jit_split = jax.jit(lambda mask: split_support_graph_islands(prepared, state, mask))
    res = jit_split(jnp.ones((n - 1,), dtype=jnp.bool_))
    assert bool(res.successful)
    assert int(res.island_count) == 1
    assert jnp.all(res.island_ids == 0)
    # Logarithmic bound: O(log2(64)) = 6 rounds (well under 4 * log2(N)).
    assert int(res.pointer_jump_iterations) <= 4 * math.ceil(math.log2(n)) + 2


@pytest.mark.strict_jax
def test_island_capacity_overflow_reported_under_strict_jax() -> None:
    """Support-graph island overflow reports island_overflow=True cleanly under strict JAX."""
    plan = SupportGraphHierarchyPlan(
        np.asarray([0, 1, 2], dtype=np.int64),
        np.asarray([-1, -1, -1], dtype=np.int32),
        np.asarray([True, True, True], dtype=np.bool_),
        np.asarray([0, 1], dtype=np.int32),
        np.asarray([1, 2], dtype=np.int32),
        np.asarray([10, 11], dtype=np.int64),
        maximum_islands=2,
    )
    prepared = plan.prepare()
    state = prepared.initialize_state()
    assert bool(state.island_count == 1)
    # Break both bonds -> 3 islands > maximum_islands=2 -> explicit overflow flag.
    res = split_support_graph_islands(
        prepared, state, jnp.asarray([False, False], dtype=jnp.bool_)
    )
    assert int(res.island_count) == 3
    assert bool(res.island_overflow)
    assert not bool(res.successful)


@pytest.mark.strict_jax
def test_island_split_conservation_and_overflow_rollback() -> None:
    """Atomic split_preallocated_owner conserves mass/momentum and rolls back on overflow."""
    # Three collinear support chunks forming one rotating rigid body; break into 3 islands.
    chunk_masses = jnp.asarray([2.0, 3.0, 5.0], dtype=jnp.float64)
    chunk_positions = jnp.asarray(
        [[-1.0, 0.2, 0.0], [0.0, -0.3, 0.4], [0.6, 0.1, -0.24]], dtype=jnp.float64
    )
    # Shift positions to exact COM = 0 in source body frame.
    com = jnp.sum(chunk_masses[:, None] * chunk_positions, axis=0) / jnp.sum(chunk_masses)
    chunk_positions = chunk_positions - com[None, :]
    chunk_inertias = jnp.stack(
        (
            jnp.diag(jnp.asarray([0.3, 0.4, 0.5], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.5, 0.6, 0.7], dtype=jnp.float64)),
            jnp.diag(jnp.asarray([0.8, 0.9, 1.1], dtype=jnp.float64)),
        ),
        axis=0,
    )
    # Exact composite Steiner inertia of the parent source owner.
    eye3 = jnp.eye(3, dtype=jnp.float64)[None, :, :]
    r_sq = jnp.sum(chunk_positions * chunk_positions, axis=-1)
    outer = chunk_positions[:, :, None] * chunk_positions[:, None, :]
    parent_inertia = jnp.sum(
        chunk_inertias
        + chunk_masses[:, None, None] * (r_sq[:, None, None] * eye3 - outer),
        axis=0,
    )
    total_mass = jnp.sum(chunk_masses)

    # Non-trivial orientation (60 deg around normalized (1, 1, 1)) and velocity/spin.
    angle = math.pi / 3.0
    axis = jnp.asarray([1.0, 1.0, 1.0], dtype=jnp.float64) / math.sqrt(3.0)
    quat = jnp.concatenate(
        (
            jnp.asarray([math.cos(0.5 * angle)], dtype=jnp.float64),
            math.sin(0.5 * angle) * axis,
        )
    )

    owner_cap = 5
    topology_plan = TopologyEventPlan(owner_cap, 3, 2, 3)
    pool_state = TopologyPoolState(
        stable_ids=jnp.arange(100, 100 + owner_cap, dtype=jnp.int64),
        active=jnp.asarray([True, False, False, False, False], dtype=jnp.bool_),
        parent_ids=-jnp.ones((owner_cap,), dtype=jnp.int64),
        position=jnp.zeros((owner_cap, 3), dtype=jnp.float64)
        .at[0]
        .set(jnp.asarray([1.5, -2.0, 0.75], dtype=jnp.float64)),
        velocity=jnp.zeros((owner_cap, 3), dtype=jnp.float64)
        .at[0]
        .set(jnp.asarray([2.0, -1.5, 0.5], dtype=jnp.float64)),
        orientation=jnp.broadcast_to(quat[None, :], (owner_cap, 4)),
        angular_velocity=jnp.zeros((owner_cap, 3), dtype=jnp.float64)
        .at[0]
        .set(jnp.asarray([0.4, -0.7, 1.2], dtype=jnp.float64)),
        mass=jnp.zeros((owner_cap,), dtype=jnp.float64).at[0].set(total_mass),
        inertia_body=jnp.broadcast_to(
            jnp.eye(3, dtype=jnp.float64)[None, :, :], (owner_cap, 3, 3)
        )
        .at[0]
        .set(parent_inertia),
        next_event_id=jnp.asarray(0, dtype=jnp.int64),
    )
    record = initialize_topology_event_record(topology_plan, np.float64)

    # Split into 2 islands: {0, 1} and {2}.
    split_2 = commit_island_split_to_topology_pool(
        topology_plan,
        pool_state,
        record,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray([0, 0, 2], dtype=jnp.int32),
        jnp.asarray([True, True, True], dtype=jnp.bool_),
        chunk_masses,
        chunk_positions,
        chunk_inertias,
        jnp.asarray(7, dtype=jnp.int32),
        jnp.asarray(0.25, dtype=jnp.float64),
        cause_bond_id=jnp.asarray(42, dtype=jnp.int64),
    )
    assert bool(split_2.successful)
    assert not bool(split_2.overflow)
    assert int(split_2.island_count) == 2
    assert not bool(split_2.accepted_pool_state.active[0])
    assert split_2.accepted_pool_state.active.tolist() == [
        False,
        True,
        True,
        False,
        False,
    ]
    assert abs(float(split_2.accepted_event_record.mass_residual[0])) < 1.0e-12
    assert (
        float(jnp.linalg.norm(split_2.accepted_event_record.linear_momentum_residual[0]))
        < 1.0e-12
    )
    assert (
        float(jnp.linalg.norm(split_2.accepted_event_record.angular_momentum_residual[0]))
        < 1.0e-12
    )

    # Overflow check 1: child-slot overflow (3 islands > maximum_children=2) -> fail-closed rollback!
    tight_plan = TopologyEventPlan(owner_cap, 2, 2, 3)
    tight_record = initialize_topology_event_record(tight_plan, np.float64)
    overflow_children = commit_island_split_to_topology_pool(
        tight_plan,
        pool_state,
        tight_record,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray([0, 1, 2], dtype=jnp.int32),
        jnp.asarray([True, True, True], dtype=jnp.bool_),
        chunk_masses,
        chunk_positions,
        chunk_inertias,
        jnp.asarray(8, dtype=jnp.int32),
        jnp.asarray(0.3, dtype=jnp.float64),
    )
    assert not bool(overflow_children.successful)
    assert bool(overflow_children.overflow)
    assert jnp.array_equal(
        overflow_children.accepted_pool_state.active, pool_state.active
    )
    assert jnp.array_equal(overflow_children.accepted_pool_state.mass, pool_state.mass)
    assert jnp.array_equal(
        overflow_children.accepted_event_record.valid, tight_record.valid
    )

    # Overflow check 2: owner-pool exhaustion (only 1 free slot left for 2 children) -> rollback!
    nearly_full = TopologyPoolState(
        stable_ids=pool_state.stable_ids,
        active=jnp.asarray([True, True, True, True, False], dtype=jnp.bool_),
        parent_ids=pool_state.parent_ids,
        position=pool_state.position,
        velocity=pool_state.velocity,
        orientation=pool_state.orientation,
        angular_velocity=pool_state.angular_velocity,
        mass=pool_state.mass,
        inertia_body=pool_state.inertia_body,
        next_event_id=pool_state.next_event_id,
    )
    overflow_pool = commit_island_split_to_topology_pool(
        topology_plan,
        nearly_full,
        record,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray([0, 0, 2], dtype=jnp.int32),
        jnp.asarray([True, True, True], dtype=jnp.bool_),
        chunk_masses,
        chunk_positions,
        chunk_inertias,
        jnp.asarray(9, dtype=jnp.int32),
        jnp.asarray(0.4, dtype=jnp.float64),
    )
    assert not bool(overflow_pool.successful)
    assert bool(overflow_pool.overflow)
    assert jnp.array_equal(overflow_pool.accepted_pool_state.active, nearly_full.active)
    assert jnp.array_equal(overflow_pool.accepted_event_record.valid, record.valid)


@pytest.mark.strict_jax
def test_rigid_topology_split_proposal_bridge() -> None:
    """build_rigid_topology_split_proposal emits an accepted RigidTopologyPlan transaction."""
    ids = jnp.asarray([10, 11, 12], dtype=jnp.int64)
    particles = ParticleSetPlan(
        ids,
        jnp.ones((3,), dtype=jnp.float64),
        ambient_dimension=3,
        active_mask=jnp.asarray([True, True, False], dtype=jnp.bool_),
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.zeros((3,), dtype=jnp.int32),
        jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64)[None, :, :], (3, 3, 3)),
        fixed_mask=jnp.asarray([True, False, False], dtype=jnp.bool_),
    ).prepare(particles)
    orient = jnp.broadcast_to(
        jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)[None, :], (3, 4)
    )
    ref_kin = bodies.kinematics(
        jnp.asarray(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=jnp.float64
        ),
        jnp.zeros((3, 3), dtype=jnp.float64),
        orient,
        jnp.zeros((3, 3), dtype=jnp.float64),
    )
    joints = RigidJointGraphPlan(
        fixed=FixedJointSetPlan(
            jnp.asarray([50], dtype=jnp.int64),
            jnp.asarray([10], dtype=jnp.int64),
            jnp.asarray([11], dtype=jnp.int64),
        )
    ).prepare(bodies, ref_kin)
    law = BreakableRigidJointLawPlan(
        jnp.asarray([50], dtype=jnp.int64), 1.0, 2.0, 1.0, minimum_loading_rate=0.1
    )
    topo = RigidTopologyPlan(
        law,
        jnp.asarray([900], dtype=jnp.int64),
        predecessor_body_ids=jnp.asarray([[11]], dtype=jnp.int64),
        successor_body_ids=jnp.asarray([[12]], dtype=jnp.int64),
        deactivated_joint_ids=jnp.asarray([[50]], dtype=jnp.int64),
        event_capacity=4,
    ).prepare(bodies, joints)
    state = topo.initialize_state()
    proposal = build_rigid_topology_split_proposal(
        topo, state, jnp.asarray([True], dtype=jnp.bool_)
    )
    applied = apply_rigid_topology_transactions(
        topo,
        state,
        proposal,
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        jnp.asarray(1, dtype=jnp.int32),
    )
    assert bool(applied.successful)
    assert applied.accepted_state.body_active_mask.tolist() == [True, False, True]
    assert applied.accepted_state.joint_state.active_mask.tolist() == [False]


@pytest.mark.strict_jax
def test_commit_island_split_rejects_out_of_range_island_ids_with_rollback() -> None:
    """Out-of-range active island_ids fail closed with exact atomic rollback."""
    chunk_masses = jnp.asarray([2.0, 3.0, 5.0], dtype=jnp.float64)
    chunk_positions = jnp.asarray(
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.4, 0.0, 0.0]], dtype=jnp.float64
    )
    chunk_inertias = jnp.broadcast_to(
        jnp.eye(3, dtype=jnp.float64)[None, :, :], (3, 3, 3)
    )
    eye3 = jnp.eye(3, dtype=jnp.float64)[None, :, :]
    r_sq = jnp.sum(chunk_positions * chunk_positions, axis=-1)
    outer = chunk_positions[:, :, None] * chunk_positions[:, None, :]
    parent_inertia = jnp.sum(
        chunk_inertias
        + chunk_masses[:, None, None] * (r_sq[:, None, None] * eye3 - outer),
        axis=0,
    )
    owner_cap = 5
    topology_plan = TopologyEventPlan(owner_cap, 3, 2, 3)
    pool_state = TopologyPoolState(
        stable_ids=jnp.arange(1, owner_cap + 1, dtype=jnp.int64),
        active=jnp.asarray([True, False, False, False, False], dtype=jnp.bool_),
        parent_ids=-jnp.ones((owner_cap,), dtype=jnp.int64),
        position=jnp.zeros((owner_cap, 3), dtype=jnp.float64),
        velocity=jnp.zeros((owner_cap, 3), dtype=jnp.float64),
        orientation=jnp.broadcast_to(
            jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)[None, :],
            (owner_cap, 4),
        ),
        angular_velocity=jnp.zeros((owner_cap, 3), dtype=jnp.float64),
        mass=jnp.zeros((owner_cap,), dtype=jnp.float64).at[0].set(jnp.sum(chunk_masses)),
        inertia_body=jnp.broadcast_to(
            jnp.eye(3, dtype=jnp.float64)[None, :, :], (owner_cap, 3, 3)
        )
        .at[0]
        .set(parent_inertia),
        next_event_id=jnp.asarray(0, dtype=jnp.int64),
    )
    record = initialize_topology_event_record(topology_plan, np.float64)

    for bad_ids in (
        jnp.asarray([-1, -1, 2], dtype=jnp.int32),
        jnp.asarray([0, 0, 99], dtype=jnp.int32),
    ):
        res = commit_island_split_to_topology_pool(
            topology_plan,
            pool_state,
            record,
            jnp.asarray(0, dtype=jnp.int32),
            bad_ids,
            jnp.asarray([True, True, True], dtype=jnp.bool_),
            chunk_masses,
            chunk_positions,
            chunk_inertias,
            jnp.asarray(1, dtype=jnp.int32),
            jnp.asarray(0.1, dtype=jnp.float64),
        )
        assert not bool(res.successful)
        assert jnp.array_equal(res.accepted_pool_state.active, pool_state.active)
        assert jnp.array_equal(res.accepted_pool_state.mass, pool_state.mass)
        assert jnp.array_equal(res.accepted_event_record.valid, record.valid)
        assert jnp.all(res.island_owner_slots == -1)
        assert not bool(jnp.any(res.island_valid_mask))


@pytest.mark.strict_jax
def test_compute_graph_impact_damage_validates_edge_weights_and_bool_source() -> None:
    """Reject negative/nonfinite edge_weights and boolean scalar source_node_index."""
    prepared = _archway_hierarchy()
    intact = jnp.ones((4,), dtype=jnp.bool_)

    # Python bool and 0-D bool JAX array must raise TypeError for source_node_index.
    with pytest.raises(TypeError, match="bool"):
        compute_graph_impact_damage(
            prepared,
            intact,
            True,
            jnp.asarray(100.0, dtype=jnp.float64),
            0.5,
            2.5,
        )
    with pytest.raises(TypeError, match="bool"):
        compute_graph_impact_damage(
            prepared,
            intact,
            jnp.asarray(False, dtype=jnp.bool_),
            jnp.asarray(100.0, dtype=jnp.float64),
            0.5,
            2.5,
        )

    # Eager negative, NaN, and infinite edge_weights raise ValueError.
    for bad_w in (
        jnp.asarray([1.0, -0.5, 1.0, 1.0], dtype=jnp.float64),
        jnp.asarray([1.0, jnp.nan, 1.0, 1.0], dtype=jnp.float64),
        jnp.asarray([1.0, jnp.inf, 1.0, 1.0], dtype=jnp.float64),
    ):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            compute_graph_impact_damage(
                prepared,
                intact,
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(100.0, dtype=jnp.float64),
                0.5,
                2.5,
                edge_weights=bad_w,
            )

    # Traced invalid edge_weights under jax.jit fail closed with zero damage and no negative cycle.
    jit_impact = jax.jit(
        lambda w: compute_graph_impact_damage(
            prepared,
            intact,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(100.0, dtype=jnp.float64),
            0.5,
            2.5,
            edge_weights=w,
        )
    )
    traced_bad = jit_impact(jnp.asarray([1.0, -1.0, 1.0, 1.0], dtype=jnp.float64))
    assert not bool(jnp.any(traced_bad.reachable_mask))
    assert jnp.all(traced_bad.node_damage == 0.0)
    assert jnp.all(traced_bad.bond_damage == 0.0)
