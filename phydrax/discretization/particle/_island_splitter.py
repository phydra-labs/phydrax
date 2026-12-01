#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Hierarchical support-graph island splitter and topological impact attenuation."""

from __future__ import annotations

import math
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import ArrayLike

from ..._admissibility import domain_guard
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked
from ._rigid_topology import (
    PreparedRigidTopology,
    RigidTopologyProposal,
    RigidTopologyState,
)
from ._topology_events import (
    jax_tree_where,
    split_preallocated_owner,
    TopologyEventPlan,
    TopologyEventRecord,
    TopologyEventResult,
    TopologyPoolState,
)


def _compute_acyclic_depths(
    parent_indices: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Validate parent bounds and acyclicity, returning ``(depths, is_leaf)``."""
    chunk_count = parent_indices.shape[0]
    if chunk_count < 1:
        raise ValueError("SupportGraphHierarchyPlan requires at least one chunk.")
    if np.any(parent_indices < -1) or np.any(parent_indices >= chunk_count):
        raise ValueError("parent_indices must be -1 (root) or in [0, chunk_count).")
    has_children = np.zeros((chunk_count,), dtype=np.bool_)
    for chunk in range(chunk_count):
        parent = int(parent_indices[chunk])
        if parent >= 0:
            has_children[parent] = True
    depths = np.full((chunk_count,), -1, dtype=np.int32)
    for chunk in range(chunk_count):
        cursor = chunk
        steps = 0
        while cursor >= 0:
            if steps >= chunk_count:
                raise ValueError("Chunk hierarchy contains a cycle.")
            cursor = int(parent_indices[cursor])
            steps += 1
        depths[chunk] = steps - 1
    return depths, ~has_children


def _validate_exact_support_hierarchy(
    parent_indices: np.ndarray,
    support_mask: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Validate acyclic tree and exact-support-coverage invariant on host.

    Every root-to-leaf path in the chunk forest must cross strictly one support
    chunk. Returns ``(depths, is_super_support, is_sub_support, support_to_chunk,
    chunk_to_support, max_depth)``.
    """
    depths, is_leaf = _compute_acyclic_depths(parent_indices)
    chunk_count = parent_indices.shape[0]
    is_super_support = np.zeros((chunk_count,), dtype=np.bool_)
    is_sub_support = np.zeros((chunk_count,), dtype=np.bool_)
    for leaf in np.flatnonzero(is_leaf):
        path: list[int] = []
        cursor = int(leaf)
        while cursor >= 0:
            path.append(cursor)
            cursor = int(parent_indices[cursor])
        support_positions = [
            pos for pos, node in enumerate(path) if bool(support_mask[node])
        ]
        if len(support_positions) == 0:
            raise ValueError(
                "Exact support coverage violated: a root-to-leaf path crosses no support chunk."
            )
        if len(support_positions) > 1:
            raise ValueError(
                "Exact support coverage violated: a root-to-leaf path crosses multiple support chunks."
            )
        sup_pos = support_positions[0]
        is_sub_support[path[:sup_pos]] = True
        is_super_support[path[sup_pos + 1 :]] = True

    if np.any(is_super_support & is_sub_support) or np.any(
        support_mask & (is_super_support | is_sub_support)
    ):
        raise ValueError(
            "Inconsistent support-chunk placement across hierarchy branches."
        )

    support_to_chunk = np.flatnonzero(support_mask).astype(np.int32)
    if support_to_chunk.size < 1:
        raise ValueError("SupportGraphHierarchyPlan requires at least one support chunk.")
    chunk_to_support = np.full((chunk_count,), -1, dtype=np.int32)
    chunk_to_support[support_to_chunk] = np.arange(support_to_chunk.size, dtype=np.int32)
    max_depth = int(np.max(depths))
    return (
        depths,
        is_super_support,
        is_sub_support,
        support_to_chunk,
        chunk_to_support,
        max_depth,
    )


def _lowest_common_ancestor(
    parent_indices: np.ndarray,
    depths: np.ndarray,
    first: int,
    second: int,
    /,
) -> int:
    a = first
    b = second
    while depths[a] > depths[b]:
        a = int(parent_indices[a])
    while depths[b] > depths[a]:
        b = int(parent_indices[b])
    while a != b:
        if a < 0 or b < 0:
            return -1
        a = int(parent_indices[a])
        b = int(parent_indices[b])
    return a


def _validate_support_bonds(
    bond_left_support_indices: ArrayLike,
    bond_right_support_indices: ArrayLike,
    bond_ids: ArrayLike,
    support_count: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    left = np.asarray(bond_left_support_indices)
    right = np.asarray(bond_right_support_indices)
    bids = np.asarray(bond_ids)
    if left.ndim != 1 or right.shape != left.shape or bids.shape != left.shape:
        raise ValueError(
            "bond_left_support_indices, bond_right_support_indices, and bond_ids must match."
        )
    if not all(np.issubdtype(arr.dtype, np.integer) for arr in (left, right, bids)):
        raise TypeError("Bond endpoints and bond_ids must be integer arrays.")
    left_i = left.astype(np.int32, copy=False)
    right_i = right.astype(np.int32, copy=False)
    bids_i = bids.astype(np.int64, copy=False)
    bond_count = left_i.size
    if np.unique(bids_i).size != bond_count:
        raise ValueError("bond_ids must be unique.")
    if bond_count > 0:
        out_of_bounds = (
            np.any(left_i < 0)
            or np.any(left_i >= support_count)
            or np.any(right_i < 0)
            or np.any(right_i >= support_count)
            or np.any(left_i == right_i)
        )
        if out_of_bounds:
            raise ValueError(
                "Bond support indices must be distinct and within [0, support_count)."
            )
        unordered = np.sort(np.stack((left_i, right_i), axis=-1), axis=-1)
        if np.unique(unordered, axis=0).shape[0] != bond_count:
            raise ValueError("Duplicate unordered support bonds are not allowed.")
    return left_i, right_i, bids_i


def _validate_hierarchy_capacities(
    support_count: int,
    maximum_islands: int | None,
    maximum_children_per_split: int | None,
    event_capacity: int | None,
    /,
) -> tuple[int, int, int]:
    max_islands = support_count if maximum_islands is None else maximum_islands
    max_children = (
        max(2, support_count)
        if maximum_children_per_split is None
        else maximum_children_per_split
    )
    ev_cap = max(1, support_count) if event_capacity is None else event_capacity
    for cap_name, cap_val, low in (
        ("maximum_islands", max_islands, 1),
        ("maximum_children_per_split", max_children, 2),
        ("event_capacity", ev_cap, 1),
    ):
        if isinstance(cap_val, bool) or not isinstance(cap_val, int):
            raise TypeError(f"{cap_name} must be an integer.")
        if cap_val < low:
            raise ValueError(f"{cap_name} must be at least {low}.")
    return max_islands, max_children, ev_cap


@final
class SupportGraphHierarchyPlan(StrictModule, NonTrainableState):
    """Fixed-capacity hierarchical support-graph plan with exact-support coverage."""

    chunk_ids: Array
    parent_indices: Array
    support_mask: Array
    bond_left_support_indices: Array
    bond_right_support_indices: Array
    bond_ids: Array
    world_bonded_mask: Array
    bond_distances: Array
    maximum_islands: int = eqx.field(static=True)
    maximum_children_per_split: int = eqx.field(static=True)
    event_capacity: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        chunk_ids: ArrayLike,
        parent_indices: ArrayLike,
        support_mask: ArrayLike,
        bond_left_support_indices: ArrayLike,
        bond_right_support_indices: ArrayLike,
        bond_ids: ArrayLike,
        /,
        *,
        world_bonded_mask: ArrayLike | None = None,
        bond_distances: ArrayLike | None = None,
        maximum_islands: int | None = None,
        maximum_children_per_split: int | None = None,
        event_capacity: int | None = None,
        plan_id: str | None = None,
    ) -> None:
        cids = np.asarray(chunk_ids)
        parents = np.asarray(parent_indices)
        sup_mask = np.asarray(support_mask, dtype=np.bool_)
        if cids.ndim != 1 or not np.issubdtype(cids.dtype, np.integer):
            raise TypeError("chunk_ids must be a rank-1 integer array.")
        if parents.ndim != 1 or not np.issubdtype(parents.dtype, np.integer):
            raise TypeError("parent_indices must be a rank-1 integer array.")
        cids = cids.astype(np.int64, copy=False)
        parents = parents.astype(np.int32, copy=False)
        chunk_count = cids.size
        if parents.shape != (chunk_count,) or sup_mask.shape != (chunk_count,):
            raise ValueError(
                "chunk_ids, parent_indices, and support_mask must share shape."
            )
        if np.unique(cids).size != chunk_count:
            raise ValueError("chunk_ids must be unique.")

        _, _, _, support_to_chunk, _, _ = _validate_exact_support_hierarchy(
            parents, sup_mask
        )
        support_count = support_to_chunk.size
        left, right, bids = _validate_support_bonds(
            bond_left_support_indices,
            bond_right_support_indices,
            bond_ids,
            support_count,
        )
        bond_count = left.size

        world = (
            np.zeros((support_count,), dtype=np.bool_)
            if world_bonded_mask is None
            else np.asarray(world_bonded_mask, dtype=np.bool_)
        )
        if world.shape != (support_count,):
            raise ValueError("world_bonded_mask must have support-node count shape.")

        distances = (
            np.ones((bond_count,), dtype=np.float64)
            if bond_distances is None
            else np.broadcast_to(
                np.asarray(bond_distances, dtype=np.float64), (bond_count,)
            ).copy()
        )
        if np.any(~np.isfinite(distances)) or np.any(distances <= 0.0):
            raise ValueError("bond_distances must be finite and strictly positive.")

        max_islands, max_children, ev_cap = _validate_hierarchy_capacities(
            support_count,
            maximum_islands,
            maximum_children_per_split,
            event_capacity,
        )

        generated = canonical_fingerprint(
            {
                "kind": "support-graph-hierarchy-plan",
                "maximum_islands": max_islands,
                "maximum_children_per_split": max_children,
                "event_capacity": ev_cap,
                "arrays": array_tree_fingerprint(
                    {
                        "chunk_ids": cids,
                        "parent_indices": parents,
                        "support_mask": sup_mask,
                        "bond_left": left,
                        "bond_right": right,
                        "bond_ids": bids,
                        "world_bonded_mask": world,
                        "bond_distances": distances,
                    }
                ),
            }
        )
        identifier = generated if plan_id is None else str(plan_id)
        if not identifier:
            raise ValueError("plan_id must be nonempty.")
        self.chunk_ids = jnp.asarray(cids, dtype=jnp.int64)
        self.parent_indices = jnp.asarray(parents, dtype=jnp.int32)
        self.support_mask = jnp.asarray(sup_mask, dtype=jnp.bool_)
        self.bond_left_support_indices = jnp.asarray(left, dtype=jnp.int32)
        self.bond_right_support_indices = jnp.asarray(right, dtype=jnp.int32)
        self.bond_ids = jnp.asarray(bids, dtype=jnp.int64)
        self.world_bonded_mask = jnp.asarray(world, dtype=jnp.bool_)
        self.bond_distances = jnp.asarray(distances, dtype=jnp.float64)
        self.maximum_islands = max_islands
        self.maximum_children_per_split = max_children
        self.event_capacity = ev_cap
        self.plan_id = identifier

    def prepare(self) -> PreparedSupportGraph:
        return PreparedSupportGraph(self)


@final
class PreparedSupportGraph(StrictModule, NonTrainableState):
    """Prepared fixed-capacity hierarchical support graph for pure-JAX island splitting."""

    plan: SupportGraphHierarchyPlan
    chunk_depths: Array
    parent_indices: Array
    is_support: Array
    is_super_support: Array
    is_sub_support: Array
    support_to_chunk: Array
    chunk_to_support: Array
    bond_lca_chunk: Array
    bond_left: Array
    bond_right: Array
    bond_distances: Array
    world_bonded_mask: Array
    chunk_count: int = eqx.field(static=True)
    support_count: int = eqx.field(static=True)
    bond_count: int = eqx.field(static=True)
    max_depth: int = eqx.field(static=True)
    pointer_jump_limit: int = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(self, plan: SupportGraphHierarchyPlan, /) -> None:
        parents = np.asarray(plan.parent_indices, dtype=np.int32)
        sup_mask = np.asarray(plan.support_mask, dtype=np.bool_)
        (
            depths,
            is_super,
            is_sub,
            support_to_chunk,
            chunk_to_support,
            max_depth,
        ) = _validate_exact_support_hierarchy(parents, sup_mask)
        left = np.asarray(plan.bond_left_support_indices, dtype=np.int32)
        right = np.asarray(plan.bond_right_support_indices, dtype=np.int32)
        bond_count = left.size
        lca = np.full((bond_count,), -1, dtype=np.int32)
        for index in range(bond_count):
            c_left = int(support_to_chunk[int(left[index])])
            c_right = int(support_to_chunk[int(right[index])])
            lca[index] = _lowest_common_ancestor(parents, depths, c_left, c_right)

        support_count = support_to_chunk.size
        total_vertices = support_count + 1
        # FastSV converges in O(log V) rounds; cap generously to guarantee termination.
        jump_limit = max(
            4 * math.ceil(math.log2(max(total_vertices, 2))) + 4,
            total_vertices,
        )
        self.plan = plan
        self.chunk_depths = jnp.asarray(depths, dtype=jnp.int32)
        self.parent_indices = plan.parent_indices
        self.is_support = plan.support_mask
        self.is_super_support = jnp.asarray(is_super, dtype=jnp.bool_)
        self.is_sub_support = jnp.asarray(is_sub, dtype=jnp.bool_)
        self.support_to_chunk = jnp.asarray(support_to_chunk, dtype=jnp.int32)
        self.chunk_to_support = jnp.asarray(chunk_to_support, dtype=jnp.int32)
        self.bond_lca_chunk = jnp.asarray(lca, dtype=jnp.int32)
        self.bond_left = plan.bond_left_support_indices
        self.bond_right = plan.bond_right_support_indices
        self.bond_distances = plan.bond_distances
        self.world_bonded_mask = plan.world_bonded_mask
        self.chunk_count = parents.size
        self.support_count = support_count
        self.bond_count = bond_count
        self.max_depth = max_depth
        self.pointer_jump_limit = jump_limit
        self.prepared_id = canonical_fingerprint(
            {"kind": "prepared-support-graph", "plan": plan.plan_id}
        )

    def initialize_state(
        self,
        *,
        bond_intact_mask: ArrayLike | None = None,
        world_bond_intact_mask: ArrayLike | None = None,
        sub_fractured_mask: ArrayLike | None = None,
    ) -> SupportGraphState:
        """Create initial support-graph state with solved islands and LOD visibility."""
        intact = (
            jnp.ones((self.bond_count,), dtype=jnp.bool_)
            if bond_intact_mask is None
            else jnp.asarray(bond_intact_mask, dtype=jnp.bool_)
        )
        world = (
            self.world_bonded_mask
            if world_bond_intact_mask is None
            else jnp.asarray(world_bond_intact_mask, dtype=jnp.bool_)
        )
        sub_frac = (
            jnp.zeros((self.support_count,), dtype=jnp.bool_)
            if sub_fractured_mask is None
            else jnp.asarray(sub_fractured_mask, dtype=jnp.bool_)
        )
        if intact.shape != (self.bond_count,):
            raise ValueError("bond_intact_mask must have bond-count shape.")
        if world.shape != (self.support_count,):
            raise ValueError("world_bond_intact_mask must have support-count shape.")
        if sub_frac.shape != (self.support_count,):
            raise ValueError("sub_fractured_mask must have support-count shape.")

        island_ids, internal_ids, world_supported, _ = _solve_graph_components(
            self, intact, world
        )
        visible = _compute_visible_chunks(self, intact, island_ids, sub_frac)
        island_count = jnp.sum(
            island_ids == jnp.arange(self.support_count, dtype=jnp.int32),
            dtype=jnp.int32,
        )
        return SupportGraphState(
            bond_intact_mask=intact,
            world_bond_intact_mask=world,
            sub_fractured_mask=sub_frac,
            island_ids=island_ids,
            internal_component_ids=internal_ids,
            world_supported_mask=world_supported,
            visible_chunk_mask=visible,
            island_count=island_count,
            prepared_id=self.prepared_id,
        )


@final
class SupportGraphState(StrictModule):
    """Dynamic support-graph connectivity, world-support, and LOD visibility state."""

    bond_intact_mask: Array
    world_bond_intact_mask: Array
    sub_fractured_mask: Array
    island_ids: Array
    internal_component_ids: Array
    world_supported_mask: Array
    visible_chunk_mask: Array
    island_count: Array
    prepared_id: str = eqx.field(static=True)


@final
class IslandSplitResult(StrictModule):
    """Output of one pure-JAX support-graph island split and LOD update."""

    state: SupportGraphState
    previous_island_ids: Array
    island_ids: Array
    internal_component_ids: Array
    world_supported_mask: Array
    visible_chunk_mask: Array
    island_count: Array
    did_split: Array
    newly_unsupported_mask: Array
    unique_island_roots: Array
    unique_island_valid: Array
    island_overflow: Array
    pointer_jump_iterations: Array
    successful: Array


@final
class IslandTopologySplitResult(StrictModule):
    """Atomic ``TopologyEventPlan`` transaction emitted from an island split."""

    topology_result: TopologyEventResult
    accepted_pool_state: TopologyPoolState
    accepted_event_record: TopologyEventRecord
    island_owner_slots: Array
    island_valid_mask: Array
    island_count: Array
    overflow: Array
    successful: Array


@final
class GraphImpactDamageResult(StrictModule):
    """Topological graph-BFS shortest-path distances and attenuated damage."""

    node_distance: Array
    node_damage: Array
    bond_damage: Array
    reachable_mask: Array
    iterations: Array


def _connected_components_pointer_jumping(
    vertex_count: int,
    edge_left: Array,
    edge_right: Array,
    edge_active: Array,
    max_rounds: int,
    /,
) -> tuple[Array, Array]:
    """Pure-JAX ``O(log N)`` FastSV hooking + pointer-jumping connected components."""
    init_parent = jnp.arange(vertex_count, dtype=jnp.int32)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    if edge_left.shape[0] == 0:
        return init_parent, zero_i

    safe_u = jnp.where(edge_active, edge_left, zero_i)
    safe_v = jnp.where(edge_active, edge_right, zero_i)
    limit = jnp.asarray(max_rounds, dtype=jnp.int32)

    def cond(carry: tuple[Array, Array, Array]) -> Array:
        _, changed, step = carry
        return changed & (step < limit)

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        parent, _, step = carry
        pu = parent[safe_u]
        pv = parent[safe_v]
        hi = jnp.maximum(pu, pv)
        lo = jnp.minimum(pu, pv)
        hooked = parent.at[hi].min(lo)
        hooked = hooked.at[safe_u].min(lo)
        hooked = hooked.at[safe_v].min(lo)
        jumped = hooked[hooked]
        jumped = jumped[jumped]
        changed = jnp.any(jumped != parent)
        return jumped, changed, step + jnp.asarray(1, dtype=jnp.int32)

    final_parent, _, iters = jax.lax.while_loop(
        cond,
        body,
        (init_parent, jnp.asarray(True, dtype=jnp.bool_), zero_i),
    )
    return final_parent, iters


def _solve_graph_components(
    prepared: PreparedSupportGraph,
    bond_intact_mask: Array,
    world_bond_intact_mask: Array,
    /,
) -> tuple[Array, Array, Array, Array]:
    """Solve world-coupled islands, internal components, and world-support mask."""
    support_count = prepared.support_count
    world_node = jnp.asarray(support_count, dtype=jnp.int32)
    support_nodes = jnp.arange(support_count, dtype=jnp.int32)
    world_targets = jnp.full((support_count,), world_node, dtype=jnp.int32)

    all_left = jnp.concatenate((prepared.bond_left, support_nodes), axis=0)
    all_right = jnp.concatenate((prepared.bond_right, world_targets), axis=0)
    all_active = jnp.concatenate((bond_intact_mask, world_bond_intact_mask), axis=0)

    world_parent, iters = _connected_components_pointer_jumping(
        support_count + 1,
        all_left,
        all_right,
        all_active,
        prepared.pointer_jump_limit,
    )
    island_ids = world_parent[:support_count]
    world_root = world_parent[support_count]
    world_supported = island_ids == world_root

    internal_ids, _ = _connected_components_pointer_jumping(
        support_count,
        prepared.bond_left,
        prepared.bond_right,
        bond_intact_mask,
        prepared.pointer_jump_limit,
    )
    return island_ids, internal_ids, world_supported, iters


def _compute_visible_chunks(
    prepared: PreparedSupportGraph,
    bond_intact_mask: Array,
    island_ids: Array,
    sub_fractured_mask: Array,
    /,
) -> Array:
    """Collapse intact sibling chunks upward to parent LOD chunks in pure JAX."""
    chunk_count = prepared.chunk_count
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    max_sentinel = jnp.asarray(chunk_count + prepared.support_count + 1, dtype=jnp.int32)
    min_sentinel = jnp.asarray(-1, dtype=jnp.int32)

    # Mark chunks whose direct subtree contains a broken internal bond via LCA.
    lca = prepared.bond_lca_chunk
    valid_lca = lca >= zero_i
    safe_lca = jnp.where(valid_lca, lca, zero_i)
    broken_internal_int = jnp.zeros((chunk_count,), dtype=jnp.int32)
    if prepared.bond_count > 0:
        broken_internal_int = broken_internal_int.at[safe_lca].max(
            (valid_lca & ~bond_intact_mask).astype(jnp.int32)
        )
    broken_internal = broken_internal_int > zero_i

    # Initialize intact status and island bounds at support and sub-support levels.
    support_intact = ~sub_fractured_mask
    chunk_intact = jnp.where(prepared.is_sub_support, True, False)
    chunk_intact = chunk_intact.at[prepared.support_to_chunk].set(support_intact)

    chunk_min_island = jnp.full((chunk_count,), max_sentinel, dtype=jnp.int32)
    chunk_max_island = jnp.full((chunk_count,), min_sentinel, dtype=jnp.int32)
    chunk_min_island = chunk_min_island.at[prepared.support_to_chunk].set(island_ids)
    chunk_max_island = chunk_max_island.at[prepared.support_to_chunk].set(island_ids)

    parents = prepared.parent_indices
    has_parent = parents >= zero_i
    safe_parents = jnp.where(has_parent, parents, zero_i)

    # Bottom-up aggregation across static hierarchy depth levels.
    for depth in range(prepared.max_depth, 0, -1):
        at_depth = (prepared.chunk_depths == jnp.asarray(depth, dtype=jnp.int32)) & (
            has_parent & ~prepared.is_sub_support
        )
        parent_depth = prepared.is_super_support & (
            prepared.chunk_depths == jnp.asarray(depth - 1, dtype=jnp.int32)
        )
        child_broken = at_depth & (~chunk_intact | broken_internal)
        broken_internal_int = broken_internal_int.at[safe_parents].max(
            child_broken.astype(jnp.int32)
        )
        broken_internal = broken_internal_int > zero_i

        child_min = jnp.where(at_depth, chunk_min_island, max_sentinel)
        child_max = jnp.where(at_depth, chunk_max_island, min_sentinel)
        chunk_min_island = chunk_min_island.at[safe_parents].min(child_min)
        chunk_max_island = chunk_max_island.at[safe_parents].max(child_max)

        single_island = (chunk_min_island == chunk_max_island) & (
            chunk_min_island < max_sentinel
        )
        collapsed = parent_depth & ~broken_internal & single_island
        chunk_intact = jnp.where(parent_depth, collapsed, chunk_intact)

    parent_intact = jnp.where(has_parent, chunk_intact[safe_parents], False)
    return chunk_intact & ~parent_intact


@checked
def split_support_graph_islands(
    prepared: PreparedSupportGraph,
    state: SupportGraphState,
    bond_intact_mask: ArrayLike,
    /,
    *,
    world_bond_intact_mask: ArrayLike | None = None,
    sub_fractured_mask: ArrayLike | None = None,
) -> IslandSplitResult:
    """Update connected islands, world-support flags, and LOD chunk visibility."""
    if state.prepared_id != prepared.prepared_id:
        raise ValueError("SupportGraphState belongs to another PreparedSupportGraph.")
    intact = jnp.asarray(bond_intact_mask, dtype=jnp.bool_)
    if intact.shape != (prepared.bond_count,):
        raise ValueError("bond_intact_mask must have bond-count shape.")
    world = (
        state.world_bond_intact_mask
        if world_bond_intact_mask is None
        else jnp.asarray(world_bond_intact_mask, dtype=jnp.bool_)
    )
    if world.shape != (prepared.support_count,):
        raise ValueError("world_bond_intact_mask must have support-count shape.")
    sub_frac = (
        state.sub_fractured_mask
        if sub_fractured_mask is None
        else jnp.asarray(sub_fractured_mask, dtype=jnp.bool_)
    )
    if sub_frac.shape != (prepared.support_count,):
        raise ValueError("sub_fractured_mask must have support-count shape.")

    island_ids, internal_ids, world_supported, iters = _solve_graph_components(
        prepared, intact, world
    )
    visible = _compute_visible_chunks(prepared, intact, island_ids, sub_frac)

    support_nodes = jnp.arange(prepared.support_count, dtype=jnp.int32)
    is_root = island_ids == support_nodes
    island_count = jnp.sum(is_root, dtype=jnp.int32)
    max_islands = prepared.plan.maximum_islands
    sentinel = jnp.asarray(prepared.support_count, dtype=jnp.int32)
    order = jnp.argsort(jnp.where(is_root, support_nodes, sentinel), stable=True).astype(
        jnp.int32
    )
    sorted_roots = support_nodes[order]
    sorted_valid = is_root[order]

    # Fixed-capacity extraction into ``maximum_islands`` slots.
    if prepared.support_count >= max_islands:
        compact_roots = sorted_roots[:max_islands]
        compact_valid = sorted_valid[:max_islands]
    else:
        pad = max_islands - prepared.support_count
        compact_roots = jnp.concatenate(
            (sorted_roots, jnp.full((pad,), -1, dtype=jnp.int32)), axis=0
        )
        compact_valid = jnp.concatenate(
            (sorted_valid, jnp.zeros((pad,), dtype=jnp.bool_)), axis=0
        )
    compact_roots = jnp.where(
        compact_valid, compact_roots, jnp.asarray(-1, dtype=jnp.int32)
    )
    overflow = island_count > jnp.asarray(max_islands, dtype=jnp.int32)

    newly_unsupported = state.world_supported_mask & ~world_supported
    did_split = (island_count > state.island_count) | jnp.any(newly_unsupported)

    next_state = SupportGraphState(
        bond_intact_mask=intact,
        world_bond_intact_mask=world,
        sub_fractured_mask=sub_frac,
        island_ids=island_ids,
        internal_component_ids=internal_ids,
        world_supported_mask=world_supported,
        visible_chunk_mask=visible,
        island_count=island_count,
        prepared_id=prepared.prepared_id,
    )
    return IslandSplitResult(
        state=next_state,
        previous_island_ids=state.island_ids,
        island_ids=island_ids,
        internal_component_ids=internal_ids,
        world_supported_mask=world_supported,
        visible_chunk_mask=visible,
        island_count=island_count,
        did_split=did_split,
        newly_unsupported_mask=newly_unsupported,
        unique_island_roots=compact_roots,
        unique_island_valid=compact_valid,
        island_overflow=overflow,
        pointer_jump_iterations=iters,
        successful=~overflow,
    )


def _parallel_axis_inertia_3d(
    masses: Array,
    offsets: Array,
    inertias: Array,
    member_mask: Array,
    /,
) -> Array:
    """Exact Steiner parallel-axis inertia tensor sum in 3-D."""
    dtype = masses.dtype
    zero = jnp.zeros((), dtype=dtype)
    eye3 = jnp.eye(3, dtype=dtype)[None, :, :]
    r_sq = jnp.sum(offsets * offsets, axis=-1)
    outer = offsets[:, :, None] * offsets[:, None, :]
    shifted = inertias + masses[:, None, None] * (r_sq[:, None, None] * eye3 - outer)
    return jnp.sum(jnp.where(member_mask[:, None, None], shifted, zero), axis=0)


@checked
def commit_island_split_to_topology_pool(
    topology_plan: TopologyEventPlan,
    pool_state: TopologyPoolState,
    event_record: TopologyEventRecord,
    source_owner: ArrayLike,
    island_ids: ArrayLike,
    support_member_mask: ArrayLike,
    chunk_masses: ArrayLike,
    chunk_local_positions: ArrayLike,
    chunk_inertia_body: ArrayLike,
    step_index: ArrayLike,
    time: ArrayLike,
    /,
    *,
    cause_bond_id: ArrayLike = -1,
    tolerance: float = 1.0e-10,
) -> IslandTopologySplitResult:
    """Atomically emit a ``split_preallocated_owner`` event conserving mass & momentum.

    Fails closed with full rollback of ``pool_state`` and ``event_record`` when
    island count exceeds ``maximum_children``, free owner slots are exhausted,
    event-record capacity overflows, or conservation checks fail.
    """
    if topology_plan.dimension != 3:
        raise ValueError("commit_island_split_to_topology_pool requires 3-D topology.")
    dtype = pool_state.mass.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    islands = jnp.asarray(island_ids, dtype=jnp.int32)
    members = jnp.asarray(support_member_mask, dtype=jnp.bool_)
    masses = jnp.asarray(chunk_masses, dtype=dtype)
    positions = jnp.asarray(chunk_local_positions, dtype=dtype)
    inertias = jnp.asarray(chunk_inertia_body, dtype=dtype)
    support_count = islands.shape[0]
    if (
        islands.ndim != 1
        or members.shape != (support_count,)
        or masses.shape != (support_count,)
        or positions.shape != (support_count, 3)
        or inertias.shape != (support_count, 3, 3)
    ):
        raise ValueError("Support-chunk mass/geometry arrays do not match island_ids.")

    # Identify unique island IDs belonging to ``support_member_mask`` deterministically.
    nodes = jnp.arange(support_count, dtype=jnp.int32)
    zero_i = jnp.asarray(0, dtype=jnp.int32)
    sentinel = jnp.asarray(support_count, dtype=jnp.int32)
    max_valid_i = jnp.asarray(max(support_count - 1, 0), dtype=jnp.int32)
    invalid_island_ids = jnp.any(members & ((islands < zero_i) | (islands >= sentinel)))
    first_member = jnp.full((support_count,), sentinel, dtype=jnp.int32)
    safe_isl = jnp.clip(islands, zero_i, max_valid_i)
    first_member = first_member.at[safe_isl].min(jnp.where(members, nodes, sentinel))
    is_unique_island = members & (nodes == first_member[safe_isl])
    island_count = jnp.sum(is_unique_island, dtype=jnp.int32)

    max_children = topology_plan.maximum_children
    order = jnp.argsort(
        jnp.where(is_unique_island, islands, sentinel), stable=True
    ).astype(jnp.int32)
    sorted_ids = islands[order]
    sorted_valid = is_unique_island[order]
    if support_count >= max_children:
        child_island_ids = sorted_ids[:max_children]
        child_valid = sorted_valid[:max_children]
    else:
        pad = max_children - support_count
        child_island_ids = jnp.concatenate(
            (sorted_ids, jnp.full((pad,), -1, dtype=jnp.int32)), axis=0
        )
        child_valid = jnp.concatenate(
            (sorted_valid, jnp.zeros((pad,), dtype=jnp.bool_)), axis=0
        )

    # Select deterministic inactive owner slots from the preallocated pool.
    owner_cap = topology_plan.owner_capacity
    owner_indices = jnp.arange(owner_cap, dtype=jnp.int32)
    inactive = ~pool_state.active
    free_count = jnp.sum(inactive, dtype=jnp.int32)
    slot_order = jnp.argsort(
        jnp.where(inactive, owner_indices, jnp.asarray(owner_cap, dtype=jnp.int32)),
        stable=True,
    ).astype(jnp.int32)
    if owner_cap >= max_children:
        child_owners = slot_order[:max_children]
    else:
        pad = max_children - owner_cap
        child_owners = jnp.concatenate(
            (slot_order, jnp.full((pad,), -1, dtype=jnp.int32)), axis=0
        )
    child_owners = jnp.where(child_valid, child_owners, jnp.asarray(-1, dtype=jnp.int32))

    event_slot = jnp.sum(event_record.valid, dtype=jnp.int32)
    overflow = (
        (island_count > jnp.asarray(max_children, dtype=jnp.int32))
        | (island_count > free_count)
        | (event_slot >= jnp.asarray(topology_plan.event_capacity, dtype=jnp.int32))
    )

    # Compute parent COM and exact Steiner parallel-axis child properties.
    member_mass = jnp.where(members, masses, zero)
    total_mass = jnp.sum(member_mass)
    has_mass = total_mass > zero
    safe_total = domain_guard(has_mass, total_mass, one)
    parent_com = jnp.sum(member_mass[:, None] * positions, axis=0) / safe_total

    def _child_props(target_island: Array, is_valid: Array) -> tuple[Array, Array, Array]:
        in_child = members & is_valid & (islands == target_island)
        c_masses = jnp.where(in_child, masses, zero)
        m_sum = jnp.sum(c_masses)
        m_pos = m_sum > zero
        safe_m = domain_guard(m_pos, m_sum, one)
        com = jnp.sum(c_masses[:, None] * positions, axis=0) / safe_m
        offset = jnp.where(m_pos, com - parent_com, zero)
        rel_pos = positions - com[None, :]
        inertia = _parallel_axis_inertia_3d(masses, rel_pos, inertias, in_child)
        eye3 = jnp.eye(3, dtype=dtype)
        inertia = jnp.where(is_valid & m_pos, inertia, eye3)
        return m_sum, offset, inertia

    child_mass, child_offset, child_inertia = jax.vmap(_child_props)(
        child_island_ids, child_valid
    )

    split_res = split_preallocated_owner(
        topology_plan,
        pool_state,
        event_record,
        jnp.asarray(source_owner, dtype=jnp.int32),
        child_owners,
        child_valid,
        child_mass,
        child_offset,
        child_inertia,
        jnp.asarray(step_index, dtype=jnp.int32),
        jnp.asarray(time, dtype=dtype),
        cause_bond_id=cause_bond_id,
        tolerance=tolerance,
    )
    accepted_ok = (
        split_res.successful
        & ~overflow
        & ~invalid_island_ids
        & (island_count >= jnp.asarray(2, dtype=jnp.int32))
    )
    accepted_pool = jax_tree_where(accepted_ok, split_res.accepted_state, pool_state)
    accepted_rec = jax_tree_where(accepted_ok, split_res.record, event_record)
    return IslandTopologySplitResult(
        topology_result=split_res,
        accepted_pool_state=accepted_pool,
        accepted_event_record=accepted_rec,
        island_owner_slots=jnp.where(
            accepted_ok, child_owners, jnp.asarray(-1, dtype=jnp.int32)
        ),
        island_valid_mask=jnp.where(
            accepted_ok, child_valid, jnp.asarray(False, dtype=jnp.bool_)
        ),
        island_count=island_count,
        overflow=overflow,
        successful=accepted_ok,
    )


@checked
def build_rigid_topology_split_proposal(
    prepared_topology: PreparedRigidTopology,
    topology_state: RigidTopologyState,
    transaction_trigger_mask: ArrayLike,
    /,
) -> RigidTopologyProposal:
    """Emit a ``RigidTopologyProposal`` bound to the current replay digest."""
    if topology_state.prepared_id != prepared_topology.prepared_id:
        raise ValueError("RigidTopologyState belongs to another PreparedRigidTopology.")
    return prepared_topology.proposal(
        transaction_trigger_mask, topology_state.replay_digest
    )


def _validate_impact_weights_and_source(
    prepared: PreparedSupportGraph,
    edge_weights: ArrayLike | None,
    source_node_index: ArrayLike,
    /,
) -> tuple[Array, Array]:
    """Validate impact edge weights and source selector (index or boolean mask)."""
    if edge_weights is None:
        weights = prepared.bond_distances
    else:
        raw_weights = jnp.asarray(edge_weights)
        if raw_weights.dtype == jnp.bool_:
            raise TypeError("edge_weights must be a real numeric array, not bool.")
        weights = raw_weights.astype(prepared.bond_distances.dtype)
        if weights.shape != (prepared.bond_count,):
            raise ValueError("edge_weights must have bond-count shape.")
        if not isinstance(weights, Tracer):
            host_weights = np.asarray(weights, dtype=np.float64)
            if np.any(~np.isfinite(host_weights)) or np.any(host_weights < 0.0):
                raise ValueError("edge_weights must be finite and nonnegative.")

    if isinstance(source_node_index, bool):
        raise TypeError(
            "source_node_index must be an integer support index or boolean mask, not bool."
        )
    raw_src = jnp.asarray(source_node_index)
    support_count = prepared.support_count
    nodes = jnp.arange(support_count, dtype=jnp.int32)
    if raw_src.ndim == 0:
        if raw_src.dtype == jnp.bool_ or not jnp.issubdtype(raw_src.dtype, jnp.integer):
            raise TypeError(
                "Scalar source_node_index must be an integer, not bool or floating."
            )
        src = raw_src.astype(jnp.int32)
        in_bounds = (src >= jnp.asarray(0, dtype=jnp.int32)) & (
            src < jnp.asarray(support_count, dtype=jnp.int32)
        )
        source_mask = in_bounds & (nodes == src)
    elif raw_src.shape == (support_count,) and raw_src.dtype == jnp.bool_:
        source_mask = raw_src
    else:
        raise ValueError(
            "source_node_index must be a scalar support index or boolean mask of shape (support_count,)."
        )
    return weights, source_mask


@checked
def compute_graph_impact_damage(
    prepared: PreparedSupportGraph,
    bond_intact_mask: ArrayLike,
    source_node_index: ArrayLike,
    impact_damage: ArrayLike,
    inner_radius: float,
    outer_radius: float,
    /,
    *,
    edge_weights: ArrayLike | None = None,
) -> GraphImpactDamageResult:
    """Propagate impact damage along intact bond paths via pure-JAX graph BFS.

    Broken bonds carry infinite distance so impact damage never jumps across
    geometric air gaps or open fracture cracks.
    """
    if isinstance(inner_radius, bool) or isinstance(outer_radius, bool):
        raise TypeError("inner_radius and outer_radius must be real numbers.")
    r_in = float(inner_radius)
    r_out = float(outer_radius)
    if not math.isfinite(r_in) or not math.isfinite(r_out) or r_in < 0.0 or r_out <= r_in:
        raise ValueError("Require 0 <= inner_radius < outer_radius with finite values.")

    intact = jnp.asarray(bond_intact_mask, dtype=jnp.bool_)
    if intact.shape != (prepared.bond_count,):
        raise ValueError("bond_intact_mask must have bond-count shape.")

    weights, source_mask = _validate_impact_weights_and_source(
        prepared, edge_weights, source_node_index
    )

    dtype = weights.dtype
    zero = jnp.zeros((), dtype=dtype)
    one = jnp.ones((), dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    dmg_in = jnp.maximum(jnp.asarray(impact_damage, dtype=dtype), zero)
    if dmg_in.ndim != 0:
        raise ValueError("impact_damage must be a scalar.")

    support_count = prepared.support_count
    valid_edge_weight = jnp.isfinite(weights) & (weights >= zero)
    weights_valid = jnp.all(valid_edge_weight)
    safe_weights = jnp.where(valid_edge_weight, weights, inf)
    init_dist = jnp.where(source_mask & weights_valid, zero, inf)
    left = prepared.bond_left
    right = prepared.bond_right
    eff_weight = jnp.where(intact & weights_valid, safe_weights, inf)
    max_steps = jnp.asarray(max(support_count, 1), dtype=jnp.int32)

    def cond(carry: tuple[Array, Array, Array]) -> Array:
        _, changed, step = carry
        return changed & (step < max_steps)

    def body(carry: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        dist, _, step = carry
        if prepared.bond_count == 0:
            return dist, jnp.asarray(False, dtype=jnp.bool_), step
        cand_right = dist[left] + eff_weight
        cand_left = dist[right] + eff_weight
        next_dist = dist.at[right].min(cand_right)
        next_dist = next_dist.at[left].min(cand_left)
        changed = jnp.any(next_dist < dist)
        return next_dist, changed, step + jnp.asarray(1, dtype=jnp.int32)

    node_dist, _, iters = jax.lax.while_loop(
        cond,
        body,
        (
            init_dist,
            jnp.asarray(prepared.bond_count > 0, dtype=jnp.bool_),
            jnp.asarray(0, dtype=jnp.int32),
        ),
    )

    r_in_arr = jnp.asarray(r_in, dtype=dtype)
    r_out_arr = jnp.asarray(r_out, dtype=dtype)
    span = r_out_arr - r_in_arr

    def _attenuation(distance: Array) -> Array:
        reachable = jnp.isfinite(distance) & (distance < r_out_arr)
        safe_d = domain_guard(reachable, distance, r_out_arr)
        linear = jnp.clip((r_out_arr - safe_d) / span, zero, one)
        return jnp.where(reachable, jnp.where(safe_d <= r_in_arr, one, linear), zero)

    node_damage = dmg_in * _attenuation(node_dist)
    if prepared.bond_count > 0:
        half = jnp.asarray(0.5, dtype=dtype)
        bond_mid_dist = jnp.where(
            intact & weights_valid,
            jnp.minimum(node_dist[left], node_dist[right]) + half * safe_weights,
            inf,
        )
        bond_damage = jnp.where(
            intact & weights_valid, dmg_in * _attenuation(bond_mid_dist), zero
        )
    else:
        bond_damage = jnp.zeros((0,), dtype=dtype)

    return GraphImpactDamageResult(
        node_distance=node_dist,
        node_damage=node_damage,
        bond_damage=bond_damage,
        reachable_mask=jnp.isfinite(node_dist),
        iterations=iters,
    )


__all__ = [
    "GraphImpactDamageResult",
    "IslandSplitResult",
    "IslandTopologySplitResult",
    "PreparedSupportGraph",
    "SupportGraphHierarchyPlan",
    "SupportGraphState",
    "build_rigid_topology_split_proposal",
    "commit_island_split_to_topology_pool",
    "compute_graph_impact_damage",
    "split_support_graph_islands",
]
