#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from itertools import product
from math import prod
from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...sparse import EdgeRelation, KeyGroupPlan
from ...typing import checked
from .._core import (
    DiscretizationCapability,
    DiscretizationKey,
    DiscretizationRole,
    PreparationReport,
    resolved_identifier,
)
from ._core import ParticleDiscretization
from ._neighborhood import (
    AbstractParticleNeighborhoodPlan,
    AbstractPreparedParticleNeighborhood,
    ParticleNeighborhoodState,
)
from ._pairwise import ParticleBox, ParticlePairRelation
from ._precision import ParticleRealization


def _cell_strides(shape: tuple[int, ...], /) -> tuple[int, ...]:
    return tuple(prod(shape[axis + 1 :]) for axis in range(len(shape)))


class HierarchicalRadiusParticleNeighborhoodPlan(AbstractParticleNeighborhoodPlan):
    """Sparse bottom-up multilevel grid for bounded interaction radii."""

    interaction_radii: Array
    level_edges: Array
    level_ids: Array
    maximum_particles_per_cell: int = eqx.field(static=True)
    maximum_pairs: int = eqx.field(static=True)
    maximum_candidate_slots: int = eqx.field(static=True)
    skin: float = eqx.field(static=True)
    box: ParticleBox
    backend: ParticleRealization = eqx.field(static=True)
    key: DiscretizationKey
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        interaction_radii: ArrayLike,
        level_edges: ArrayLike,
        maximum_particles_per_cell: int,
        maximum_pairs: int,
        box: ParticleBox,
        /,
        *,
        skin: float = 0.0,
        maximum_candidate_slots: int = 10_000_000,
        name: str = "hierarchical-radius-particle-neighborhood",
        plan_id: str | None = None,
    ) -> None:
        radii = np.asarray(interaction_radii)
        edges = np.asarray(level_edges)
        cell_capacity = int(maximum_particles_per_cell)
        pair_capacity = int(maximum_pairs)
        candidate_capacity = int(maximum_candidate_slots)
        skin_ = float(skin)
        if radii.ndim != 1 or radii.size == 0:
            raise ValueError("interaction_radii must be a nonempty rank-1 array.")
        if np.any(~np.isfinite(radii)) or np.any(radii <= 0.0):
            raise ValueError("interaction_radii must be finite and positive.")
        if (
            edges.ndim != 1
            or edges.size < 2
            or np.any(~np.isfinite(edges))
            or np.any(np.diff(edges) <= 0.0)
        ):
            raise ValueError("level_edges must be finite and strictly increasing.")
        if edges[0] > np.min(radii) or edges[-1] < np.max(radii):
            raise ValueError("level_edges must cover every interaction radius.")
        if cell_capacity <= 0 or pair_capacity <= 0 or candidate_capacity <= 0:
            raise ValueError("Cell, pair, and candidate capacities must be positive.")
        if not np.isfinite(skin_) or skin_ < 0.0:
            raise ValueError("skin must be finite and nonnegative.")
        levels = np.searchsorted(edges[1:-1], radii, side="right").astype(np.int32)
        key = DiscretizationKey(
            name,
            DiscretizationRole.AUXILIARY,
            domain_labels=("material_point", "pair_relation", "radius_hierarchy"),
        )
        self.interaction_radii = jnp.asarray(radii)
        self.level_edges = jnp.asarray(edges)
        self.level_ids = jnp.asarray(levels)
        self.maximum_particles_per_cell = cell_capacity
        self.maximum_pairs = pair_capacity
        self.maximum_candidate_slots = candidate_capacity
        self.skin = skin_
        self.box = box
        self.backend = "cell_edge_list"
        self.key = key
        self.plan_id = resolved_identifier(
            "plan_id",
            plan_id,
            {
                "kind": "hierarchical-radius-particle-neighborhood-plan",
                "interaction_radii": array_tree_fingerprint(radii),
                "level_edges": edges.tolist(),
                "maximum_particles_per_cell": cell_capacity,
                "maximum_pairs": pair_capacity,
                "maximum_candidate_slots": candidate_capacity,
                "skin": skin_,
                "box": box.box_id,
                "key": key.key_id,
            },
        )

    def prepare(
        self, particles: ParticleDiscretization, /
    ) -> PreparedHierarchicalRadiusParticleNeighborhood:
        return PreparedHierarchicalRadiusParticleNeighborhood(self, particles)


class PreparedHierarchicalRadiusParticleNeighborhood(
    AbstractPreparedParticleNeighborhood
):
    plan: HierarchicalRadiusParticleNeighborhoodPlan
    particle_ids: Array
    active_mask: Array
    cell_shapes: Array
    cell_widths: Array
    cell_strides: Array
    cell_counts_by_level: Array
    level_cell_offsets: Array
    neighbor_offsets: Array
    level_members: tuple[Array, ...]
    key_group_plans: tuple[KeyGroupPlan, ...]
    preparation: PreparationReport
    key: DiscretizationKey
    box: ParticleBox
    backend: ParticleRealization = eqx.field(static=True)
    level_count: int = eqx.field(static=True)
    neighbor_width: int = eqx.field(static=True)
    pair_capacity: int = eqx.field(static=True)
    particle_capacity: int = eqx.field(static=True)
    ambient_dimension: int = eqx.field(static=True)
    candidate_slot_count: int = eqx.field(static=True)
    particle_discretization_id: str = eqx.field(static=True)
    source_support_id: str = eqx.field(static=True)
    relation_schema_id: str = eqx.field(static=True)
    numeric_version: str = eqx.field(static=True)
    artifact_kind: str = eqx.field(static=True)
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: HierarchicalRadiusParticleNeighborhoodPlan,
        particles: ParticleDiscretization,
        /,
    ) -> None:
        if plan.interaction_radii.shape != (particles.capacity,):
            raise ValueError("Interaction radii must match particle capacity.")
        if plan.box.ambient_dimension != particles.ambient_dimension:
            raise ValueError("ParticleBox dimension does not match particle support.")
        level_count = plan.level_edges.shape[0] - 1
        dimension = particles.ambient_dimension
        lengths = np.asarray(plan.box.lengths, dtype=np.float64)
        upper_edges = np.asarray(plan.level_edges[1:], dtype=np.float64)
        shapes = []
        widths = []
        strides = []
        cell_counts = []
        for upper in upper_edges:
            desired_width = 2.0 * upper + plan.skin
            shape = tuple(
                max(int(np.floor(length / desired_width)), 1) for length in lengths
            )
            width = lengths / np.asarray(shape, dtype=np.float64)
            shapes.append(shape)
            widths.append(width)
            strides.append(_cell_strides(shape))
            cell_counts.append(prod(shape))
        neighbor_cell_capacity = 3**dimension
        level_population = np.bincount(np.asarray(plan.level_ids), minlength=level_count)
        candidate_slots = int(
            sum(
                int(level_population[level])
                * (level_count - level)
                * neighbor_cell_capacity
                * plan.maximum_particles_per_cell
                for level in range(level_count)
            )
        )
        if candidate_slots > plan.maximum_candidate_slots:
            raise ValueError(
                f"Hierarchical relation requires {candidate_slots} candidate slots, "
                f"exceeding maximum_candidate_slots={plan.maximum_candidate_slots}."
            )
        offsets = np.asarray(
            tuple(product((-1, 0, 1), repeat=dimension)),
            dtype=np.int32,
        )
        relation_schema_id = canonical_fingerprint(
            {
                "kind": "hierarchical-radius-pair-relation-schema",
                "plan": plan.plan_id,
                "particles": particles.prepared_id,
                "pair_capacity": plan.maximum_pairs,
            }
        )
        level_offsets = np.cumsum((0, *cell_counts[:-1]), dtype=np.int64)
        preparation = PreparationReport(
            capabilities=(
                DiscretizationCapability.DIFFERENTIABLE_GEOMETRY,
                DiscretizationCapability.MATRIX_FREE,
                DiscretizationCapability.TOPOLOGY_REFRESH_FIXED_CAPACITY,
            ),
            diagnostics=(
                "immutable interaction-radius classes",
                "sparse occupied-cell lookup by stable sorted keys",
                "bottom-up cross-level traversal",
                "pair-specific interaction-radius fine filtering",
                "cell, candidate, and pair overflow fail closed",
            ),
            resource_counts={
                "particle_capacity": particles.capacity,
                "radius_levels": level_count,
                "maximum_level_population": int(np.max(level_population)),
                "neighbor_width": offsets.shape[0],
                "maximum_particles_per_cell": plan.maximum_particles_per_cell,
                "candidate_slot_count": candidate_slots,
                "pair_capacity": plan.maximum_pairs,
                "sorted_cell_slots": particles.capacity * level_count,
                "dense_cell_slots": 0,
            },
        )
        self.plan = plan
        self.particle_ids = particles.particle_ids
        self.active_mask = particles.active_mask
        self.cell_shapes = jnp.asarray(shapes, dtype=jnp.int32)
        self.cell_widths = jnp.asarray(widths, dtype=plan.box.lengths.dtype)
        self.cell_strides = jnp.asarray(strides, dtype=jnp.int64)
        self.cell_counts_by_level = jnp.asarray(cell_counts, dtype=jnp.int64)
        self.level_cell_offsets = jnp.asarray(level_offsets, dtype=jnp.int64)
        self.neighbor_offsets = jnp.asarray(offsets, dtype=jnp.int32)
        self.level_members = tuple(
            jnp.asarray(
                np.flatnonzero(np.asarray(plan.level_ids) == level),
                dtype=jnp.int32,
            )
            for level in range(level_count)
        )
        self.key_group_plans = tuple(
            KeyGroupPlan(
                particles.capacity,
                max(min(particles.capacity, cell_count), 1),
                cell_count - 1,
                maximum_group_size=plan.maximum_particles_per_cell,
            )
            for cell_count in cell_counts
        )
        self.preparation = preparation
        self.key = plan.key
        self.box = plan.box
        self.backend = plan.backend
        self.level_count = level_count
        self.neighbor_width = offsets.shape[0]
        self.pair_capacity = plan.maximum_pairs
        self.particle_capacity = particles.capacity
        self.ambient_dimension = dimension
        self.candidate_slot_count = candidate_slots
        self.particle_discretization_id = particles.prepared_id
        self.source_support_id = particles.support.support_id
        self.relation_schema_id = relation_schema_id
        self.numeric_version = particles.numeric_version
        self.artifact_kind = "hierarchical-radius-particle-neighborhood"
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-hierarchical-radius-particle-neighborhood",
                "plan": plan.plan_id,
                "particles": particles.prepared_id,
                "cell_shapes": shapes,
                "candidate_slot_count": candidate_slots,
                "relation_schema": relation_schema_id,
                "preparation": preparation.report_id,
            }
        )

    def _level_cells(
        self, position: Array, active: Array, level: int, /
    ) -> tuple[Array, Array, Array]:
        finite = jnp.all(jnp.isfinite(position), axis=-1)
        lower = self.box.lower.astype(position.dtype)[None, :]
        safe = jnp.where(finite[:, None], position, lower)
        relative = (safe - lower) / self.cell_widths[level].astype(safe.dtype)[None, :]
        coordinates = jax.lax.stop_gradient(jnp.floor(relative).astype(jnp.int32))
        domain_valid = finite
        resolved = []
        for axis in range(self.ambient_dimension):
            coordinate = coordinates[:, axis]
            size = self.cell_shapes[level, axis]
            if self.box.periodic_axes[axis]:
                coordinate = jnp.mod(coordinate, size)
            else:
                axis_valid = (safe[:, axis] >= self.box.lower[axis]) & (
                    safe[:, axis] < self.box.upper[axis]
                )
                domain_valid = domain_valid & axis_valid
                coordinate = jnp.clip(coordinate, 0, size - 1)
            resolved.append(coordinate)
        coordinate_array = jnp.stack(resolved, axis=-1)
        cell_ids = jnp.sum(
            coordinate_array.astype(jnp.int64) * self.cell_strides[level][None, :],
            axis=-1,
        )
        return coordinate_array, cell_ids, active & ~domain_valid

    def _neighbor_keys(
        self, coordinates: Array, query_valid: Array, level: int, /
    ) -> tuple[Array, Array]:
        candidates = coordinates[:, None, :] + self.neighbor_offsets[None, :, :]
        valid = jnp.broadcast_to(query_valid[:, None], candidates.shape[:2])
        resolved = []
        for axis in range(self.ambient_dimension):
            coordinate = candidates[:, :, axis]
            size = self.cell_shapes[level, axis]
            if self.box.periodic_axes[axis]:
                coordinate = jnp.mod(coordinate, size)
            else:
                axis_valid = (coordinate >= 0) & (coordinate < size)
                valid = valid & axis_valid
                coordinate = jnp.clip(coordinate, 0, size - 1)
            resolved.append(coordinate)
        coordinate_array = jnp.stack(resolved, axis=-1)
        keys = jnp.sum(
            coordinate_array.astype(jnp.int64) * self.cell_strides[level][None, None, :],
            axis=-1,
        )
        sentinel = self.cell_counts_by_level[level]
        sortable = jnp.where(valid, keys, sentinel)
        ordered = jnp.sort(sortable, axis=1)
        unique = (ordered < sentinel) & (
            (jnp.arange(self.neighbor_width)[None, :] == 0)
            | (ordered != jnp.roll(ordered, 1, axis=1))
        )
        return ordered, unique

    def build(
        self, positions: ArrayLike, /, *, active_mask: ArrayLike | None = None
    ) -> ParticleNeighborhoodState:
        position = jnp.asarray(positions)
        expected = (self.particle_capacity, self.ambient_dimension)
        if position.shape != expected:
            raise ValueError(f"Particle positions must have shape {expected}.")
        active = self.active_mask
        if active_mask is not None:
            requested = jnp.asarray(active_mask, dtype=jnp.bool_)
            if requested.shape != (self.particle_capacity,):
                raise ValueError("active_mask must have particle-capacity shape.")
            active = active & requested
        level_coordinates = []
        level_cells = []
        level_groups = []
        domain_violations = jnp.zeros((self.particle_capacity,), dtype=jnp.bool_)
        maximum_occupancy = jnp.zeros((), dtype=jnp.int32)
        cell_overflow_count = jnp.zeros((), dtype=jnp.int32)
        indices = jnp.arange(self.particle_capacity, dtype=jnp.int32)
        for level in range(self.level_count):
            coordinates, cell_ids, violations = self._level_cells(position, active, level)
            domain_violations = domain_violations | violations
            target_valid = active & ~violations & (self.plan.level_ids == level)
            groups = self.key_group_plans[level].build(
                cell_ids,
                target_valid,
                stable_ids=self.particle_ids,
            )
            occupancy = groups.evidence.maximum_group_size
            overflow = jnp.sum(
                jnp.maximum(
                    groups.group_counts - self.plan.maximum_particles_per_cell,
                    0,
                ),
                dtype=jnp.int32,
            )
            maximum_occupancy = jnp.maximum(maximum_occupancy, occupancy)
            cell_overflow_count = cell_overflow_count + overflow
            level_coordinates.append(coordinates)
            level_cells.append(cell_ids)
            level_groups.append(groups)

        candidate_left = []
        candidate_right = []
        candidate_valid = []
        broad_candidate_count = jnp.zeros((), dtype=jnp.int32)
        occupant_rank = jnp.arange(self.plan.maximum_particles_per_cell, dtype=jnp.int32)
        for query_level in range(self.level_count):
            query_indices = self.level_members[query_level]
            query_valid = active[query_indices] & ~domain_violations[query_indices]
            for target_level in range(query_level, self.level_count):
                keys, neighbor_valid = self._neighbor_keys(
                    level_coordinates[target_level][query_indices],
                    query_valid,
                    target_level,
                )
                groups = level_groups[target_level]
                lookup = groups.lookup(keys, valid=neighbor_valid)
                starts = groups.group_starts[lookup.group_slots]
                counts = groups.group_counts[lookup.group_slots]
                slots = starts[:, :, None] + occupant_rank[None, None, :]
                in_bounds = slots < self.particle_capacity
                safe_slots = jnp.clip(slots, 0, self.particle_capacity - 1)
                right = groups.storage_to_logical[safe_slots]
                matched = (
                    in_bounds
                    & lookup.supported[:, :, None]
                    & (occupant_rank[None, None, :] < counts[:, :, None])
                )
                left = jnp.broadcast_to(query_indices[:, None, None], right.shape)
                left_ids = self.particle_ids[left]
                right_ids = self.particle_ids[right]
                matched = matched & query_valid[:, None, None]
                if query_level == target_level:
                    matched = matched & (left_ids < right_ids)
                canonical_left = jnp.where(left_ids < right_ids, left, right)
                canonical_right = jnp.where(left_ids < right_ids, right, left)
                broad_candidate_count = broad_candidate_count + jnp.sum(
                    matched, dtype=jnp.int32
                )
                displacement = self.box.minimum_image(
                    position[canonical_left] - position[canonical_right]
                )
                distance_squared = jnp.sum(displacement * displacement, axis=-1)
                reach = (
                    self.plan.interaction_radii[canonical_left]
                    + self.plan.interaction_radii[canonical_right]
                    + self.plan.skin
                )
                valid = matched & (distance_squared < reach**2)
                candidate_left.append(canonical_left.reshape((-1,)))
                candidate_right.append(canonical_right.reshape((-1,)))
                candidate_valid.append(valid.reshape((-1,)))

        all_left = jnp.concatenate(candidate_left)
        all_right = jnp.concatenate(candidate_right)
        all_valid = jnp.concatenate(candidate_valid)
        pair_count_unclipped = jnp.sum(all_valid, dtype=jnp.int32)
        pair_overflow_count = jnp.maximum(pair_count_unclipped - self.pair_capacity, 0)
        selected = jax.lax.stop_gradient(
            jnp.nonzero(all_valid, size=self.pair_capacity, fill_value=0)[0]
        )
        pair_count = jnp.minimum(pair_count_unclipped, self.pair_capacity)
        route_valid = jnp.arange(self.pair_capacity, dtype=jnp.int32) < pair_count
        selected_left = all_left[selected]
        selected_right = all_right[selected]
        selected_left_ids = self.particle_ids[selected_left]
        selected_right_ids = self.particle_ids[selected_right]
        sentinel_id = jnp.iinfo(jnp.int64).max
        sort_left = jnp.where(route_valid, selected_left_ids, sentinel_id)
        sort_right = jnp.where(route_valid, selected_right_ids, sentinel_id)
        pair_order = jax.lax.stop_gradient(
            jnp.lexsort((sort_right, sort_left)).astype(jnp.int32)
        )
        selected_left = selected_left[pair_order]
        selected_right = selected_right[pair_order]
        route_valid = route_valid[pair_order]
        relation = EdgeRelation(
            selected_left,
            selected_right,
            source_size=self.particle_capacity,
            target_size=self.particle_capacity,
            valid=route_valid,
        )
        pairs = ParticlePairRelation(
            relation,
            self.particle_ids[selected_left],
            self.particle_ids[selected_right],
            source_support_id=self.source_support_id,
            target_support_id=self.source_support_id,
            same_set=True,
            unordered=True,
            relation_schema_id=self.relation_schema_id,
        )
        cells_by_level = jnp.stack(level_cells, axis=1)
        own_cells = jnp.take_along_axis(
            cells_by_level,
            self.plan.level_ids[:, None],
            axis=1,
        )[:, 0]
        global_cells = own_cells + self.level_cell_offsets[self.plan.level_ids]
        global_cells = jnp.where(active & ~domain_violations, global_cells, -1)
        sortable_global = jnp.where(
            global_cells >= 0,
            global_cells,
            jnp.sum(self.cell_counts_by_level),
        )
        storage_to_logical = jax.lax.stop_gradient(
            jnp.lexsort((self.particle_ids, sortable_global)).astype(jnp.int32)
        )
        logical_to_storage = (
            jnp.zeros((self.particle_capacity,), dtype=jnp.int32)
            .at[storage_to_logical]
            .set(indices)
        )
        level_counts = jnp.bincount(
            jnp.where(active & ~domain_violations, self.plan.level_ids, self.level_count),
            weights=(active & ~domain_violations).astype(jnp.int32),
            length=self.level_count + 1,
        )[: self.level_count].astype(jnp.int32)
        level_offsets = jnp.cumsum(level_counts, dtype=jnp.int32) - level_counts
        domain_violation_count = jnp.sum(domain_violations, dtype=jnp.int32)
        return ParticleNeighborhoodState(
            pairs,
            box=self.box,
            storage_to_logical=storage_to_logical,
            logical_to_storage=logical_to_storage,
            cell_ids=global_cells,
            cell_counts=level_counts,
            cell_offsets=level_offsets,
            candidate_pair_count=broad_candidate_count,
            pair_count=pair_count,
            maximum_cell_occupancy=maximum_occupancy,
            cell_overflow=cell_overflow_count > 0,
            cell_overflow_count=cell_overflow_count,
            pair_overflow=pair_overflow_count > 0,
            pair_overflow_count=pair_overflow_count,
            domain_violation=domain_violation_count > 0,
            domain_violation_count=domain_violation_count,
            prepared_neighborhood_id=self.prepared_id,
            relation_schema_id=self.relation_schema_id,
        )


# ---------------------------------------------------------------------------
# Ogarko–Luding (2012) Polydisperse Hierarchical Grid Level Optimizer
# ---------------------------------------------------------------------------


_MAX_OPTIMIZER_BINS = 64


@final
class HGridOptimizationResult(StrictModule, NonTrainableState):
    """Optimal multilevel grid edges and Ogarko–Luding analytical cost diagnostics."""

    level_edges: Array
    level_populations: Array
    level_count: int = eqx.field(static=True)
    estimated_cost: float = eqx.field(static=True)
    uniform_grid_cost: float = eqx.field(static=True)
    speedup_ratio: float = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


def _build_radius_bins(
    sorted_radii: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group sorted positive radii into at most 64 disjoint non-empty radius bins."""
    unique_r, unique_counts = np.unique(sorted_radii, return_counts=True)
    if unique_r.size <= _MAX_OPTIMIZER_BINS:
        return unique_r, unique_r.copy(), unique_counts.astype(np.int64)
    # Log-spaced bin boundaries preserve resolution across wide size ratios.
    log_edges = np.geomspace(unique_r[0], unique_r[-1], _MAX_OPTIMIZER_BINS + 1)
    bin_ids = np.clip(
        np.searchsorted(log_edges[1:-1], unique_r, side="right"),
        0,
        _MAX_OPTIMIZER_BINS - 1,
    )
    lows: list[float] = []
    highs: list[float] = []
    counts: list[int] = []
    for b in range(_MAX_OPTIMIZER_BINS):
        mask = bin_ids == b
        if np.any(mask):
            vals = unique_r[mask]
            lows.append(float(vals[0]))
            highs.append(float(vals[-1]))
            counts.append(int(np.sum(unique_counts[mask])))
    return (
        np.asarray(lows, dtype=np.float64),
        np.asarray(highs, dtype=np.float64),
        np.asarray(counts, dtype=np.int64),
    )


def _best_dp_split(
    dp_prev: np.ndarray,
    bin_hi: np.ndarray,
    j: int,
    lvl: int,
    min_ratio: float,
    level_cost_fn: Callable[[int, int], float],
    /,
) -> tuple[float, int]:
    """Select the minimum-cost predecessor bin index ``i`` for level ending at ``j``."""
    upper_j = float(bin_hi[j - 1])
    best = np.inf
    best_i = -1
    for i in range(lvl - 1, j):
        prev_cost = float(dp_prev[i])
        if not np.isfinite(prev_cost) or upper_j < min_ratio * float(bin_hi[i - 1]):
            continue
        cand = prev_cost + level_cost_fn(i, j)
        if cand < best:
            best = cand
            best_i = i
    return best, best_i


def _ogarko_luding_dp(
    bin_hi: np.ndarray,
    prefix: np.ndarray,
    total_volume: float,
    dimension: int,
    skin: float,
    cell_lookup_cost: float,
    max_levels: int,
    min_ratio: float,
    /,
) -> tuple[list[int], float, float]:
    """Exact dynamic programming minimization of the Ogarko–Luding additive HGrid cost."""
    m = bin_hi.size
    neighbor_cells = float(3**dimension)
    max_l = min(max_levels, m)

    def level_cost(start: int, end: int) -> float:
        n_t = float(prefix[end] - prefix[start])
        n_below = float(prefix[start])
        cell_w = 2.0 * float(bin_hi[end - 1]) + skin
        occupancy = (n_t / total_volume) * (cell_w**dimension)
        pair_checks = neighbor_cells * occupancy * (n_below + 0.5 * n_t)
        lookup_overhead = cell_lookup_cost * neighbor_cells * (n_below + n_t)
        return pair_checks + lookup_overhead

    dp = np.full((max_l + 1, m + 1), np.inf, dtype=np.float64)
    parent = np.full((max_l + 1, m + 1), -1, dtype=np.int32)
    for j in range(1, m + 1):
        dp[1, j] = level_cost(0, j)
        parent[1, j] = 0

    for lvl in range(2, max_l + 1):
        for j in range(lvl, m + 1):
            dp[lvl, j], parent[lvl, j] = _best_dp_split(
                dp[lvl - 1], bin_hi, j, lvl, min_ratio, level_cost
            )

    uniform_cost = float(dp[1, m])
    best_lvl = int(np.argmin(dp[1 : max_l + 1, m])) + 1
    best_cost = float(dp[best_lvl, m])

    splits: list[int] = []
    curr = m
    for lvl in range(best_lvl, 1, -1):
        prev = int(parent[lvl, curr])
        splits.append(prev)
        curr = prev
    splits.reverse()
    return splits, best_cost, uniform_cost


def optimize_hgrid_levels(
    radii: ArrayLike,
    /,
    *,
    max_levels: int = 8,
    min_ratio: float = 1.05,
    dimension: int = 3,
    skin: float = 0.0,
    volume_fraction: float = 0.5,
    cell_lookup_cost: float = 0.05,
) -> HGridOptimizationResult:
    """Solve Ogarko–Luding (2012) analytical cost minimization for optimal HGrid levels.

    Produces strictly increasing ``level_edges`` covering ``[min(radii), max(radii)]``
    that plug directly into :class:`HierarchicalRadiusParticleNeighborhoodPlan`.
    """
    rad = np.asarray(radii, dtype=np.float64)
    if rad.ndim != 1 or rad.size == 0:
        raise ValueError("radii must be a nonempty rank-1 array.")
    if np.any(~np.isfinite(rad)) or np.any(rad <= 0.0):
        raise ValueError("radii must be finite and positive.")
    max_l = int(max_levels)
    ratio = float(min_ratio)
    dim = int(dimension)
    skin_ = float(skin)
    phi = float(volume_fraction)
    lookup = float(cell_lookup_cost)
    if max_l <= 0:
        raise ValueError("max_levels must be positive.")
    if not np.isfinite(ratio) or ratio <= 1.0:
        raise ValueError("min_ratio must be finite and strictly greater than 1.0.")
    if dim not in (2, 3):
        raise ValueError("dimension must be 2 or 3.")
    if not np.isfinite(skin_) or skin_ < 0.0:
        raise ValueError("skin must be finite and nonnegative.")
    if not np.isfinite(phi) or not (0.0 < phi <= 1.0):
        raise ValueError("volume_fraction must lie in (0, 1].")
    if not np.isfinite(lookup) or lookup < 0.0:
        raise ValueError("cell_lookup_cost must be finite and nonnegative.")

    sorted_r = np.sort(rad)
    r_min = float(sorted_r[0])
    r_max = float(sorted_r[-1])
    solid_vol = float(
        np.sum((4.0 / 3.0) * np.pi * (sorted_r**3))
        if dim == 3
        else np.sum(np.pi * (sorted_r**2))
    )
    total_volume = solid_vol / phi

    bin_lo, bin_hi, bin_counts = _build_radius_bins(sorted_r)
    prefix = np.concatenate(([0], np.cumsum(bin_counts)))
    splits, best_cost, uniform_cost = _ogarko_luding_dp(
        bin_hi, prefix, total_volume, dim, skin_, lookup, max_l, ratio
    )

    if r_min == r_max:
        edges = np.asarray([r_min, r_max * (1.0 + 1.0e-6)], dtype=np.float64)
    else:
        interior = [0.5 * (float(bin_hi[s - 1]) + float(bin_lo[s])) for s in splits]
        edges = np.asarray([r_min, *interior, r_max], dtype=np.float64)

    level_count = edges.size - 1
    levels = np.searchsorted(edges[1:-1], rad, side="right")
    populations = np.bincount(levels, minlength=level_count).astype(np.int32)
    speedup = uniform_cost / best_cost if best_cost > 0.0 else 1.0
    plan_id = canonical_fingerprint(
        {
            "kind": "hgrid-optimization-result",
            "level_edges": edges.tolist(),
            "level_count": level_count,
            "dimension": dim,
            "skin": skin_,
            "volume_fraction": phi,
            "min_ratio": ratio,
        }
    )
    return HGridOptimizationResult(
        level_edges=jnp.asarray(edges, dtype=jnp.float64),
        level_populations=jnp.asarray(populations, dtype=jnp.int32),
        level_count=level_count,
        estimated_cost=best_cost,
        uniform_grid_cost=uniform_cost,
        speedup_ratio=speedup,
        dimension=dim,
        plan_id=plan_id,
    )


@final
class HGridOptimizer(StrictModule, NonTrainableState):
    """Configurable Ogarko–Luding (2012) polydisperse hierarchical grid optimizer."""

    max_levels: int = eqx.field(static=True)
    min_ratio: float = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    skin: float = eqx.field(static=True)
    volume_fraction: float = eqx.field(static=True)
    cell_lookup_cost: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        max_levels: int = 8,
        min_ratio: float = 1.05,
        dimension: int = 3,
        skin: float = 0.0,
        volume_fraction: float = 0.5,
        cell_lookup_cost: float = 0.05,
    ) -> None:
        max_l = int(max_levels)
        ratio = float(min_ratio)
        dim = int(dimension)
        skin_ = float(skin)
        phi = float(volume_fraction)
        lookup = float(cell_lookup_cost)
        if max_l <= 0:
            raise ValueError("max_levels must be positive.")
        if not np.isfinite(ratio) or ratio <= 1.0:
            raise ValueError("min_ratio must be finite and strictly greater than 1.0.")
        if dim not in (2, 3):
            raise ValueError("dimension must be 2 or 3.")
        if not np.isfinite(skin_) or skin_ < 0.0:
            raise ValueError("skin must be finite and nonnegative.")
        if not np.isfinite(phi) or not (0.0 < phi <= 1.0):
            raise ValueError("volume_fraction must lie in (0, 1].")
        if not np.isfinite(lookup) or lookup < 0.0:
            raise ValueError("cell_lookup_cost must be finite and nonnegative.")
        self.max_levels = max_l
        self.min_ratio = ratio
        self.dimension = dim
        self.skin = skin_
        self.volume_fraction = phi
        self.cell_lookup_cost = lookup
        self.plan_id = canonical_fingerprint(
            {
                "kind": "hgrid-optimizer",
                "max_levels": max_l,
                "min_ratio": ratio,
                "dimension": dim,
                "skin": skin_,
                "volume_fraction": phi,
                "cell_lookup_cost": lookup,
            }
        )

    def optimize(self, radii: ArrayLike, /) -> HGridOptimizationResult:
        """Compute optimal hierarchical grid edges for ``radii``."""
        return optimize_hgrid_levels(
            radii,
            max_levels=self.max_levels,
            min_ratio=self.min_ratio,
            dimension=self.dimension,
            skin=self.skin,
            volume_fraction=self.volume_fraction,
            cell_lookup_cost=self.cell_lookup_cost,
        )


__all__ = [
    "HGridOptimizationResult",
    "HGridOptimizer",
    "HierarchicalRadiusParticleNeighborhoodPlan",
    "PreparedHierarchicalRadiusParticleNeighborhood",
    "optimize_hgrid_levels",
]
