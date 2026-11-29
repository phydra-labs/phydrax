#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ._types import MPMParticleState
from ._volumetric import MPMVolumetricStabilizationPlan


class MPMLifecycleState(StrictModule):
    particle_ids: Array
    masses: Array
    active: Array
    parent_ids: Array
    generation: Array


class MPMLifecycleEvidence(StrictModule):
    mass_defect: Array
    momentum_defect: Array
    volume_defect: Array
    id_unique: Array
    capacity_remaining: Array
    successful: Array


class MPMLifecycleResult(StrictModule):
    particles: MPMParticleState
    lifecycle: MPMLifecycleState
    evidence: MPMLifecycleEvidence


class MPMParticleLifecyclePlan(StrictModule, NonTrainableState):
    capacity: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, capacity: int, /) -> None:
        capacity_ = int(capacity)
        if capacity_ <= 0:
            raise ValueError("Particle lifecycle capacity must be positive.")
        self.capacity = capacity_
        self.plan_id = canonical_fingerprint(
            {"kind": "mpm-particle-lifecycle", "capacity": capacity_}
        )

    def initialize(
        self, particle_ids: ArrayLike, masses: ArrayLike, active: ArrayLike, /
    ) -> tuple[MPMLifecycleState, Array]:
        identifiers = jnp.asarray(particle_ids, dtype=jnp.int64)
        mass = jnp.asarray(masses)
        active_ = jnp.asarray(active, dtype=jnp.bool_)
        if (
            identifiers.shape != (self.capacity,)
            or mass.shape != identifiers.shape
            or active_.shape != identifiers.shape
        ):
            raise ValueError("Lifecycle arrays must have prepared capacity shape.")
        unique = jnp.unique(jnp.where(active_, identifiers, -1), size=self.capacity)
        valid = jnp.all(jnp.where(active_, mass > 0.0, True)) & (
            jnp.sum(unique >= 0) == jnp.sum(active_)
        )
        state = MPMLifecycleState(
            identifiers,
            mass,
            active_,
            -jnp.ones_like(identifiers),
            jnp.zeros((), dtype=jnp.int32),
        )
        return state, valid

    @staticmethod
    def _evidence(
        before: MPMLifecycleState,
        after: MPMLifecycleState,
        particles_before: MPMParticleState,
        particles_after: MPMParticleState,
    ) -> MPMLifecycleEvidence:
        before_mass = jnp.sum(jnp.where(before.active, before.masses, 0.0))
        after_mass = jnp.sum(jnp.where(after.active, after.masses, 0.0))
        before_momentum = jnp.sum(
            jnp.where(
                before.active[:, None],
                before.masses[:, None] * particles_before.velocity,
                0.0,
            ),
            axis=0,
        )
        after_momentum = jnp.sum(
            jnp.where(
                after.active[:, None],
                after.masses[:, None] * particles_after.velocity,
                0.0,
            ),
            axis=0,
        )
        before_volume = jnp.sum(
            jnp.where(before.active, particles_before.reference_volume, 0.0)
        )
        after_volume = jnp.sum(
            jnp.where(after.active, particles_after.reference_volume, 0.0)
        )
        active_ids = jnp.where(after.active, after.particle_ids, -1)
        unique = jnp.unique(active_ids, size=active_ids.size)
        id_unique = jnp.sum(unique >= 0) == jnp.sum(after.active)
        mass_defect = jnp.abs(after_mass - before_mass) / jnp.maximum(1.0, before_mass)
        momentum_defect = jnp.linalg.norm(after_momentum - before_momentum) / jnp.maximum(
            1.0, jnp.linalg.norm(before_momentum)
        )
        volume_defect = jnp.abs(after_volume - before_volume) / jnp.maximum(
            1.0, before_volume
        )
        remaining = jnp.sum(~after.active, dtype=jnp.int32)
        return MPMLifecycleEvidence(
            mass_defect,
            momentum_defect,
            volume_defect,
            id_unique,
            remaining,
            id_unique
            & (mass_defect <= 1.0e-12)
            & (momentum_defect <= 1.0e-12)
            & (volume_defect <= 1.0e-12),
        )

    def activate(
        self,
        particles: MPMParticleState,
        lifecycle: MPMLifecycleState,
        slots: ArrayLike,
        particle_ids: ArrayLike,
        masses: ArrayLike,
        /,
    ) -> MPMLifecycleResult:
        slots_ = jnp.asarray(slots, dtype=jnp.int32)
        identifiers = jnp.asarray(particle_ids, dtype=jnp.int64)
        masses_ = jnp.asarray(masses, dtype=lifecycle.masses.dtype)
        if (
            slots_.ndim != 1
            or slots_.shape != identifiers.shape
            or slots_.shape != masses_.shape
        ):
            raise ValueError("Activation slot/ID/mass arrays must share shape.")
        in_bounds = (slots_ >= 0) & (slots_ < self.capacity)
        safe_slots = jnp.clip(slots_, 0, self.capacity - 1)
        distinct = ~jnp.any(
            (slots_[:, None] == slots_[None, :]) & ~jnp.eye(slots_.size, dtype=jnp.bool_)
        )
        available = (
            jnp.all(in_bounds)
            & distinct
            & jnp.all(~lifecycle.active[safe_slots])
            & jnp.all(jnp.isfinite(masses_) & (masses_ > 0.0))
        )
        next_state = MPMLifecycleState(
            lifecycle.particle_ids.at[safe_slots].set(
                jnp.where(available, identifiers, lifecycle.particle_ids[safe_slots])
            ),
            lifecycle.masses.at[safe_slots].set(
                jnp.where(available, masses_, lifecycle.masses[safe_slots])
            ),
            lifecycle.active.at[safe_slots].set(
                jnp.where(available, True, lifecycle.active[safe_slots])
            ),
            lifecycle.parent_ids.at[safe_slots].set(
                jnp.where(available, -1, lifecycle.parent_ids[safe_slots])
            ),
            lifecycle.generation + available.astype(jnp.int32),
        )
        evidence = self._evidence(lifecycle, next_state, particles, particles)
        evidence = eqx.tree_at(
            lambda value: value.successful,
            evidence,
            available & evidence.id_unique,
        )
        return MPMLifecycleResult(particles, next_state, evidence)

    def retire(
        self,
        particles: MPMParticleState,
        lifecycle: MPMLifecycleState,
        slots: ArrayLike,
        /,
    ) -> MPMLifecycleResult:
        slots_ = jnp.asarray(slots, dtype=jnp.int32)
        next_state = MPMLifecycleState(
            lifecycle.particle_ids,
            lifecycle.masses,
            lifecycle.active.at[slots_].set(False),
            lifecycle.parent_ids,
            lifecycle.generation + 1,
        )
        return MPMLifecycleResult(
            particles,
            next_state,
            self._evidence(lifecycle, next_state, particles, particles),
        )

    def split(
        self,
        particles: MPMParticleState,
        lifecycle: MPMLifecycleState,
        parent_slot: int,
        child_slots: ArrayLike,
        child_ids: ArrayLike,
        mass_fractions: ArrayLike,
        position_offsets: ArrayLike,
        /,
    ) -> MPMLifecycleResult:
        parent = int(parent_slot)
        children = jnp.asarray(child_slots, dtype=jnp.int32)
        identifiers = jnp.asarray(child_ids, dtype=jnp.int64)
        fractions = jnp.asarray(mass_fractions, dtype=lifecycle.masses.dtype)
        offsets = jnp.asarray(position_offsets, dtype=particles.position.dtype)
        if (
            children.ndim != 1
            or children.shape != identifiers.shape
            or children.shape != fractions.shape
            or offsets.shape != (children.size, particles.position.shape[1])
        ):
            raise ValueError("Particle split inputs have incompatible shapes.")
        available = (
            lifecycle.active[parent]
            & jnp.all(~lifecycle.active[children])
            & jnp.all(fractions > 0.0)
            & jnp.isclose(jnp.sum(fractions), 1.0)
        )

        def copy_parent(array: Array) -> Array:
            return array.at[children].set(
                jnp.broadcast_to(array[parent], array[children].shape)
            )

        next_particles = MPMParticleState(
            particles.position.at[children].set(particles.position[parent] + offsets),
            copy_parent(particles.velocity),
            copy_parent(particles.deformation_gradient),
            copy_parent(particles.affine_velocity),
            particles.reference_volume.at[children].set(
                particles.reference_volume[parent] * fractions
            ),
            copy_parent(particles.first_piola),
            copy_parent(particles.reference_energy_density),
            copy_parent(particles.maximum_wave_speed),
            copy_parent(particles.material_state),
            None
            if particles.physical_deformation_gradient is None
            else copy_parent(particles.physical_deformation_gradient),
        )
        next_active = lifecycle.active.at[parent].set(False).at[children].set(True)
        next_mass = lifecycle.masses.at[children].set(
            lifecycle.masses[parent] * fractions
        )
        next_state = MPMLifecycleState(
            lifecycle.particle_ids.at[children].set(identifiers),
            next_mass,
            next_active,
            lifecycle.parent_ids.at[children].set(lifecycle.particle_ids[parent]),
            lifecycle.generation + available.astype(jnp.int32),
        )
        evidence = self._evidence(lifecycle, next_state, particles, next_particles)
        evidence = eqx.tree_at(
            lambda value: value.successful, evidence, available & evidence.successful
        )
        return MPMLifecycleResult(next_particles, next_state, evidence)

    def merge(
        self,
        particles: MPMParticleState,
        lifecycle: MPMLifecycleState,
        source_slots: ArrayLike,
        target_slot: int,
        target_id: int,
        /,
    ) -> MPMLifecycleResult:
        sources = jnp.asarray(source_slots, dtype=jnp.int32)
        target = int(target_slot)
        masses = lifecycle.masses[sources]
        total = jnp.sum(masses)
        weights = masses / jnp.where(total > 0.0, total, 1.0)

        def merge_field(array: Array) -> Array:
            merged = jnp.tensordot(weights, array[sources], axes=(0, 0))
            return array.at[target].set(merged)

        next_particles = MPMParticleState(
            merge_field(particles.position),
            merge_field(particles.velocity),
            merge_field(particles.deformation_gradient),
            merge_field(particles.affine_velocity),
            particles.reference_volume.at[target].set(
                jnp.sum(particles.reference_volume[sources])
            ),
            merge_field(particles.first_piola),
            merge_field(particles.reference_energy_density),
            merge_field(particles.maximum_wave_speed),
            merge_field(particles.material_state),
            None
            if particles.physical_deformation_gradient is None
            else merge_field(particles.physical_deformation_gradient),
        )
        next_active = lifecycle.active.at[sources].set(False).at[target].set(True)
        next_state = MPMLifecycleState(
            lifecycle.particle_ids.at[target].set(int(target_id)),
            lifecycle.masses.at[target].set(total),
            next_active,
            lifecycle.parent_ids.at[target].set(-1),
            lifecycle.generation + 1,
        )
        evidence = self._evidence(lifecycle, next_state, particles, next_particles)
        return MPMLifecycleResult(next_particles, next_state, evidence)


class MPMCapacityBucketPlan(StrictModule, NonTrainableState):
    buckets: tuple[int, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, buckets: Sequence[int], /) -> None:
        values = tuple(sorted(set(int(value) for value in buckets)))
        if not values or any(value <= 0 for value in values):
            raise ValueError("Capacity buckets must be positive.")
        self.buckets = values
        self.plan_id = canonical_fingerprint(
            {"kind": "mpm-capacity-buckets", "buckets": values}
        )

    def select(self, required: int, /) -> int:
        required_ = int(required)
        for value in self.buckets:
            if required_ <= value:
                return value
        raise OverflowError("No MPM capacity bucket admits the requested state.")


class MPMPageTableState(StrictModule):
    keys: Array
    values: Array
    occupied: Array
    count: Array
    overflow: Array


class MPMPageTablePlan(StrictModule, NonTrainableState):
    capacity: int = eqx.field(static=True)
    maximum_probes: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(self, capacity: int, /, *, maximum_probes: int = 16) -> None:
        capacity_ = int(capacity)
        probes = int(maximum_probes)
        if capacity_ <= 0 or probes <= 0:
            raise ValueError("Page-table capacity/probes must be positive.")
        self.capacity = capacity_
        self.maximum_probes = probes
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mpm-page-table",
                "capacity": capacity_,
                "maximum_probes": probes,
            }
        )

    def empty(self) -> MPMPageTableState:
        return MPMPageTableState(
            -jnp.ones((self.capacity,), dtype=jnp.int64),
            -jnp.ones((self.capacity,), dtype=jnp.int32),
            jnp.zeros((self.capacity,), dtype=jnp.bool_),
            jnp.zeros((), dtype=jnp.int32),
            jnp.asarray(False),
        )

    def insert(
        self, state: MPMPageTableState, keys: ArrayLike, values: ArrayLike, /
    ) -> tuple[MPMPageTableState, Array]:
        """Vectorized parallel open-addressing insertion with deterministic collision priority."""
        keys_ = jnp.asarray(keys, dtype=jnp.int64)
        values_ = jnp.asarray(values, dtype=jnp.int32)
        if keys_.shape != values_.shape:
            raise ValueError("Page-table keys and values must share shape.")
        flat_keys = keys_.reshape((-1,))
        flat_values = values_.reshape((-1,))
        item_count = flat_keys.size
        if item_count == 0:
            return state, jnp.zeros(keys_.shape, dtype=jnp.bool_)

        original = jnp.arange(item_count, dtype=jnp.int32)
        order = jnp.lexsort((original, flat_keys)).astype(jnp.int32)
        sorted_keys = flat_keys[order]
        sorted_values = flat_values[order]
        is_first = jnp.concatenate(
            (jnp.ones((1,), dtype=jnp.bool_), sorted_keys[1:] != sorted_keys[:-1])
        )
        is_last = jnp.concatenate(
            (sorted_keys[:-1] != sorted_keys[1:], jnp.ones((1,), dtype=jnp.bool_))
        )
        group_id = jnp.cumsum(is_first.astype(jnp.int32)) - 1
        # Earliest batch position per unique key gives strictly distinct deterministic priority.
        group_first_priority = (
            jnp.full((item_count,), item_count, dtype=jnp.int32).at[group_id].min(order)
        )
        priority = group_first_priority[group_id]

        probe_limit = min(self.maximum_probes, self.capacity)
        starts = jnp.mod(sorted_keys, self.capacity).astype(jnp.int32)
        probe_offsets = jnp.arange(probe_limit, dtype=jnp.int32)
        probe_slots = jnp.mod(starts[:, None] + probe_offsets[None, :], self.capacity)

        # Phase A: parallel last-write-wins update of keys already present in the table.
        matches = (
            is_last[:, None]
            & state.occupied[probe_slots]
            & (state.keys[probe_slots] == sorted_keys[:, None])
        )
        found_existing = jnp.any(matches, axis=1)
        existing_slot = probe_slots[original, jnp.argmax(matches, axis=1)]
        update_slot = jnp.where(found_existing, existing_slot, self.capacity)
        table = MPMPageTableState(
            state.keys,
            state.values.at[update_slot].set(sorted_values, mode="drop"),
            state.occupied,
            state.count,
            state.overflow,
        )
        placed = found_existing
        pending = is_last & ~placed
        sentinel_priority = jnp.asarray(item_count, dtype=jnp.int32)

        # Phase B: parallel open-addressing rounds over at most probe_limit steps.
        def probe_round(
            probe: int | Array,
            carry: tuple[MPMPageTableState, Array, Array],
        ) -> tuple[MPMPageTableState, Array, Array]:
            current, current_placed, current_pending = carry
            candidate_slot = jnp.mod(starts + probe, self.capacity)
            can_claim = current_pending & ~current.occupied[candidate_slot]
            claim_priority = jnp.where(can_claim, priority, sentinel_priority)
            slot_winner = (
                jnp.full((self.capacity,), sentinel_priority, dtype=jnp.int32)
                .at[candidate_slot]
                .min(claim_priority)
            )
            won = can_claim & (slot_winner[candidate_slot] == priority)
            write_slot = jnp.where(won, candidate_slot, self.capacity)
            next_table = MPMPageTableState(
                current.keys.at[write_slot].set(sorted_keys, mode="drop"),
                current.values.at[write_slot].set(sorted_values, mode="drop"),
                current.occupied.at[write_slot].set(True, mode="drop"),
                current.count + jnp.sum(won, dtype=jnp.int32),
                current.overflow,
            )
            return next_table, current_placed | won, current_pending & ~won

        table, placed, _ = jax.lax.fori_loop(
            0, probe_limit, probe_round, (table, placed, pending)
        )
        group_placed = jnp.zeros((item_count,), dtype=jnp.bool_).at[group_id].max(placed)
        inserted = (
            jnp.zeros((item_count,), dtype=jnp.bool_)
            .at[order]
            .set(group_placed[group_id])
        )
        overflow = state.overflow | jnp.any(is_last & ~placed)
        table = eqx.tree_at(lambda value: value.overflow, table, overflow)
        return table, inserted.reshape(keys_.shape)

    def lookup(self, state: MPMPageTableState, keys: ArrayLike, /) -> tuple[Array, Array]:
        """Look up keys in parallel within ``maximum_probes`` linear probes."""
        keys_ = jnp.asarray(keys, dtype=jnp.int64)
        flat_keys = keys_.reshape((-1,))
        if flat_keys.size == 0:
            return (
                jnp.full(keys_.shape, -1, dtype=jnp.int32),
                jnp.zeros(keys_.shape, dtype=jnp.bool_),
            )
        probe_limit = min(self.maximum_probes, self.capacity)
        starts = jnp.mod(flat_keys, self.capacity).astype(jnp.int32)
        probe_offsets = jnp.arange(probe_limit, dtype=jnp.int32)
        probe_slots = jnp.mod(starts[:, None] + probe_offsets[None, :], self.capacity)
        matches = state.occupied[probe_slots] & (
            state.keys[probe_slots] == flat_keys[:, None]
        )
        found = jnp.any(matches, axis=1)
        slots = probe_slots[
            jnp.arange(flat_keys.size, dtype=jnp.int32), jnp.argmax(matches, axis=1)
        ]
        values = jnp.where(found, state.values[slots], jnp.asarray(-1, dtype=jnp.int32))
        return values.reshape(keys_.shape), found.reshape(keys_.shape)


class MPMAMRPlan(StrictModule, NonTrainableState):
    level_shapes: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    refinement_ratio: int = eqx.field(static=True)
    maximum_blocks: tuple[int, ...] = eqx.field(static=True)
    subcycles: tuple[int, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        level_shapes: Sequence[Sequence[int]],
        maximum_blocks: Sequence[int],
        /,
        *,
        refinement_ratio: int = 2,
        volumetric_stabilization: MPMVolumetricStabilizationPlan | None = None,
    ) -> None:
        stabilization = (
            MPMVolumetricStabilizationPlan()
            if volumetric_stabilization is None
            else volumetric_stabilization
        )
        if stabilization.kind != "none":
            raise ValueError(
                "MPM AMR volumetric stabilization requires cross-level projection restriction."
            )
        shapes = tuple(tuple(shape) for shape in level_shapes)
        blocks = tuple(maximum_blocks)
        ratio = int(refinement_ratio)
        if (
            not shapes
            or len(shapes) != len(blocks)
            or ratio != 2
            or any(value <= 0 for shape in shapes for value in shape)
            or any(value <= 0 for value in blocks)
            or any(
                any(
                    fine != ratio * coarse
                    for fine, coarse in zip(shapes[level], shapes[level - 1], strict=True)
                )
                for level in range(1, len(shapes))
            )
        ):
            raise ValueError("MPM AMR hierarchy must be ratio-two nested grids.")
        self.level_shapes = shapes
        self.refinement_ratio = ratio
        self.maximum_blocks = blocks
        self.subcycles = tuple(ratio**level for level in range(len(shapes)))
        self.plan_id = canonical_fingerprint(
            {
                "kind": "mpm-amr-plan",
                "level_shapes": shapes,
                "maximum_blocks": blocks,
                "refinement_ratio": ratio,
                "subcycles": self.subcycles,
            }
        )

    def restrict(self, fine: ArrayLike, /) -> Array:
        value = jnp.asarray(fine)
        dimension = len(self.level_shapes[0])
        result = value
        for axis in range(dimension):
            shape = result.shape
            result = result.reshape(
                shape[:axis] + (shape[axis] // 2, 2) + shape[axis + 1 :]
            ).mean(axis=axis + 1)
        return result

    def prolong(self, coarse: ArrayLike, /) -> Array:
        value = jnp.asarray(coarse)
        result = value
        for axis in range(len(self.level_shapes[0])):
            result = jnp.repeat(result, 2, axis=axis)
        return result

    def select_particle_level(self, half_extent_cells: ArrayLike, /) -> Array:
        extent = jnp.asarray(half_extent_cells)
        maximum = jnp.max(extent, axis=-1)
        level = jnp.floor(-jnp.log2(jnp.maximum(maximum, 1.0e-30))).astype(jnp.int32)
        return jnp.clip(level, 0, len(self.level_shapes) - 1)


class MPMAMRTopologyJournal(StrictModule):
    attempted: Array
    accepted: Array
    generations: Array
    refined_blocks: Array
    coarsened_blocks: Array
    level_counts: Array
    capacity_overflow: Array


__all__ = [
    "MPMAMRPlan",
    "MPMAMRTopologyJournal",
    "MPMCapacityBucketPlan",
    "MPMLifecycleEvidence",
    "MPMLifecycleResult",
    "MPMLifecycleState",
    "MPMPageTablePlan",
    "MPMPageTableState",
    "MPMParticleLifecyclePlan",
]
