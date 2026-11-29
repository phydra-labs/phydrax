#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._numerics._compensated import compensated_sum
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ._volumetric import MPMVolumetricStabilizationPlan


class MPMDistributedPlan(StrictModule, NonTrainableState):
    logical_grid_shape: tuple[int, ...] = eqx.field(static=True)
    block_shape: tuple[int, ...] = eqx.field(static=True)
    block_owner: Array
    device_count: int = eqx.field(static=True)
    particle_capacity_per_device: int = eqx.field(static=True)
    halo_blocks: int = eqx.field(static=True)
    periodic_axes: tuple[bool, ...] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        logical_grid_shape: Sequence[int],
        block_shape: Sequence[int],
        block_owner: ArrayLike,
        /,
        *,
        device_count: int,
        particle_capacity_per_device: int,
        halo_blocks: int = 1,
        periodic_axes: Sequence[bool] | None = None,
        volumetric_stabilization: MPMVolumetricStabilizationPlan | None = None,
    ) -> None:
        stabilization = (
            MPMVolumetricStabilizationPlan()
            if volumetric_stabilization is None
            else volumetric_stabilization
        )
        if stabilization.kind != "none":
            raise ValueError(
                "Distributed MPM volumetric stabilization requires projection halo exchange."
            )
        grid = tuple(logical_grid_shape)
        block = tuple(block_shape)
        owners = np.asarray(block_owner, dtype=np.int32)
        devices = int(device_count)
        capacity = int(particle_capacity_per_device)
        halo = int(halo_blocks)
        periodic = (
            (False,) * len(grid)
            if periodic_axes is None
            else tuple(bool(value) for value in periodic_axes)
        )
        block_grid = tuple(g // b for g, b in zip(grid, block, strict=True))
        if (
            len(grid) != len(block)
            or any(
                g <= 0 or b <= 0 or g % b != 0 for g, b in zip(grid, block, strict=True)
            )
            or owners.shape != block_grid
            or devices <= 0
            or capacity <= 0
            or halo < 0
            or np.any(owners < 0)
            or np.any(owners >= devices)
            or len(periodic) != len(grid)
        ):
            raise ValueError("Distributed MPM ownership plan is invalid.")
        self.logical_grid_shape = grid
        self.block_shape = block
        self.block_owner = jnp.asarray(owners)
        self.device_count = devices
        self.particle_capacity_per_device = capacity
        self.halo_blocks = halo
        self.periodic_axes = periodic
        self.plan_id = canonical_fingerprint(
            {
                "kind": "distributed-mpm-plan",
                "logical_grid_shape": grid,
                "block_shape": block,
                "block_owner": array_tree_fingerprint(owners),
                "device_count": devices,
                "particle_capacity_per_device": capacity,
                "halo_blocks": halo,
                "periodic_axes": periodic,
            }
        )

    def boundary_halo_mask(
        self,
        *,
        active_blocks: ArrayLike | None = None,
    ) -> Array:
        """Boolean mask of active blocks adjacent to another device's blocks."""
        return boundary_halo_mask(self, active_blocks=active_blocks)

    def exchange_halo_first(
        self,
        block_values: ArrayLike,
        /,
        *,
        active_blocks: ArrayLike | None = None,
        interior_update: Callable[[Array, Array], Array] | None = None,
        halo_capacity: int | None = None,
    ) -> MPMHaloFirstExchangeResult:
        """Sparse halo-first boundary exchange overlapping interior nodal updates."""
        return exchange_halo_first(
            self,
            block_values,
            active_blocks=active_blocks,
            interior_update=interior_update,
            halo_capacity=halo_capacity,
        )


@final
class MPMHaloFirstExchangeResult(StrictModule):
    """Result and sparse communication payload of halo-first boundary exchange."""

    exchanged_values: Array
    boundary_halo_mask: Array
    interior_mask: Array
    sparse_halo_indices: Array
    sparse_halo_payload: Array
    halo_block_count: Array
    total_block_count: int = eqx.field(static=True)
    halo_checksum: Array
    interior_updated: Array | None
    overflow: Array
    successful: Array


class MPMParticleMigration(StrictModule):
    owner: Array
    previous_owner: Array
    per_device_count: Array
    migrated: Array
    overflow: Array
    in_domain: Array
    successful: Array


class MPMDistributedTransaction(StrictModule):
    local_success: Array
    global_success: Array
    failure_shards: Array
    commit_generation: Array


class MPMDistributedEvidence(StrictModule):
    migration: MPMParticleMigration
    halo_checksum: Array
    reduction_defect: Array
    transaction: MPMDistributedTransaction
    successful: Array


class MPMShardCheckpointManifest(StrictModule, NonTrainableState):
    generation: int = eqx.field(static=True)
    shard_payload_ids: tuple[str, ...] = eqx.field(static=True)
    ownership_plan_id: str = eqx.field(static=True)
    global_manifest_id: str = eqx.field(static=True)

    def __init__(
        self,
        generation: int,
        shard_payload_ids: Sequence[str],
        ownership_plan_id: str,
        /,
    ) -> None:
        generation_ = int(generation)
        shards = tuple(str(value) for value in shard_payload_ids)
        owner = str(ownership_plan_id)
        if (
            generation_ < 0
            or not shards
            or any(not value for value in shards)
            or not owner
        ):
            raise ValueError("Distributed checkpoint manifest is incomplete.")
        self.generation = generation_
        self.shard_payload_ids = shards
        self.ownership_plan_id = owner
        self.global_manifest_id = canonical_fingerprint(
            {
                "kind": "mpm-shard-checkpoint-manifest",
                "generation": generation_,
                "shards": shards,
                "ownership": owner,
            }
        )


def particle_owners(
    plan: MPMDistributedPlan,
    position: ArrayLike,
    bounds: ArrayLike,
    /,
) -> Array:
    value = jnp.asarray(position)
    bounds_ = jnp.asarray(bounds, dtype=value.dtype)
    if value.shape[-1] != len(plan.logical_grid_shape) or bounds_.shape != (
        2,
        value.shape[-1],
    ):
        raise ValueError("Distributed particle positions/bounds changed dimension.")
    normalized = (value - bounds_[0]) / (bounds_[1] - bounds_[0])
    grid_shape_arr = jnp.asarray(plan.logical_grid_shape, dtype=jnp.int32)
    block_shape_arr = jnp.asarray(plan.block_shape, dtype=jnp.int32)
    logical = jnp.floor(normalized * grid_shape_arr.astype(value.dtype)).astype(jnp.int32)
    logical = jnp.clip(
        logical,
        jnp.asarray(0, dtype=jnp.int32),
        grid_shape_arr - jnp.asarray(1, dtype=jnp.int32),
    )
    block = logical // block_shape_arr
    return plan.block_owner[tuple(block[..., axis] for axis in range(block.shape[-1]))]


def migrate_particles(
    plan: MPMDistributedPlan,
    position: ArrayLike,
    bounds: ArrayLike,
    previous_owner: ArrayLike,
    active: ArrayLike,
    /,
) -> MPMParticleMigration:
    position_ = jnp.asarray(position)
    bounds_ = jnp.asarray(bounds, dtype=position_.dtype)
    owner = particle_owners(plan, position_, bounds_)
    previous = jnp.asarray(previous_owner, dtype=jnp.int32)
    active_ = jnp.asarray(active, dtype=jnp.bool_)
    if owner.shape != previous.shape or owner.shape != active_.shape:
        raise ValueError("Distributed particle ownership arrays changed shape.")
    bounds_valid = jnp.all(jnp.isfinite(bounds_)) & jnp.all(bounds_[1] > bounds_[0])
    in_domain = (
        jnp.all(jnp.isfinite(position_), axis=-1)
        & jnp.all(position_ >= bounds_[0], axis=-1)
        & jnp.all(position_ < bounds_[1], axis=-1)
    )
    counts = jnp.bincount(
        jnp.where(active_, owner, 0),
        weights=active_.astype(jnp.int32),
        length=plan.device_count,
    ).astype(jnp.int32)
    overflow = counts > plan.particle_capacity_per_device
    migrated = active_ & (owner != previous)
    successful = ~jnp.any(overflow) & bounds_valid & jnp.all((~active_) | in_domain)
    return MPMParticleMigration(
        owner,
        previous,
        counts,
        migrated,
        overflow,
        in_domain,
        successful,
    )


def _shift_validity_masks(
    shape: tuple[int, ...],
    axis: int,
    shift: int,
    periodic: bool,
    /,
) -> tuple[Array, Array]:
    axis_size = shape[axis]
    mask_shape = [1] * len(shape)
    mask_shape[axis] = axis_size
    if periodic:
        ones = jnp.ones(tuple(mask_shape), dtype=jnp.bool_)
        return ones, ones
    indices = jnp.arange(axis_size, dtype=jnp.int32)
    positive_valid = (indices >= shift).reshape(tuple(mask_shape))
    negative_valid = (indices < axis_size - shift).reshape(tuple(mask_shape))
    return positive_valid, negative_valid


def boundary_halo_mask(
    plan: MPMDistributedPlan,
    /,
    *,
    active_blocks: ArrayLike | None = None,
) -> Array:
    """Return mask of blocks needing cross-device halo exchange within ``halo_blocks``."""
    owners = plan.block_owner
    mask = jnp.zeros(owners.shape, dtype=jnp.bool_)
    for axis in range(len(plan.logical_grid_shape)):
        periodic = plan.periodic_axes[axis]
        for shift in range(1, plan.halo_blocks + 1):
            positive_valid, negative_valid = _shift_validity_masks(
                owners.shape, axis, shift, periodic
            )
            pos_owner = jnp.roll(owners, shift, axis=axis)
            neg_owner = jnp.roll(owners, -shift, axis=axis)
            mask = (
                mask
                | (positive_valid & (pos_owner != owners))
                | (negative_valid & (neg_owner != owners))
            )
    if active_blocks is not None:
        active = jnp.asarray(active_blocks, dtype=jnp.bool_)
        if active.shape != owners.shape:
            raise ValueError(f"active_blocks must have block-grid shape {owners.shape}.")
        mask = mask & active
    return mask


def _owner_checksum(plan: MPMDistributedPlan, /) -> Array:
    """Deterministic 64-bit ownership checksum identical in eager and JIT execution."""
    flat = plan.block_owner.reshape((-1,)).astype(jnp.uint64)
    positions = jnp.arange(flat.size, dtype=jnp.uint64) + jnp.asarray(1, dtype=jnp.uint64)
    z = (flat + jnp.asarray(0x9E3779B97F4A7C15, dtype=jnp.uint64)) ^ (
        positions * jnp.asarray(0xBF58476D1CE4E5B9, dtype=jnp.uint64)
    )
    z = (z ^ (z >> jnp.asarray(30, dtype=jnp.uint64))) * jnp.asarray(
        0xBF58476D1CE4E5B9, dtype=jnp.uint64
    )
    z = (z ^ (z >> jnp.asarray(27, dtype=jnp.uint64))) * jnp.asarray(
        0x94D049BB133111EB, dtype=jnp.uint64
    )
    z = z ^ (z >> jnp.asarray(31, dtype=jnp.uint64))
    return jnp.sum(z, dtype=jnp.uint64)


def exchange_block_halo(
    plan: MPMDistributedPlan,
    block_values: ArrayLike,
    /,
) -> tuple[Array, Array]:
    values = jnp.asarray(block_values)
    if values.shape[: len(plan.block_owner.shape)] != plan.block_owner.shape:
        raise ValueError("Distributed halo values must begin with block-grid shape.")
    zero = jnp.zeros((), dtype=values.dtype)
    accumulated = values
    for axis in range(len(plan.logical_grid_shape)):
        axis_size = values.shape[axis]
        for shift in range(1, plan.halo_blocks + 1):
            positive = jnp.roll(values, shift, axis=axis)
            negative = jnp.roll(values, -shift, axis=axis)
            if not plan.periodic_axes[axis]:
                indices = jnp.arange(axis_size, dtype=jnp.int32)
                positive_valid = indices >= shift
                negative_valid = indices < axis_size - shift
                mask_shape = [1] * values.ndim
                mask_shape[axis] = axis_size
                positive = jnp.where(positive_valid.reshape(mask_shape), positive, zero)
                negative = jnp.where(negative_valid.reshape(mask_shape), negative, zero)
            accumulated = accumulated + positive + negative
    checksum = _owner_checksum(plan)
    return accumulated, checksum


def _accumulate_partitioned_shifts(
    plan: MPMDistributedPlan,
    source_values: Array,
    *,
    cross_owner_only: bool,
) -> Array:
    owners = plan.block_owner
    block_ndim = owners.ndim
    trailing_ones = (1,) * (source_values.ndim - block_ndim)
    zero = jnp.zeros((), dtype=source_values.dtype)
    accumulated = jnp.zeros_like(source_values) if cross_owner_only else source_values
    for axis in range(len(plan.logical_grid_shape)):
        periodic = plan.periodic_axes[axis]
        for shift in range(1, plan.halo_blocks + 1):
            positive_valid, negative_valid = _shift_validity_masks(
                owners.shape, axis, shift, periodic
            )
            pos_owner = jnp.roll(owners, shift, axis=axis)
            neg_owner = jnp.roll(owners, -shift, axis=axis)
            if cross_owner_only:
                pos_select = positive_valid & (pos_owner != owners)
                neg_select = negative_valid & (neg_owner != owners)
            else:
                pos_select = positive_valid & (pos_owner == owners)
                neg_select = negative_valid & (neg_owner == owners)
            positive = jnp.where(
                pos_select.reshape(owners.shape + trailing_ones),
                jnp.roll(source_values, shift, axis=axis),
                zero,
            )
            negative = jnp.where(
                neg_select.reshape(owners.shape + trailing_ones),
                jnp.roll(source_values, -shift, axis=axis),
                zero,
            )
            accumulated = accumulated + positive + negative
    return accumulated


def exchange_halo_first(
    plan: MPMDistributedPlan,
    block_values: ArrayLike,
    /,
    *,
    active_blocks: ArrayLike | None = None,
    interior_update: Callable[[Array, Array], Array] | None = None,
    halo_capacity: int | None = None,
) -> MPMHaloFirstExchangeResult:
    """Sparse halo-first boundary exchange overlapping interior nodal updates.

    Extracts only active cross-owner boundary blocks into a compact sparse halo
    payload, evaluates same-owner local shifts and any independent
    ``interior_update`` on interior blocks, and deterministically merges the
    remote halo contributions with exact parity against ``exchange_block_halo``.
    """
    values = jnp.asarray(block_values)
    block_grid = plan.block_owner.shape
    block_ndim = len(block_grid)
    if values.shape[:block_ndim] != block_grid:
        raise ValueError("Distributed halo values must begin with block-grid shape.")
    trailing_shape = values.shape[block_ndim:]
    trailing_ndim = len(trailing_shape)
    total_blocks = plan.block_owner.size

    cross_owner = boundary_halo_mask(plan)
    if active_blocks is not None:
        active_mask = jnp.asarray(active_blocks, dtype=jnp.bool_)
        if active_mask.shape != block_grid:
            raise ValueError(f"active_blocks must have block-grid shape {block_grid}.")
        effective_values = jnp.where(
            active_mask.reshape(block_grid + (1,) * trailing_ndim),
            values,
            jnp.zeros((), dtype=values.dtype),
        )
    else:
        active_mask = jnp.ones(block_grid, dtype=jnp.bool_)
        effective_values = values

    halo_mask = cross_owner & active_mask
    interior_mask = (~cross_owner) & active_mask
    halo_count = jnp.sum(halo_mask, dtype=jnp.int32)

    if halo_capacity is not None:
        capacity = int(halo_capacity)
        if capacity < 0:
            raise ValueError("halo_capacity must be nonnegative.")
    elif not isinstance(halo_mask, jax_core.Tracer):
        capacity = int(np.sum(np.asarray(halo_mask)))
    elif not isinstance(cross_owner, jax_core.Tracer):
        capacity = int(np.sum(np.asarray(cross_owner)))
    else:
        capacity = total_blocks

    overflow = halo_count > jnp.asarray(capacity, dtype=jnp.int32)

    # Phase 1: Pack ONLY sparse active boundary-halo blocks for collective exchange.
    flat_effective = effective_values.reshape((total_blocks,) + trailing_shape)
    if capacity == 0:
        sparse_indices = jnp.empty((0,), dtype=jnp.int32)
        sparse_payload = jnp.empty((0,) + trailing_shape, dtype=values.dtype)
        halo_source = jnp.zeros_like(effective_values)
    else:
        sparse_indices = jnp.nonzero(
            halo_mask.reshape((-1,)), size=capacity, fill_value=-1
        )[0].astype(jnp.int32)
        valid_slot = sparse_indices >= 0
        safe_indices = jnp.where(valid_slot, sparse_indices, 0)
        sparse_payload = jnp.where(
            valid_slot.reshape((capacity,) + (1,) * trailing_ndim),
            flat_effective[safe_indices],
            jnp.zeros((), dtype=values.dtype),
        )
        halo_flat = jnp.zeros_like(flat_effective)
        halo_flat = halo_flat.at[safe_indices].add(sparse_payload)
        halo_source = halo_flat.reshape(values.shape)

    # Phase 2: Compute same-owner local shifts and optional interior updates
    # independently while remote halo payloads are in flight.
    local_accumulated = _accumulate_partitioned_shifts(
        plan, effective_values, cross_owner_only=False
    )
    interior_updated = (
        None
        if interior_update is None
        else interior_update(local_accumulated, interior_mask)
    )

    # Phase 3: Deterministically merge exchanged cross-owner halo contributions
    # and fail closed on halo buffer capacity overflow.
    remote_accumulated = _accumulate_partitioned_shifts(
        plan, halo_source, cross_owner_only=True
    )
    exchanged = local_accumulated + remote_accumulated
    finite_output = jnp.all(jnp.isfinite(exchanged)) & (
        jnp.asarray(True)
        if interior_updated is None
        else jnp.all(jnp.isfinite(interior_updated))
    )
    successful = (~overflow) & finite_output
    exchanged = jnp.where(overflow, jnp.zeros_like(exchanged), exchanged)
    sparse_indices = jnp.where(
        overflow, jnp.full_like(sparse_indices, -1), sparse_indices
    )
    sparse_payload = jnp.where(overflow, jnp.zeros_like(sparse_payload), sparse_payload)
    if interior_updated is not None:
        interior_updated = jnp.where(
            overflow, jnp.zeros_like(interior_updated), interior_updated
        )
    checksum = _owner_checksum(plan)
    return MPMHaloFirstExchangeResult(
        exchanged_values=exchanged,
        boundary_halo_mask=halo_mask,
        interior_mask=interior_mask,
        sparse_halo_indices=sparse_indices,
        sparse_halo_payload=sparse_payload,
        halo_block_count=halo_count,
        total_block_count=total_blocks,
        halo_checksum=checksum,
        interior_updated=interior_updated,
        overflow=overflow,
        successful=successful,
    )


def distributed_p2g_reduce(shard_values: ArrayLike, /) -> tuple[Array, Array]:
    values = jnp.asarray(shard_values)
    if values.ndim < 1:
        raise ValueError("Distributed P2G values need leading shard axis.")
    reduced = compensated_sum(values, axis=0)
    reference = jnp.sum(values, axis=0)
    defect = jnp.linalg.norm(reduced - reference) / jnp.maximum(
        1.0, jnp.linalg.norm(reduced)
    )
    return reduced, defect


def distributed_global_transaction(
    local_success: ArrayLike,
    accepted_generation: ArrayLike,
    /,
) -> MPMDistributedTransaction:
    success = jnp.asarray(local_success, dtype=jnp.bool_)
    generation = jnp.asarray(accepted_generation, dtype=jnp.int32)
    global_success = jnp.all(success)
    failures = jnp.nonzero(~success, size=success.size, fill_value=-1)[0]
    return MPMDistributedTransaction(
        success,
        global_success,
        failures,
        generation + global_success.astype(jnp.int32),
    )


__all__ = [
    "MPMDistributedEvidence",
    "MPMDistributedPlan",
    "MPMDistributedTransaction",
    "MPMHaloFirstExchangeResult",
    "MPMParticleMigration",
    "MPMShardCheckpointManifest",
    "boundary_halo_mask",
    "distributed_global_transaction",
    "distributed_p2g_reduce",
    "exchange_block_halo",
    "exchange_halo_first",
    "migrate_particles",
    "particle_owners",
]
