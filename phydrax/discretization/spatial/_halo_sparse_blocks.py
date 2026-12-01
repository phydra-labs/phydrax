#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""1-voxel halo-padded sparse block topology with 27-neighbor LUT and hysteresis."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product
from math import isfinite
from typing import assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked, parse
from ._block_sparse import (
    SparseBlockBuildEvidence,
    SparseBlockTopologyPlan,
    SparseBlockTopologyState,
    SparseBlockTransition,
)


type HaloBoundaryMode = Literal["ambient", "zero-gradient", "periodic"]

_NEIGHBOR_OFFSETS_3D: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz) for dx, dy, dz in product((-1, 0, 1), repeat=3)
)
_NEIGHBOR_OFFSETS_ARRAY: np.ndarray = np.asarray(_NEIGHBOR_OFFSETS_3D, dtype=np.int32)
_CENTER_NEIGHBOR_SLOT: int = 13


def _exact_int(value: int, name: str, /, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return value


def _effective_periodic_axes(
    plan: SparseBlockTopologyPlan,
    mode: HaloBoundaryMode,
    /,
) -> tuple[bool, bool, bool]:
    match mode:
        case "periodic":
            return (True, True, True)
        case "ambient" | "zero-gradient":
            axes = plan.periodic_axes
            return (axes[0], axes[1], axes[2])
        case unreachable:
            assert_never(unreachable)


def _validate_interior_values(
    state: HaloSparseBlockTopologyState,
    interior_values: ArrayLike,
    /,
) -> Array:
    values = jnp.asarray(interior_values)
    expected_prefix = (state.plan.block_capacity,) + state.plan.block_shape
    if values.ndim < 4 or values.shape[:4] != expected_prefix:
        raise ValueError(
            f"interior_values must begin with shape {expected_prefix}; got {values.shape}."
        )
    return values


def _broadcast_ambient(
    ambient_value: ArrayLike,
    trailing_shape: tuple[int, ...],
    dtype: DTypeLike,
    /,
) -> Array:
    ambient = jnp.asarray(ambient_value, dtype=dtype)
    if ambient.shape == ():
        return jnp.broadcast_to(ambient, (1, 1, 1, 1) + trailing_shape)
    if ambient.shape == trailing_shape:
        return ambient.reshape((1, 1, 1, 1) + trailing_shape)
    raise ValueError(
        f"ambient_value must be scalar or have trailing shape {trailing_shape}; "
        f"got {ambient.shape}."
    )


def _neighbor_source_slice(offset: int, block_extent: int, halo_width: int, /) -> slice:
    if offset == -1:
        return slice(block_extent - halo_width, block_extent)
    if offset == 0:
        return slice(0, block_extent)
    return slice(0, halo_width)


def _zero_gradient_patch(
    values: Array,
    offset: tuple[int, int, int],
    halo_width: int,
    /,
) -> Array:
    result = values
    for axis, delta in enumerate(offset):
        spatial_axis = axis + 1
        extent = values.shape[spatial_axis]
        if delta == -1:
            edge = jnp.take(
                result,
                jnp.zeros((halo_width,), dtype=jnp.int32),
                axis=spatial_axis,
            )
            result = edge
        elif delta == 1:
            edge = jnp.take(
                result,
                jnp.full((halo_width,), extent - 1, dtype=jnp.int32),
                axis=spatial_axis,
            )
            result = edge
    return result


def compute_neighbor_block_lut(
    base: SparseBlockTopologyState,
    /,
    *,
    periodic_axes: tuple[bool, bool, bool],
) -> Array:
    """Precompute per-block 27-neighbor physical slot LUT (``-1`` = ambient)."""
    plan = base.plan
    if plan.dimension != 3:
        raise ValueError("27-neighbor block LUT requires a 3D SparseBlockTopologyState.")
    active = base.groups.group_active & base.evidence.successful
    coords = base.block_coordinates.astype(jnp.int32)
    offsets = jnp.asarray(_NEIGHBOR_OFFSETS_ARRAY, dtype=jnp.int32)
    raw = coords[:, None, :] + offsets[None, :, :]
    in_bounds = jnp.broadcast_to(active[:, None], raw.shape[:-1])
    resolved_axes: list[Array] = []
    for axis, size in enumerate(plan.block_grid_shape):
        coord = raw[..., axis]
        if periodic_axes[axis]:
            coord = jnp.mod(coord, jnp.asarray(size, dtype=jnp.int32))
        else:
            in_bounds = in_bounds & (coord >= 0) & (coord < size)
            coord = jnp.clip(coord, 0, size - 1)
        resolved_axes.append(coord)
    neighbor_coords = jnp.stack(resolved_axes, axis=-1)
    keys = plan._encode_block_coordinates(neighbor_coords)
    lookup = base.groups.lookup(keys, valid=in_bounds)
    return jnp.where(
        lookup.supported,
        lookup.group_slots.astype(jnp.int32),
        jnp.asarray(-1, dtype=jnp.int32),
    )


def _block_coords_to_logical_indices(
    topology_plan: SparseBlockTopologyPlan,
    block_coordinates: Array,
    valid: Array,
    /,
) -> tuple[Array, Array]:
    coords = block_coordinates.astype(jnp.int32)
    block_shape = jnp.asarray(topology_plan.block_shape, dtype=jnp.int32)
    grid_shape = jnp.asarray(topology_plan.block_grid_shape, dtype=jnp.int32)
    in_grid = jnp.all((coords >= 0) & (coords < grid_shape[None, :]), axis=-1)
    safe_coords = jnp.where(in_grid[:, None], coords, jnp.asarray(0, dtype=jnp.int32))
    voxel_origin = safe_coords * block_shape[None, :]
    flat_indices, flat_in_domain = topology_plan.layout.flat_indices(voxel_origin)
    return flat_indices, valid & in_grid & flat_in_domain


def _remap_lifetimes_after_transition(
    previous_lifetimes: Array,
    transition: SparseBlockTransition,
    hysteresis_steps: int,
    /,
) -> Array:
    candidate_active = (
        transition.candidate.groups.group_active
        & transition.candidate.evidence.successful
    )
    retained = transition.key_transition.candidate_retained
    prev_slots = transition.key_transition.candidate_to_previous
    safe_prev = jnp.clip(prev_slots, 0, previous_lifetimes.shape[0] - 1)
    carried = previous_lifetimes[safe_prev]
    fresh = jnp.asarray(hysteresis_steps, dtype=jnp.int32)
    zero = jnp.asarray(0, dtype=jnp.int32)
    return jnp.where(candidate_active, jnp.where(retained, carried, fresh), zero)


def _refresh_extra_block_lifetimes(
    topology_plan: SparseBlockTopologyPlan,
    candidate: SparseBlockTopologyState,
    lifetimes: Array,
    extra_coords: Array,
    extra_valid: Array,
    hysteresis_steps: int,
    /,
) -> Array:
    """Reset hysteresis lifetimes on any active candidate block explicitly requested."""
    grid_shape = jnp.asarray(topology_plan.block_grid_shape, dtype=jnp.int32)
    in_grid = extra_valid & jnp.all(
        (extra_coords >= 0) & (extra_coords < grid_shape[None, :]), axis=-1
    )
    safe_coords = jnp.where(
        in_grid[:, None], extra_coords, jnp.asarray(0, dtype=jnp.int32)
    )
    extra_keys = topology_plan._encode_block_coordinates(safe_coords)
    lookup = candidate.groups.lookup(extra_keys, valid=in_grid)
    cap = topology_plan.block_capacity
    sink = jnp.asarray(cap, dtype=jnp.int32)
    target_slots = jnp.where(lookup.supported, lookup.group_slots.astype(jnp.int32), sink)
    requested_buf = jnp.zeros((cap + 1,), dtype=jnp.bool_).at[target_slots].set(True)
    extra_requested = requested_buf[:cap]
    candidate_active = candidate.groups.group_active & candidate.evidence.successful
    return jnp.where(
        extra_requested & candidate_active,
        jnp.asarray(hysteresis_steps, dtype=jnp.int32),
        lifetimes,
    )


@final
class BlockActivitySummary(StrictModule, NonTrainableState):
    """Per-block magnitude, energy, active flags, and hysteresis lifetimes."""

    block_max_abs: Array
    block_energy: Array
    active_flags: Array
    next_lifetimes: Array
    retained_flags: Array
    active_block_count: Array
    retained_block_count: Array


@final
class HaloSparseBlockTopologyPlan(StrictModule, NonTrainableState):
    """Fixed-capacity 3D sparse block topology with halo padding and hysteresis."""

    topology_plan: SparseBlockTopologyPlan
    halo_width: int = eqx.field(static=True)
    hysteresis_steps: int = eqx.field(static=True)
    activity_threshold: float = eqx.field(static=True)
    default_boundary_mode: HaloBoundaryMode = eqx.field(static=True)
    padded_block_shape: tuple[int, int, int] = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        topology_plan: SparseBlockTopologyPlan,
        /,
        *,
        halo_width: int = 1,
        hysteresis_steps: int = 3,
        activity_threshold: float = 1.0e-4,
        default_boundary_mode: HaloBoundaryMode = "ambient",
    ) -> None:
        if topology_plan.dimension != 3:
            raise ValueError(
                "HaloSparseBlockTopologyPlan requires a 3D SparseBlockTopologyPlan."
            )
        width = _exact_int(halo_width, "halo_width", minimum=1)
        if width > min(topology_plan.block_shape):
            raise ValueError(
                "halo_width cannot exceed the smallest block dimension "
                f"{min(topology_plan.block_shape)}."
            )
        steps = _exact_int(hysteresis_steps, "hysteresis_steps", minimum=0)
        threshold = float(activity_threshold)
        if not isfinite(threshold) or threshold < 0.0:
            raise ValueError("activity_threshold must be finite and nonnegative.")
        mode = parse(default_boundary_mode, HaloBoundaryMode, "default_boundary_mode")
        bx, by, bz = topology_plan.block_shape
        padded = (bx + 2 * width, by + 2 * width, bz + 2 * width)
        self.topology_plan = topology_plan
        self.halo_width = width
        self.hysteresis_steps = steps
        self.activity_threshold = threshold
        self.default_boundary_mode = mode
        self.padded_block_shape = padded
        self.plan_id = canonical_fingerprint(
            {
                "kind": "halo-sparse-block-topology-plan",
                "topology_plan": topology_plan.plan_id,
                "halo_width": width,
                "hysteresis_steps": steps,
                "activity_threshold": threshold,
                "default_boundary_mode": mode,
            }
        )

    @property
    def block_shape(self) -> tuple[int, int, int]:
        bx, by, bz = self.topology_plan.block_shape
        return (bx, by, bz)

    @property
    def block_grid_shape(self) -> tuple[int, int, int]:
        gx, gy, gz = self.topology_plan.block_grid_shape
        return (gx, gy, gz)

    @property
    def logical_shape(self) -> tuple[int, int, int]:
        nx, ny, nz = self.topology_plan.layout.shape
        return (nx, ny, nz)

    @property
    def block_capacity(self) -> int:
        return self.topology_plan.block_capacity

    @property
    def periodic_axes(self) -> tuple[bool, bool, bool]:
        px, py, pz = self.topology_plan.periodic_axes
        return (px, py, pz)

    def voxel_spacing(self, /, *, dtype: DTypeLike = jnp.float64) -> Array:
        """Return per-axis voxel spacing ``(hx, hy, hz)``."""
        spacings = tuple(
            jnp.mean(jnp.asarray(measure, dtype=dtype))
            for measure in self.topology_plan.layout.measures_by_axis
        )
        return jnp.stack(spacings, axis=0)

    def domain_lower(self, /, *, dtype: DTypeLike = jnp.float64) -> Array:
        """Return physical lower corner ``(x0, y0, z0)`` of the tensor domain."""
        lowers = tuple(
            jnp.asarray(axis.bounds[0], dtype=dtype)
            for axis in self.topology_plan.index_space.structured_axes
        )
        return jnp.stack(lowers, axis=0)

    def allocate_interior(
        self,
        /,
        *,
        trailing_shape: Sequence[int] = (),
        dtype: DTypeLike = jnp.float64,
        fill_value: float = 0.0,
    ) -> Array:
        """Allocate interior physical blocks ``(block_capacity, Bx, By, Bz, *trailing)``."""
        tail = tuple(
            _exact_int(s, "trailing_shape entry", minimum=1) for s in trailing_shape
        )
        shape = (self.block_capacity,) + self.block_shape + tail
        return jnp.full(shape, jnp.asarray(fill_value, dtype=dtype), dtype=dtype)

    def allocate_padded(
        self,
        /,
        *,
        trailing_shape: Sequence[int] = (),
        dtype: DTypeLike = jnp.float64,
        fill_value: float = 0.0,
    ) -> Array:
        """Allocate halo-padded blocks ``(block_capacity, Bx+2w, By+2w, Bz+2w, *trailing)``."""
        tail = tuple(
            _exact_int(s, "trailing_shape entry", minimum=1) for s in trailing_shape
        )
        shape = (self.block_capacity,) + self.padded_block_shape + tail
        return jnp.full(shape, jnp.asarray(fill_value, dtype=dtype), dtype=dtype)

    def build(
        self,
        logical_indices: ArrayLike,
        valid: ArrayLike | None = None,
        /,
        *,
        stable_site_ids: ArrayLike | None = None,
        generation: ArrayLike = 0,
        boundary_mode: HaloBoundaryMode | None = None,
    ) -> HaloSparseBlockTopologyState:
        """Build halo-ready sparse block state with precomputed 27-neighbor LUT."""
        mode = (
            self.default_boundary_mode
            if boundary_mode is None
            else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
        )
        base = self.topology_plan.build(
            logical_indices,
            valid,
            stable_site_ids=stable_site_ids,
            generation=generation,
        )
        periodic = _effective_periodic_axes(self.topology_plan, mode)
        neighbor_slots = compute_neighbor_block_lut(base, periodic_axes=periodic)
        active = base.groups.group_active & base.evidence.successful
        lifetimes = jnp.where(
            active,
            jnp.asarray(self.hysteresis_steps, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
        )
        return HaloSparseBlockTopologyState(
            plan=self,
            base=base,
            neighbor_slots=neighbor_slots,
            block_lifetimes=lifetimes,
            boundary_mode=mode,
        )

    def build_from_block_coordinates(
        self,
        block_coordinates: ArrayLike,
        valid: ArrayLike | None = None,
        /,
        *,
        generation: ArrayLike = 0,
        boundary_mode: HaloBoundaryMode | None = None,
    ) -> HaloSparseBlockTopologyState:
        """Build halo-ready sparse block state directly from ``(N, 3)`` block coordinates."""
        coords = jnp.asarray(block_coordinates)
        if (
            coords.ndim != 2
            or coords.shape[1] != 3
            or not jnp.issubdtype(coords.dtype, jnp.integer)
        ):
            raise ValueError(
                "block_coordinates must be an integer array with shape (count, 3)."
            )
        valid_mask = (
            jnp.ones((coords.shape[0],), dtype=jnp.bool_)
            if valid is None
            else jnp.asarray(valid, dtype=jnp.bool_)
        )
        if valid_mask.shape != (coords.shape[0],):
            raise ValueError("valid must have shape (count,).")
        indices, site_valid = _block_coords_to_logical_indices(
            self.topology_plan, coords, valid_mask
        )
        return self.build(
            indices,
            site_valid,
            generation=generation,
            boundary_mode=boundary_mode,
        )

    @checked
    def refresh(
        self,
        previous: HaloSparseBlockTopologyState,
        logical_indices: ArrayLike,
        valid: ArrayLike | None = None,
        /,
        *,
        stable_site_ids: ArrayLike | None = None,
        boundary_mode: HaloBoundaryMode | None = None,
    ) -> HaloSparseBlockTransition:
        """Refresh sparse block topology from logical site indices and update LUT."""
        if previous.plan.plan_id != self.plan_id:
            raise ValueError("previous state belongs to another halo topology plan.")
        mode = (
            previous.boundary_mode
            if boundary_mode is None
            else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
        )
        base_transition = self.topology_plan.refresh(
            previous.base,
            logical_indices,
            valid,
            stable_site_ids=stable_site_ids,
        )
        periodic = _effective_periodic_axes(self.topology_plan, mode)
        neighbor_slots = compute_neighbor_block_lut(
            base_transition.candidate, periodic_axes=periodic
        )
        lifetimes = _remap_lifetimes_after_transition(
            previous.block_lifetimes, base_transition, self.hysteresis_steps
        )
        candidate = HaloSparseBlockTopologyState(
            plan=self,
            base=base_transition.candidate,
            neighbor_slots=neighbor_slots,
            block_lifetimes=lifetimes,
            boundary_mode=mode,
        )
        return HaloSparseBlockTransition(
            previous=previous,
            candidate=candidate,
            base_transition=base_transition,
            activity_summary=None,
            successful=base_transition.successful,
        )

    @checked
    def refresh_from_activity(
        self,
        previous: HaloSparseBlockTopologyState,
        interior_values: ArrayLike,
        /,
        *,
        threshold: float | None = None,
        hysteresis_steps: int | None = None,
        extra_block_coordinates: ArrayLike | None = None,
        extra_valid: ArrayLike | None = None,
        boundary_mode: HaloBoundaryMode | None = None,
    ) -> HaloSparseBlockTransition:
        """Evaluate activity + hysteresis lifetimes and drive ``SparseBlockTopologyPlan.refresh``."""
        if previous.plan.plan_id != self.plan_id:
            raise ValueError("previous state belongs to another halo topology plan.")
        mode = (
            previous.boundary_mode
            if boundary_mode is None
            else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
        )
        steps = (
            self.hysteresis_steps
            if hysteresis_steps is None
            else _exact_int(hysteresis_steps, "hysteresis_steps", minimum=0)
        )
        summary = evaluate_block_activity_summary(
            previous,
            interior_values,
            threshold=threshold,
            hysteresis_steps=steps,
        )
        coords = previous.block_coordinates.astype(jnp.int32)
        retained = summary.retained_flags
        extra_coords_i32: Array | None = None
        extra_mask: Array | None = None
        if extra_block_coordinates is not None:
            extra_coords = jnp.asarray(extra_block_coordinates)
            if (
                extra_coords.ndim != 2
                or extra_coords.shape[1] != 3
                or not jnp.issubdtype(extra_coords.dtype, jnp.integer)
            ):
                raise ValueError(
                    "extra_block_coordinates must be an integer array of shape (count, 3)."
                )
            extra_mask = (
                jnp.ones((extra_coords.shape[0],), dtype=jnp.bool_)
                if extra_valid is None
                else jnp.asarray(extra_valid, dtype=jnp.bool_)
            )
            if extra_mask.shape != (extra_coords.shape[0],):
                raise ValueError("extra_valid must match extra_block_coordinates.")
            extra_coords_i32 = extra_coords.astype(jnp.int32)
            coords = jnp.concatenate((coords, extra_coords_i32), axis=0)
            retained = jnp.concatenate((retained, extra_mask), axis=0)
        indices, site_valid = _block_coords_to_logical_indices(
            self.topology_plan, coords, retained
        )
        base_transition = self.topology_plan.refresh(
            previous.base,
            indices,
            site_valid,
        )
        periodic = _effective_periodic_axes(self.topology_plan, mode)
        neighbor_slots = compute_neighbor_block_lut(
            base_transition.candidate, periodic_axes=periodic
        )
        lifetimes = _remap_lifetimes_after_transition(
            summary.next_lifetimes, base_transition, steps
        )
        if extra_coords_i32 is not None and extra_mask is not None:
            lifetimes = _refresh_extra_block_lifetimes(
                self.topology_plan,
                base_transition.candidate,
                lifetimes,
                extra_coords_i32,
                extra_mask,
                steps,
            )
        candidate = HaloSparseBlockTopologyState(
            plan=self,
            base=base_transition.candidate,
            neighbor_slots=neighbor_slots,
            block_lifetimes=lifetimes,
            boundary_mode=mode,
        )
        return HaloSparseBlockTransition(
            previous=previous,
            candidate=candidate,
            base_transition=base_transition,
            activity_summary=summary,
            successful=base_transition.successful,
        )


@final
class HaloSparseBlockTopologyState(StrictModule, NonTrainableState):
    """Fixed-capacity sparse block state with 27-neighbor physical slot LUT and lifetimes."""

    plan: HaloSparseBlockTopologyPlan
    base: SparseBlockTopologyState
    neighbor_slots: Array
    block_lifetimes: Array
    boundary_mode: HaloBoundaryMode = eqx.field(static=True)

    @property
    def block_active(self) -> Array:
        return self.base.groups.group_active & self.base.evidence.successful

    @property
    def block_coordinates(self) -> Array:
        return self.base.block_coordinates

    @property
    def active_block_count(self) -> Array:
        return self.base.evidence.required_blocks

    @property
    def generation(self) -> Array:
        return self.base.generation

    @property
    def evidence(self) -> SparseBlockBuildEvidence:
        return self.base.evidence

    @property
    def successful(self) -> Array:
        return self.base.evidence.successful

    def voxel_coordinates(self, /, *, dtype: DTypeLike = jnp.float64) -> Array:
        """Return physical coordinates ``(block_capacity, Bx, By, Bz, 3)`` for all slots."""
        layout = self.plan.topology_plan.layout
        bx, by, bz = self.plan.block_shape
        coords = self.block_coordinates.astype(jnp.int32)
        ox = coords[:, 0, None] * bx + jnp.arange(bx, dtype=jnp.int32)[None, :]
        oy = coords[:, 1, None] * by + jnp.arange(by, dtype=jnp.int32)[None, :]
        oz = coords[:, 2, None] * bz + jnp.arange(bz, dtype=jnp.int32)[None, :]
        ax = jnp.asarray(layout.coordinates_by_axis[0], dtype=dtype)[ox]
        ay = jnp.asarray(layout.coordinates_by_axis[1], dtype=dtype)[oy]
        az = jnp.asarray(layout.coordinates_by_axis[2], dtype=dtype)[oz]
        gx = jnp.broadcast_to(
            ax[:, :, None, None], (self.plan.block_capacity, bx, by, bz)
        )
        gy = jnp.broadcast_to(
            ay[:, None, :, None], (self.plan.block_capacity, bx, by, bz)
        )
        gz = jnp.broadcast_to(
            az[:, None, None, :], (self.plan.block_capacity, bx, by, bz)
        )
        return jnp.stack((gx, gy, gz), axis=-1)

    def materialize_dense(
        self,
        interior_values: ArrayLike,
        /,
        *,
        ambient_value: ArrayLike = 0.0,
    ) -> Array:
        """Scatter active interior blocks onto a dense ``(Nx, Ny, Nz, *trailing)`` array."""
        values = _validate_interior_values(self, interior_values)
        trailing = values.shape[4:]
        ambient = _broadcast_ambient(ambient_value, trailing, values.dtype)
        dense_shape = self.plan.logical_shape + trailing
        dense_size = self.plan.topology_plan.layout.size
        flat_dense = jnp.broadcast_to(
            ambient.reshape((1,) + trailing),
            (dense_size + 1,) + trailing,
        )
        ids = self.base.logical_node_ids.reshape((-1,))
        valid = self.base.node_valid.reshape((-1,))
        flat_values = values.reshape((-1,) + trailing)
        # Route invalid slots to the trailing sink index so voxel 0 is never overwritten.
        sink_ids = jnp.where(valid, ids, jnp.asarray(dense_size, dtype=jnp.int32))
        updated = flat_dense.at[sink_ids].set(flat_values)
        return updated[:dense_size].reshape(dense_shape)

    def extract_from_dense(
        self,
        dense_values: ArrayLike,
        /,
        *,
        ambient_value: ArrayLike = 0.0,
    ) -> Array:
        """Gather active interior block slots from a dense ``(Nx, Ny, Nz, *trailing)`` array."""
        dense = jnp.asarray(dense_values)
        logical = self.plan.logical_shape
        if dense.ndim < 3 or dense.shape[:3] != logical:
            raise ValueError(
                f"dense_values must begin with shape {logical}; got {dense.shape}."
            )
        trailing = dense.shape[3:]
        flat_dense = dense.reshape((-1,) + trailing)
        ids = self.base.logical_node_ids.reshape((-1,))
        valid = self.base.node_valid.reshape((-1,))
        safe_ids = jnp.where(valid, ids, jnp.asarray(0, dtype=jnp.int32))
        gathered = flat_dense[safe_ids]
        ambient = _broadcast_ambient(ambient_value, trailing, dense.dtype).reshape(
            (1,) + trailing
        )
        valid_bcast = valid.reshape((-1,) + (1,) * len(trailing))
        masked = jnp.where(valid_bcast, gathered, ambient)
        return masked.reshape(
            (self.plan.block_capacity,) + self.plan.block_shape + trailing
        )


@final
class HaloSparseBlockTransition(StrictModule, NonTrainableState):
    """Uncommitted halo sparse-block transition with persistent field remapping."""

    previous: HaloSparseBlockTopologyState
    candidate: HaloSparseBlockTopologyState
    base_transition: SparseBlockTransition
    activity_summary: BlockActivitySummary | None
    successful: Array

    def remap_interior(
        self,
        previous_values: ArrayLike,
        /,
        *,
        ambient_value: ArrayLike = 0.0,
    ) -> Array:
        """Remap interior block fields from previous slots onto candidate slots."""
        values = _validate_interior_values(self.previous, previous_values)
        trailing = values.shape[4:]
        ambient = _broadcast_ambient(ambient_value, trailing, values.dtype)
        key_transition = self.base_transition.key_transition
        prev_slots = jnp.clip(
            key_transition.candidate_to_previous,
            0,
            self.previous.plan.block_capacity - 1,
        )
        retained = key_transition.candidate_retained & self.candidate.block_active
        gathered = values[prev_slots]
        mask = retained.reshape(
            (self.candidate.plan.block_capacity, 1, 1, 1) + (1,) * len(trailing)
        )
        return jnp.where(mask, gathered, ambient)


@checked
def sync_block_halos(
    state: HaloSparseBlockTopologyState,
    interior_values: ArrayLike,
    /,
    *,
    ambient_value: ArrayLike = 0.0,
    boundary_mode: HaloBoundaryMode | None = None,
) -> Array:
    """Populate halo-padded blocks ``(C, Bx+2w, By+2w, Bz+2w, *trailing)`` via LUT only.

    Uses the precomputed 27-neighbor physical slot LUT on ``state`` so stencils
    on padded blocks perform zero hash lookups.
    """
    values = _validate_interior_values(state, interior_values)
    mode = (
        state.boundary_mode
        if boundary_mode is None
        else parse(boundary_mode, HaloBoundaryMode, "boundary_mode")
    )
    trailing = values.shape[4:]
    ambient = _broadcast_ambient(ambient_value, trailing, values.dtype)
    active = state.block_active
    active_bcast = active.reshape(
        (state.plan.block_capacity, 1, 1, 1) + (1,) * len(trailing)
    )
    clean_values = jnp.where(active_bcast, values, ambient)

    requested_periodic = _effective_periodic_axes(state.plan.topology_plan, mode)
    state_periodic = _effective_periodic_axes(
        state.plan.topology_plan, state.boundary_mode
    )
    neighbor_slots = (
        state.neighbor_slots
        if requested_periodic == state_periodic
        else compute_neighbor_block_lut(state.base, periodic_axes=requested_periodic)
    )

    bx, by, bz = state.plan.block_shape
    w = state.plan.halo_width
    extents = (bx, by, bz)
    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    slices_per_axis = tuple(
        tuple(_neighbor_source_slice(delta, extent, w) for delta in (-1, 0, 1))
        for extent in extents
    )

    x_slabs: list[Array] = []
    for ix, ox in enumerate((-1, 0, 1)):
        sx = slices_per_axis[0][ix]
        y_strips: list[Array] = []
        for iy, oy in enumerate((-1, 0, 1)):
            sy = slices_per_axis[1][iy]
            z_patches: list[Array] = []
            for iz, oz in enumerate((-1, 0, 1)):
                sz = slices_per_axis[2][iz]
                slot_index = ix * 9 + iy * 3 + iz
                if slot_index == _CENTER_NEIGHBOR_SLOT:
                    z_patches.append(clean_values)
                    continue
                nbr = neighbor_slots[:, slot_index]
                has_nbr = (nbr >= zero_i32) & active
                safe_nbr = jnp.maximum(nbr, zero_i32)
                gathered = clean_values[safe_nbr, sx, sy, sz]
                has_nbr_bcast = has_nbr.reshape(
                    (state.plan.block_capacity, 1, 1, 1) + (1,) * len(trailing)
                )
                match mode:
                    case "ambient" | "periodic":
                        fallback = ambient
                    case "zero-gradient":
                        fallback = jnp.where(
                            active_bcast,
                            _zero_gradient_patch(clean_values, (ox, oy, oz), w),
                            ambient,
                        )
                    case unreachable:
                        assert_never(unreachable)
                z_patches.append(jnp.where(has_nbr_bcast, gathered, fallback))
            y_strips.append(jnp.concatenate(z_patches, axis=3))
        x_slabs.append(jnp.concatenate(y_strips, axis=2))
    return jnp.concatenate(x_slabs, axis=1)


@checked
def evaluate_block_activity_summary(
    state: HaloSparseBlockTopologyState,
    interior_values: ArrayLike,
    /,
    *,
    threshold: float | None = None,
    hysteresis_steps: int | None = None,
) -> BlockActivitySummary:
    """Summarize per-block field magnitude, energy, and hysteresis lifetimes."""
    values = _validate_interior_values(state, interior_values)
    thresh_val = state.plan.activity_threshold if threshold is None else float(threshold)
    if not isfinite(thresh_val) or thresh_val < 0.0:
        raise ValueError("threshold must be finite and nonnegative.")
    steps = (
        state.plan.hysteresis_steps
        if hysteresis_steps is None
        else _exact_int(hysteresis_steps, "hysteresis_steps", minimum=0)
    )
    reduce_axes = tuple(range(1, values.ndim))
    real_dtype = (
        jnp.finfo(values.dtype).dtype
        if jnp.issubdtype(values.dtype, jnp.inexact)
        else jnp.float64
    )
    values_inexact = (
        values if jnp.issubdtype(values.dtype, jnp.inexact) else values.astype(real_dtype)
    )
    zero = jnp.asarray(0.0, dtype=real_dtype)
    active = state.block_active
    raw_max = jnp.max(jnp.abs(values_inexact), axis=reduce_axes).astype(real_dtype)
    raw_energy = jnp.sum(
        jnp.real(values_inexact * jnp.conj(values_inexact)), axis=reduce_axes
    ).astype(real_dtype)
    block_max_abs = jnp.where(active, raw_max, zero)
    block_energy = jnp.where(active, raw_energy, zero)
    active_flags = active & (block_max_abs > jnp.asarray(thresh_val, dtype=real_dtype))

    zero_i32 = jnp.asarray(0, dtype=jnp.int32)
    one_i32 = jnp.asarray(1, dtype=jnp.int32)
    reset_i32 = jnp.asarray(steps, dtype=jnp.int32)
    prev_lifetimes = jnp.minimum(state.block_lifetimes.astype(jnp.int32), reset_i32)
    decremented = jnp.maximum(prev_lifetimes - one_i32, zero_i32)
    next_lifetimes = jnp.where(
        active_flags,
        reset_i32,
        jnp.where(active, decremented, zero_i32),
    )
    retained_flags = active & (active_flags | (prev_lifetimes > zero_i32))
    return BlockActivitySummary(
        block_max_abs=block_max_abs,
        block_energy=block_energy,
        active_flags=active_flags,
        next_lifetimes=next_lifetimes,
        retained_flags=retained_flags,
        active_block_count=jnp.sum(active_flags, dtype=jnp.int32),
        retained_block_count=jnp.sum(retained_flags, dtype=jnp.int32),
    )


__all__ = [
    "BlockActivitySummary",
    "HaloBoundaryMode",
    "HaloSparseBlockTopologyPlan",
    "HaloSparseBlockTopologyState",
    "HaloSparseBlockTransition",
    "compute_neighbor_block_lut",
    "evaluate_block_activity_summary",
    "sync_block_halos",
]
