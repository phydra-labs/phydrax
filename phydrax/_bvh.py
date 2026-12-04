#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Packed axis-aligned bounding-volume hierarchies.

`prepare_bvh` is the single host construction entry point (median, Morton
radix-tree, or binned surface-area-heuristic splits).  Every build produces the
same level-ordered `PackedBVH`, whose device queries use explicit bounded stacks
and whose fixed topology is refitted to new item bounds with one vectorized
update per tree level.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from enum import StrEnum
from typing import Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from ._exact_kernels import bvh_pair_blocks
from ._fixed_order import ordered_sum, product
from ._jax_config import x64_enabled
from ._meshcore import (
    bvh_build,
    BVH_BUILD_MEDIAN,
    BVH_BUILD_MORTON,
    BVH_BUILD_SAH,
    meshcore_available,
    morton_encode_u64,
)
from ._strict import StrictModule
from ._trainable import NonTrainableState


class BVHBuildKind(StrEnum):
    """Host construction strategy of a packed BVH."""

    MEDIAN = "median"
    MORTON = "morton"
    SAH = "sah"


_MORTON_CODE_BITS = (30, 63)
_MAXIMUM_SAH_BINS = 256
# Upper bound on item-pair tests evaluated together by the host overlap search.
_HOST_ITEM_PAIR_BLOCK = 1 << 20
_HOST_NODE_PAIR_BLOCK = 1 << 16


class BVHBuildPolicy(StrictModule):
    """Construction strategy, leaf payload capacity, and SAH bin budget.

    `MEDIAN` splits the longest node-box axis at the median item center.
    `MORTON` builds the Karras (2012) radix tree over sorted `morton_code_bits`
    (30 or 63) Morton codes of item centers and collapses subtrees that fit one
    leaf.  `SAH` minimizes the binned surface-area heuristic over `sah_bins`
    candidate planes per axis.  Every strategy splits each node holding more than
    `leaf_size` items, so leaf payloads stay bounded, and orders ties by item index.
    """

    kind: BVHBuildKind = eqx.field(static=True)
    leaf_size: int = eqx.field(static=True)
    sah_bins: int = eqx.field(static=True)
    morton_code_bits: int = eqx.field(static=True)

    def __init__(
        self,
        kind: BVHBuildKind = BVHBuildKind.MEDIAN,
        leaf_size: int = 16,
        sah_bins: int = 16,
        *,
        morton_code_bits: int = 63,
    ) -> None:
        if not isinstance(kind, BVHBuildKind):
            raise TypeError("kind must be a BVHBuildKind.")
        for name, value in (
            ("leaf_size", leaf_size),
            ("sah_bins", sah_bins),
            ("morton_code_bits", morton_code_bits),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer.")
        if leaf_size < 1:
            raise ValueError(f"leaf_size must be positive, got {leaf_size}.")
        if not 2 <= sah_bins <= _MAXIMUM_SAH_BINS:
            raise ValueError(
                f"sah_bins must lie in [2, {_MAXIMUM_SAH_BINS}], got {sah_bins}."
            )
        if morton_code_bits not in _MORTON_CODE_BITS:
            raise ValueError(
                f"morton_code_bits must be one of {_MORTON_CODE_BITS}, "
                f"got {morton_code_bits}."
            )
        self.kind = kind
        self.leaf_size = int(leaf_size)
        self.sah_bins = int(sah_bins)
        self.morton_code_bits = int(morton_code_bits)


class PackedBVH(StrictModule, NonTrainableState):
    """Level-ordered packed binary AABB hierarchy with fixed-size leaf payloads.

    Node 0 is the root and the nodes of depth `d` occupy
    `level_offsets[d]:level_offsets[d + 1]`, so every child lies in the level
    after its parent.  Internal nodes have `leaf_id == -1`; leaves have
    `left == right == -1` and list at most `leaf_size` item indices (padded with
    `-1`) in `leaf_items`.  Node bounds contain the stored item bounds.
    """

    bbox_min: Array
    bbox_max: Array
    left: Array
    right: Array
    leaf_id: Array
    leaf_items: Array
    leaf_node: Array
    item_bbox_min: Array
    item_bbox_max: Array
    leaf_size: int = eqx.field(static=True)
    max_depth: int = eqx.field(static=True)
    level_offsets: tuple[int, ...] = eqx.field(static=True)
    build_kind: BVHBuildKind = eqx.field(static=True)

    @property
    def node_count(self) -> int:
        return self.left.shape[0]

    @property
    def item_count(self) -> int:
        return self.item_bbox_min.shape[0]

    @property
    def dimension(self) -> int:
        return self.bbox_min.shape[1]


# Host construction.  Builders return per-level node lists in breadth-first
# order: item permutation `order` plus, for each level, the node ranges
# `[start, stop)` into `order` and the child node ids (`-1` at leaves).
_Levels = tuple[
    np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]
]


def _segment_positions(
    starts: np.ndarray, stops: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = stops - starts
    offsets = np.concatenate((np.zeros((1,), dtype=np.int64), np.cumsum(counts)[:-1]))
    segment = np.repeat(np.arange(counts.shape[0], dtype=np.int64), counts)
    positions = (
        starts[segment] + np.arange(segment.shape[0], dtype=np.int64) - offsets[segment]
    )
    return positions, segment, offsets


def _build_split_levels(
    item_count: int,
    leaf_size: int,
    split: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    /,
) -> _Levels:
    """Level-synchronous top-down build; `split` reorders segments in place."""
    order = np.arange(item_count, dtype=np.int64)
    level_start = np.zeros((1,), dtype=np.int64)
    level_stop = np.full((1,), item_count, dtype=np.int64)
    starts: list[np.ndarray] = []
    stops: list[np.ndarray] = []
    lefts: list[np.ndarray] = []
    rights: list[np.ndarray] = []
    node_count = 1
    while level_start.shape[0] > 0:
        divide = level_stop - level_start > leaf_size
        left = np.full(level_start.shape, -1, dtype=np.int64)
        right = np.full(level_start.shape, -1, dtype=np.int64)
        segment_start = level_start[divide]
        segment_stop = level_stop[divide]
        middle = (
            split(order, segment_start, segment_stop)
            if segment_start.shape[0] > 0
            else segment_start
        )
        children = node_count + np.arange(2 * segment_start.shape[0], dtype=np.int64)
        left[divide] = children[0::2]
        right[divide] = children[1::2]
        node_count += children.shape[0]
        starts.append(level_start)
        stops.append(level_stop)
        lefts.append(left)
        rights.append(right)
        level_start = np.stack((segment_start, middle), axis=1).reshape((-1,))
        level_stop = np.stack((middle, segment_stop), axis=1).reshape((-1,))
    return order, starts, stops, lefts, rights


def _median_split(lower: np.ndarray, upper: np.ndarray, centers: np.ndarray, /) -> Any:
    def split(order: Any, segment_start: Any, segment_stop: Any) -> Any:
        positions, segment, offsets = _segment_positions(segment_start, segment_stop)
        items = order[positions]
        box_min = np.minimum.reduceat(lower[items], offsets, axis=0)
        box_max = np.maximum.reduceat(upper[items], offsets, axis=0)
        axis = np.argmax(box_max - box_min, axis=1)
        key = centers[items, axis[segment]]
        order[positions] = items[np.lexsort((items, key, segment))]
        return segment_start + (segment_stop - segment_start) // 2

    return split


def _half_area(extent: np.ndarray, /) -> np.ndarray:
    """Half the boundary measure of boxes; comparisons only need proportionality."""
    dimension = extent.shape[-1]
    if dimension == 1:
        return extent[..., 0]
    area = np.zeros(extent.shape[:-1], dtype=extent.dtype)
    for first in range(dimension):
        for second in range(first + 1, dimension):
            area = area + extent[..., first] * extent[..., second]
    return area


def _sah_split(
    lower: np.ndarray, upper: np.ndarray, centers: np.ndarray, bins: int, /
) -> Any:
    def split(order: Any, segment_start: Any, segment_stop: Any) -> Any:
        positions, segment, offsets = _segment_positions(segment_start, segment_stop)
        items = order[positions]
        counts = segment_stop - segment_start
        segment_count = counts.shape[0]
        dimension = centers.shape[1]
        item_centers = centers[items]
        item_lower = lower[items]
        item_upper = upper[items]
        center_min = np.minimum.reduceat(item_centers, offsets, axis=0)
        center_extent = np.maximum.reduceat(item_centers, offsets, axis=0) - center_min
        best_cost = np.full((segment_count,), np.inf, dtype=np.float64)
        best_axis = np.zeros((segment_count,), dtype=np.int64)
        best_plane = np.zeros((segment_count,), dtype=np.int64)
        item_bins = np.empty((items.shape[0], dimension), dtype=np.int64)
        for axis in range(dimension):
            extent = center_extent[:, axis]
            scale = np.where(
                extent > 0.0, bins / np.where(extent > 0.0, extent, 1.0), 0.0
            )
            bin_index = np.clip(
                np.floor(
                    (item_centers[:, axis] - center_min[segment, axis]) * scale[segment]
                ).astype(np.int64),
                0,
                bins - 1,
            )
            item_bins[:, axis] = bin_index
            flat = segment * bins + bin_index
            bin_count = np.bincount(flat, minlength=segment_count * bins).reshape(
                (segment_count, bins)
            )
            bin_min = np.full((segment_count * bins, dimension), np.inf)
            bin_max = np.full((segment_count * bins, dimension), -np.inf)
            np.minimum.at(bin_min, flat, item_lower)
            np.maximum.at(bin_max, flat, item_upper)
            bin_min = bin_min.reshape((segment_count, bins, dimension))
            bin_max = bin_max.reshape((segment_count, bins, dimension))
            left_count = np.cumsum(bin_count, axis=1)[:, :-1]
            right_count = np.cumsum(bin_count[:, ::-1], axis=1)[:, ::-1][:, 1:]
            left_extent = (
                np.maximum.accumulate(bin_max, axis=1)[:, :-1]
                - np.minimum.accumulate(bin_min, axis=1)[:, :-1]
            )
            right_extent = (
                np.maximum.accumulate(bin_max[:, ::-1], axis=1)[:, ::-1][:, 1:]
                - np.minimum.accumulate(bin_min[:, ::-1], axis=1)[:, ::-1][:, 1:]
            )
            separable = (left_count > 0) & (right_count > 0)
            cost = np.where(
                separable,
                _half_area(np.where(separable[..., None], left_extent, 0.0)) * left_count
                + _half_area(np.where(separable[..., None], right_extent, 0.0))
                * right_count,
                np.inf,
            )
            plane = np.argmin(cost, axis=1)
            axis_cost = cost[np.arange(segment_count), plane]
            better = axis_cost < best_cost
            best_cost = np.where(better, axis_cost, best_cost)
            best_axis = np.where(better, axis, best_axis)
            best_plane = np.where(better, plane, best_plane)
        # Centers sharing one bin on every axis admit no separating plane; such
        # segments split at their current median position instead.
        separable = np.isfinite(best_cost)[segment]
        rank = np.arange(items.shape[0], dtype=np.int64) - offsets[segment]
        side = np.where(
            separable,
            item_bins[np.arange(items.shape[0]), best_axis[segment]]
            > best_plane[segment],
            rank >= counts[segment] // 2,
        )
        order[positions] = items[np.lexsort((items, side, segment))]
        left_count = np.bincount(
            segment, weights=(~side).astype(np.float64), minlength=segment_count
        ).astype(np.int64)
        return segment_start + left_count

    return split


def _bit_length(values: np.ndarray, /) -> np.ndarray:
    remaining = values.astype(np.uint64, copy=True)
    length = np.zeros(values.shape, dtype=np.int64)
    for shift in (32, 16, 8, 4, 2, 1):
        high = (remaining >> np.uint64(shift)) != 0
        length = length + np.where(high, shift, 0)
        remaining = np.where(high, remaining >> np.uint64(shift), remaining)
    return length + (remaining != 0)


def _morton_codes(centers: np.ndarray, code_bits: int, /) -> np.ndarray:
    dimension = centers.shape[1]
    depth = code_bits // dimension
    lower = np.min(centers, axis=0)
    extent = np.max(centers, axis=0) - lower
    normalized = (centers - lower) / np.where(extent > 0.0, extent, 1.0)
    resolution = np.float64(2.0) ** depth
    integer = np.floor(
        np.minimum(normalized * resolution, np.nextafter(resolution, 0.0))
    ).astype(np.uint64)
    if (
        meshcore_available()
        and dimension in (1, 2, 3)
        and depth >= 1
        and dimension * depth <= 63
    ):
        return morton_encode_u64(integer, depth)
    # Lazy import: the discretization package imports this module at load time.
    from .discretization.spatial._morton import morton_encode_integer

    return np.asarray(
        morton_encode_integer(jnp.asarray(integer, dtype=jnp.uint64), depth)
    )


def _build_morton_levels(
    lower: np.ndarray, upper: np.ndarray, leaf_size: int, code_bits: int, /
) -> _Levels:
    """Karras (2012) radix tree over sorted Morton codes, collapsed to leaves."""
    item_count, dimension = lower.shape
    if dimension > 3:
        raise ValueError("MORTON BVH construction supports dimensions 1, 2, and 3.")
    codes = _morton_codes(0.5 * (lower + upper), code_bits)
    order = np.lexsort((np.arange(item_count, dtype=np.int64), codes)).astype(np.int64)
    keys = codes[order]
    internal_count = item_count - 1
    # Radix-tree arrays have the fixed capacity 2N - 1: internal nodes first,
    # then one single-item leaf per sorted position.
    range_start = np.concatenate(
        (np.zeros((internal_count,), dtype=np.int64), np.arange(item_count))
    )
    range_stop = np.concatenate(
        (np.zeros((internal_count,), dtype=np.int64), np.arange(1, item_count + 1))
    )
    tree_left = np.full((2 * item_count - 1,), -1, dtype=np.int64)
    tree_right = np.full((2 * item_count - 1,), -1, dtype=np.int64)
    if internal_count > 0:
        node = np.arange(internal_count, dtype=np.int64)

        def common_prefix(other: np.ndarray) -> np.ndarray:
            inside = (other >= 0) & (other < item_count)
            safe = np.clip(other, 0, item_count - 1)
            difference = keys[node] ^ keys[safe]
            # Equal codes are disambiguated by their sorted position (Karras 2012).
            prefix = np.where(
                difference == 0,
                128 - _bit_length(node.astype(np.uint64) ^ safe.astype(np.uint64)),
                64 - _bit_length(difference),
            )
            return np.where(inside, prefix, -1)

        direction = np.where(common_prefix(node + 1) > common_prefix(node - 1), 1, -1)
        minimum_prefix = common_prefix(node - direction)
        bound = np.full((internal_count,), 2, dtype=np.int64)
        grow = common_prefix(node + bound * direction) > minimum_prefix
        while np.any(grow):
            bound = np.where(grow, 2 * bound, bound)
            grow = grow & (common_prefix(node + bound * direction) > minimum_prefix)
        length = np.zeros((internal_count,), dtype=np.int64)
        step = bound // 2
        while np.any(step >= 1):
            take = (step >= 1) & (
                common_prefix(node + (length + step) * direction) > minimum_prefix
            )
            length = np.where(take, length + step, length)
            step = step // 2
        other = node + length * direction
        node_prefix = common_prefix(other)
        split = np.zeros((internal_count,), dtype=np.int64)
        divisor = 2
        while True:
            step = (length + divisor - 1) // divisor
            take = common_prefix(node + (split + step) * direction) > node_prefix
            split = np.where(take, split + step, split)
            if np.all(step <= 1):
                break
            divisor *= 2
        gamma = node + split * direction + np.minimum(direction, 0)
        first = np.minimum(node, other)
        last = np.maximum(node, other)
        range_start[:internal_count] = first
        range_stop[:internal_count] = last + 1
        tree_left[:internal_count] = np.where(
            first == gamma, internal_count + gamma, gamma
        )
        tree_right[:internal_count] = np.where(
            last == gamma + 1, internal_count + gamma + 1, gamma + 1
        )
    starts: list[np.ndarray] = []
    stops: list[np.ndarray] = []
    lefts: list[np.ndarray] = []
    rights: list[np.ndarray] = []
    frontier = np.zeros((1,), dtype=np.int64)
    node_count = 1
    while frontier.shape[0] > 0:
        start = range_start[frontier]
        stop = range_stop[frontier]
        divide = stop - start > leaf_size
        left = np.full(frontier.shape, -1, dtype=np.int64)
        right = np.full(frontier.shape, -1, dtype=np.int64)
        children = node_count + np.arange(2 * np.count_nonzero(divide), dtype=np.int64)
        left[divide] = children[0::2]
        right[divide] = children[1::2]
        node_count += children.shape[0]
        starts.append(start)
        stops.append(stop)
        lefts.append(left)
        rights.append(right)
        frontier = np.stack(
            (tree_left[frontier[divide]], tree_right[frontier[divide]]), axis=1
        ).reshape((-1,))
    return order, starts, stops, lefts, rights


def _outward_cast(
    lower: np.ndarray, upper: np.ndarray, dtype: np.dtype, /
) -> tuple[np.ndarray, np.ndarray]:
    """Cast bounds to `dtype`, rounding outward so boxes stay conservative."""
    cast_lower = lower.astype(dtype)
    cast_upper = upper.astype(dtype)
    cast_lower = np.where(
        cast_lower.astype(np.float64) > lower,
        np.nextafter(cast_lower, dtype.type(-np.inf)),
        cast_lower,
    )
    cast_upper = np.where(
        cast_upper.astype(np.float64) < upper,
        np.nextafter(cast_upper, dtype.type(np.inf)),
        cast_upper,
    )
    return cast_lower, cast_upper


def _transfer_private_indices(values: np.ndarray, /) -> Array:
    """Stage private int32 BVH indices without shape-specific device casts."""
    private = values.astype(np.int32)
    private.setflags(write=False)
    return jax.device_put(private, may_alias=True)


def _pack(
    lower: np.ndarray,
    upper: np.ndarray,
    levels: _Levels,
    policy: BVHBuildPolicy,
    dtype: np.dtype,
    /,
) -> PackedBVH:
    order, starts, stops, lefts, rights = levels
    start = np.concatenate(starts)
    stop = np.concatenate(stops)
    left = np.concatenate(lefts)
    right = np.concatenate(rights)
    level_offsets = tuple(
        int(value)
        for value in np.concatenate(
            ((0,), np.cumsum([level.shape[0] for level in starts]))
        )
    )
    leaf_node = np.flatnonzero(left < 0)
    leaf_id = np.full(left.shape, -1, dtype=np.int64)
    leaf_id[leaf_node] = np.arange(leaf_node.shape[0])
    slots = start[leaf_node, None] + np.arange(policy.leaf_size)[None, :]
    leaf_items = np.where(
        slots < stop[leaf_node, None],
        order[np.minimum(slots, order.shape[0] - 1)],
        -1,
    )
    item_lower, item_upper = _outward_cast(lower, upper, dtype)
    # Every node covers one contiguous range of `order`; the trailing sentinel
    # row keeps `reduceat` indices in range for ranges that end at the last item.
    boundaries = np.stack((start, stop), axis=1).reshape((-1,))
    sorted_lower = np.concatenate((item_lower[order], item_lower[order[:1]]))
    sorted_upper = np.concatenate((item_upper[order], item_upper[order[:1]]))
    node_lower = np.minimum.reduceat(sorted_lower, boundaries, axis=0)[0::2]
    node_upper = np.maximum.reduceat(sorted_upper, boundaries, axis=0)[0::2]
    return PackedBVH(
        bbox_min=jnp.asarray(node_lower, dtype=dtype),
        bbox_max=jnp.asarray(node_upper, dtype=dtype),
        left=_transfer_private_indices(left),
        right=_transfer_private_indices(right),
        leaf_id=_transfer_private_indices(leaf_id),
        leaf_items=_transfer_private_indices(leaf_items),
        leaf_node=_transfer_private_indices(leaf_node),
        item_bbox_min=jnp.asarray(item_lower, dtype=dtype),
        item_bbox_max=jnp.asarray(item_upper, dtype=dtype),
        leaf_size=policy.leaf_size,
        max_depth=len(starts) - 1,
        level_offsets=level_offsets,
        build_kind=policy.kind,
    )


def prepare_bvh(
    item_bbox_min: ArrayLike,
    item_bbox_max: ArrayLike,
    /,
    *,
    policy: BVHBuildPolicy = BVHBuildPolicy(),
    dtype: DTypeLike = jnp.float32,
) -> PackedBVH:
    """Build a level-ordered packed BVH over item bounding boxes (host NumPy).

    Bounds narrower than float64 are rounded outward, so stored boxes contain the
    supplied ones.  Point sets use `prepare_bvh(points, points, ...)`.
    """
    if not isinstance(policy, BVHBuildPolicy):
        raise TypeError("policy must be a BVHBuildPolicy.")
    storage = np.dtype(dtype)
    if not np.issubdtype(storage, np.floating):
        raise TypeError("dtype must be a floating dtype.")
    lower = np.asarray(item_bbox_min, dtype=np.float64)
    upper = np.asarray(item_bbox_max, dtype=np.float64)
    if lower.ndim != 2 or upper.shape != lower.shape or lower.shape[1] == 0:
        raise ValueError(
            "item_bbox_min/max must share shape (item_count, dimension > 0)."
        )
    if lower.shape[0] == 0:
        raise ValueError("cannot build a BVH over an empty item set.")
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        raise ValueError("item bounds must be finite.")
    if np.any(lower > upper):
        raise ValueError("every item_bbox_min component must be <= item_bbox_max.")
    centers = 0.5 * (lower + upper)
    item_count = lower.shape[0]
    if meshcore_available():
        return _pack(lower, upper, _native_levels(lower, upper, policy), policy, storage)
    match policy.kind:
        case BVHBuildKind.MEDIAN:
            levels = _build_split_levels(
                item_count, policy.leaf_size, _median_split(lower, upper, centers)
            )
        case BVHBuildKind.SAH:
            levels = _build_split_levels(
                item_count,
                policy.leaf_size,
                _sah_split(lower, upper, centers, policy.sah_bins),
            )
        case BVHBuildKind.MORTON:
            levels = _build_morton_levels(
                lower, upper, policy.leaf_size, policy.morton_code_bits
            )
        case _:
            raise ValueError(f"Unsupported BVH build kind {policy.kind!r}.")
    return _pack(lower, upper, levels, policy, storage)


def _native_levels(
    lower: np.ndarray, upper: np.ndarray, policy: BVHBuildPolicy, /
) -> _Levels:
    """The topology of the host builders, built by ``phx_mc_bvh_build``."""
    codes = None
    match policy.kind:
        case BVHBuildKind.MEDIAN:
            kind = BVH_BUILD_MEDIAN
        case BVHBuildKind.SAH:
            kind = BVH_BUILD_SAH
        case BVHBuildKind.MORTON:
            if lower.shape[1] > 3:
                raise ValueError(
                    "MORTON BVH construction supports dimensions 1, 2, and 3."
                )
            kind = BVH_BUILD_MORTON
            codes = _morton_codes(0.5 * (lower + upper), policy.morton_code_bits)
        case _:
            raise ValueError(f"Unsupported BVH build kind {policy.kind!r}.")
    order, start, stop, left, right, offsets = bvh_build(
        kind, lower, upper, codes, policy.leaf_size, policy.sah_bins
    )
    bounds = offsets.tolist()
    levels = [slice(first, last) for first, last in zip(bounds, bounds[1:], strict=False)]
    return (
        order,
        [start[level] for level in levels],
        [stop[level] for level in levels],
        [left[level] for level in levels],
        [right[level] for level in levels],
    )


class _MedianBVHLayout(StrictModule):
    """Depth-sized integer metadata for capacity-fixed MEDIAN topology."""

    item_capacity: int = eqx.field(static=True)
    leaf_size: int = eqx.field(static=True)
    level_node_counts: tuple[int, ...] = eqx.field(static=True)
    leaf_count: int = eqx.field(static=True)
    level_offsets: tuple[int, ...] = eqx.field(static=True)
    max_depth: int = eqx.field(static=True)

    def __init__(self, item_capacity: int, leaf_size: int) -> None:
        for name, value in (("item_capacity", item_capacity), ("leaf_size", leaf_size)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be positive.")
        if item_capacity > np.iinfo(np.int32).max:
            raise ValueError("item_capacity exceeds int32 indexing.")

        sizes = {item_capacity: 1}
        level_counts: list[int] = []
        offsets = [0]
        leaf_count = 0
        # Each level has at most two distinct segment sizes. Multiplicities,
        # rather than individual nodes/items, keep host preparation O(depth).
        while sizes:
            count = sum(sizes.values())
            level_counts.append(count)
            offsets.append(offsets[-1] + count)
            children: dict[int, int] = {}
            for size, multiplicity in sizes.items():
                if size <= leaf_size:
                    leaf_count += multiplicity
                else:
                    lower_size = size // 2
                    upper_size = size - lower_size
                    children[lower_size] = children.get(lower_size, 0) + multiplicity
                    children[upper_size] = children.get(upper_size, 0) + multiplicity
            sizes = children
        if offsets[-1] > np.iinfo(np.int32).max:
            raise ValueError("node count exceeds int32 indexing.")
        self.item_capacity = item_capacity
        self.leaf_size = leaf_size
        self.level_node_counts = tuple(level_counts)
        self.level_offsets = tuple(offsets)
        self.max_depth = len(level_counts) - 1
        self.leaf_count = leaf_count


def _median_bvh_topology(
    layout: _MedianBVHLayout, /
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Construct breadth-first child and leaf indices entirely on device."""
    node_count = layout.level_offsets[-1]
    starts = jnp.zeros((node_count,), dtype=jnp.int32)
    stops = jnp.zeros((node_count,), dtype=jnp.int32).at[0].set(layout.item_capacity)
    left = jnp.full((node_count,), -1, dtype=jnp.int32)
    right = jnp.full((node_count,), -1, dtype=jnp.int32)
    for level in range(layout.max_depth):
        first = layout.level_offsets[level]
        last = layout.level_offsets[level + 1]
        node_starts = starts[first:last]
        node_stops = stops[first:last]
        dividing = node_stops - node_starts > layout.leaf_size
        child_rank = jnp.cumsum(dividing, dtype=jnp.int32) - 1
        left_child = last + 2 * child_rank
        right_child = left_child + 1
        left = left.at[first:last].set(jnp.where(dividing, left_child, -1))
        right = right.at[first:last].set(jnp.where(dividing, right_child, -1))
        middle = node_starts + (node_stops - node_starts) // 2
        # Nondividing nodes have no children; out-of-range scatter indices are
        # explicitly dropped, including levels with both leaves and internals.
        left_slot = jnp.where(dividing, left_child, node_count)
        right_slot = jnp.where(dividing, right_child, node_count)
        starts = starts.at[left_slot].set(node_starts, mode="drop")
        stops = stops.at[left_slot].set(middle, mode="drop")
        starts = starts.at[right_slot].set(middle, mode="drop")
        stops = stops.at[right_slot].set(node_stops, mode="drop")
    leaf_node = jnp.nonzero(left < 0, size=layout.leaf_count)[0].astype(jnp.int32)
    leaf_id = (
        jnp.full((node_count,), -1, dtype=jnp.int32)
        .at[leaf_node]
        .set(jnp.arange(layout.leaf_count, dtype=jnp.int32))
    )
    return left, right, leaf_id, leaf_node, starts[leaf_node], stops[leaf_node]


def _build_median_bvh(
    layout: _MedianBVHLayout,
    item_bbox_min: Array,
    item_bbox_max: Array,
    /,
    *,
    active_mask: Array | None = None,
) -> PackedBVH:
    """Device MEDIAN build; masked trees are private to point-query consumers.

    Host MEDIAN computes extents and centers in float64. Use that same decision
    precision under x64, without changing the input/storage dtype. A single
    segmented sort per dividing level preserves completed ranges.
    """
    lower = jax.lax.stop_gradient(item_bbox_min)
    upper = jax.lax.stop_gradient(item_bbox_max)
    if lower.shape != upper.shape or lower.shape[0] != layout.item_capacity:
        raise ValueError("item bounds must match layout capacity and each other.")
    if lower.ndim != 2 or lower.shape[1] < 1:
        raise ValueError("item bounds must have shape (capacity, dimension > 0).")
    if lower.dtype != upper.dtype or not jnp.issubdtype(lower.dtype, jnp.floating):
        raise TypeError("item bounds must have the same floating dtype.")
    active = jnp.all(jnp.isfinite(lower) & jnp.isfinite(upper) & (lower <= upper), axis=1)
    if active_mask is not None:
        if active_mask.shape != (layout.item_capacity,):
            raise ValueError("active_mask must match layout capacity.")
        active &= active_mask
    decision_lower = lower.astype(jnp.float64 if x64_enabled() else lower.dtype)
    decision_upper = upper.astype(decision_lower.dtype)
    centers = (decision_lower + decision_upper) * jnp.asarray(
        0.5, dtype=decision_lower.dtype
    )
    positions = jnp.arange(layout.item_capacity, dtype=jnp.int32)
    order = positions
    starts = jnp.zeros((layout.item_capacity,), dtype=jnp.int32)
    stops = jnp.full((layout.item_capacity,), layout.item_capacity, dtype=jnp.int32)
    for _ in range(layout.max_depth):
        dividing = stops - starts > layout.leaf_size
        # Completed positions have singleton segment IDs and cannot move.
        segment_ids = jnp.where(dividing, starts, positions)
        admitted = active[order, None]
        lower_bounds = jax.ops.segment_min(
            jnp.where(admitted, decision_lower[order], jnp.inf),
            segment_ids,
            num_segments=layout.item_capacity,
            indices_are_sorted=True,
        )
        upper_bounds = jax.ops.segment_max(
            jnp.where(admitted, decision_upper[order], -jnp.inf),
            segment_ids,
            num_segments=layout.item_capacity,
            indices_are_sorted=True,
        )
        axes = jnp.argmax(upper_bounds - lower_bounds, axis=1).astype(jnp.int32)[
            segment_ids
        ]
        key = centers[order, axes]
        _, _, _, order = jax.lax.sort(
            (
                segment_ids,
                jnp.where(active[order], key, jnp.inf),
                order,
                order,
            ),
            num_keys=3,
        )
        middle = starts + (stops - starts) // 2
        goes_left = positions < middle
        starts = jnp.where(dividing & ~goes_left, middle, starts)
        stops = jnp.where(dividing & goes_left, middle, stops)
    left, right, leaf_id, leaf_node, leaf_starts, leaf_stops = _median_bvh_topology(
        layout
    )
    slots = leaf_starts[:, None] + jnp.arange(layout.leaf_size, dtype=jnp.int32)[None, :]
    items = order[jnp.minimum(slots, layout.item_capacity - 1)]
    valid = (slots < leaf_stops[:, None]) & active[items]
    # Sorting the Boolean occupancy compacts each leaf, including unsplit roots.
    _, items = jax.lax.sort(
        (~valid, jnp.where(valid, items, -1)), dimension=1, num_keys=1
    )
    node_shape = (layout.level_offsets[-1], lower.shape[1])
    tree = PackedBVH(
        bbox_min=jnp.zeros(node_shape, dtype=lower.dtype),
        bbox_max=jnp.zeros(node_shape, dtype=lower.dtype),
        left=left,
        right=right,
        leaf_id=leaf_id,
        leaf_items=items,
        leaf_node=leaf_node,
        item_bbox_min=lower,
        item_bbox_max=upper,
        leaf_size=layout.leaf_size,
        max_depth=layout.max_depth,
        level_offsets=layout.level_offsets,
        build_kind=BVHBuildKind.MEDIAN,
    )
    return eqx.tree_at(
        lambda value: (value.bbox_min, value.bbox_max),
        tree,
        (
            reduce_packed_bvh_nodes(tree, lower, reduction="min"),
            reduce_packed_bvh_nodes(tree, upper, reduction="max"),
        ),
    )


def reduce_packed_bvh_nodes(
    bvh: PackedBVH,
    item_values: ArrayLike,
    /,
    *,
    reduction: Literal["sum", "min", "max"],
) -> Array:
    """Reduce floating item values over every node subtree, one level at a time.

    Returns shape `(node_count, *item_values.shape[1:])`.  The level sweep is
    differentiable with respect to `item_values`.
    """
    if not isinstance(bvh, PackedBVH):
        raise TypeError("bvh must be a PackedBVH.")
    values = jnp.asarray(item_values)
    if values.ndim < 1 or values.shape[0] != bvh.item_count:
        raise ValueError(f"item_values must have leading dimension {bvh.item_count}.")
    if not jnp.issubdtype(values.dtype, jnp.floating):
        raise TypeError("item_values must be floating.")
    match reduction:
        case "sum":
            identity = jnp.asarray(0.0, dtype=values.dtype)
            combine = jnp.add
        case "min":
            identity = jnp.asarray(jnp.inf, dtype=values.dtype)
            combine = jnp.minimum
        case "max":
            identity = jnp.asarray(-jnp.inf, dtype=values.dtype)
            combine = jnp.maximum
        case _:
            raise ValueError(f"Unsupported BVH node reduction {reduction!r}.")
    trailing = (1,) * (values.ndim - 1)
    valid = bvh.leaf_items >= 0
    gathered = values[jnp.maximum(bvh.leaf_items, 0)]
    masked = jnp.where(valid.reshape(valid.shape + trailing), gathered, identity)
    # Slots combine left to right so every execution mode rounds sums alike.
    leaf_values = masked[:, 0]
    for slot in range(1, masked.shape[1]):
        leaf_values = combine(leaf_values, masked[:, slot])
    nodes = jnp.full((bvh.node_count,) + values.shape[1:], identity, dtype=values.dtype)
    nodes = nodes.at[bvh.leaf_node].set(leaf_values)
    # Children occupy the level after their parent, so one vectorized update per
    # level (deepest first) finalizes every internal node.
    for level in range(bvh.max_depth - 1, -1, -1):
        start = bvh.level_offsets[level]
        stop = bvh.level_offsets[level + 1]
        left = bvh.left[start:stop]
        internal = (left >= 0).reshape((stop - start,) + trailing)
        combined = combine(
            nodes[jnp.maximum(left, 0)], nodes[jnp.maximum(bvh.right[start:stop], 0)]
        )
        nodes = nodes.at[start:stop].set(jnp.where(internal, combined, nodes[start:stop]))
    return nodes


def _validate_host_refit_bounds(
    item_bbox_min: ArrayLike,
    item_bbox_max: ArrayLike,
    expected: tuple[int, ...],
    /,
) -> None:
    """Validate host-resident refit bounds without synchronizing device arrays."""
    lower = np.asarray(item_bbox_min)
    upper = np.asarray(item_bbox_max)
    if (
        lower.dtype == np.bool_
        or upper.dtype == np.bool_
        or np.issubdtype(lower.dtype, np.complexfloating)
        or np.issubdtype(upper.dtype, np.complexfloating)
    ):
        raise TypeError("item_bbox_min/max must contain real numeric values.")
    lower_f = lower.astype(np.float64, copy=False)
    upper_f = upper.astype(np.float64, copy=False)
    if lower_f.shape != expected or upper_f.shape != expected:
        raise ValueError(f"item_bbox_min/max must have shape {expected}.")
    if not (np.all(np.isfinite(lower_f)) and np.all(np.isfinite(upper_f))):
        raise ValueError("item bounds must be finite.")
    if np.any(lower_f > upper_f):
        raise ValueError("every item_bbox_min component must be <= item_bbox_max.")


def _outward_cast_jax(
    lower: Array, upper: Array, target_dtype: jnp.dtype, /
) -> tuple[Array, Array]:
    """Cast device bounds to ``target_dtype``, rounding outward while preserving JVP."""
    cast_lower = lower.astype(target_dtype)
    cast_upper = upper.astype(target_dtype)
    zero = jnp.asarray(0.0, dtype=target_dtype)
    if lower.dtype.itemsize > target_dtype.itemsize:
        neg_inf = jnp.asarray(-jnp.inf, dtype=target_dtype)
        too_high = jnp.isfinite(lower) & (cast_lower.astype(lower.dtype) > lower)
        step_down = jnp.nextafter(cast_lower, neg_inf) - cast_lower
        cast_lower = cast_lower + jax.lax.stop_gradient(
            jnp.where(too_high, step_down, zero)
        )
    if upper.dtype.itemsize > target_dtype.itemsize:
        pos_inf = jnp.asarray(jnp.inf, dtype=target_dtype)
        too_low = jnp.isfinite(upper) & (cast_upper.astype(upper.dtype) < upper)
        step_up = jnp.nextafter(cast_upper, pos_inf) - cast_upper
        cast_upper = cast_upper + jax.lax.stop_gradient(jnp.where(too_low, step_up, zero))
    valid = jnp.isfinite(lower) & jnp.isfinite(upper) & (lower <= upper)
    nan = jnp.asarray(jnp.nan, dtype=target_dtype)
    return jnp.where(valid, cast_lower, nan), jnp.where(valid, cast_upper, nan)


def refit_packed_bvh_bounds(
    bvh: PackedBVH,
    item_bbox_min: ArrayLike,
    item_bbox_max: ArrayLike,
    /,
) -> PackedBVH:
    """Refit fixed BVH topology to differentiable current item bounds.

    Bounds narrower than the input floating dtype are rounded outward so stored
    boxes remain conservative enclosures matching :func:`prepare_bvh`.
    """
    if not isinstance(bvh, PackedBVH):
        raise TypeError("bvh must be a PackedBVH.")
    expected = bvh.item_bbox_min.shape
    if not isinstance(item_bbox_min, jax.Array) and not isinstance(
        item_bbox_max, jax.Array
    ):
        _validate_host_refit_bounds(item_bbox_min, item_bbox_max, expected)
    raw_min = jnp.asarray(item_bbox_min)
    raw_max = jnp.asarray(item_bbox_max)
    if (
        raw_min.dtype == jnp.bool_
        or raw_max.dtype == jnp.bool_
        or jnp.issubdtype(raw_min.dtype, jnp.complexfloating)
        or jnp.issubdtype(raw_max.dtype, jnp.complexfloating)
    ):
        raise TypeError("item_bbox_min/max must contain real numeric values.")
    if raw_min.shape != expected or raw_max.shape != expected:
        raise ValueError(f"item_bbox_min/max must have shape {expected}.")
    target_dtype = bvh.bbox_min.dtype
    default_float = jnp.dtype(jnp.float64 if x64_enabled() else target_dtype)
    if not jnp.issubdtype(raw_min.dtype, jnp.floating):
        raw_min = raw_min.astype(default_float)
    if not jnp.issubdtype(raw_max.dtype, jnp.floating):
        raw_max = raw_max.astype(default_float)
    if raw_min.dtype != raw_max.dtype:
        common = jnp.result_type(raw_min.dtype, raw_max.dtype)
        raw_min = raw_min.astype(common)
        raw_max = raw_max.astype(common)
    item_min, item_max = _outward_cast_jax(raw_min, raw_max, target_dtype)
    return eqx.tree_at(
        lambda tree: (
            tree.bbox_min,
            tree.bbox_max,
            tree.item_bbox_min,
            tree.item_bbox_max,
        ),
        bvh,
        (
            reduce_packed_bvh_nodes(bvh, item_min, reduction="min"),
            reduce_packed_bvh_nodes(bvh, item_max, reduction="max"),
            item_min,
            item_max,
        ),
    )


def aabb_dist2(p: Array, bmin: Array, bmax: Array, /) -> Array:
    """Squared point-box distance in the fixed schedule of the native kernels.

    Squares are rounded on their own and summed left to right over the axes, so
    every execution mode rounds alike; the computed bound never exceeds the
    computed squared distance of a point inside the box, ties included.
    """
    z = jnp.asarray(0.0, dtype=p.dtype)
    d = jnp.maximum(z, jnp.maximum(bmin - p, p - bmax))
    return ordered_sum(product(d, d))


def beam_select_nodes(
    points: Array,
    /,
    *,
    bvh: PackedBVH,
    beam_width: int,
    steps: int,
) -> Array:
    """Beam traverse BVH by AABB lower bounds. Returns node ids with shape (N, B)."""
    if beam_width <= 0:
        raise ValueError(f"beam_width must be positive, got {beam_width}.")
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}.")

    pts = jnp.asarray(points, dtype=bvh.bbox_min.dtype)
    if pts.ndim == 1:
        pts = pts.reshape((1, -1))
    if pts.ndim != 2:
        raise ValueError("points must have shape (N, dim) or (dim,).")

    B = int(beam_width)
    inf = jnp.asarray(jnp.inf, dtype=pts.dtype)

    bbox_min = bvh.bbox_min
    bbox_max = bvh.bbox_max
    left = bvh.left
    right = bvh.right
    leaf_id = bvh.leaf_id

    nodes = jnp.full((pts.shape[0], B), jnp.int32(-1))
    nodes = nodes.at[:, 0].set(jnp.int32(0))

    def _step(_: Any, nodes: Any) -> Any:
        valid = nodes >= 0
        safe = jnp.where(valid, nodes, jnp.int32(0))
        is_leaf = valid & (leaf_id[safe] >= 0)

        lch = jnp.where(valid, left[safe], jnp.int32(-1))
        rch = jnp.where(valid, right[safe], jnp.int32(-1))

        cand0 = jnp.where(is_leaf, safe, lch)
        cand1 = jnp.where(is_leaf, jnp.int32(-1), rch)
        cand_nodes = jnp.concatenate([cand0, cand1], axis=1)  # (N, 2B)

        cand_safe = jnp.where(cand_nodes >= 0, cand_nodes, jnp.int32(0))
        bmin = bbox_min[cand_safe]
        bmax = bbox_max[cand_safe]
        d2 = aabb_dist2(pts[:, None, :], bmin, bmax)
        d2 = jnp.where(cand_nodes >= 0, d2, inf)

        _, idx = jax.lax.top_k(-d2, B)
        return jnp.take_along_axis(cand_nodes, idx, axis=1)

    nodes = jax.lax.fori_loop(0, int(steps), _step, nodes)
    return nodes


def beam_select_leaf_items(
    points: Array,
    /,
    *,
    bvh: PackedBVH,
    beam_width: int,
    steps: int,
) -> tuple[Array, Array]:
    """Return candidate leaf items (and validity mask) using beam BVH traversal."""
    pts = jnp.asarray(points, dtype=bvh.bbox_min.dtype)
    is_single = pts.ndim == 1
    if is_single:
        pts = pts.reshape((1, -1))
    if pts.ndim != 2:
        raise ValueError("points must have shape (N, dim) or (dim,).")

    nodes = beam_select_nodes(pts, bvh=bvh, beam_width=beam_width, steps=steps)

    safe_nodes = jnp.where(nodes >= 0, nodes, jnp.int32(0))
    lids = bvh.leaf_id[safe_nodes]
    valid_leaf = (nodes >= 0) & (lids >= 0)
    safe_lids = jnp.where(valid_leaf, lids, jnp.int32(0))

    items = bvh.leaf_items[safe_lids]  # (N, B, leaf_size)
    items = jnp.where(valid_leaf[..., None], items, jnp.int32(-1))
    items = items.reshape((pts.shape[0], int(beam_width * bvh.leaf_size)))

    valid = items >= 0
    safe_items = jnp.where(valid, items, jnp.int32(0))
    if is_single:
        return safe_items.reshape((-1,)), valid.reshape((-1,))
    return safe_items, valid


def _bounded_leaf_candidates(
    overlaps: Any,
    bvh: PackedBVH,
    maximum_candidates: int,
    /,
    *,
    item_overlaps: Any = None,
) -> tuple[Array, Array, Array]:
    capacity = int(maximum_candidates)
    if capacity <= 0:
        raise ValueError("maximum_candidates must be positive.")
    node_count = bvh.left.shape[0]
    stack_capacity = min(node_count, max(1, int(bvh.max_depth) + 2))
    stack = jnp.full((stack_capacity,), -1, dtype=jnp.int32).at[0].set(0)
    candidates = jnp.full((capacity,), -1, dtype=jnp.int32)

    def visit_leaf(leaf_items: Any, state: Any) -> Any:
        values, count = state

        def append_item(slot: Any, carry: Any) -> Any:
            current, current_count = carry
            item = leaf_items[slot]
            item_valid = item >= 0
            if item_overlaps is not None:
                safe = jnp.maximum(item, 0)
                item_valid = item_valid & item_overlaps(
                    bvh.item_bbox_min[safe], bvh.item_bbox_max[safe]
                )
            has_space = current_count < capacity
            target = jnp.minimum(current_count, capacity - 1)
            current = current.at[target].set(
                jnp.where(item_valid & has_space, item, current[target])
            )
            return current, current_count + item_valid.astype(jnp.int32)

        return jax.lax.fori_loop(
            0,
            bvh.leaf_size,
            append_item,
            (values, count),
        )

    def continue_traversal(state: Any) -> Any:
        _, top, _, _, visits, stack_overflow = state
        return (top > 0) & (visits < node_count) & ~stack_overflow

    def traverse(state: Any) -> Any:
        current_stack, top, values, count, visits, stack_overflow = state
        popped_top = top - 1
        node = current_stack[popped_top]
        hit = overlaps(
            bvh.bbox_min[node],
            bvh.bbox_max[node],
        )
        leaf = hit & (bvh.leaf_id[node] >= 0)
        internal = hit & ~leaf
        leaf_index = jnp.maximum(bvh.leaf_id[node], 0)
        # Arithmetic selection: a batched lax.cond would broadcast every
        # closed-over tree array to the query lane count.
        visited_values, visited_count = visit_leaf(
            bvh.leaf_items[leaf_index], (values, count)
        )
        values = jnp.where(leaf, visited_values, values)
        count = jnp.where(leaf, visited_count, count)
        can_push = popped_top + 1 < stack_capacity
        push = internal & can_push
        stack_overflow = stack_overflow | (internal & ~can_push)
        left = jnp.maximum(bvh.left[node], 0)
        right = jnp.maximum(bvh.right[node], 0)
        current_stack = current_stack.at[popped_top].set(
            jnp.where(push, left, current_stack[popped_top])
        )
        second_slot = jnp.minimum(popped_top + 1, stack_capacity - 1)
        current_stack = current_stack.at[second_slot].set(
            jnp.where(push, right, current_stack[second_slot])
        )
        next_top = jnp.where(push, popped_top + 2, popped_top)
        return (
            current_stack,
            next_top,
            values,
            count,
            visits + 1,
            stack_overflow,
        )

    _, top, candidates, count, _, stack_overflow = jax.lax.while_loop(
        continue_traversal,
        traverse,
        (
            stack,
            jnp.asarray(1, dtype=jnp.int32),
            candidates,
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(False),
        ),
    )
    retained = jnp.minimum(count, capacity)
    valid = jnp.arange(capacity, dtype=jnp.int32) < retained
    complete = (count <= capacity) & ~stack_overflow & (top == 0)
    return jnp.maximum(candidates, 0), valid, complete


def _map_bounded_queries(query: Any, arguments: Any, query_batch_capacity: int, /) -> Any:
    count = arguments[0].shape[0]
    capacity = int(query_batch_capacity)
    if capacity <= 0:
        raise ValueError("query_batch_capacity must be positive.")
    if count <= capacity:
        return jax.vmap(query)(*arguments)
    chunk_count = (count + capacity - 1) // capacity
    padded_count = chunk_count * capacity
    padding = padded_count - count
    padded = tuple(
        jnp.concatenate(
            (
                value,
                jnp.broadcast_to(value[-1], (padding,) + value.shape[1:]),
            ),
            axis=0,
        ).reshape((chunk_count, capacity) + value.shape[1:])
        for value in arguments
    )
    mapped = jax.lax.map(lambda chunk: jax.vmap(query)(*chunk), padded)
    return jax.tree.map(
        lambda value: value.reshape((padded_count,) + value.shape[2:])[:count],
        mapped,
    )


def point_select_leaf_items(
    points: ArrayLike,
    /,
    *,
    bvh: PackedBVH,
    maximum_candidates: int,
    tolerance: ArrayLike = 0.0,
    query_batch_capacity: int = 64,
) -> tuple[Array, Array, Array]:
    """Return the bounded items whose own boxes contain each point.

    Hit leaves are traversed through node boxes and each leaf item is kept only
    when its stored item box, padded by `tolerance`, contains the point, so the
    candidate count is the local box overlap rather than whole leaf payloads.
    Callers must store item boxes that enclose each whole item (for curved cells,
    a certified bound of the mapped cell rather than its coordinate nodes);
    an item whose box misses a point it contains is never returned.
    """
    values = jnp.asarray(points, dtype=bvh.bbox_min.dtype)
    single = values.ndim == 1
    if single:
        values = values[None, :]
    if values.ndim != 2 or values.shape[-1] != bvh.bbox_min.shape[-1]:
        raise ValueError("points must have shape (queries, dimension) or (dimension,).")
    padding = jnp.asarray(tolerance, dtype=values.dtype)
    if padding.shape != ():
        raise ValueError("tolerance must be a scalar.")
    if isinstance(tolerance, (int, float)) and tolerance < 0.0:
        raise ValueError("tolerance must be non-negative.")

    def query(point: Any) -> Any:
        def contains(lower: Any, upper: Any) -> Any:
            return jnp.all((point >= lower - padding) & (point <= upper + padding))

        return _bounded_leaf_candidates(
            contains, bvh, maximum_candidates, item_overlaps=contains
        )

    if single:
        return query(values[0])
    return _map_bounded_queries(
        query,
        (values,),
        query_batch_capacity,
    )


def ray_select_leaf_items(
    origins: ArrayLike,
    directions: ArrayLike,
    /,
    *,
    bvh: PackedBVH,
    maximum_candidates: int,
    minimum_parameter: ArrayLike = 0.0,
    maximum_parameter: ArrayLike = jnp.inf,
    query_batch_capacity: int = 64,
) -> tuple[Array, Array, Array]:
    """Return bounded leaf candidates intersected by each ray."""
    ray_origins = jnp.asarray(origins, dtype=bvh.bbox_min.dtype)
    ray_directions = jnp.asarray(directions, dtype=ray_origins.dtype)
    single = ray_origins.ndim == 1
    if single:
        ray_origins = ray_origins[None, :]
        ray_directions = ray_directions[None, :]
    if (
        ray_origins.ndim != 2
        or ray_origins.shape != ray_directions.shape
        or ray_origins.shape[-1] != bvh.bbox_min.shape[-1]
    ):
        raise ValueError(
            "origins and directions must share shape (rays, dimension) or (dimension,)."
        )
    parameter_shape = (ray_origins.shape[0],)
    lower_parameter = jnp.broadcast_to(
        jnp.asarray(minimum_parameter, dtype=ray_origins.dtype),
        parameter_shape,
    )
    upper_parameter = jnp.broadcast_to(
        jnp.asarray(maximum_parameter, dtype=ray_origins.dtype),
        parameter_shape,
    )

    def query(
        origin: Any, direction: Any, parameter_lower: Any, parameter_upper: Any
    ) -> Any:
        def overlaps(lower: Any, upper: Any) -> Any:
            parallel = jnp.abs(direction) <= jnp.finfo(direction.dtype).tiny
            outside = parallel & ((origin < lower) | (origin > upper))
            inverse = jnp.where(parallel, 1.0, 1.0 / direction)
            first = (lower - origin) * inverse
            second = (upper - origin) * inverse
            axis_lower = jnp.where(parallel, -jnp.inf, jnp.minimum(first, second))
            axis_upper = jnp.where(parallel, jnp.inf, jnp.maximum(first, second))
            entry = jnp.maximum(jnp.max(axis_lower), parameter_lower)
            exit = jnp.minimum(jnp.min(axis_upper), parameter_upper)
            return ~jnp.any(outside) & (entry <= exit)

        return _bounded_leaf_candidates(overlaps, bvh, maximum_candidates)

    if single:
        return query(
            ray_origins[0],
            ray_directions[0],
            lower_parameter[0],
            upper_parameter[0],
        )
    return _map_bounded_queries(
        query,
        (
            ray_origins,
            ray_directions,
            lower_parameter,
            upper_parameter,
        ),
        query_batch_capacity,
    )


class BVHNearestResult(StrictModule):
    """Exact nearest items per query ordered by (squared distance, item index).

    `items` is `-1` and `distance_squared` is infinite where fewer than `k`
    items have a finite distance.
    """

    items: Array
    distance_squared: Array


def _item_box_distance(bvh: PackedBVH, /) -> Any:
    def distance(point: Array, items: Array) -> Array:
        return aabb_dist2(point, bvh.item_bbox_min[items], bvh.item_bbox_max[items])

    return distance


def _nearest_items_one(
    bvh: PackedBVH,
    point: Array,
    k: int,
    distance: Callable[[Array, Array], Array],
    /,
    *,
    item_filter: Callable[[Array], Array] | None = None,
    stable_ids: Array | None = None,
    node_empty: Array | None = None,
    node_min_id: Array | None = None,
    node_distance: Callable[[Array, Array], Array] | None = None,
    maximum_distance: Array | None = None,
    stop_selection_gradient: bool = False,
    runnable: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    # Batched lax.cond converts to a select that broadcasts every closed-over
    # operand (the whole tree, points, and IDs) to the lane count. The traversal
    # therefore selects branch results arithmetically, and admission filters
    # only the visited leaf items.
    if stop_selection_gradient:
        point = jax.lax.stop_gradient(point)
    infinity = jnp.asarray(jnp.inf, dtype=point.dtype)
    identifiers = (
        jnp.arange(bvh.item_count, dtype=jnp.int32) if stable_ids is None else stable_ids
    )
    empty = (
        jnp.zeros((bvh.node_count,), dtype=jnp.bool_)
        if node_empty is None
        else node_empty
    )
    limit = infinity if maximum_distance is None else maximum_distance

    def bound(node: Array) -> Array:
        if node_distance is None:
            return aabb_dist2(point, bvh.bbox_min[node], bvh.bbox_max[node])
        return node_distance(point, node)

    # Depth-first order keeps at most one pending sibling per depth.
    stack = jnp.zeros((bvh.max_depth + 2,), dtype=jnp.int32)

    def visit_leaf(node: Array, state: Any) -> Any:
        stack_, top, best_distance, best_items, best_ids, visits, complete = state
        leaf = bvh.leaf_id[node]
        items = bvh.leaf_items[jnp.clip(leaf, 0, bvh.leaf_items.shape[0] - 1)]
        safe_items = jnp.maximum(items, 0)
        candidate = distance(point, safe_items).astype(point.dtype)
        if stop_selection_gradient:
            candidate = jax.lax.stop_gradient(candidate)
        valid = (items >= 0) & (items < bvh.item_count)
        if item_filter is not None:
            valid &= item_filter(safe_items)
        valid &= jnp.isfinite(candidate) & (candidate <= limit)
        merged_distance = jnp.concatenate(
            (best_distance, jnp.where(valid, candidate, infinity))
        )
        merged_items = jnp.concatenate((best_items, jnp.where(valid, items, -1)))
        merged_ids = jnp.concatenate((best_ids, identifiers[safe_items]))
        order = jnp.lexsort((merged_ids, merged_distance, merged_items < 0))[:k]
        complete &= (leaf < bvh.leaf_items.shape[0]) & jnp.all(items < bvh.item_count)
        return (
            stack_,
            top,
            merged_distance[order],
            merged_items[order],
            merged_ids[order],
            visits,
            complete,
        )

    def visit_internal(node: Array, state: Any) -> Any:
        stack_, top, best_distance, best_items, best_ids, visits, complete = state
        left, right = bvh.left[node], bvh.right[node]
        fits = (top + 2 <= stack_.shape[0]) & (left >= 0) & (right >= 0)
        fits &= (left < bvh.node_count) & (right < bvh.node_count)
        near_left = bound(left) <= bound(right)
        stack_ = stack_.at[top].set(jnp.where(near_left, right, left))
        stack_ = stack_.at[top + 1].set(jnp.where(near_left, left, right))
        return (
            stack_,
            jnp.where(fits, top + 2, 0),
            best_distance,
            best_items,
            best_ids,
            visits,
            complete & fits,
        )

    def body(state: Any) -> Any:
        stack_, top, best_distance, best_items, best_ids, visits, complete = state
        top -= 1
        raw_node = stack_[top]
        node = jnp.clip(raw_node, 0, bvh.node_count - 1)
        complete &= (raw_node >= 0) & (raw_node < bvh.node_count)
        lower = bound(node)
        worst = jnp.minimum(limit, best_distance[k - 1])
        visit = ~empty[node] & (lower <= worst)
        if node_min_id is not None:
            # IDs never encode absence: int64/uint64 maximum is a valid ID.
            visit &= (
                (best_items[k - 1] < 0)
                | (lower < best_distance[k - 1])
                | (node_min_id[node] < best_ids[k - 1])
            )
        carry = (stack_, top, best_distance, best_items, best_ids, visits + 1, complete)
        is_leaf = bvh.leaf_id[node] >= 0
        stepped = jax.tree.map(
            lambda leaf_value, internal_value: jnp.where(
                is_leaf, leaf_value, internal_value
            ),
            visit_leaf(node, carry),
            visit_internal(node, carry),
        )
        take = visit & complete
        return jax.tree.map(lambda new, old: jnp.where(take, new, old), stepped, carry)

    state = jax.lax.while_loop(
        lambda value: (value[1] > 0) & (value[5] < bvh.node_count) & value[6],
        body,
        (
            stack,
            jnp.asarray(1, dtype=jnp.int32)
            if runnable is None
            else jnp.where(runnable, 1, 0).astype(jnp.int32),
            jnp.full((k,), infinity),
            jnp.full((k,), -1, dtype=jnp.int32),
            jnp.zeros((k,), dtype=identifiers.dtype),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(True, dtype=jnp.bool_),
        ),
    )
    _, top, best_distance, best_items, _, visits, complete = state
    complete &= top == 0
    return (
        jnp.where(complete, best_items, -1),
        jnp.where(complete, best_distance, infinity),
        complete,
        visits,
    )


def _native_point_tree_valid(tree: tuple[np.ndarray, ...], /) -> bool:
    node_min, node_max, left, right, leaf, leaf_items, item_min, item_max = tree
    node_count = node_min.shape[0]
    leaf_count = leaf_items.shape[0]
    item_count = item_min.shape[0]
    if (
        node_count < 1
        or leaf_items.ndim != 2
        or leaf_items.shape[1] < 1
        or not np.array_equal(item_min, item_max)
        or not np.all(np.isfinite(node_min))
        or not np.all(np.isfinite(node_max))
        or not np.all(np.isfinite(item_min))
    ):
        return False
    if np.any(leaf >= leaf_count):
        return False
    internal = leaf < 0
    if np.any((left[internal] < 0) | (left[internal] >= node_count)):
        return False
    if np.any((right[internal] < 0) | (right[internal] >= node_count)):
        return False
    return not np.any(leaf_items >= item_count)


def bvh_nearest_items(
    bvh: PackedBVH,
    points: ArrayLike,
    /,
    *,
    k: int = 1,
    item_distance_squared: Callable[[Array, Array], Array] | None = None,
    query_batch_capacity: int = 64,
) -> BVHNearestResult:
    """Return the exact `k` nearest items of each point by branch and bound.

    `item_distance_squared(point, items)` maps one point `(dimension,)` and leaf
    item indices `(leaf_size,)` to squared distances; it must be bounded below
    by the squared distance to each item's box.  The default is the squared
    distance to the stored item boxes, which is exact for point sets.
    """
    if not isinstance(bvh, PackedBVH):
        raise TypeError("bvh must be a PackedBVH.")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("k must be an integer.")
    if k < 1:
        raise ValueError(f"k must be positive, got {k}.")
    values = jnp.asarray(points, dtype=bvh.bbox_min.dtype)
    single = values.ndim == 1
    if single:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != bvh.dimension:
        raise ValueError("points must have shape (queries, dimension) or (dimension,).")
    if not single and int(query_batch_capacity) <= 0:
        raise ValueError("query_batch_capacity must be positive.")

    if (
        item_distance_squared is None
        and bvh.dimension == 3
        and bvh.bbox_min.dtype == jnp.float64
        and k <= np.iinfo(np.int32).max
    ):
        from ._bvh_native import bvh_query_nearest_points, native_point_queries

        if native_point_queries(bvh, values):
            tree = host_tree_arrays(bvh)
            if _native_point_tree_valid(tree):
                native = bvh_query_nearest_points(
                    tree,
                    tree[6],
                    np.asarray(values, dtype=np.float64),
                    k=k,
                    exclude_self_index=False,
                )
                if single:
                    return BVHNearestResult(
                        items=jnp.asarray(native.indices[0], dtype=jnp.int32),
                        distance_squared=jnp.asarray(
                            native.distance_squared[0], dtype=jnp.float64
                        ),
                    )
                return BVHNearestResult(
                    items=jnp.asarray(native.indices, dtype=jnp.int32),
                    distance_squared=jnp.asarray(
                        native.distance_squared, dtype=jnp.float64
                    ),
                )

    distance = (
        _item_box_distance(bvh)
        if item_distance_squared is None
        else item_distance_squared
    )

    def query(point: Any) -> Any:
        return _nearest_items_one(bvh, point, k, distance)[:2]

    if single:
        items, distance_squared = query(values[0])
    else:
        items, distance_squared = _map_bounded_queries(
            query, (values,), query_batch_capacity
        )
    return BVHNearestResult(items=items, distance_squared=distance_squared)


def bvh_hierarchical_sum(
    bvh: PackedBVH,
    points: ArrayLike,
    /,
    *,
    open_node: Callable[[Array, Array], Array],
    far_value: Callable[[Array, Array], Array],
    leaf_value: Callable[[Array, Array], Array],
    query_batch_capacity: int = 64,
) -> Array:
    """Sum per-query contributions over the BVH cut selected by `open_node`.

    Traversal starts at the root.  A node for which `open_node(point, node)` is
    false contributes `far_value(point, node)`; an opened leaf contributes
    `leaf_value(point, leaf_index)`; an opened internal node is replaced by its
    two children.  Every item lies below exactly one cut node, so the sum is
    exact whenever `far_value` reproduces its subtree's contribution exactly and
    a Barnes-Hut style approximation otherwise.
    """
    if not isinstance(bvh, PackedBVH):
        raise TypeError("bvh must be a PackedBVH.")
    values = jnp.asarray(points, dtype=bvh.bbox_min.dtype)
    single = values.ndim == 1
    if single:
        values = values[None, :]
    if values.ndim != 2 or values.shape[1] != bvh.dimension:
        raise ValueError("points must have shape (queries, dimension) or (dimension,).")

    def query(point: Any) -> Any:
        def far(state: Any) -> Any:
            stack, top, total, node = state
            return stack, top, total + far_value(point, node).astype(total.dtype), node

        def leaf(state: Any) -> Any:
            stack, top, total, node = state
            contribution = leaf_value(point, bvh.leaf_id[node]).astype(total.dtype)
            return stack, top, total + contribution, node

        def internal(state: Any) -> Any:
            stack, top, total, node = state
            stack = stack.at[top].set(bvh.right[node]).at[top + 1].set(bvh.left[node])
            return stack, top + 2, total, node

        def body(state: Any) -> Any:
            stack, top, total = state
            top = top - 1
            node = stack[top]
            branch = jnp.where(
                open_node(point, node), jnp.where(bvh.leaf_id[node] >= 0, 1, 2), 0
            )
            stack, top, total, _ = jax.lax.switch(
                branch, (far, leaf, internal), (stack, top, total, node)
            )
            return stack, top, total

        _, _, total = jax.lax.while_loop(
            lambda state: state[1] > 0,
            body,
            (
                jnp.zeros((bvh.max_depth + 2,), dtype=jnp.int32),
                jnp.asarray(1, dtype=jnp.int32),
                jnp.zeros((), dtype=point.dtype),
            ),
        )
        return total

    if single:
        return query(values[0])
    return _map_bounded_queries(query, (values,), query_batch_capacity)


class BVHPairResult(StrictModule):
    """Bounded overlapping item pairs of two BVHs in lexicographic order.

    `count` (int64) is the number of overlapping pairs found; pairs beyond the
    output capacity are dropped.  `overflow` is set when pairs were dropped or
    when the traversal stack capacity was exhausted (then `count` is a lower
    bound).
    """

    first_items: Array
    second_items: Array
    valid: Array
    count: Array
    overflow: Array


def _boxes_overlap(
    first_min: Any,
    first_max: Any,
    second_min: Any,
    second_max: Any,
    padding: Any,
    include_touching: bool,
    /,
) -> Any:
    extent = (
        jnp.minimum(first_max, second_max) - jnp.maximum(first_min, second_min) + padding
    )
    if include_touching:
        return jnp.all(extent >= 0.0, axis=-1)
    return jnp.all(extent > 0.0, axis=-1)


def bvh_overlap_pairs(
    first: PackedBVH,
    second: PackedBVH,
    /,
    *,
    capacity: int,
    include_touching: bool = False,
    padding: ArrayLike = 0.0,
    traversal_width: int = 64,
) -> BVHPairResult:
    """Return overlapping item pairs by simultaneous bounded traversal (JAX).

    A pair overlaps when, on every axis, `min(max) - max(min) + padding` is
    positive (non-negative with `include_touching`).  Each step expands up to
    `traversal_width` node pairs from a stack of capacity
    `traversal_width * (first.max_depth + second.max_depth + 2)`, always
    descending the larger internal node.
    """
    if not isinstance(first, PackedBVH) or not isinstance(second, PackedBVH):
        raise TypeError("first and second must be PackedBVH instances.")
    if first.dimension != second.dimension:
        raise ValueError("first and second must share their spatial dimension.")
    for name, value in (("capacity", capacity), ("traversal_width", traversal_width)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")
        if value < 1:
            raise ValueError(f"{name} must be positive, got {value}.")
    if not isinstance(include_touching, bool):
        raise TypeError("include_touching must be a bool.")
    if not x64_enabled():
        raise RuntimeError(
            "bvh_overlap_pairs counts pairs in int64; enable jax_enable_x64."
        )
    dtype = jnp.result_type(first.bbox_min.dtype, second.bbox_min.dtype)
    pad = jnp.asarray(padding, dtype=dtype)
    if pad.shape != ():
        raise ValueError("padding must be a scalar.")
    width = traversal_width
    stack_capacity = width * (first.max_depth + second.max_depth + 2)
    lanes = jnp.arange(width, dtype=jnp.int32)
    first_size = jnp.sum(first.bbox_max - first.bbox_min, axis=-1)
    second_size = jnp.sum(second.bbox_max - second.bbox_min, axis=-1)

    pair_shape = (width, first.leaf_size, second.leaf_size)

    def node_overlap(first_nodes: Any, second_nodes: Any) -> Any:
        return _boxes_overlap(
            first.bbox_min[first_nodes],
            first.bbox_max[first_nodes],
            second.bbox_min[second_nodes],
            second.bbox_max[second_nodes],
            pad,
            include_touching,
        )

    def emit(state: Any, first_nodes: Any, second_nodes: Any, both_leaf: Any) -> Any:
        first_out, second_out, count = state
        first_items = first.leaf_items[jnp.maximum(first.leaf_id[first_nodes], 0)]
        second_items = second.leaf_items[jnp.maximum(second.leaf_id[second_nodes], 0)]
        safe_first = jnp.maximum(first_items, 0)[:, :, None]
        safe_second = jnp.maximum(second_items, 0)[:, None, :]
        hit = (
            both_leaf[:, None, None]
            & (first_items >= 0)[:, :, None]
            & (second_items >= 0)[:, None, :]
            & _boxes_overlap(
                first.item_bbox_min[safe_first],
                first.item_bbox_max[safe_first],
                second.item_bbox_min[safe_second],
                second.item_bbox_max[safe_second],
                pad,
                include_touching,
            )
        ).reshape((-1,))
        position = count + jnp.cumsum(hit, dtype=jnp.int64) - 1
        target = jnp.where(hit & (position < capacity), position, capacity)
        first_out = first_out.at[target].set(
            jnp.broadcast_to(safe_first, pair_shape).reshape((-1,)), mode="drop"
        )
        second_out = second_out.at[target].set(
            jnp.broadcast_to(safe_second, pair_shape).reshape((-1,)), mode="drop"
        )
        return first_out, second_out, count + jnp.sum(hit, dtype=jnp.int64)

    def body(state: Any) -> Any:
        first_stack, second_stack, top, first_out, second_out, count, exhausted = state
        start = jnp.maximum(top - width, 0)
        first_nodes = jax.lax.dynamic_slice(first_stack, (start,), (width,))
        second_nodes = jax.lax.dynamic_slice(second_stack, (start,), (width,))
        active = start + lanes < top
        first_leaf = first.leaf_id[first_nodes] >= 0
        second_leaf = second.leaf_id[second_nodes] >= 0
        both_leaf = active & first_leaf & second_leaf
        first_out, second_out, count = emit(
            (first_out, second_out, count), first_nodes, second_nodes, both_leaf
        )
        descend_first = (
            active
            & ~first_leaf
            & (second_leaf | (first_size[first_nodes] >= second_size[second_nodes]))
        )
        descend_second = active & ~both_leaf & ~descend_first
        child_first = jnp.stack(
            (
                jnp.where(descend_first, first.left[first_nodes], first_nodes),
                jnp.where(descend_first, first.right[first_nodes], first_nodes),
            ),
            axis=1,
        ).reshape((-1,))
        child_second = jnp.stack(
            (
                jnp.where(descend_second, second.left[second_nodes], second_nodes),
                jnp.where(descend_second, second.right[second_nodes], second_nodes),
            ),
            axis=1,
        ).reshape((-1,))
        expanded = jnp.repeat(descend_first | descend_second, 2)
        push = expanded & node_overlap(
            jnp.maximum(child_first, 0), jnp.maximum(child_second, 0)
        )
        position = start + jnp.cumsum(push, dtype=jnp.int32) - 1
        fits = push & (position < stack_capacity)
        target = jnp.where(fits, position, stack_capacity)
        first_stack = first_stack.at[target].set(child_first, mode="drop")
        second_stack = second_stack.at[target].set(child_second, mode="drop")
        exhausted = exhausted | jnp.any(push & ~fits)
        top = start + jnp.sum(fits, dtype=jnp.int32)
        return first_stack, second_stack, top, first_out, second_out, count, exhausted

    root = node_overlap(jnp.asarray(0), jnp.asarray(0))
    initial = (
        jnp.zeros((stack_capacity,), dtype=jnp.int32),
        jnp.zeros((stack_capacity,), dtype=jnp.int32),
        root.astype(jnp.int32),
        jnp.full((capacity,), -1, dtype=jnp.int32),
        jnp.full((capacity,), -1, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int64),
        jnp.asarray(False),
    )
    _, _, _, first_out, second_out, count, exhausted = jax.lax.while_loop(
        lambda state: (state[2] > 0) & ~state[6], body, initial
    )
    valid = jnp.arange(capacity, dtype=jnp.int32) < jnp.minimum(count, capacity)
    sentinel = jnp.iinfo(jnp.int32).max
    order = jnp.lexsort(
        (
            jnp.where(valid, second_out, sentinel),
            jnp.where(valid, first_out, sentinel),
        )
    )
    return BVHPairResult(
        first_items=jnp.where(valid, first_out[order], -1),
        second_items=jnp.where(valid, second_out[order], -1),
        valid=valid,
        count=count,
        overflow=(count > capacity) | exhausted,
    )


def _host_boxes_overlap(
    first_min: np.ndarray,
    first_max: np.ndarray,
    second_min: np.ndarray,
    second_max: np.ndarray,
    include_touching: bool,
    absolute_tolerance: float,
    relative_tolerance: float,
    /,
) -> np.ndarray:
    extent = np.minimum(first_max, second_max) - np.maximum(first_min, second_min)
    if not include_touching:
        return np.all(extent > 0.0, axis=-1)
    scale = np.maximum(
        1.0,
        np.maximum(
            np.abs(first_min),
            np.maximum(
                np.abs(first_max), np.maximum(np.abs(second_min), np.abs(second_max))
            ),
        ),
    )
    return np.all(extent >= -(absolute_tolerance + relative_tolerance * scale), axis=-1)


def host_tree_arrays(bvh: PackedBVH, /) -> tuple[np.ndarray, ...]:
    """The concrete tree as the float64/int64 host arrays of the native tree view."""
    return (
        np.asarray(bvh.bbox_min, dtype=np.float64),
        np.asarray(bvh.bbox_max, dtype=np.float64),
        np.asarray(bvh.left, dtype=np.int64),
        np.asarray(bvh.right, dtype=np.int64),
        np.asarray(bvh.leaf_id, dtype=np.int64),
        np.asarray(bvh.leaf_items, dtype=np.int64),
        np.asarray(bvh.item_bbox_min, dtype=np.float64),
        np.asarray(bvh.item_bbox_max, dtype=np.float64),
    )


def _host_pair_blocks(
    first: tuple[np.ndarray, ...],
    second: tuple[np.ndarray, ...],
    test: Callable[..., np.ndarray],
    item_block: int,
    /,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    first_min, first_max, first_left, first_right, first_leaf, first_items = first[:6]
    second_min, second_max, second_left, second_right, second_leaf, second_items = second[
        :6
    ]
    first_item_min, first_item_max = first[6:]
    second_item_min, second_item_max = second[6:]
    first_size = np.sum(first_max - first_min, axis=-1)
    second_size = np.sum(second_max - second_min, axis=-1)
    leaf_pair_block = max(1, item_block // (first_items.shape[1] * second_items.shape[1]))
    root = np.zeros((1,), dtype=np.int64)
    pending = (
        [(root, root)]
        if test(first_min[:1], first_max[:1], second_min[:1], second_max[:1])[0]
        else []
    )
    # Last-in first-out blocks keep the pending working set proportional to the
    # tree depth times the block size.
    while pending:
        first_nodes, second_nodes = pending.pop()
        if first_nodes.shape[0] > _HOST_NODE_PAIR_BLOCK:
            pending.append(
                (
                    first_nodes[_HOST_NODE_PAIR_BLOCK:],
                    second_nodes[_HOST_NODE_PAIR_BLOCK:],
                )
            )
            first_nodes = first_nodes[:_HOST_NODE_PAIR_BLOCK]
            second_nodes = second_nodes[:_HOST_NODE_PAIR_BLOCK]
        first_is_leaf = first_leaf[first_nodes] >= 0
        second_is_leaf = second_leaf[second_nodes] >= 0
        both_leaf = first_is_leaf & second_is_leaf
        leaf_first = first_leaf[first_nodes[both_leaf]]
        leaf_second = second_leaf[second_nodes[both_leaf]]
        for offset in range(0, leaf_first.shape[0], leaf_pair_block):
            items_a = first_items[leaf_first[offset : offset + leaf_pair_block]]
            items_b = second_items[leaf_second[offset : offset + leaf_pair_block]]
            shape = (items_a.shape[0], items_a.shape[1], items_b.shape[1])
            items_a = np.broadcast_to(items_a[:, :, None], shape).reshape((-1,))
            items_b = np.broadcast_to(items_b[:, None, :], shape).reshape((-1,))
            present = (items_a >= 0) & (items_b >= 0)
            items_a = items_a[present]
            items_b = items_b[present]
            hit = test(
                first_item_min[items_a],
                first_item_max[items_a],
                second_item_min[items_b],
                second_item_max[items_b],
            )
            if np.any(hit):
                yield items_a[hit], items_b[hit]
        descend_first = ~first_is_leaf & (
            second_is_leaf | (first_size[first_nodes] >= second_size[second_nodes])
        )
        descend_second = ~both_leaf & ~descend_first
        first_parents = first_nodes[descend_first]
        second_parents = second_nodes[descend_second]
        child_first = np.concatenate(
            (
                np.stack(
                    (first_left[first_parents], first_right[first_parents]), axis=1
                ).reshape((-1,)),
                np.repeat(first_nodes[descend_second], 2),
            )
        )
        child_second = np.concatenate(
            (
                np.repeat(second_nodes[descend_first], 2),
                np.stack(
                    (second_left[second_parents], second_right[second_parents]), axis=1
                ).reshape((-1,)),
            )
        )
        keep = test(
            first_min[child_first],
            first_max[child_first],
            second_min[child_second],
            second_max[child_second],
        )
        if np.any(keep):
            pending.append((child_first[keep], child_second[keep]))


def _validate_host_pair_arguments(
    first: PackedBVH,
    second: PackedBVH,
    include_touching: bool,
    absolute_tolerance: float,
    relative_tolerance: float,
    /,
) -> Callable[..., np.ndarray]:
    if not isinstance(first, PackedBVH) or not isinstance(second, PackedBVH):
        raise TypeError("first and second must be PackedBVH instances.")
    if first.dimension != second.dimension:
        raise ValueError("first and second must share their spatial dimension.")
    if not isinstance(include_touching, bool):
        raise TypeError("include_touching must be a bool.")
    tolerances = np.asarray((absolute_tolerance, relative_tolerance), dtype=np.float64)
    if not np.all(np.isfinite(tolerances)) or np.any(tolerances < 0.0):
        raise ValueError("tolerances must be finite and non-negative.")
    if not include_touching and np.any(tolerances > 0.0):
        raise ValueError("tolerances apply only when include_touching is True.")
    atol, rtol = (float(value) for value in tolerances)

    def test(first_min: Any, first_max: Any, second_min: Any, second_max: Any) -> Any:
        return _host_boxes_overlap(
            first_min, first_max, second_min, second_max, include_touching, atol, rtol
        )

    return test


def bvh_overlap_pair_blocks(
    first: PackedBVH,
    second: PackedBVH,
    /,
    *,
    include_touching: bool = False,
    absolute_tolerance: float = 0.0,
    relative_tolerance: float = 0.0,
    item_block: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Enumerate exact overlapping item pairs in bounded host blocks.

    Blocks arrive in deterministic traversal order and together contain every
    overlapping pair exactly once. ``item_block`` controls traversal batching,
    not the set of pairs or a scientific limit. See `bvh_overlap_pairs_host`
    for the overlap predicate.
    """
    if item_block is None:
        item_block = _HOST_ITEM_PAIR_BLOCK
    if isinstance(item_block, bool) or not isinstance(item_block, (int, np.integer)):
        raise TypeError("item_block must be an integer.")
    if item_block < 1:
        raise ValueError("item_block must be positive.")
    test = _validate_host_pair_arguments(
        first, second, include_touching, absolute_tolerance, relative_tolerance
    )
    first_arrays = host_tree_arrays(first)
    second_arrays = host_tree_arrays(second)
    if (
        meshcore_available()
        and first_arrays[0].shape[0] > 0
        and second_arrays[0].shape[0] > 0
        and first_arrays[5].shape[1] > 0
        and second_arrays[5].shape[1] > 0
    ):
        # The native stream repeats this traversal block for block.
        return bvh_pair_blocks(
            first_arrays,
            second_arrays,
            include_touching=include_touching,
            absolute_tolerance=float(absolute_tolerance),
            relative_tolerance=float(relative_tolerance),
            item_block=int(item_block),
            node_block=_HOST_NODE_PAIR_BLOCK,
        )
    return _host_pair_blocks(first_arrays, second_arrays, test, int(item_block))


def bvh_overlap_pairs_host(
    first: PackedBVH,
    second: PackedBVH,
    /,
    *,
    include_touching: bool = False,
    absolute_tolerance: float = 0.0,
    relative_tolerance: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return every overlapping item pair, sorted by (first, second) item index.

    Items `i` and `j` overlap when `extent = min(max_i, max_j) - max(min_i, min_j)`
    is positive on every axis or, with `include_touching`, when
    `extent >= -(absolute_tolerance + relative_tolerance * scale)` with
    `scale = max(1, |coordinates of both boxes on that axis|)`.  Tolerances must
    be zero otherwise.  Evaluation uses float64 copies of the stored bounds, so
    float64 builds are exact with respect to their input boxes.  A self query
    returns every ordered pair, including `(i, i)`.
    """
    blocks = list(
        bvh_overlap_pair_blocks(
            first,
            second,
            include_touching=include_touching,
            absolute_tolerance=absolute_tolerance,
            relative_tolerance=relative_tolerance,
        )
    )
    if not blocks:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty.copy()
    first_items = np.concatenate([block[0] for block in blocks])
    second_items = np.concatenate([block[1] for block in blocks])
    order = np.lexsort((second_items, first_items))
    return first_items[order], second_items[order]


__all__ = [
    "BVHBuildKind",
    "BVHBuildPolicy",
    "BVHNearestResult",
    "BVHPairResult",
    "PackedBVH",
    "aabb_dist2",
    "beam_select_leaf_items",
    "beam_select_nodes",
    "bvh_hierarchical_sum",
    "bvh_nearest_items",
    "bvh_overlap_pair_blocks",
    "bvh_overlap_pairs",
    "bvh_overlap_pairs_host",
    "host_tree_arrays",
    "point_select_leaf_items",
    "prepare_bvh",
    "ray_select_leaf_items",
    "reduce_packed_bvh_nodes",
    "refit_packed_bvh_bounds",
]
