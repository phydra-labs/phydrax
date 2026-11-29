#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Anisotropic Hilbert SFC, Cornerstone linear octrees, LET, supercluster P2P, and BFS traversal."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax._fingerprint import canonical_fingerprint
from phydrax._strict import StrictModule
from phydrax._trainable import NonTrainableState
from phydrax.ein import contract
from phydrax.typing import parse

from ._morton import morton_decode_integer, morton_encode_integer


SFCCurve: TypeAlias = Literal["hilbert", "morton"]

_MAX_SFC_BITS = 63


def _gray_code_tables(dimension: int) -> tuple[Array, Array]:
    """Return static Hamilton-Rau-Chaplin entry ``e(w)`` and direction ``d(w)`` tables."""
    size = 1 << dimension
    entries: list[int] = []
    directions: list[int] = []
    for w in range(size):
        if w == 0:
            entries.append(0)
            directions.append(0)
        else:
            even_prev = 2 * ((w - 1) // 2)
            entries.append(even_prev ^ (even_prev >> 1))
            probe = (w - 1) if (w % 2 == 0) else w
            trailing_ones = 0
            while (probe >> trailing_ones) & 1:
                trailing_ones += 1
            directions.append(trailing_ones % dimension)
    return (
        jnp.asarray(entries, dtype=jnp.uint64),
        jnp.asarray(directions, dtype=jnp.uint64),
    )


def _rot_right(value: Array, shift: Array, dimension: int) -> Array:
    mask = jnp.uint64((1 << dimension) - 1)
    s = shift % jnp.uint64(dimension)
    dim_u = jnp.uint64(dimension)
    return ((value >> s) | (value << (dim_u - s))) & mask


def _rot_left(value: Array, shift: Array, dimension: int) -> Array:
    mask = jnp.uint64((1 << dimension) - 1)
    s = shift % jnp.uint64(dimension)
    dim_u = jnp.uint64(dimension)
    return ((value << s) | (value >> (dim_u - s))) & mask


def _gray_inverse(gray: Array, dimension: int) -> Array:
    out = gray
    for shift in range(1, dimension):
        out = out ^ (gray >> jnp.uint64(shift))
    return out


def _validate_axis_bits(axis_bits: Sequence[int]) -> tuple[int, ...]:
    bits = tuple(int(value) for value in axis_bits)
    if len(bits) not in (2, 3):
        raise ValueError("Anisotropic Hilbert encoding supports dimensions 2 and 3.")
    if any(value < 1 for value in bits):
        raise ValueError("Every Hilbert axis bit depth must be at least 1.")
    if sum(bits) > _MAX_SFC_BITS:
        raise ValueError(
            f"Total Hilbert bit budget sum(axis_bits)={sum(bits)} exceeds {_MAX_SFC_BITS}."
        )
    return bits


def encode_hilbert_keys(
    integer_coordinates: ArrayLike,
    axis_bits: Sequence[int],
    /,
) -> Array:
    """Encode quantized integer coordinates to compact anisotropic Hilbert keys.

    Implements Hamilton & Rau-Chaplin (2008) compact Hilbert indices via
    pure-JAX Gray-code state-table bit interleaving. Exact bijection onto
    ``[0, 2**sum(axis_bits))`` for both isotropic and anisotropic boxes.
    """
    bits = _validate_axis_bits(axis_bits)
    dim = len(bits)
    coords = jnp.asarray(integer_coordinates, dtype=jnp.uint64)
    if coords.ndim < 1 or coords.shape[-1] != dim:
        raise ValueError(
            f"integer_coordinates must have trailing dimension {dim}; got {coords.shape}."
        )
    max_bits = max(bits)
    batch_shape = coords.shape[:-1]
    e_table, d_table = _gray_code_tables(dim)
    entry = jnp.zeros(batch_shape, dtype=jnp.uint64)
    direction = jnp.zeros(batch_shape, dtype=jnp.uint64)
    key = jnp.zeros(batch_shape, dtype=jnp.uint64)
    dim_u = jnp.uint64(dim)

    for bit_idx in range(max_bits - 1, -1, -1):
        mu_raw_int = 0
        active_count = 0
        for axis in range(dim):
            if bits[axis] > bit_idx:
                mu_raw_int |= 1 << axis
                active_count += 1
        mu_raw = jnp.uint64(mu_raw_int)
        mu = _rot_right(mu_raw, direction + jnp.uint64(1), dim)

        point_bits = jnp.zeros(batch_shape, dtype=jnp.uint64)
        for axis in range(dim):
            if bits[axis] > bit_idx:
                bit_val = (coords[..., axis] >> jnp.uint64(bit_idx)) & jnp.uint64(1)
                point_bits = point_bits | (bit_val << jnp.uint64(axis))

        transformed = _rot_right(point_bits ^ entry, direction + jnp.uint64(1), dim)
        w = _gray_inverse(transformed, dim)

        # Compact Gray-code rank: pack bits of w at positions where mu has a 1-bit.
        rank = jnp.zeros(batch_shape, dtype=jnp.uint64)
        for j in range(dim - 1, -1, -1):
            j_u = jnp.uint64(j)
            free = ((mu >> j_u) & jnp.uint64(1)) != 0
            w_bit = (w >> j_u) & jnp.uint64(1)
            rank = jnp.where(free, (rank << jnp.uint64(1)) | w_bit, rank)

        key = (key << jnp.uint64(active_count)) | rank
        entry = entry ^ _rot_left(e_table[w], direction + jnp.uint64(1), dim)
        direction = (direction + d_table[w] + jnp.uint64(1)) % dim_u
    return key


def decode_hilbert_keys(
    keys: ArrayLike,
    axis_bits: Sequence[int],
    /,
) -> Array:
    """Decode compact anisotropic Hilbert keys back into exact integer coordinates."""
    bits = _validate_axis_bits(axis_bits)
    dim = len(bits)
    key_arr = jnp.asarray(keys, dtype=jnp.uint64)
    batch_shape = key_arr.shape
    max_bits = max(bits)
    total_bits = sum(bits)
    e_table, d_table = _gray_code_tables(dim)
    entry = jnp.zeros(batch_shape, dtype=jnp.uint64)
    direction = jnp.zeros(batch_shape, dtype=jnp.uint64)
    axes = [jnp.zeros(batch_shape, dtype=jnp.uint64) for _ in range(dim)]
    dim_u = jnp.uint64(dim)
    consumed = 0

    for bit_idx in range(max_bits - 1, -1, -1):
        mu_raw_int = 0
        active_count = 0
        for axis in range(dim):
            if bits[axis] > bit_idx:
                mu_raw_int |= 1 << axis
                active_count += 1
        shift_rem = total_bits - consumed - active_count
        rank_mask = jnp.uint64((1 << active_count) - 1)
        rank = (key_arr >> jnp.uint64(shift_rem)) & rank_mask
        consumed += active_count

        mu_raw = jnp.uint64(mu_raw_int)
        mu = _rot_right(mu_raw, direction + jnp.uint64(1), dim)
        pi_fixed = _rot_right(entry, direction + jnp.uint64(1), dim) & (~mu)

        # Invert Gray-code rank to recover both full w and transformed Gray bits l.
        w = jnp.zeros(batch_shape, dtype=jnp.uint64)
        gray_l = jnp.zeros(batch_shape, dtype=jnp.uint64)
        prev_w_bit = jnp.zeros(batch_shape, dtype=jnp.uint64)
        rank_pos = jnp.full(batch_shape, active_count, dtype=jnp.int32)
        for j in range(dim - 1, -1, -1):
            j_u = jnp.uint64(j)
            free = ((mu >> j_u) & jnp.uint64(1)) != 0
            next_pos = jnp.where(free, rank_pos - 1, rank_pos)
            safe_pos = jnp.maximum(next_pos, 0).astype(jnp.uint64)
            r_bit = (rank >> safe_pos) & jnp.uint64(1)
            pi_bit = (pi_fixed >> j_u) & jnp.uint64(1)
            w_bit = jnp.where(free, r_bit, pi_bit ^ prev_w_bit)
            l_bit = jnp.where(free, w_bit ^ prev_w_bit, pi_bit)
            w = w | (w_bit << j_u)
            gray_l = gray_l | (l_bit << j_u)
            prev_w_bit = w_bit
            rank_pos = next_pos

        point_bits = _rot_left(gray_l, direction + jnp.uint64(1), dim) ^ entry
        for axis in range(dim):
            if bits[axis] > bit_idx:
                axis_bit = (point_bits >> jnp.uint64(axis)) & jnp.uint64(1)
                axes[axis] = axes[axis] | (axis_bit << jnp.uint64(bit_idx))

        entry = entry ^ _rot_left(e_table[w], direction + jnp.uint64(1), dim)
        direction = (direction + d_table[w] + jnp.uint64(1)) % dim_u

    return jnp.stack([axis_val.astype(jnp.int64) for axis_val in axes], axis=-1)


@final
class HilbertEncoding(StrictModule, NonTrainableState):
    """Anisotropic Hilbert SFC keys and explicit domain evidence for a point batch."""

    keys: Array
    integer_coordinates: Array
    coordinates: Array
    finite: Array
    in_domain: Array
    successful: Array


def _allocate_anisotropic_bits(
    extents: tuple[float, ...],
    max_bits_per_axis: int,
) -> tuple[int, ...]:
    if max_bits_per_axis < 1:
        raise ValueError("max_bits_per_axis must be at least 1.")
    longest = max(extents)
    allocated = [
        max(1, max_bits_per_axis - int(round(math.log2(longest / length))))
        for length in extents
    ]
    while sum(allocated) > _MAX_SFC_BITS:
        idx = allocated.index(max(allocated))
        if allocated[idx] <= 1:
            raise ValueError("Anisotropic Hilbert bit budget exceeds uint64 capacity.")
        allocated[idx] -= 1
    return tuple(allocated)


@final
class AnisotropicHilbertAddressPlan(StrictModule, NonTrainableState):
    """Anisotropic-box 2-D/3-D Hilbert SFC addressing plan.

    Allocates per-axis Hilbert coordinate bits proportionally to box aspect
    ratios ``(L_x, L_y, L_z)`` so finest cells remain near-cubic, and provides
    exact bijective pure-JAX Gray-code Hilbert encoding and decoding.
    """

    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)
    periodic_axes: tuple[bool, ...] = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    axis_bits: tuple[int, ...] = eqx.field(static=True)
    total_bits: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        lower: Sequence[float],
        upper: Sequence[float],
        *,
        max_bits_per_axis: int = 10,
        axis_bits: Sequence[int] | None = None,
        periodic_axes: Sequence[bool] | None = None,
    ) -> None:
        lo = tuple(float(v) for v in lower)
        hi = tuple(float(v) for v in upper)
        if len(lo) not in (2, 3) or len(hi) != len(lo):
            raise ValueError(
                "AnisotropicHilbertAddressPlan requires matching 2-D or 3-D bounds."
            )
        lo_arr = np.asarray(lo, dtype=np.float64)
        hi_arr = np.asarray(hi, dtype=np.float64)
        if not np.all(np.isfinite(lo_arr)) or not np.all(np.isfinite(hi_arr)):
            raise ValueError("Hilbert box bounds must be finite.")
        if np.any(hi_arr <= lo_arr):
            raise ValueError("Every upper bound must strictly exceed its lower bound.")
        dim = len(lo)
        extents = tuple(float(hi[a] - lo[a]) for a in range(dim))
        if axis_bits is None:
            bits = _allocate_anisotropic_bits(extents, int(max_bits_per_axis))
        else:
            bits = _validate_axis_bits(axis_bits)
            if len(bits) != dim:
                raise ValueError("axis_bits length must match box dimension.")
        if periodic_axes is None:
            periodic = (False,) * dim
        else:
            periodic = tuple(bool(v) for v in periodic_axes)
            if len(periodic) != dim:
                raise ValueError("periodic_axes length must match box dimension.")
        self.lower = lo
        self.upper = hi
        self.periodic_axes = periodic
        self.dimension = dim
        self.axis_bits = bits
        self.total_bits = sum(bits)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "anisotropic-hilbert-address-plan",
                "lower": list(lo),
                "upper": list(hi),
                "periodic_axes": list(periodic),
                "axis_bits": list(bits),
            }
        )

    @property
    def resolutions(self) -> tuple[int, ...]:
        return tuple(1 << b for b in self.axis_bits)

    def encode(self, points: ArrayLike, /) -> HilbertEncoding:
        """Quantize physical points and encode to compact anisotropic Hilbert keys."""
        values = jnp.asarray(points)
        if values.ndim < 1 or values.shape[-1] != self.dimension:
            raise ValueError(
                f"points must have trailing dimension {self.dimension}; got {values.shape}."
            )
        dtype = values.dtype
        lo = jnp.broadcast_to(jnp.asarray(self.lower, dtype=dtype), values.shape)
        hi = jnp.broadcast_to(jnp.asarray(self.upper, dtype=dtype), values.shape)
        extent = hi - lo
        periodic = jnp.broadcast_to(
            jnp.asarray(self.periodic_axes, dtype=jnp.bool_), values.shape
        )
        finite_comp = jnp.isfinite(values)
        finite = jnp.all(finite_comp, axis=-1)
        safe = jnp.where(finite_comp, values, lo)
        wrapped = jnp.where(periodic, lo + jnp.mod(safe - lo, extent), safe)
        comp_in = periodic | ((wrapped >= lo) & (wrapped < hi))
        in_domain = finite & jnp.all(comp_in, axis=-1)
        normalized = (wrapped - lo) / extent
        res = jnp.broadcast_to(jnp.asarray(self.resolutions, dtype=dtype), values.shape)
        max_idx = jnp.broadcast_to(
            jnp.asarray([r - 1 for r in self.resolutions], dtype=jnp.int64),
            values.shape,
        )
        integer = jnp.floor(normalized * res).astype(jnp.int64)
        integer = jnp.clip(integer, jnp.int64(0), max_idx)
        integer = jnp.where(in_domain[..., None], integer, jnp.int64(0))
        keys = encode_hilbert_keys(integer, self.axis_bits)
        keys = jnp.where(in_domain, keys, jnp.uint64(0))
        keys = jax.lax.stop_gradient(keys)
        integer = jax.lax.stop_gradient(integer)
        return HilbertEncoding(
            keys=keys,
            integer_coordinates=integer,
            coordinates=wrapped,
            finite=finite,
            in_domain=in_domain,
            successful=jnp.all(in_domain),
        )

    def encode_hilbert_keys(self, points: ArrayLike, /) -> HilbertEncoding:
        """Encode physical points into anisotropic Hilbert keys."""
        return self.encode(points)

    def decode(self, keys: ArrayLike, /) -> Array:
        """Decode compact anisotropic Hilbert keys to exact integer coordinates."""
        return decode_hilbert_keys(keys, self.axis_bits)

    def decode_hilbert_keys(self, keys: ArrayLike, /) -> Array:
        """Decode compact anisotropic Hilbert keys to exact integer coordinates."""
        return self.decode(keys)

    def cell_centers_from_keys(self, keys: ArrayLike, /) -> Array:
        """Return physical centers of finest anisotropic cells addressed by ``keys``."""
        coords = self.decode(keys).astype(jnp.float64)
        lo = jnp.broadcast_to(jnp.asarray(self.lower, dtype=jnp.float64), coords.shape)
        hi = jnp.broadcast_to(jnp.asarray(self.upper, dtype=jnp.float64), coords.shape)
        res = jnp.broadcast_to(
            jnp.asarray(self.resolutions, dtype=jnp.float64), coords.shape
        )
        return lo + (hi - lo) * (coords + 0.5) / res


@final
class CornerstoneOctreeEvidence(StrictModule, NonTrainableState):
    """Build and capacity diagnostics for one Cornerstone linear octree."""

    leaf_count: Array
    node_count: Array
    active_points: Array
    max_leaf_count: Array
    leaf_overflow: Array
    node_overflow: Array
    successful: Array


@final
class CornerstoneOctreeState(StrictModule):
    """Pointer-free sorted SFC linear octree (Keller et al. 2023).

    Represents the entire adaptive octree via the flat sorted leaf interval
    endpoints ``tree_codes[0..n_leaves]``, leaf counts and levels, plus exact
    binary-search ``searchsorted`` internal-node spans and parent/child tables.
    """

    tree_codes: Array
    leaf_offsets: Array
    counts: Array
    level: Array
    leaf_active: Array
    n_leaves: Array
    node_code_starts: Array
    node_code_ends: Array
    node_levels: Array
    parent_offsets: Array
    node_children: Array
    node_is_leaf: Array
    node_active: Array
    node_leaf_starts: Array
    node_leaf_ends: Array
    node_particle_starts: Array
    node_particle_ends: Array
    node_centers: Array
    node_half_widths: Array
    sorted_codes: Array
    sorted_positions: Array
    sorted_active: Array
    storage_to_logical: Array
    logical_to_storage: Array
    evidence: CornerstoneOctreeEvidence
    max_depth: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    bucket_size: int = eqx.field(static=True)
    curve: SFCCurve = eqx.field(static=True)

    def locate(self, codes: ArrayLike, /) -> Array:
        """Return the leaf index containing each SFC code via ``searchsorted``."""
        code_arr = jnp.asarray(codes, dtype=jnp.uint64)
        slots = jnp.searchsorted(self.tree_codes, code_arr, side="right") - 1
        return jnp.clip(slots, 0, jnp.maximum(self.n_leaves - 1, 0)).astype(jnp.int32)

    def internal_span(
        self, code_start: ArrayLike, code_end: ArrayLike, /
    ) -> tuple[Array, Array, Array, Array]:
        """Resolve exact ``(leaf_start, leaf_end, particle_start, particle_end)`` via binary search."""
        start_u = jnp.asarray(code_start, dtype=jnp.uint64)
        end_u = jnp.asarray(code_end, dtype=jnp.uint64)
        leaf_start = jnp.searchsorted(self.tree_codes, start_u, side="left").astype(
            jnp.int32
        )
        leaf_end = jnp.searchsorted(self.tree_codes, end_u, side="left").astype(jnp.int32)
        max_idx = self.leaf_offsets.shape[0] - 1
        p_start = self.leaf_offsets[jnp.clip(leaf_start, 0, max_idx)]
        p_end = self.leaf_offsets[jnp.clip(leaf_end, 0, max_idx)]
        return leaf_start, leaf_end, p_start, p_end


@final
class CornerstoneMultipoles(StrictModule):
    """Bottom-up monopole and traceless quadrupole moments over Cornerstone nodes."""

    node_mass: Array
    node_center_of_mass: Array
    node_quadrupole: Array
    sorted_masses: Array


def _sfc_encode_isotropic(integer_coords: Array, depth: int, curve: SFCCurve) -> Array:
    dim = integer_coords.shape[-1]
    match curve:
        case "hilbert":
            return encode_hilbert_keys(integer_coords, (depth,) * dim)
        case "morton":
            return morton_encode_integer(integer_coords, depth)
        case _:
            assert_never(curve)


def _sfc_decode_isotropic(
    codes: Array, dimension: int, depth: int, curve: SFCCurve
) -> Array:
    match curve:
        case "hilbert":
            return decode_hilbert_keys(codes, (depth,) * dimension)
        case "morton":
            return morton_decode_integer(codes, dimension, depth)
        case _:
            assert_never(curve)


def _cornerstone_refine_leaves(
    sorted_codes_padded: Array,
    *,
    dimension: int,
    max_depth: int,
    bucket_size: int,
    max_leaves: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Pure-JAX adaptive Cornerstone leaf subdivision with zero scatters."""
    branching = 1 << dimension
    total_bits = dimension * max_depth
    k_max = jnp.uint64(1) << jnp.uint64(total_bits)
    tree_codes = (
        jnp.full((max_leaves + 1,), k_max, dtype=jnp.uint64).at[0].set(jnp.uint64(0))
    )
    n_leaves = jnp.asarray(1, dtype=jnp.int32)
    overflow = jnp.asarray(False, dtype=jnp.bool_)
    leaf_slots = jnp.arange(max_leaves, dtype=jnp.int32)

    for _ in range(max_depth):
        offsets = jnp.searchsorted(sorted_codes_padded, tree_codes, side="left").astype(
            jnp.int32
        )
        counts = offsets[1:] - offsets[:-1]
        active = leaf_slots < n_leaves
        widths = tree_codes[1:] - tree_codes[:-1]
        can_split = active & (counts > bucket_size) & (widths > jnp.uint64(1))
        produced = jnp.where(active, jnp.where(can_split, branching, 1), 0).astype(
            jnp.int32
        )
        new_ends = jnp.cumsum(produced, dtype=jnp.int32)
        new_starts = new_ends - produced
        new_n_leaves = new_ends[-1]
        step_overflow = new_n_leaves > max_leaves
        overflow = overflow | step_overflow

        parent_idx = jnp.clip(
            jnp.searchsorted(new_ends, leaf_slots, side="right"),
            0,
            max_leaves - 1,
        )
        sub_idx = (leaf_slots - new_starts[parent_idx]).astype(jnp.uint64)
        p_code = tree_codes[parent_idx]
        p_width = widths[parent_idx]
        p_split = can_split[parent_idx]
        child_width = p_width >> jnp.uint64(dimension)
        next_leaf_codes = jnp.where(
            leaf_slots < new_n_leaves,
            jnp.where(p_split, p_code + sub_idx * child_width, p_code),
            k_max,
        )
        candidate_codes = jnp.concatenate(
            (next_leaf_codes, jnp.asarray([k_max], dtype=jnp.uint64))
        )
        tree_codes = jnp.where(step_overflow, tree_codes, candidate_codes)
        n_leaves = jnp.where(step_overflow, n_leaves, new_n_leaves)

    leaf_offsets = jnp.searchsorted(sorted_codes_padded, tree_codes, side="left").astype(
        jnp.int32
    )
    counts = jnp.where(
        leaf_slots < n_leaves, leaf_offsets[1:] - leaf_offsets[:-1], 0
    ).astype(jnp.int32)
    widths = tree_codes[1:] - tree_codes[:-1]
    leaf_level = jnp.zeros((max_leaves,), dtype=jnp.int32)
    for lvl in range(max_depth + 1):
        w_lvl = jnp.uint64(1) << jnp.uint64(dimension * (max_depth - lvl))
        leaf_level = jnp.where(
            (leaf_slots < n_leaves) & (widths == w_lvl), jnp.int32(lvl), leaf_level
        )
    return tree_codes, leaf_offsets, counts, leaf_level, n_leaves, overflow


def _cornerstone_build_node_table(
    tree_codes: Array,
    leaf_offsets: Array,
    leaf_level: Array,
    n_leaves: Array,
    *,
    dimension: int,
    max_depth: int,
    max_leaves: int,
    max_nodes: int,
    curve: SFCCurve,
    lower: tuple[float, ...],
    upper: tuple[float, ...],
    dtype: jnp.dtype,
) -> tuple[
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
    Array,
]:
    """Assemble flat pointer-free internal+leaf node spans via binary search."""
    branching = 1 << dimension
    leaf_slots = jnp.arange(max_leaves, dtype=jnp.int32)
    leaf_active = leaf_slots < n_leaves
    k_max = jnp.uint64(1) << jnp.uint64(dimension * max_depth)

    node_code_starts = jnp.full((max_nodes,), k_max, dtype=jnp.uint64)
    node_code_ends = jnp.full((max_nodes,), k_max, dtype=jnp.uint64)
    node_levels = jnp.zeros((max_nodes,), dtype=jnp.int32)
    node_is_leaf = jnp.zeros((max_nodes,), dtype=jnp.bool_)
    node_active = jnp.zeros((max_nodes,), dtype=jnp.bool_)
    parent_offsets = jnp.full((max_nodes,), -1, dtype=jnp.int32)
    node_children = jnp.full((max_nodes, branching), -1, dtype=jnp.int32)
    write_cursor = jnp.asarray(0, dtype=jnp.int32)
    node_overflow = jnp.asarray(False, dtype=jnp.bool_)
    prev_level_start = jnp.asarray(0, dtype=jnp.int32)
    prev_level_count = jnp.asarray(0, dtype=jnp.int32)
    prev_starts_buf = jnp.full((max_nodes,), k_max, dtype=jnp.uint64)

    for lvl in range(max_depth + 1):
        shift = jnp.uint64(dimension * (max_depth - lvl))
        width = jnp.uint64(1) << shift
        eligible = leaf_active & (leaf_level >= lvl)
        aligned = (tree_codes[:-1] >> shift) << shift
        prev_eligible = jnp.concatenate(
            (jnp.asarray([False], dtype=jnp.bool_), eligible[:-1])
        )
        prev_aligned = jnp.concatenate(
            (jnp.asarray([k_max], dtype=jnp.uint64), aligned[:-1])
        )
        is_new = eligible & (~prev_eligible | (aligned != prev_aligned))
        lvl_count = jnp.sum(is_new, dtype=jnp.int32)
        sel = jnp.nonzero(is_new, size=max_leaves, fill_value=0)[0]
        sel_valid = leaf_slots < lvl_count
        sel_starts = aligned[sel]
        sel_ends = sel_starts + width
        sel_is_leaf = leaf_level[sel] == lvl

        step_overflow = (write_cursor + lvl_count) > max_nodes
        node_overflow = node_overflow | step_overflow
        dst = write_cursor + leaf_slots
        can_write = sel_valid & (dst < max_nodes)
        safe_dst = jnp.where(can_write, dst, max_nodes)

        node_code_starts = node_code_starts.at[safe_dst].set(sel_starts, mode="drop")
        node_code_ends = node_code_ends.at[safe_dst].set(sel_ends, mode="drop")
        node_levels = node_levels.at[safe_dst].set(
            jnp.full((max_leaves,), lvl, dtype=jnp.int32), mode="drop"
        )
        node_is_leaf = node_is_leaf.at[safe_dst].set(sel_is_leaf, mode="drop")
        node_active = node_active.at[safe_dst].set(
            jnp.ones((max_leaves,), dtype=jnp.bool_), mode="drop"
        )

        if lvl > 0:
            p_shift = jnp.uint64(dimension * (max_depth - (lvl - 1)))
            p_aligned = (sel_starts >> p_shift) << p_shift
            p_rel = jnp.searchsorted(prev_starts_buf, p_aligned, side="left").astype(
                jnp.int32
            )
            p_rel = jnp.clip(p_rel, 0, jnp.maximum(prev_level_count - 1, 0))
            p_global = prev_level_start + p_rel
            parent_offsets = parent_offsets.at[safe_dst].set(p_global, mode="drop")
            octant = ((sel_starts >> shift) & jnp.uint64(branching - 1)).astype(jnp.int32)
            safe_p = jnp.where(can_write, p_global, max_nodes)
            node_children = node_children.at[safe_p, octant].set(dst, mode="drop")

        prev_starts_buf = (
            jnp.full((max_nodes,), k_max, dtype=jnp.uint64)
            .at[jnp.where(sel_valid & (leaf_slots < max_nodes), leaf_slots, max_nodes)]
            .set(sel_starts, mode="drop")
        )
        prev_level_start = write_cursor
        prev_level_count = jnp.minimum(lvl_count, max_nodes - write_cursor)
        write_cursor = jnp.minimum(write_cursor + lvl_count, max_nodes)

    node_leaf_starts = jnp.where(
        node_active,
        jnp.searchsorted(tree_codes, node_code_starts, side="left").astype(jnp.int32),
        0,
    )
    node_leaf_ends = jnp.where(
        node_active,
        jnp.searchsorted(tree_codes, node_code_ends, side="left").astype(jnp.int32),
        0,
    )
    node_particle_starts = leaf_offsets[jnp.clip(node_leaf_starts, 0, max_leaves)]
    node_particle_ends = leaf_offsets[jnp.clip(node_leaf_ends, 0, max_leaves)]

    # Exact dyadic cell centers and half-widths (valid for both Hilbert & Morton!).
    safe_starts = jnp.where(node_active, node_code_starts, jnp.uint64(0))
    decoded = _sfc_decode_isotropic(safe_starts, dimension, max_depth, curve)
    cell_shift = (max_depth - node_levels).astype(jnp.int64)
    lower_corner = (decoded >> cell_shift[:, None]) << cell_shift[:, None]
    lo_arr = jnp.asarray(lower, dtype=dtype)[None, :]
    hi_arr = jnp.asarray(upper, dtype=dtype)[None, :]
    extent = hi_arr - lo_arr
    res = jnp.asarray(float(1 << max_depth), dtype=dtype)
    phys_lower = lo_arr + extent * lower_corner.astype(dtype) / res
    phys_width = extent * jnp.exp2(-node_levels.astype(dtype))[:, None]
    node_centers = jnp.where(node_active[:, None], phys_lower + 0.5 * phys_width, 0.0)
    node_half_widths = jnp.where(node_active[:, None], 0.5 * phys_width, 0.0)
    total_nodes = jnp.sum(node_active, dtype=jnp.int32)
    return (
        node_code_starts,
        node_code_ends,
        node_levels,
        parent_offsets,
        node_children,
        node_is_leaf,
        node_active,
        node_leaf_starts,
        node_leaf_ends,
        node_particle_starts,
        node_particle_ends,
        node_centers,
        node_half_widths,
        total_nodes,
        node_overflow,
    )


@final
class CornerstoneOctreePlan(StrictModule, NonTrainableState):
    """Pure-JAX builder for pointer-free sorted SFC Cornerstone octrees."""

    lower: tuple[float, ...] = eqx.field(static=True)
    upper: tuple[float, ...] = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    max_depth: int = eqx.field(static=True)
    bucket_size: int = eqx.field(static=True)
    max_leaves: int = eqx.field(static=True)
    max_nodes: int = eqx.field(static=True)
    curve: SFCCurve = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        lower: Sequence[float],
        upper: Sequence[float],
        *,
        max_depth: int = 8,
        bucket_size: int = 8,
        max_leaves: int = 256,
        max_nodes: int | None = None,
        curve: SFCCurve = "hilbert",
    ) -> None:
        lo = tuple(float(v) for v in lower)
        hi = tuple(float(v) for v in upper)
        if len(lo) not in (2, 3) or len(hi) != len(lo):
            raise ValueError("CornerstoneOctreePlan supports 2-D and 3-D boxes.")
        lo_arr = np.asarray(lo, dtype=np.float64)
        hi_arr = np.asarray(hi, dtype=np.float64)
        if not np.all(np.isfinite(lo_arr)) or not np.all(np.isfinite(hi_arr)):
            raise ValueError("Cornerstone box bounds must be finite.")
        if np.any(hi_arr <= lo_arr):
            raise ValueError("Every Cornerstone upper bound must exceed lower.")
        dim = len(lo)
        depth = int(max_depth)
        bucket = int(bucket_size)
        leaves = int(max_leaves)
        nodes = (2 * leaves) if max_nodes is None else int(max_nodes)
        parsed_curve = parse(curve, SFCCurve, "curve")
        if depth < 1 or dim * depth > _MAX_SFC_BITS:
            raise ValueError("Cornerstone max_depth exceeds uint64 SFC bit budget.")
        if bucket < 1 or leaves < 1 or nodes < leaves:
            raise ValueError("Cornerstone bucket_size/max_leaves/max_nodes are invalid.")
        self.lower = lo
        self.upper = hi
        self.dimension = dim
        self.max_depth = depth
        self.bucket_size = bucket
        self.max_leaves = leaves
        self.max_nodes = nodes
        self.curve = parsed_curve
        self.plan_id = canonical_fingerprint(
            {
                "kind": "cornerstone-octree-plan",
                "lower": list(lo),
                "upper": list(hi),
                "max_depth": depth,
                "bucket_size": bucket,
                "max_leaves": leaves,
                "max_nodes": nodes,
                "curve": parsed_curve,
            }
        )

    def build(
        self,
        positions: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
    ) -> CornerstoneOctreeState:
        """Build a pointer-free sorted SFC Cornerstone octree (``jax.jit``-compatible)."""
        pos = jnp.asarray(positions)
        if pos.ndim != 2 or pos.shape[1] != self.dimension or pos.shape[0] < 1:
            raise ValueError(
                f"positions must have shape (N, {self.dimension}) with N >= 1."
            )
        dtype = pos.dtype
        n_pts = pos.shape[0]
        active = (
            jnp.ones((n_pts,), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        if active.shape != (n_pts,):
            raise ValueError("active_mask must have shape (N,).")
        lo = jnp.asarray(self.lower, dtype=dtype)
        hi = jnp.asarray(self.upper, dtype=dtype)
        extent = hi - lo
        finite = jnp.all(jnp.isfinite(pos), axis=-1)
        safe_pos = jnp.where(finite[:, None], pos, lo[None, :])
        in_box = finite & jnp.all(
            (safe_pos >= lo[None, :]) & (safe_pos < hi[None, :]), axis=-1
        )
        valid = active & in_box
        res = float(1 << self.max_depth)
        norm = (safe_pos - lo[None, :]) / extent[None, :]
        int_coords = jnp.clip(
            jnp.floor(norm * res).astype(jnp.int64), 0, (1 << self.max_depth) - 1
        )
        int_coords = jnp.where(valid[:, None], int_coords, jnp.int64(0))
        codes = _sfc_encode_isotropic(int_coords, self.max_depth, self.curve)
        k_max = jnp.uint64(1) << jnp.uint64(self.dimension * self.max_depth)
        sort_keys = jnp.where(valid, codes, k_max)
        stable_ids = jnp.arange(n_pts, dtype=jnp.int32)
        order = jnp.lexsort((stable_ids, sort_keys, (~valid).astype(jnp.int32))).astype(
            jnp.int32
        )
        inverse = jnp.zeros_like(order).at[order].set(stable_ids)
        sorted_codes = codes[order]
        sorted_padded = sort_keys[order]
        sorted_positions = safe_pos[order]
        sorted_active = valid[order]

        tree_codes, leaf_offsets, counts, leaf_level, n_leaves, leaf_overflow = (
            _cornerstone_refine_leaves(
                sorted_padded,
                dimension=self.dimension,
                max_depth=self.max_depth,
                bucket_size=self.bucket_size,
                max_leaves=self.max_leaves,
            )
        )
        (
            node_code_starts,
            node_code_ends,
            node_levels,
            parent_offsets,
            node_children,
            node_is_leaf,
            node_active,
            node_leaf_starts,
            node_leaf_ends,
            node_particle_starts,
            node_particle_ends,
            node_centers,
            node_half_widths,
            total_nodes,
            node_overflow,
        ) = _cornerstone_build_node_table(
            tree_codes,
            leaf_offsets,
            leaf_level,
            n_leaves,
            dimension=self.dimension,
            max_depth=self.max_depth,
            max_leaves=self.max_leaves,
            max_nodes=self.max_nodes,
            curve=self.curve,
            lower=self.lower,
            upper=self.upper,
            dtype=dtype,
        )
        all_active_in_domain = jnp.all(~active | in_box)
        successful = all_active_in_domain & ~leaf_overflow & ~node_overflow
        evidence = CornerstoneOctreeEvidence(
            leaf_count=n_leaves,
            node_count=total_nodes,
            active_points=jnp.sum(valid, dtype=jnp.int32),
            max_leaf_count=jnp.max(counts, initial=0).astype(jnp.int32),
            leaf_overflow=leaf_overflow,
            node_overflow=node_overflow,
            successful=successful,
        )
        return CornerstoneOctreeState(
            tree_codes=tree_codes,
            leaf_offsets=leaf_offsets,
            counts=counts,
            level=leaf_level,
            leaf_active=jnp.arange(self.max_leaves, dtype=jnp.int32) < n_leaves,
            n_leaves=n_leaves,
            node_code_starts=node_code_starts,
            node_code_ends=node_code_ends,
            node_levels=node_levels,
            parent_offsets=parent_offsets,
            node_children=node_children,
            node_is_leaf=node_is_leaf,
            node_active=node_active,
            node_leaf_starts=node_leaf_starts,
            node_leaf_ends=node_leaf_ends,
            node_particle_starts=node_particle_starts,
            node_particle_ends=node_particle_ends,
            node_centers=node_centers,
            node_half_widths=node_half_widths,
            sorted_codes=sorted_codes,
            sorted_positions=sorted_positions,
            sorted_active=sorted_active,
            storage_to_logical=order,
            logical_to_storage=inverse,
            evidence=evidence,
            max_depth=self.max_depth,
            dimension=self.dimension,
            bucket_size=self.bucket_size,
            curve=self.curve,
        )

    def compute_multipoles(
        self,
        tree: CornerstoneOctreeState,
        masses: ArrayLike,
        /,
    ) -> CornerstoneMultipoles:
        """Compute bottom-up node masses, centers of mass, and traceless quadrupoles."""
        mass = jnp.asarray(masses, dtype=tree.sorted_positions.dtype)
        if mass.shape != (tree.sorted_positions.shape[0],):
            raise ValueError("masses must match tree particle count.")
        dtype = tree.sorted_positions.dtype
        dim = self.dimension
        sorted_mass = jnp.where(tree.sorted_active, mass[tree.storage_to_logical], 0.0)
        eye_d = jnp.eye(dim, dtype=dtype)

        # Prefix sums give O(1) exact particle-range reduction for every leaf/node!
        p_mass_prefix = jnp.concatenate(
            (jnp.zeros((1,), dtype=dtype), jnp.cumsum(sorted_mass))
        )
        p_mpos_prefix = jnp.concatenate(
            (
                jnp.zeros((1, dim), dtype=dtype),
                jnp.cumsum(sorted_mass[:, None] * tree.sorted_positions, axis=0),
            ),
            axis=0,
        )
        node_mass = jnp.where(
            tree.node_active,
            p_mass_prefix[tree.node_particle_ends]
            - p_mass_prefix[tree.node_particle_starts],
            0.0,
        )
        safe_mass = jnp.where(node_mass > 0.0, node_mass, 1.0)
        node_mpos = jnp.where(
            tree.node_active[:, None],
            p_mpos_prefix[tree.node_particle_ends]
            - p_mpos_prefix[tree.node_particle_starts],
            0.0,
        )
        node_com = jnp.where(
            (node_mass > 0.0)[:, None], node_mpos / safe_mass[:, None], 0.0
        )

        # Exact prefix-sum second moments yield O(1) traceless quadrupole per node.
        p_outer = (
            sorted_mass[:, None, None]
            * tree.sorted_positions[:, :, None]
            * tree.sorted_positions[:, None, :]
        )
        p_outer_prefix = jnp.concatenate(
            (
                jnp.zeros((1, dim, dim), dtype=dtype),
                jnp.cumsum(p_outer, axis=0),
            ),
            axis=0,
        )
        raw_second = jnp.where(
            tree.node_active[:, None, None],
            p_outer_prefix[tree.node_particle_ends]
            - p_outer_prefix[tree.node_particle_starts],
            0.0,
        )
        centered_second = (
            raw_second
            - node_mass[:, None, None] * node_com[:, :, None] * node_com[:, None, :]
        )
        trace_second = jnp.trace(centered_second, axis1=-2, axis2=-1)
        node_quad = jnp.where(
            (node_mass > 0.0)[:, None, None],
            3.0 * centered_second - trace_second[:, None, None] * eye_d[None, :, :],
            0.0,
        )
        return CornerstoneMultipoles(
            node_mass=node_mass,
            node_center_of_mass=node_com,
            node_quadrupole=node_quad,
            sorted_masses=sorted_mass,
        )

    def evaluate_reference_gravity(
        self,
        tree: CornerstoneOctreeState,
        multipoles: CornerstoneMultipoles,
        /,
        *,
        gravitational_constant: float = 1.0,
        softening: float = 1.0e-3,
        opening_angle: float = 0.5,
        use_quadrupole: bool = True,
        allowed_node_mask: ArrayLike | None = None,
    ) -> Array:
        """Evaluate exact top-down tree gravity (reference for BFS & Focused LET parity)."""
        if not math.isfinite(softening) or softening < 0.0:
            raise ValueError("softening must be finite and non-negative.")
        if not math.isfinite(opening_angle) or opening_angle < 0.0:
            raise ValueError("opening_angle must be finite and non-negative.")
        dtype = tree.sorted_positions.dtype
        zero = jnp.asarray(0.0, dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        n_pts = tree.sorted_positions.shape[0]
        n_nodes = self.max_nodes
        g_const = jnp.asarray(gravitational_constant, dtype=dtype)
        eps_sq = jnp.asarray(softening**2, dtype=dtype)
        theta = jnp.asarray(opening_angle, dtype=dtype)
        allowed = (
            tree.node_active
            if allowed_node_mask is None
            else (tree.node_active & jnp.asarray(allowed_node_mask, dtype=jnp.bool_))
        )
        node_size = jnp.asarray(2.0, dtype=dtype) * jnp.max(
            tree.node_half_widths, axis=-1
        )
        node_valid = allowed & (multipoles.node_mass > zero)
        sorted_idx = jnp.arange(n_pts, dtype=jnp.int32)
        # Map every storage particle to its containing occupied leaf node index.
        leaf_mask = (
            tree.node_active
            & tree.node_is_leaf
            & (tree.node_particle_ends > tree.node_particle_starts)
        )
        leaf_starts = jnp.where(leaf_mask, tree.node_particle_starts, n_pts)
        # Every storage slot belongs to a unique leaf node in [0, n_nodes).
        order_leaves = jnp.argsort(leaf_starts)
        sorted_leaf_starts = leaf_starts[order_leaves]
        pt_leaf_slot = jnp.clip(
            jnp.searchsorted(sorted_leaf_starts, sorted_idx, side="right") - 1,
            0,
            n_nodes - 1,
        )
        leaf_nodes_by_pt = order_leaves[pt_leaf_slot]

        def eval_one(target_storage: Array) -> Array:
            t_pos = tree.sorted_positions[target_storage]
            t_act = tree.sorted_active[target_storage]
            disp = multipoles.node_center_of_mass - t_pos[None, :]
            r2 = jnp.sum(disp * disp, axis=-1) + eps_sq
            r2_pos = r2 > zero
            safe_r2 = jnp.where(r2_pos, r2, one)
            safe_r = jnp.sqrt(safe_r2)
            r = jnp.where(r2_pos, safe_r, zero)
            contains = (target_storage >= tree.node_particle_starts) & (
                target_storage < tree.node_particle_ends
            )
            accept = node_valid & ~tree.node_is_leaf & ~contains & (node_size < theta * r)

            def prop_blocked(node: Array, blocked: Array) -> Array:
                parent = tree.parent_offsets[node]
                safe_p = jnp.maximum(parent, 0)
                val = (parent >= 0) & (blocked[safe_p] | accept[safe_p])
                return blocked.at[node].set(val)

            blocked = jax.lax.fori_loop(
                0, n_nodes, prop_blocked, jnp.zeros((n_nodes,), dtype=jnp.bool_)
            )
            sel_far = t_act & accept & ~blocked & r2_pos
            sel_leaf = t_act & node_valid & tree.node_is_leaf & ~blocked

            inv_r3 = jnp.where(sel_far, safe_r2 ** jnp.asarray(-1.5, dtype=dtype), zero)
            far_contrib = g_const * multipoles.node_mass[:, None] * disp * inv_r3[:, None]
            if use_quadrupole:
                q_r = contract("nij,nj->ni", multipoles.node_quadrupole, disp)
                r_q_r = jnp.sum(disp * q_r, axis=-1)
                inv_r5 = jnp.where(
                    sel_far, safe_r ** jnp.asarray(-5.0, dtype=dtype), zero
                )
                inv_r7 = jnp.where(
                    sel_far, safe_r ** jnp.asarray(-7.0, dtype=dtype), zero
                )
                far_contrib = far_contrib + g_const * (
                    jnp.asarray(2.5, dtype=dtype) * (r_q_r * inv_r7)[:, None] * disp
                    - q_r * inv_r5[:, None]
                )
            far_acc = jnp.sum(jnp.where(sel_far[:, None], far_contrib, zero), axis=0)

            direct_mask = (
                t_act
                & tree.sorted_active
                & sel_leaf[leaf_nodes_by_pt]
                & (sorted_idx != target_storage)
            )
            p_disp = tree.sorted_positions - t_pos[None, :]
            p_r2 = jnp.sum(p_disp * p_disp, axis=-1) + eps_sq
            p_valid = direct_mask & (p_r2 > zero)
            safe_p_r2 = jnp.where(p_valid, p_r2, one)
            p_inv_r3 = jnp.where(
                p_valid, safe_p_r2 ** jnp.asarray(-1.5, dtype=dtype), zero
            )
            p_contrib = (
                g_const * multipoles.sorted_masses[:, None] * p_disp * p_inv_r3[:, None]
            )
            direct_acc = jnp.sum(jnp.where(p_valid[:, None], p_contrib, zero), axis=0)
            return far_acc + direct_acc

        sorted_acc = jax.vmap(eval_one)(sorted_idx)
        logical_acc = (
            jnp.zeros_like(tree.sorted_positions)
            .at[tree.storage_to_logical]
            .set(sorted_acc)
        )
        return logical_acc


@final
class FocusedOctreeLETEvidence(StrictModule, NonTrainableState):
    """Peer-only Locally Essential Tree coverage and compression diagnostics."""

    num_ranks: Array
    local_node_counts: Array
    peer_node_counts: Array
    focused_node_counts: Array
    total_active_nodes: Array
    compression_ratio: Array
    successful: Array


@final
class FocusedOctreeLETState(StrictModule):
    """Per-rank focused Locally Essential Tree masks and SFC domain bounds."""

    rank_code_bounds: Array
    particle_ranks: Array
    rank_box_lower: Array
    rank_box_upper: Array
    local_node_mask: Array
    peer_focus_mask: Array
    focused_node_mask: Array
    remote_particle_mask: Array
    evidence: FocusedOctreeLETEvidence


def _min_point_to_box_distance(
    points: Array, box_lower: Array, box_upper: Array
) -> Array:
    """Minimum Euclidean distance from each point to axis-aligned box ``[lo, hi]``."""
    delta = jnp.maximum(
        jnp.maximum(box_lower - points, points - box_upper),
        jnp.zeros_like(points),
    )
    sq = jnp.sum(delta * delta, axis=-1)
    safe_sq = jnp.where(sq > 0.0, sq, 1.0)
    return jnp.where(sq > 0.0, jnp.sqrt(safe_sq), 0.0)


@final
class FocusedOctreeLETPlan(StrictModule, NonTrainableState):
    """Peer-only Locally Essential Tree (LET) exchange plan across logical/sharded ranks.

    Partitions the Cornerstone SFC domain across ``num_ranks`` peers, identifies
    the minimal MAC-required remote octree cells (``peer_focus_mask``) per rank,
    and merges local + peer essential cells into a compact focused octree giving
    exact parity with global tree evaluation.
    """

    num_ranks: int = eqx.field(static=True)
    opening_angle: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        num_ranks: int,
        *,
        opening_angle: float = 0.5,
    ) -> None:
        ranks = int(num_ranks)
        theta = float(opening_angle)
        if ranks < 1:
            raise ValueError("num_ranks must be at least 1.")
        if not math.isfinite(theta) or not (0.0 < theta < 1.0):
            raise ValueError("opening_angle must lie strictly in (0, 1).")
        self.num_ranks = ranks
        self.opening_angle = theta
        self.plan_id = canonical_fingerprint(
            {
                "kind": "focused-octree-let-plan",
                "num_ranks": ranks,
                "opening_angle": theta,
            }
        )

    def build(
        self,
        tree: CornerstoneOctreeState,
        multipoles: CornerstoneMultipoles | None = None,
        /,
    ) -> FocusedOctreeLETState:
        """Partition SFC domain and compute minimal per-rank ``peer_focus_mask``."""
        dtype = tree.sorted_positions.dtype
        n_pts = tree.sorted_positions.shape[0]
        n_nodes = tree.node_active.shape[0]
        dim = tree.dimension
        r_count = self.num_ranks
        k_max = jnp.uint64(1) << jnp.uint64(dim * tree.max_depth)
        active_total = jnp.sum(tree.sorted_active, dtype=jnp.int32)

        # Partition sorted active particles evenly across ranks along the SFC.
        split_indices = (
            jnp.arange(r_count + 1, dtype=jnp.int32) * active_total
        ) // r_count
        interior_idx = jnp.clip(split_indices[1:-1], 0, n_pts - 1)
        interior_codes = jnp.where(
            split_indices[1:-1] < active_total,
            tree.sorted_codes[interior_idx],
            k_max,
        )
        rank_bounds = jnp.concatenate(
            (
                jnp.asarray([0], dtype=jnp.uint64),
                interior_codes,
                jnp.asarray([k_max], dtype=jnp.uint64),
            )
        )
        # Ensure non-decreasing rank boundaries.
        rank_bounds = jax.lax.associative_scan(jnp.maximum, rank_bounds)

        storage_idx = jnp.arange(n_pts, dtype=jnp.int32)
        particle_ranks_sorted = jnp.clip(
            jnp.searchsorted(split_indices[1:], storage_idx, side="right"),
            0,
            r_count - 1,
        ).astype(jnp.int32)
        particle_ranks = (
            jnp.zeros((n_pts,), dtype=jnp.int32)
            .at[tree.storage_to_logical]
            .set(particle_ranks_sorted)
        )

        # Compute tight physical bounding box for each rank's owned particles.
        inf = jnp.asarray(jnp.inf, dtype=dtype)
        neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)

        def rank_box(r: Array) -> tuple[Array, Array]:
            owned = tree.sorted_active & (particle_ranks_sorted == r)
            lo = jnp.min(jnp.where(owned[:, None], tree.sorted_positions, inf), axis=0)
            hi = jnp.max(
                jnp.where(owned[:, None], tree.sorted_positions, neg_inf), axis=0
            )
            has_pts = jnp.any(owned)
            return jnp.where(has_pts, lo, 0.0), jnp.where(has_pts, hi, 0.0)

        rank_ids = jnp.arange(r_count, dtype=jnp.int32)
        rank_lo, rank_hi = jax.vmap(rank_box)(rank_ids)

        node_size = 2.0 * jnp.max(tree.node_half_widths, axis=-1)
        theta = jnp.asarray(self.opening_angle, dtype=dtype)
        use_com = multipoles is not None
        node_ref_point = (
            multipoles.node_center_of_mass
            if multipoles is not None
            else tree.node_centers
        )
        node_occupied = (
            (multipoles.node_mass > 0.0)
            if multipoles is not None
            else (tree.node_particle_ends > tree.node_particle_starts)
        )

        def build_rank_let(
            r: Array, r_lo: Array, r_hi: Array
        ) -> tuple[Array, Array, Array, Array]:
            p_start = split_indices[r]
            p_end = split_indices[r + 1]
            # Local nodes overlap rank r's owned sorted particle span [p_start, p_end).
            overlaps_local = (
                tree.node_active
                & (tree.node_particle_ends > p_start)
                & (tree.node_particle_starts < p_end)
            )
            if use_com:
                min_dist = _min_point_to_box_distance(
                    node_ref_point, r_lo[None, :], r_hi[None, :]
                )
            else:
                # Conservative box-to-box minimum distance guarantees any internal CoM satisfies MAC.
                node_lo = tree.node_centers - tree.node_half_widths
                node_hi = tree.node_centers + tree.node_half_widths
                gap = jnp.maximum(
                    jnp.maximum(r_lo[None, :] - node_hi, node_lo - r_hi[None, :]),
                    0.0,
                )
                sq = jnp.sum(gap * gap, axis=-1)
                safe_sq = jnp.where(sq > 0.0, sq, 1.0)
                min_dist = jnp.where(sq > 0.0, jnp.sqrt(safe_sq), 0.0)

            remote_accept = (
                tree.node_active
                & node_occupied
                & ~overlaps_local
                & ~tree.node_is_leaf
                & (node_size < theta * min_dist)
            )

            # Prune descendants of remote nodes already accepted for all of rank r.
            def prop_pruned(node: Array, pruned: Array) -> Array:
                parent = tree.parent_offsets[node]
                safe_p = jnp.maximum(parent, 0)
                val = (parent >= 0) & (pruned[safe_p] | remote_accept[safe_p])
                return pruned.at[node].set(val)

            pruned = jax.lax.fori_loop(
                0, n_nodes, prop_pruned, jnp.zeros((n_nodes,), dtype=jnp.bool_)
            )
            peer_focus = tree.node_active & node_occupied & ~overlaps_local & ~pruned
            focused = overlaps_local | peer_focus

            # Remote particles are needed for all unpruned focused leaves (both peer
            # leaves and local leaves that straddle a rank boundary).
            need_leaf = focused & tree.node_is_leaf
            leaf_starts = jnp.where(need_leaf, tree.node_particle_starts, n_pts)
            leaf_ends = jnp.where(need_leaf, tree.node_particle_ends, 0)
            in_needed_leaf = jnp.any(
                (storage_idx[None, :] >= leaf_starts[:, None])
                & (storage_idx[None, :] < leaf_ends[:, None]),
                axis=0,
            )
            remote_needed = (
                tree.sorted_active & in_needed_leaf & (particle_ranks_sorted != r)
            )
            remote_pts_logical = (
                jnp.zeros((n_pts,), dtype=jnp.bool_)
                .at[tree.storage_to_logical]
                .set(remote_needed)
            )
            return overlaps_local, peer_focus, focused, remote_pts_logical

        local_mask, peer_mask, focused_mask, remote_pt_mask = jax.vmap(build_rank_let)(
            rank_ids, rank_lo, rank_hi
        )
        local_counts = jnp.sum(local_mask, axis=1, dtype=jnp.int32)
        peer_counts = jnp.sum(peer_mask, axis=1, dtype=jnp.int32)
        focused_counts = jnp.sum(focused_mask, axis=1, dtype=jnp.int32)
        total_active = jnp.sum(tree.node_active, dtype=jnp.int32)
        safe_total = jnp.maximum(
            total_active.astype(dtype), jnp.asarray(1.0, dtype=dtype)
        )
        compression = jnp.mean(focused_counts.astype(dtype)) / safe_total
        evidence = FocusedOctreeLETEvidence(
            num_ranks=jnp.asarray(r_count, dtype=jnp.int32),
            local_node_counts=local_counts,
            peer_node_counts=peer_counts,
            focused_node_counts=focused_counts,
            total_active_nodes=total_active,
            compression_ratio=compression,
            successful=tree.evidence.successful,
        )
        return FocusedOctreeLETState(
            rank_code_bounds=rank_bounds,
            particle_ranks=particle_ranks,
            rank_box_lower=rank_lo,
            rank_box_upper=rank_hi,
            local_node_mask=local_mask,
            peer_focus_mask=peer_mask,
            focused_node_mask=focused_mask,
            remote_particle_mask=remote_pt_mask,
            evidence=evidence,
        )

    def evaluate_focused_gravity(
        self,
        let_state: FocusedOctreeLETState,
        tree_plan: CornerstoneOctreePlan,
        tree: CornerstoneOctreeState,
        multipoles: CornerstoneMultipoles,
        /,
        *,
        gravitational_constant: float = 1.0,
        softening: float = 1.0e-3,
        use_quadrupole: bool = True,
    ) -> Array:
        """Evaluate gravity independently per rank on its compact focused LET."""
        n_pts = tree.sorted_positions.shape[0]
        dim = tree.dimension
        dtype = tree.sorted_positions.dtype
        output = jnp.zeros((n_pts, dim), dtype=dtype)
        for rank in range(self.num_ranks):
            rank_acc = tree_plan.evaluate_reference_gravity(
                tree,
                multipoles,
                gravitational_constant=gravitational_constant,
                softening=softening,
                opening_angle=self.opening_angle,
                use_quadrupole=use_quadrupole,
                allowed_node_mask=let_state.focused_node_mask[rank],
            )
            owned = let_state.particle_ranks == rank
            output = jnp.where(owned[:, None], rank_acc, output)
        return output


@final
class SuperclusterLayout(StrictModule):
    """Contiguous fixed-size supercluster tiles and per-cluster AABBs."""

    cluster_positions: Array
    cluster_masses: Array
    cluster_active: Array
    cluster_ids: Array
    aabb_min: Array
    aabb_max: Array
    cluster_valid: Array
    permutation: Array
    point_count: int = eqx.field(static=True)


@final
class SuperclusterP2PResult(StrictModule):
    """Block-tiled supercluster P2P accelerations, potentials, and culling evidence."""

    acceleration: Array
    potential: Array
    evaluated_cluster_pairs: Array
    culled_cluster_pairs: Array
    total_cluster_pairs: Array
    pair_overflow: Array
    finite: Array
    successful: Array


@final
class SuperclusterPairKernelPlan(StrictModule, NonTrainableState):
    """Pall & Hess (2013) / Keller et al. (2023) ``B x B`` (default ``8 x 8``) supercluster tiled P2P plan.

    Packs SFC-sorted particles into contiguous fixed-size superclusters of
    ``cluster_size`` particles, computes cluster AABBs for ``O((N/B)^2)``
    cluster-pair culling, and executes vectorized ``B x B`` tile kernels via
    ``phydrax.ein.contract`` and ``jax.vmap`` with exact direct-P2P parity.
    """

    cluster_size: int = eqx.field(static=True)
    gravitational_constant: float = eqx.field(static=True)
    softening: float = eqx.field(static=True)
    cutoff: float | None = eqx.field(static=True)
    max_cluster_pairs: int | None = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        cluster_size: int = 8,
        gravitational_constant: float = 1.0,
        softening: float = 1.0e-3,
        cutoff: float | None = None,
        max_cluster_pairs: int | None = None,
    ) -> None:
        c_size = int(cluster_size)
        gravity = float(gravitational_constant)
        eps = float(softening)
        cut = None if cutoff is None else float(cutoff)
        max_pairs = None if max_cluster_pairs is None else int(max_cluster_pairs)
        invalid = (
            c_size < 1
            or not math.isfinite(gravity)
            or gravity <= 0.0
            or not math.isfinite(eps)
            or eps <= 0.0
            or (cut is not None and (not math.isfinite(cut) or cut <= 0.0))
            or (max_pairs is not None and max_pairs < 1)
        )
        if invalid:
            raise ValueError("SuperclusterPairKernelPlan parameters are invalid.")
        self.cluster_size = c_size
        self.gravitational_constant = gravity
        self.softening = eps
        self.cutoff = cut
        self.max_cluster_pairs = max_pairs
        self.plan_id = canonical_fingerprint(
            {
                "kind": "supercluster-pair-kernel-plan",
                "cluster_size": c_size,
                "gravitational_constant": gravity,
                "softening": eps,
                "cutoff": cut,
                "max_cluster_pairs": max_pairs,
            }
        )

    def pack_superclusters(
        self,
        positions: ArrayLike,
        masses: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
        permutation: ArrayLike | None = None,
    ) -> SuperclusterLayout:
        """Group particles into contiguous ``cluster_size`` tiles with AABBs."""
        pos = jnp.asarray(positions)
        if pos.ndim != 2 or pos.shape[0] < 1:
            raise ValueError("positions must have shape (N, dim) with N >= 1.")
        dtype = pos.dtype
        n_pts, dim = pos.shape
        mass = jnp.asarray(masses, dtype=dtype)
        if mass.shape != (n_pts,):
            raise ValueError("masses must have shape (N,).")
        active = (
            jnp.ones((n_pts,), dtype=jnp.bool_)
            if active_mask is None
            else jnp.asarray(active_mask, dtype=jnp.bool_)
        )
        if active.shape != (n_pts,):
            raise ValueError("active_mask must have shape (N,).")
        perm = (
            jnp.arange(n_pts, dtype=jnp.int32)
            if permutation is None
            else jnp.asarray(permutation, dtype=jnp.int32)
        )
        if perm.shape != (n_pts,):
            raise ValueError("permutation must have shape (N,).")

        ord_pos = pos[perm]
        ord_mass = jnp.where(active[perm], mass[perm], 0.0)
        ord_act = active[perm]
        ord_ids = perm

        b = self.cluster_size
        n_clusters = (n_pts + b - 1) // b
        pad = n_clusters * b - n_pts
        c_pos = jnp.pad(ord_pos, ((0, pad), (0, 0))).reshape((n_clusters, b, dim))
        c_mass = jnp.pad(ord_mass, (0, pad)).reshape((n_clusters, b))
        c_act = jnp.pad(ord_act, (0, pad), constant_values=False).reshape((n_clusters, b))
        c_ids = jnp.pad(ord_ids, (0, pad), constant_values=-1).reshape((n_clusters, b))

        inf = jnp.asarray(jnp.inf, dtype=dtype)
        neg_inf = jnp.asarray(-jnp.inf, dtype=dtype)
        c_valid = jnp.any(c_act, axis=1)
        aabb_min = jnp.min(jnp.where(c_act[:, :, None], c_pos, inf), axis=1)
        aabb_max = jnp.max(jnp.where(c_act[:, :, None], c_pos, neg_inf), axis=1)
        aabb_min = jnp.where(c_valid[:, None], aabb_min, 0.0)
        aabb_max = jnp.where(c_valid[:, None], aabb_max, 0.0)
        return SuperclusterLayout(
            cluster_positions=c_pos,
            cluster_masses=c_mass,
            cluster_active=c_act,
            cluster_ids=c_ids,
            aabb_min=aabb_min,
            aabb_max=aabb_max,
            cluster_valid=c_valid,
            permutation=perm,
            point_count=n_pts,
        )

    def cull_cluster_pairs(
        self, layout: SuperclusterLayout, /
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Perform ``O((N/B)^2)`` AABB-to-AABB cluster-pair culling."""
        n_clusters = layout.cluster_valid.shape[0]
        gap = jnp.maximum(
            jnp.maximum(
                layout.aabb_min[:, None, :] - layout.aabb_max[None, :, :],
                layout.aabb_min[None, :, :] - layout.aabb_max[:, None, :],
            ),
            0.0,
        )
        min_dist_sq = jnp.sum(gap * gap, axis=-1)
        pair_mat = layout.cluster_valid[:, None] & layout.cluster_valid[None, :]
        if self.cutoff is not None:
            pair_mat = pair_mat & (min_dist_sq <= self.cutoff**2)
        total_pairs = jnp.asarray(n_clusters * n_clusters, dtype=jnp.int32)
        required = jnp.sum(pair_mat, dtype=jnp.int32)
        pair_cap = (
            n_clusters * n_clusters
            if self.max_cluster_pairs is None
            else self.max_cluster_pairs
        )
        tgt_idx, src_idx = jnp.nonzero(pair_mat, size=pair_cap, fill_value=0)
        pair_valid = jnp.arange(pair_cap, dtype=jnp.int32) < jnp.minimum(
            required, pair_cap
        )
        overflow = required > pair_cap
        return (
            tgt_idx.astype(jnp.int32),
            src_idx.astype(jnp.int32),
            pair_valid,
            required,
            overflow | (total_pairs < 0),
        )

    def evaluate(
        self,
        positions: ArrayLike,
        masses: ArrayLike,
        /,
        *,
        active_mask: ArrayLike | None = None,
        permutation: ArrayLike | None = None,
    ) -> SuperclusterP2PResult:
        """Execute block-tiled ``B x B`` supercluster P2P kernel with exact parity."""
        layout = self.pack_superclusters(
            positions, masses, active_mask=active_mask, permutation=permutation
        )
        tgt_clusters, src_clusters, pair_valid, required, overflow = (
            self.cull_cluster_pairs(layout)
        )
        dtype = layout.cluster_positions.dtype
        g_const = jnp.asarray(self.gravitational_constant, dtype=dtype)
        eps_sq = jnp.asarray(self.softening**2, dtype=dtype)
        cut_sq = (
            None
            if self.cutoff is None
            else jnp.asarray(self.cutoff**2 + self.softening**2, dtype=dtype)
        )

        def tile_kernel(t_idx: Array, s_idx: Array, valid: Array) -> tuple[Array, Array]:
            t_pos = layout.cluster_positions[t_idx]
            s_pos = layout.cluster_positions[s_idx]
            s_mass = layout.cluster_masses[s_idx]
            t_act = layout.cluster_active[t_idx]
            s_act = layout.cluster_active[s_idx]
            t_id = layout.cluster_ids[t_idx]
            s_id = layout.cluster_ids[s_idx]
            disp = s_pos[None, :, :] - t_pos[:, None, :]
            r2 = jnp.sum(disp * disp, axis=-1) + eps_sq
            mask = (
                valid & t_act[:, None] & s_act[None, :] & (t_id[:, None] != s_id[None, :])
            )
            if cut_sq is not None:
                mask = mask & (r2 <= cut_sq)
            weights = jnp.where(mask, g_const * s_mass[None, :] * (r2 ** (-1.5)), 0.0)
            tile_acc = contract("ij,ijd->id", weights, disp)
            pot_w = jnp.where(mask, -g_const / jnp.sqrt(r2), 0.0)
            tile_pot = contract("ij,j->i", pot_w, s_mass)
            return tile_acc, tile_pot

        tile_accs, tile_pots = jax.vmap(tile_kernel)(
            tgt_clusters, src_clusters, pair_valid
        )
        n_clusters = layout.cluster_positions.shape[0]
        dim = layout.cluster_positions.shape[2]
        c_acc = (
            jnp.zeros((n_clusters, self.cluster_size, dim), dtype=dtype)
            .at[tgt_clusters]
            .add(jnp.where(pair_valid[:, None, None], tile_accs, 0.0))
        )
        c_pot = (
            jnp.zeros((n_clusters, self.cluster_size), dtype=dtype)
            .at[tgt_clusters]
            .add(jnp.where(pair_valid[:, None], tile_pots, 0.0))
        )
        flat_acc = c_acc.reshape((-1, dim))[: layout.point_count]
        flat_pot = c_pot.reshape((-1,))[: layout.point_count]
        logical_acc = jnp.zeros_like(flat_acc).at[layout.permutation].set(flat_acc)
        logical_pot = jnp.zeros_like(flat_pot).at[layout.permutation].set(flat_pot)
        total_pairs = jnp.asarray(n_clusters * n_clusters, dtype=jnp.int32)
        evaluated = jnp.minimum(required, pair_valid.shape[0])
        culled = jnp.maximum(total_pairs - required, 0)
        finite = jnp.all(jnp.isfinite(logical_acc)) & jnp.all(jnp.isfinite(logical_pot))
        successful = finite & ~overflow
        return SuperclusterP2PResult(
            acceleration=logical_acc,
            potential=logical_pot,
            evaluated_cluster_pairs=evaluated,
            culled_cluster_pairs=culled,
            total_cluster_pairs=total_pairs,
            pair_overflow=overflow,
            finite=finite,
            successful=successful,
        )


@final
class WarpBFSTraversalEvidence(StrictModule, NonTrainableState):
    """Queue occupancy and interaction diagnostics for level-by-level BFS traversal."""

    m2p_interactions: Array
    p2p_interactions: Array
    max_frontier_occupancy: Array
    frontier_capacity: Array
    frontier_overflow: Array
    finite: Array
    successful: Array


@final
class WarpBFSTraversalResult(StrictModule):
    """Accelerations and traversal diagnostics from Bedorf et al. (2014) BFS tree traversal."""

    acceleration: Array
    evidence: WarpBFSTraversalEvidence
    successful: Array


@final
class WarpBFSTreeTraversalPlan(StrictModule, NonTrainableState):
    """Bedorf et al. (2014) level-by-level BFS segmented tree traversal (P2P + M2P).

    Maintains fixed-capacity active frontier queues per level, evaluates MAC
    admissibility in parallel across the entire frontier, accumulates far M2P
    and direct leaf P2P interactions, and expands children into the next level's
    frontier via pure-JAX ``jax.lax.scan`` (zero recursive pointer chasing).
    """

    gravitational_constant: float = eqx.field(static=True)
    softening: float = eqx.field(static=True)
    opening_angle: float = eqx.field(static=True)
    use_quadrupole: bool = eqx.field(static=True)
    frontier_capacity: int = eqx.field(static=True)
    warp_size: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        gravitational_constant: float = 1.0,
        softening: float = 1.0e-3,
        opening_angle: float = 0.5,
        use_quadrupole: bool = True,
        frontier_capacity: int = 128,
        warp_size: int = 16,
    ) -> None:
        gravity = float(gravitational_constant)
        eps = float(softening)
        theta = float(opening_angle)
        f_cap = int(frontier_capacity)
        w_size = int(warp_size)
        invalid = (
            not math.isfinite(gravity)
            or gravity <= 0.0
            or not math.isfinite(eps)
            or eps <= 0.0
            or not math.isfinite(theta)
            or not (0.0 < theta < 1.0)
            or f_cap < 1
            or w_size < 1
        )
        if invalid:
            raise ValueError("WarpBFSTreeTraversalPlan parameters are invalid.")
        self.gravitational_constant = gravity
        self.softening = eps
        self.opening_angle = theta
        self.use_quadrupole = bool(use_quadrupole)
        self.frontier_capacity = f_cap
        self.warp_size = w_size
        self.plan_id = canonical_fingerprint(
            {
                "kind": "warp-bfs-tree-traversal-plan",
                "gravitational_constant": gravity,
                "softening": eps,
                "opening_angle": theta,
                "use_quadrupole": bool(use_quadrupole),
                "frontier_capacity": f_cap,
                "warp_size": w_size,
            }
        )

    def evaluate(
        self,
        tree: CornerstoneOctreeState,
        multipoles: CornerstoneMultipoles,
        /,
        *,
        allowed_node_mask: ArrayLike | None = None,
        max_leaf_particles: int | None = None,
    ) -> WarpBFSTraversalResult:
        """Execute level-by-level ``jax.lax.scan`` BFS traversal for all targets."""
        dtype = tree.sorted_positions.dtype
        n_pts, dim = tree.sorted_positions.shape
        g_const = jnp.asarray(self.gravitational_constant, dtype=dtype)
        eps_sq = jnp.asarray(self.softening**2, dtype=dtype)
        theta = jnp.asarray(self.opening_angle, dtype=dtype)
        allowed = (
            tree.node_active
            if allowed_node_mask is None
            else (tree.node_active & jnp.asarray(allowed_node_mask, dtype=jnp.bool_))
        )
        node_valid_table = allowed & (multipoles.node_mass > 0.0)
        node_size_table = 2.0 * jnp.max(tree.node_half_widths, axis=-1)
        f_cap = self.frontier_capacity
        f_slots = jnp.arange(f_cap, dtype=jnp.int32)
        leaf_width = (
            tree.bucket_size if max_leaf_particles is None else int(max_leaf_particles)
        )
        if leaf_width < 1:
            raise ValueError("max_leaf_particles must be at least 1.")
        leaf_offsets = jnp.arange(leaf_width, dtype=jnp.int32)
        num_levels = tree.max_depth + 1

        def traverse_target(
            inputs: tuple[Array, Array, Array],
        ) -> tuple[Array, Array, Array, Array, Array]:
            t_pos, t_storage, t_active = inputs
            init_queue = jnp.full((f_cap,), -1, dtype=jnp.int32).at[0].set(0)
            init_count = jnp.where(t_active & node_valid_table[0], 1, 0).astype(jnp.int32)
            init_carry = (
                init_queue,
                init_count,
                jnp.zeros((dim,), dtype=dtype),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0, dtype=jnp.int32),
                init_count,
                jnp.asarray(False, dtype=jnp.bool_),
            )

            def bfs_level(
                carry: tuple[Array, Array, Array, Array, Array, Array, Array],
                _: Array,
            ) -> tuple[tuple[Array, Array, Array, Array, Array, Array, Array], None]:
                queue, q_count, acc, m2p_cnt, p2p_cnt, max_occ, overflow = carry
                in_q = (f_slots < q_count) & (queue >= 0)
                safe_q = jnp.maximum(queue, 0)
                valid_node = in_q & node_valid_table[safe_q]
                is_leaf = tree.node_is_leaf[safe_q]

                disp = multipoles.node_center_of_mass[safe_q] - t_pos[None, :]
                r2 = jnp.sum(disp * disp, axis=-1) + eps_sq
                r = jnp.sqrt(r2)
                contains = (t_storage >= tree.node_particle_starts[safe_q]) & (
                    t_storage < tree.node_particle_ends[safe_q]
                )
                accept_m2p = (
                    valid_node
                    & ~is_leaf
                    & ~contains
                    & (node_size_table[safe_q] < theta * r)
                )
                eval_leaf = valid_node & is_leaf
                open_node = valid_node & ~is_leaf & ~accept_m2p

                # Vectorized M2P over frontier.
                m2p_w = jnp.where(
                    accept_m2p,
                    g_const * multipoles.node_mass[safe_q] * (r2 ** (-1.5)),
                    0.0,
                )
                acc_m2p = contract("f,fd->d", m2p_w, disp)
                if self.use_quadrupole:
                    q_r = contract("fij,fj->fi", multipoles.node_quadrupole[safe_q], disp)
                    r_q_r = jnp.sum(disp * q_r, axis=-1)
                    quad_term = g_const * (
                        2.5 * r_q_r[:, None] * disp / (r[:, None] ** 7)
                        - q_r / (r[:, None] ** 5)
                    )
                    acc_m2p = acc_m2p + jnp.sum(
                        jnp.where(accept_m2p[:, None], quad_term, 0.0), axis=0
                    )

                # Vectorized coalesced leaf P2P over frontier.
                p_starts = tree.node_particle_starts[safe_q]
                p_ends = tree.node_particle_ends[safe_q]
                leaf_truncated = jnp.any(eval_leaf & ((p_ends - p_starts) > leaf_width))
                p_slots = p_starts[:, None] + leaf_offsets[None, :]
                safe_p = jnp.clip(p_slots, 0, n_pts - 1)
                p_valid = (
                    eval_leaf[:, None]
                    & (p_slots < p_ends[:, None])
                    & tree.sorted_active[safe_p]
                    & (p_slots != t_storage)
                )
                p_disp = tree.sorted_positions[safe_p] - t_pos[None, None, :]
                p_r2 = jnp.sum(p_disp * p_disp, axis=-1) + eps_sq
                p_w = jnp.where(
                    p_valid,
                    g_const * multipoles.sorted_masses[safe_p] * (p_r2 ** (-1.5)),
                    0.0,
                )
                acc_p2p = contract("fb,fbd->d", p_w, p_disp)

                # Expand opened internal nodes into next level's BFS frontier.
                children = tree.node_children[safe_q]
                child_valid = open_node[:, None] & (children >= 0)
                flat_children = children.reshape((-1,))
                flat_valid = child_valid.reshape((-1,))
                req_next = jnp.sum(flat_valid, dtype=jnp.int32)
                sel = jnp.nonzero(flat_valid, size=f_cap, fill_value=0)[0]
                nxt_count = jnp.minimum(req_next, f_cap)
                nxt_queue = jnp.where(f_slots < nxt_count, flat_children[sel], -1)
                nxt_carry = (
                    nxt_queue,
                    nxt_count,
                    acc + acc_m2p + acc_p2p,
                    m2p_cnt + jnp.sum(accept_m2p, dtype=jnp.int32),
                    p2p_cnt + jnp.sum(p_valid, dtype=jnp.int32),
                    jnp.maximum(max_occ, req_next),
                    overflow | (req_next > f_cap) | leaf_truncated,
                )
                return nxt_carry, None

            final_carry, _ = jax.lax.scan(
                bfs_level, init_carry, jnp.arange(num_levels, dtype=jnp.int32)
            )
            _, rem_q, acc, m2p_cnt, p2p_cnt, max_occ, overflow = final_carry
            return acc, m2p_cnt, p2p_cnt, max_occ, overflow | (rem_q > 0)

        sorted_acc, m2p_cnts, p2p_cnts, max_occs, overflows = jax.lax.map(
            traverse_target,
            (
                tree.sorted_positions,
                jnp.arange(n_pts, dtype=jnp.int32),
                tree.sorted_active,
            ),
            batch_size=min(self.warp_size, n_pts),
        )
        logical_acc = (
            jnp.zeros_like(tree.sorted_positions)
            .at[tree.storage_to_logical]
            .set(sorted_acc)
        )
        any_overflow = jnp.any(overflows)
        finite = jnp.all(jnp.isfinite(logical_acc))
        successful = tree.evidence.successful & finite & ~any_overflow
        evidence = WarpBFSTraversalEvidence(
            m2p_interactions=jnp.sum(m2p_cnts, dtype=jnp.int32),
            p2p_interactions=jnp.sum(p2p_cnts, dtype=jnp.int32),
            max_frontier_occupancy=jnp.max(max_occs, initial=0).astype(jnp.int32),
            frontier_capacity=jnp.asarray(f_cap, dtype=jnp.int32),
            frontier_overflow=any_overflow,
            finite=finite,
            successful=successful,
        )
        return WarpBFSTraversalResult(
            acceleration=logical_acc,
            evidence=evidence,
            successful=successful,
        )


__all__ = [
    "AnisotropicHilbertAddressPlan",
    "CornerstoneMultipoles",
    "CornerstoneOctreeEvidence",
    "CornerstoneOctreePlan",
    "CornerstoneOctreeState",
    "FocusedOctreeLETEvidence",
    "FocusedOctreeLETPlan",
    "FocusedOctreeLETState",
    "HilbertEncoding",
    "SFCCurve",
    "SuperclusterLayout",
    "SuperclusterP2PResult",
    "SuperclusterPairKernelPlan",
    "WarpBFSTraversalEvidence",
    "WarpBFSTraversalResult",
    "WarpBFSTreeTraversalPlan",
    "decode_hilbert_keys",
    "encode_hilbert_keys",
]
