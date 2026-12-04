#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._compute._coloring import (
    color_periodic_seams,
    coloring_compute_available,
)
from .._fingerprint import canonical_fingerprint
from .._trainable import NonTrainableState
from ..typing import parse
from ._costs import PreconditionerCostEstimate
from ._materialization import MaterializationPolicy
from ._operators import AbstractLinearOperator, estimate_operator_action_cost
from ._preconditioner_properties import PreconditionerProperties
from ._preconditioners import _prepared_action_cost, AbstractPreconditioner
from ._preconditioning import (
    AbstractPreconditionerBuilder,
    PlannedPreconditionerSetup,
    PreconditionerRefreshPolicy,
)
from ._spaces import (
    _coordinate_dtype,
    _has_euclidean_pairing,
    AbstractVectorSpace,
    ArraySpace,
)
from ._tridiagonal_lines import (
    BlockTridiagonalFactor,
    factor_block_tridiagonal,
    solve_factored_block_tridiagonal,
    TridiagonalLineMethod,
)


LineProbingStencil: TypeAlias = Literal["isolated-1d", "star-1", "moore-1", "diamond-2"]


def _positive_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an exact integer.")
    if value < 1:
        raise ValueError(f"{name} must be positive.")
    return value


def _validate_group_slice(item: object, component_count: int, /) -> slice:
    if not isinstance(item, slice):
        raise TypeError("Every entry in group_slices must be a slice.")
    if item.step is not None:
        if isinstance(item.step, bool) or not isinstance(item.step, int):
            raise TypeError("group_slices step must be an exact integer or None.")
        if item.step != 1:
            raise ValueError("group_slices must use unit stride.")
    for name, endpoint in (("start", item.start), ("stop", item.stop)):
        if endpoint is None:
            continue
        if isinstance(endpoint, bool) or not isinstance(endpoint, int):
            raise TypeError(f"group_slices {name} must be an exact integer or None.")
        if endpoint < -component_count or endpoint > component_count:
            raise ValueError(
                f"group_slices {name} ({endpoint}) is out of bounds for "
                f"{component_count} components."
            )
    start, stop, _ = item.indices(component_count)
    if stop <= start:
        raise ValueError("Every group slice must be nonempty.")
    return slice(start, stop)


def _normalize_group_slices(
    group_slices: Sequence[slice] | None,
    component_count: int,
    /,
) -> tuple[slice, ...]:
    if group_slices is None:
        return (slice(0, component_count),)
    if not group_slices:
        raise ValueError("group_slices must contain at least one slice.")
    normalized: list[slice] = []
    covered = np.zeros((component_count,), dtype=np.bool_)
    for item in group_slices:
        resolved = _validate_group_slice(item, component_count)
        if np.any(covered[resolved.start : resolved.stop]):
            raise ValueError("group_slices must be pairwise disjoint.")
        covered[resolved.start : resolved.stop] = True
        normalized.append(resolved)
    if not bool(np.all(covered)):
        raise ValueError("group_slices must partition all component indices.")
    return tuple(normalized)


def _slices_in_contiguous_order(
    group_slices: tuple[slice, ...],
    component_count: int,
    /,
) -> bool:
    cursor = 0
    for item in group_slices:
        if item.start != cursor:
            return False
        cursor = item.stop
    return cursor == component_count


def _stencil_offsets(
    ndim: int,
    line_axis: int,
    stencil: LineProbingStencil,
    /,
) -> tuple[tuple[int, ...], ...]:
    match stencil:
        case "isolated-1d":
            zero = [0] * ndim
            left = list(zero)
            left[line_axis] = -1
            right = list(zero)
            right[line_axis] = 1
            return (tuple(left), tuple(zero), tuple(right))
        case "star-1":
            offsets: list[tuple[int, ...]] = [(0,) * ndim]
            for axis in range(ndim):
                for delta in (-1, 1):
                    point = [0] * ndim
                    point[axis] = delta
                    offsets.append(tuple(point))
            return tuple(offsets)
        case "moore-1":
            return tuple(itertools.product((-1, 0, 1), repeat=ndim))
        case "diamond-2":
            return tuple(
                point
                for point in itertools.product((-2, -1, 0, 1, 2), repeat=ndim)
                if sum(abs(delta) for delta in point) <= 2
            )
        case _:
            assert_never(stencil)


def _base_lattice_coloring(
    grid_shape: tuple[int, ...],
    line_axis: int,
    stencil: LineProbingStencil,
    /,
) -> tuple[np.ndarray, tuple[int, ...]]:
    ndim = len(grid_shape)
    coords = np.indices(grid_shape, dtype=np.int32)
    match stencil:
        case "isolated-1d":
            colors = coords[line_axis] % 3
            periods = tuple(3 if axis == line_axis else 1 for axis in range(ndim))
            return colors.astype(np.int32), periods
        case "star-1":
            modulus = 2 * ndim + 1
            accum = np.zeros(grid_shape, dtype=np.int32)
            for axis in range(ndim):
                accum = accum + (axis + 1) * coords[axis]
            colors = accum % modulus
            periods = tuple(
                modulus // math.gcd(modulus, axis + 1) for axis in range(ndim)
            )
            return colors.astype(np.int32), periods
        case "moore-1":
            accum = np.zeros(grid_shape, dtype=np.int32)
            for axis in range(ndim):
                accum = accum * 3 + (coords[axis] % 3)
            periods = (3,) * ndim
            return accum.astype(np.int32), periods
        case "diamond-2":
            if ndim == 1:
                return (coords[0] % 5).astype(np.int32), (5,)
            if ndim == 2:
                return ((coords[0] + 5 * coords[1]) % 13).astype(np.int32), (13, 13)
            if ndim == 3:
                return ((coords[0] + 4 * coords[1] + 10 * coords[2]) % 27).astype(
                    np.int32
                ), (27, 27, 27)
            return np.full(grid_shape, -1, dtype=np.int32), (0,) * ndim
        case _:
            assert_never(stencil)


def _shift_colors(
    colors: np.ndarray,
    offset: tuple[int, ...],
    periodic_axes: tuple[bool, ...],
    /,
) -> np.ndarray:
    """Return ``colors[r - offset]`` with ``-1`` for out-of-bounds non-periodic cells."""
    shifted = colors
    for axis, delta in enumerate(offset):
        if delta == 0:
            continue
        length = shifted.shape[axis]
        if periodic_axes[axis]:
            shifted = np.roll(shifted, delta, axis=axis)
        else:
            out = np.full_like(shifted, -1)
            if abs(delta) < length:
                dst_slices: list[slice] = [slice(None)] * shifted.ndim
                src_slices: list[slice] = [slice(None)] * shifted.ndim
                if delta > 0:
                    dst_slices[axis] = slice(delta, length)
                    src_slices[axis] = slice(0, length - delta)
                else:
                    dst_slices[axis] = slice(0, length + delta)
                    src_slices[axis] = slice(-delta, length)
                out[tuple(dst_slices)] = shifted[tuple(src_slices)]
            shifted = out
    return shifted


def _verify_coloring_collision_free(
    colors: np.ndarray,
    offsets: tuple[tuple[int, ...], ...],
    periodic_axes: tuple[bool, ...],
    /,
) -> None:
    """Exhaustively verify that no two distinct stencil neighbors share a color."""
    if np.any(colors < 0):
        raise RuntimeError("Coloring verification failed: uncolored grid cell found.")
    grid_shape = colors.shape
    ndim = len(grid_shape)
    shifted_tables = [_shift_colors(colors, offset, periodic_axes) for offset in offsets]
    count = len(offsets)
    for first in range(count):
        offset_a = offsets[first]
        table_a = shifted_tables[first]
        for second in range(first + 1, count):
            offset_b = offsets[second]
            same_cell = all(
                ((offset_a[axis] - offset_b[axis]) % grid_shape[axis] == 0)
                if periodic_axes[axis]
                else (offset_a[axis] == offset_b[axis])
                for axis in range(ndim)
            )
            if same_cell:
                continue
            table_b = shifted_tables[second]
            collision = (table_a != -1) & (table_b != -1) & (table_a == table_b)
            if bool(np.any(collision)):
                raise RuntimeError(
                    "Coloring verification failed: distinct stencil neighbors "
                    f"{offset_a} and {offset_b} share a color on grid {grid_shape} "
                    f"with periodic_axes={periodic_axes}."
                )


def _seam_cell_mask(
    colors: np.ndarray,
    offsets: tuple[tuple[int, ...], ...],
    periodic_axes: tuple[bool, ...],
    axis_periods: tuple[int, ...],
    /,
) -> np.ndarray | None:
    grid_shape = colors.shape
    ndim = len(grid_shape)
    radii = tuple(max(abs(offset[axis]) for offset in offsets) for axis in range(ndim))
    needs_seam = tuple(
        (axis_periods[axis] == 0)
        or (
            periodic_axes[axis]
            and (
                grid_shape[axis] % axis_periods[axis] != 0
                or grid_shape[axis] <= 2 * radii[axis]
            )
        )
        for axis in range(ndim)
    )
    if not any(needs_seam):
        return None
    seam_mask = colors < 0
    coords = np.indices(grid_shape, dtype=np.int32)
    for axis in range(ndim):
        if not needs_seam[axis]:
            continue
        if axis_periods[axis] == 0 or grid_shape[axis] <= 2 * radii[axis]:
            seam_mask |= np.ones(grid_shape, dtype=np.bool_)
        else:
            seam_mask |= coords[axis] >= (grid_shape[axis] - 2 * radii[axis])
    return seam_mask


def _neighbor_cell(
    cell: tuple[int, ...],
    delta: tuple[int, ...],
    grid_shape: tuple[int, ...],
    periodic_axes: tuple[bool, ...],
    /,
) -> tuple[int, ...] | None:
    neighbor: list[int] = []
    for axis, (coord_value, step) in enumerate(zip(cell, delta, strict=True)):
        coord = coord_value + step
        size = grid_shape[axis]
        if periodic_axes[axis]:
            coord %= size
        elif coord < 0 or coord >= size:
            return None
        neighbor.append(coord)
    return tuple(neighbor)


def _first_available_color(
    colors: np.ndarray,
    cell: tuple[int, ...],
    diff_offsets: list[tuple[int, ...]],
    grid_shape: tuple[int, ...],
    periodic_axes: tuple[bool, ...],
    /,
) -> int:
    forbidden: set[int] = set()
    for delta in diff_offsets:
        neighbor = _neighbor_cell(cell, delta, grid_shape, periodic_axes)
        if neighbor is None or neighbor == cell:
            continue
        color_value = int(colors[neighbor])
        if color_value >= 0:
            forbidden.add(color_value)
    chosen = 0
    while chosen in forbidden:
        chosen += 1
    return chosen


def _resolve_periodic_seams(
    colors: np.ndarray,
    offsets: tuple[tuple[int, ...], ...],
    periodic_axes: tuple[bool, ...],
    axis_periods: tuple[int, ...],
    /,
) -> np.ndarray:
    seam_mask = _seam_cell_mask(colors, offsets, periodic_axes, axis_periods)
    if seam_mask is None:
        return colors
    grid_shape = colors.shape
    ndim = len(grid_shape)
    diff_offsets = sorted(
        {
            tuple(offset_a[axis] - offset_b[axis] for axis in range(ndim))
            for offset_a in offsets
            for offset_b in offsets
            if offset_a != offset_b
        }
    )
    if coloring_compute_available():
        diff_arr = np.asarray(diff_offsets, dtype=np.int32).reshape((-1, ndim))
        return color_periodic_seams(
            grid_shape,
            periodic_axes,
            seam_mask,
            diff_arr,
            colors,
        )
    result = colors.copy()
    result[seam_mask] = -1
    for raw_index in np.argwhere(seam_mask):
        cell = tuple(int(coord) for coord in raw_index)
        result[cell] = _first_available_color(
            result, cell, diff_offsets, grid_shape, periodic_axes
        )
    return result


@final
@dataclass(frozen=True, slots=True)
class _LineProbingSchedule:
    colors: np.ndarray
    left_colors: np.ndarray
    right_colors: np.ndarray
    num_colors: int


@functools.lru_cache(maxsize=64)
def _build_probing_schedule(
    grid_shape: tuple[int, ...],
    line_axis: int,
    stencil: LineProbingStencil,
    periodic_axes: tuple[bool, ...],
    /,
) -> _LineProbingSchedule:
    offsets = _stencil_offsets(len(grid_shape), line_axis, stencil)
    base_colors, axis_periods = _base_lattice_coloring(grid_shape, line_axis, stencil)
    resolved = _resolve_periodic_seams(
        base_colors,
        offsets,
        periodic_axes,
        axis_periods,
    )
    unique_colors, inverse = np.unique(resolved, return_inverse=True)
    compacted = inverse.reshape(grid_shape).astype(np.int32)
    _verify_coloring_collision_free(compacted, offsets, periodic_axes)

    line_length = grid_shape[line_axis]
    left_colors = np.full(grid_shape, -1, dtype=np.int32)
    right_colors = np.full(grid_shape, -1, dtype=np.int32)
    if line_length > 1:
        dst_left: list[slice] = [slice(None)] * len(grid_shape)
        src_left: list[slice] = [slice(None)] * len(grid_shape)
        dst_left[line_axis] = slice(1, line_length)
        src_left[line_axis] = slice(0, line_length - 1)
        left_colors[tuple(dst_left)] = compacted[tuple(src_left)]

        dst_right: list[slice] = [slice(None)] * len(grid_shape)
        src_right: list[slice] = [slice(None)] * len(grid_shape)
        dst_right[line_axis] = slice(0, line_length - 1)
        src_right[line_axis] = slice(1, line_length)
        right_colors[tuple(dst_right)] = compacted[tuple(src_right)]

    compacted.setflags(write=False)
    left_colors.setflags(write=False)
    right_colors.setflags(write=False)
    return _LineProbingSchedule(
        colors=compacted,
        left_colors=left_colors,
        right_colors=right_colors,
        num_colors=unique_colors.shape[0],
    )


def _factor_storage_bytes(
    grid_shape: tuple[int, ...],
    line_axis: int,
    group_slices: tuple[slice, ...],
    method: TridiagonalLineMethod,
    itemsize: int,
    /,
) -> int:
    line_length = grid_shape[line_axis]
    transverse = math.prod(grid_shape) // line_length
    int_itemsize = jnp.dtype(jnp.int32).itemsize
    total = 0
    for item in group_slices:
        width = item.stop - item.start
        match method:
            case "cyclic-reduction":
                even_blocks = 0
                odd_blocks = 0
                length = line_length
                while length > 1:
                    even_blocks += (length + 1) // 2
                    odd_blocks += length // 2
                    length //= 2
                # Even levels store (de_factors, l_even, u_even) + de_perm;
                # odd levels store (l_odd, u_odd); root stores 1 factor + 1 perm.
                total += transverse * (
                    (3 * even_blocks + 2 * odd_blocks + 1) * width * width * itemsize
                    + (even_blocks + 1) * width * int_itemsize
                )
            case "thomas":
                # Stores (thomas_factors, thomas_lower, thomas_gain) + thomas_perm.
                total += transverse * (
                    3 * line_length * width * width * itemsize
                    + line_length * width * int_itemsize
                )
            case _:
                assert_never(method)
    return total


def _fixed_line_properties() -> PreconditionerProperties:
    return PreconditionerProperties(
        linear=True,
        stationary=True,
        evidence={"linear": "construction", "stationary": "construction"},
    )


def _factor_dtype(factor: BlockTridiagonalFactor, /) -> jnp.dtype:
    array = (
        factor.root_factors
        if factor.method == "cyclic-reduction"
        else factor.thomas_factors
    )
    if array is None:
        raise RuntimeError("Invalid BlockTridiagonalFactor state.")
    return array.dtype


def _validate_line_factors(
    factors: Sequence[BlockTridiagonalFactor],
    grid_shape: tuple[int, ...] | None,
    line_axis: int | None,
    /,
) -> tuple[tuple[BlockTridiagonalFactor, ...], tuple[int, ...], int, jnp.dtype]:
    factor_tuple = tuple(factors)
    if not factor_tuple:
        raise ValueError("factors must contain at least one BlockTridiagonalFactor.")
    if not all(isinstance(item, BlockTridiagonalFactor) for item in factor_tuple):
        raise TypeError("Every factor must be a BlockTridiagonalFactor.")
    first = factor_tuple[0]
    inferred_grid = (
        first.batch_shape[: first.axis]
        + (first.line_length,)
        + first.batch_shape[first.axis :]
    )
    resolved_grid = inferred_grid if grid_shape is None else tuple(grid_shape)
    if line_axis is None:
        expected_axis = first.axis
    else:
        if isinstance(line_axis, bool) or not isinstance(line_axis, int):
            raise TypeError("line_axis must be an exact integer or None.")
        expected_axis = line_axis + len(resolved_grid) if line_axis < 0 else line_axis
    if expected_axis != first.axis:
        raise ValueError("line_axis must match the factored line axis.")
    if resolved_grid != inferred_grid:
        raise ValueError("grid_shape must match the factored line and batch shapes.")
    first_dtype = _factor_dtype(first)
    for item in factor_tuple[1:]:
        if (
            item.axis != first.axis
            or item.line_length != first.line_length
            or item.batch_shape != first.batch_shape
        ):
            raise ValueError("All factors must share one grid layout and line axis.")
        if _factor_dtype(item) != first_dtype:
            raise TypeError("All factors must share one coordinate dtype.")
    return factor_tuple, resolved_grid, expected_axis, first_dtype


def _resolve_line_group_slices(
    factors: tuple[BlockTridiagonalFactor, ...],
    group_slices: Sequence[slice] | None,
    /,
) -> tuple[tuple[slice, ...], int]:
    if group_slices is None:
        cursor = 0
        inferred: list[slice] = []
        for item in factors:
            inferred.append(slice(cursor, cursor + item.block_size))
            cursor += item.block_size
        return tuple(inferred), cursor
    component_count = sum(item.block_size for item in factors)
    resolved = _normalize_group_slices(group_slices, component_count)
    if len(resolved) != len(factors):
        raise ValueError("group_slices length must match factors length.")
    for item, group_slice in zip(factors, resolved, strict=True):
        if group_slice.stop - group_slice.start != item.block_size:
            raise ValueError("Each group slice width must match its factor block_size.")
    return resolved, component_count


def _resolve_line_space(
    space: AbstractVectorSpace | None,
    grid_shape: tuple[int, ...],
    component_count: int,
    dtype: jnp.dtype,
    /,
) -> AbstractVectorSpace:
    space_ = (
        ArraySpace((*grid_shape, component_count), dtype=dtype)
        if space is None
        else space
    )
    if not isinstance(space_, AbstractVectorSpace):
        raise TypeError("space must be an AbstractVectorSpace or None.")
    expected_size = math.prod(grid_shape) * component_count
    if space_.size != expected_size:
        raise ValueError(
            f"space size ({space_.size}) must match grid_shape * component_count ({expected_size})."
        )
    if _coordinate_dtype(space_) != dtype:
        raise TypeError("space coordinate dtype must match the factor dtype.")
    return space_


@final
class BlockTridiagonalLinePreconditioner(AbstractPreconditioner, NonTrainableState):
    """Prepared block-tridiagonal line preconditioner with exact adjoint action."""

    factors: tuple[BlockTridiagonalFactor, ...]
    group_slices: tuple[slice, ...] = eqx.field(static=True)
    line_axis: int = eqx.field(static=True)
    grid_shape: tuple[int, ...] = eqx.field(static=True)
    component_count: int = eqx.field(static=True)
    builder_id: str | None = eqx.field(static=True)

    def __init__(
        self,
        factors: Sequence[BlockTridiagonalFactor],
        /,
        *,
        space: AbstractVectorSpace | None = None,
        grid_shape: tuple[int, ...] | None = None,
        group_slices: Sequence[slice] | None = None,
        line_axis: int | None = None,
        builder_id: str | None = None,
        preconditioner_id: str | None = None,
    ) -> None:
        factor_tuple, resolved_grid, expected_axis, first_dtype = _validate_line_factors(
            factors, grid_shape, line_axis
        )
        resolved_slices, component_count = _resolve_line_group_slices(
            factor_tuple, group_slices
        )
        space_ = _resolve_line_space(space, resolved_grid, component_count, first_dtype)

        self.factors = factor_tuple
        self.group_slices = resolved_slices
        self.line_axis = expected_axis
        self.grid_shape = resolved_grid
        self.component_count = component_count
        self.builder_id = builder_id
        self.space = space_
        self.properties = _fixed_line_properties()
        if preconditioner_id is None:
            self.preconditioner_id = canonical_fingerprint(
                {
                    "kind": "block-tridiagonal-line-preconditioner",
                    "space": space_.space_id,
                    "grid_shape": list(resolved_grid),
                    "line_axis": expected_axis,
                    "groups": [[item.start, item.stop] for item in resolved_slices],
                    "methods": [item.method for item in factor_tuple],
                    "builder": builder_id,
                }
            )
        else:
            identifier = str(preconditioner_id)
            if not identifier:
                raise ValueError("preconditioner_id must be non-empty.")
            self.preconditioner_id = identifier

    @property
    def preparation_failed(self) -> Array:
        return ~jnp.all(jnp.stack([factor.successful for factor in self.factors]))

    def _apply_coordinates(
        self,
        residual: PyTree[Any],
        /,
        *,
        adjoint: bool,
    ) -> PyTree[Array]:
        coordinates = self.space.flatten(self.space.validate(residual))
        field = coordinates.reshape((*self.grid_shape, self.component_count))
        solved_groups: list[Array] = []
        for factor, group_slice in zip(self.factors, self.group_slices, strict=True):
            rhs_group = field[..., group_slice]
            result = solve_factored_block_tridiagonal(
                factor,
                rhs_group,
                adjoint=adjoint,
                compute_residual=False,
            )
            invalid = jnp.full((), jnp.nan, dtype=result.value.dtype)
            solved_groups.append(jnp.where(result.successful, result.value, invalid))
        if len(solved_groups) == 1:
            combined = solved_groups[0]
        elif _slices_in_contiguous_order(self.group_slices, self.component_count):
            combined = jnp.concatenate(solved_groups, axis=-1)
        else:
            combined = jnp.zeros_like(field)
            for group_slice, group_value in zip(
                self.group_slices, solved_groups, strict=True
            ):
                combined = combined.at[..., group_slice].set(group_value)
        return self.space.unflatten(combined.reshape((-1,)))

    def apply(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        del iteration
        return self._apply_coordinates(residual, adjoint=False)

    def apply_adjoint(
        self,
        residual: PyTree[Any],
        /,
        *,
        iteration: ArrayLike | None = None,
    ) -> PyTree[Array]:
        """Apply the exact pairing adjoint of the block-tridiagonal inverse."""
        del iteration
        if _has_euclidean_pairing(self.space):
            return self._apply_coordinates(residual, adjoint=True)
        covector = self.space.riesz(residual)
        solved = self._apply_coordinates(covector, adjoint=True)
        return self.space.inverse_riesz(solved)

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        del materialization
        return _prepared_action_cost(
            self,
            setup_operator,
            apply_workspace_multiplier=3,
            reason="block-tridiagonal line factors and solve workspace",
        )


def _probe_group_tridiagonal_blocks(
    setup_operator: AbstractLinearOperator,
    schedule: _LineProbingSchedule,
    grid_shape: tuple[int, ...],
    component_count: int,
    group_slice: slice,
    /,
) -> tuple[Array, Array, Array]:
    """Probe exact ``(lower, diagonal, upper)`` blocks for one component group."""
    dtype = _coordinate_dtype(setup_operator.source)
    width = group_slice.stop - group_slice.start
    start = group_slice.start
    colors = jnp.asarray(schedule.colors, dtype=jnp.int32)
    left_colors = jnp.asarray(schedule.left_colors, dtype=jnp.int32)
    right_colors = jnp.asarray(schedule.right_colors, dtype=jnp.int32)
    block_shape = (*grid_shape, width, width)
    zero_blocks = jnp.zeros(block_shape, dtype=dtype)
    local_indices = jnp.arange(width, dtype=jnp.int32)
    color_indices = jnp.arange(schedule.num_colors, dtype=jnp.int32)

    def probe_color(
        carry: tuple[Array, Array, Array],
        color_id: Array,
    ) -> tuple[tuple[Array, Array, Array], None]:
        lower_acc, diag_acc, upper_acc = carry
        spatial_mask = (colors == color_id).astype(dtype)

        def probe_component(local_col: Array) -> Array:
            comp_index = jnp.asarray(start, dtype=jnp.int32) + local_col
            basis = jnp.zeros((*grid_shape, component_count), dtype=dtype)
            basis = basis.at[..., comp_index].set(spatial_mask)
            response = setup_operator.target.flatten(
                setup_operator.mv(setup_operator.source.unflatten(basis.reshape((-1,))))
            )
            return response.reshape((*grid_shape, component_count))[..., group_slice]

        # Output shape: (*grid_shape, row_comp=width, col_comp=width).
        columns = jax.vmap(probe_component, in_axes=0, out_axes=-1)(local_indices)
        diag_mask = (colors == color_id)[..., None, None]
        lower_mask = (left_colors == color_id)[..., None, None]
        upper_mask = (right_colors == color_id)[..., None, None]
        next_diag = jnp.where(diag_mask, columns, diag_acc)
        next_lower = jnp.where(lower_mask, columns, lower_acc)
        next_upper = jnp.where(upper_mask, columns, upper_acc)
        return (next_lower, next_diag, next_upper), None

    (lower, diagonal, upper), _ = jax.lax.scan(
        probe_color,
        (zero_blocks, zero_blocks, zero_blocks),
        color_indices,
    )
    return lower, diagonal, upper


@final
class ProbedBlockTridiagonalPreconditionerBuilder(AbstractPreconditionerBuilder):
    """Matrix-free stencil-colored probing builder for block-tridiagonal lines."""

    grid_shape: tuple[int, ...] = eqx.field(static=True)
    component_count: int = eqx.field(static=True)
    line_axis: int = eqx.field(static=True)
    stencil: LineProbingStencil = eqx.field(static=True)
    periodic_axes: tuple[bool, ...] = eqx.field(static=True)
    group_slices: tuple[slice, ...] = eqx.field(static=True)
    method: TridiagonalLineMethod = eqx.field(static=True)
    pivot_tolerance: float = eqx.field(static=True)
    num_colors: int = eqx.field(static=True)
    _builder_id: str = eqx.field(static=True)

    def __init__(
        self,
        grid_shape: tuple[int, ...],
        component_count: int,
        line_axis: int,
        *,
        stencil: LineProbingStencil = "star-1",
        periodic_axes: tuple[bool, ...] | None = None,
        group_slices: tuple[slice, ...] | None = None,
        method: TridiagonalLineMethod = "cyclic-reduction",
        pivot_tolerance: float = 1.0e-14,
    ) -> None:
        if not grid_shape:
            raise ValueError("grid_shape must contain at least one spatial axis.")
        resolved_shape = tuple(
            _positive_int(extent, f"grid_shape[{index}]")
            for index, extent in enumerate(grid_shape)
        )
        ndim = len(resolved_shape)
        components = _positive_int(component_count, "component_count")
        if isinstance(line_axis, bool) or not isinstance(line_axis, int):
            raise TypeError("line_axis must be an exact integer.")
        resolved_axis = line_axis + ndim if line_axis < 0 else line_axis
        if not 0 <= resolved_axis < ndim:
            raise ValueError(
                f"line_axis {line_axis} is out of bounds for {ndim} spatial axes."
            )
        resolved_stencil = parse(stencil, LineProbingStencil, "stencil")
        if periodic_axes is None:
            resolved_periodic = (False,) * ndim
        else:
            if len(periodic_axes) != ndim:
                raise ValueError("periodic_axes length must match len(grid_shape).")
            if not all(isinstance(flag, bool) for flag in periodic_axes):
                raise TypeError("periodic_axes entries must be booleans.")
            resolved_periodic = tuple(periodic_axes)
        resolved_slices = _normalize_group_slices(group_slices, components)
        resolved_method = parse(method, TridiagonalLineMethod, "method")
        if isinstance(pivot_tolerance, bool) or not isinstance(
            pivot_tolerance, (int, float, np.integer, np.floating)
        ):
            raise TypeError("pivot_tolerance must be a real number.")
        tolerance = float(pivot_tolerance)
        if not math.isfinite(tolerance) or tolerance < 0.0:
            raise ValueError("pivot_tolerance must be finite and non-negative.")

        schedule = _build_probing_schedule(
            resolved_shape,
            resolved_axis,
            resolved_stencil,
            resolved_periodic,
        )
        self.grid_shape = resolved_shape
        self.component_count = components
        self.line_axis = resolved_axis
        self.stencil = resolved_stencil
        self.periodic_axes = resolved_periodic
        self.group_slices = resolved_slices
        self.method = resolved_method
        self.pivot_tolerance = tolerance
        self.num_colors = schedule.num_colors
        self._builder_id = canonical_fingerprint(
            {
                "kind": "probed-block-tridiagonal-preconditioner-builder",
                "grid_shape": list(resolved_shape),
                "component_count": components,
                "line_axis": resolved_axis,
                "stencil": resolved_stencil,
                "periodic_axes": list(resolved_periodic),
                "group_slices": [[item.start, item.stop] for item in resolved_slices],
                "method": resolved_method,
                "pivot_tolerance": tolerance,
                "num_colors": schedule.num_colors,
            }
        )

    @property
    def builder_id(self) -> str:
        return self._builder_id

    @property
    def default_refresh(self) -> PreconditionerRefreshPolicy:
        return "numeric"

    def _validate_operator(self, setup_operator: AbstractLinearOperator, /) -> None:
        if not isinstance(setup_operator, AbstractLinearOperator):
            raise TypeError("setup_operator must be an AbstractLinearOperator.")
        if setup_operator.batch_shape or not setup_operator.source.compatible(
            setup_operator.target
        ):
            raise ValueError(
                "Probed block-tridiagonal preconditioning requires an unbatched endomorphism."
            )
        expected_size = math.prod(self.grid_shape) * self.component_count
        if setup_operator.source.size != expected_size:
            raise ValueError(
                f"setup_operator size ({setup_operator.source.size}) must equal "
                f"prod(grid_shape) * component_count ({expected_size})."
            )
        if not jnp.issubdtype(_coordinate_dtype(setup_operator.source), jnp.inexact):
            raise TypeError(
                "Probed block-tridiagonal preconditioning requires an inexact coordinate dtype."
            )

    def properties_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
    ) -> PreconditionerProperties:
        self._validate_operator(setup_operator)
        return _fixed_line_properties()

    def cost_for(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PreconditionerCostEstimate:
        return self.plan_setup(setup_operator, materialization=materialization).cost

    def plan_setup(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy | None = None,
    ) -> PlannedPreconditionerSetup:
        del materialization
        self._validate_operator(setup_operator)
        schedule = _build_probing_schedule(
            self.grid_shape,
            self.line_axis,
            self.stencil,
            self.periodic_axes,
        )
        itemsize = _coordinate_dtype(setup_operator.source).itemsize
        cells = math.prod(self.grid_shape)
        storage_bytes = _factor_storage_bytes(
            self.grid_shape,
            self.line_axis,
            self.group_slices,
            self.method,
            itemsize,
        )
        action_cost = estimate_operator_action_cost(setup_operator)
        max_width = max(item.stop - item.start for item in self.group_slices)
        block_workspace = sum(
            3 * cells * (item.stop - item.start) ** 2 * itemsize
            for item in self.group_slices
        )
        probe_workspace = max_width * (
            2 * setup_operator.source.size * itemsize
            + action_cost.apply_workspace_bytes_per_rhs
        )
        cost = PreconditionerCostEstimate(
            component=self.builder_id,
            storage_bytes=storage_bytes,
            preparation_workspace_bytes=block_workspace + probe_workspace,
            apply_workspace_bytes_per_rhs=3 * setup_operator.source.size * itemsize,
            setup_matvec_count=schedule.num_colors * self.component_count,
            accepted=True,
            reason=(
                f"collision-free {self.stencil} line probing "
                f"({schedule.num_colors} colors x {self.component_count} components) "
                f"and {self.method} block-tridiagonal factorization"
            ),
        )
        return PlannedPreconditionerSetup(
            cost,
            construction=schedule,
            content_id=setup_operator.operator_id,
        )

    def _prepare_with_schedule(
        self,
        setup_operator: AbstractLinearOperator,
        schedule: _LineProbingSchedule,
        /,
    ) -> BlockTridiagonalLinePreconditioner:
        self._validate_operator(setup_operator)
        factors: list[BlockTridiagonalFactor] = []
        for group_slice in self.group_slices:
            lower, diagonal, upper = _probe_group_tridiagonal_blocks(
                setup_operator,
                schedule,
                self.grid_shape,
                self.component_count,
                group_slice,
            )
            factors.append(
                factor_block_tridiagonal(
                    lower,
                    diagonal,
                    upper,
                    axis=self.line_axis,
                    method=self.method,
                    pivot_tolerance=self.pivot_tolerance,
                )
            )
        return BlockTridiagonalLinePreconditioner(
            factors,
            space=setup_operator.source,
            grid_shape=self.grid_shape,
            group_slices=self.group_slices,
            line_axis=self.line_axis,
            builder_id=self.builder_id,
            preconditioner_id=canonical_fingerprint(
                {
                    "kind": "prepared-probed-block-tridiagonal",
                    "builder": self.builder_id,
                    "setup_operator": setup_operator.operator_id,
                }
            ),
        )

    def prepare_planned(
        self,
        planned: PlannedPreconditionerSetup,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> BlockTridiagonalLinePreconditioner:
        del materialization
        schedule = planned.construction_for(setup_operator.operator_id)
        if not isinstance(schedule, _LineProbingSchedule):
            schedule = _build_probing_schedule(
                self.grid_shape,
                self.line_axis,
                self.stencil,
                self.periodic_axes,
            )
        return self._prepare_with_schedule(setup_operator, schedule)

    def prepare(
        self,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> BlockTridiagonalLinePreconditioner:
        del materialization
        schedule = _build_probing_schedule(
            self.grid_shape,
            self.line_axis,
            self.stencil,
            self.periodic_axes,
        )
        return self._prepare_with_schedule(setup_operator, schedule)

    def refresh(
        self,
        preconditioner: AbstractPreconditioner,
        setup_operator: AbstractLinearOperator,
        /,
        *,
        materialization: MaterializationPolicy,
    ) -> BlockTridiagonalLinePreconditioner:
        if not isinstance(preconditioner, BlockTridiagonalLinePreconditioner):
            raise TypeError(
                "Line preconditioner refresh requires a BlockTridiagonalLinePreconditioner."
            )
        if preconditioner.builder_id != self.builder_id:
            raise ValueError(
                "Line preconditioner refresh must preserve the builder and layout."
            )
        return self.prepare(setup_operator, materialization=materialization)


__all__ = [
    "BlockTridiagonalLinePreconditioner",
    "LineProbingStencil",
    "ProbedBlockTridiagonalPreconditionerBuilder",
]
