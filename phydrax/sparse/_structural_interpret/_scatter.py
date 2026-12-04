"""Propagation rule for scatter operations."""

import itertools
import math

import numpy as np
from jax._src.core import JaxprEqn
from jax.lax import GatherScatterMode

from ._common import (
    _atom_const_val,
    _atom_numel,
    _atom_shape,
    _atom_value_bounds,
    _check_no_index_sets,
    _conservative_indices,
    _enumerate_bounded_patterns,
    _index_sets,
    _MAX_ENUM_COMBINATIONS,
    _native_get_id,
    _native_set_id,
    _native_store,
    _numel,
    _row_strides,
    IndexSet,
    StateBounds,
    StateConsts,
    StateIndices,
)


def _scatter_flat_map(
    concrete_indices: np.ndarray,
    eqn: JaxprEqn,
    operand_shape: tuple[int, ...],
    updates_shape: tuple[int, ...],
) -> np.ndarray | None:
    """Compute the flat update-to-operand position map for a scatter with known indices.

    Each entry is the flat operand position for one update element, or ``-1``
    for a dropped window. Return ``None`` for a violated in-bounds promise.
    """
    dim_nums = eqn.params["dimension_numbers"]
    mode = eqn.params["mode"]
    clip = mode == GatherScatterMode.CLIP
    drop = mode == GatherScatterMode.FILL_OR_DROP
    updates_size = _numel(updates_shape)
    if updates_size == 0:
        return np.empty(0, dtype=np.intp)

    removed = set(dim_nums.inserted_window_dims) | set(dim_nums.operand_batching_dims)
    window_operand_dims = [d for d in range(len(operand_shape)) if d not in removed]
    window_pairs = tuple(
        zip(window_operand_dims, dim_nums.update_window_dims, strict=True)
    )
    window_extents = [1] * len(operand_shape)
    for operand_dim, update_dim in window_pairs:
        window_extents[operand_dim] = updates_shape[update_dim]
    max_starts = [
        extent - window
        for extent, window in zip(operand_shape, window_extents, strict=True)
    ]
    if any(bound < 0 for bound in max_starts):
        # No nonempty update window fits an empty operand axis.
        return np.full(updates_size, -1, dtype=np.intp) if clip or drop else None

    # The non-window update axes correspond to the scatter index axes in
    # their original order, even when a batching axis is not leading.
    window_dims = set(dim_nums.update_window_dims)
    scatter_shape = concrete_indices.shape[:-1]
    strides = _row_strides(operand_shape)
    window_base = np.zeros(scatter_shape, dtype=np.intp)
    valid = np.ones(scatter_shape, dtype=np.bool_) if drop else None
    index_info = np.iinfo(concrete_indices.dtype)
    for component, operand_dim in enumerate(dim_nums.scatter_dims_to_operand_dims):
        raw = concrete_indices[..., component]
        upper = concrete_indices.dtype.type(min(max_starts[operand_dim], index_info.max))
        # Compare or clip before narrowing, and before adding window offsets.
        if clip:
            raw = np.clip(raw, 0, upper)
        else:
            in_bounds = raw <= upper
            if index_info.min < 0:
                in_bounds &= raw >= 0
            if valid is not None:
                valid &= in_bounds
                raw = np.where(in_bounds, raw, 0)
            elif not np.all(in_bounds):
                return None
        window_base += raw.astype(np.intp, copy=False) * strides[operand_dim]

    for operand_dim, index_dim in zip(
        dim_nums.operand_batching_dims,
        dim_nums.scatter_indices_batching_dims,
        strict=True,
    ):
        window_base += _axis_coordinates(scatter_shape, index_dim) * strides[operand_dim]

    # Expand one base position per window to the layout of the updates.
    broadcast_shape = tuple(
        size if d not in window_dims else 1 for d, size in enumerate(updates_shape)
    )
    flat_map = np.empty(updates_shape, dtype=np.intp)
    flat_map[...] = window_base.reshape(broadcast_shape)
    for operand_dim, update_dim in window_pairs:
        flat_map += _axis_coordinates(updates_shape, update_dim) * strides[operand_dim]
    if valid is not None:
        np.copyto(flat_map, -1, where=~valid.reshape(broadcast_shape))
    return flat_map.ravel()


def _axis_coordinates(shape: tuple[int, ...], axis: int) -> np.ndarray:
    """Coordinates along one axis, broadcastable over all other axes."""
    size = shape[axis]
    return np.arange(size, dtype=np.intp).reshape(
        (1,) * axis + (size,) + (1,) * (len(shape) - axis - 1)
    )


def _scatter_for_indices(
    concrete_indices: np.ndarray,
    eqn: JaxprEqn,
    operand_indices: list[IndexSet],
    updates_indices: list[IndexSet],
) -> list[IndexSet] | None:
    """Compute output index sets for a scatter with known concrete indices.

    Uses ``_scatter_flat_map`` to determine which operand position
    each update element targets,
    then combines index sets according to scatter semantics.
    """
    update_jaxpr = eqn.params.get("update_jaxpr")
    is_combine = update_jaxpr is not None

    operand_shape = _atom_shape(eqn.invars[0])
    updates_shape = _atom_shape(eqn.invars[2])

    flat_map = _scatter_flat_map(concrete_indices, eqn, operand_shape, updates_shape)
    if flat_map is None:
        return None

    out_indices = operand_indices.copy()
    written: set[int] = set()
    for update_flat, operand_flat in enumerate(flat_map):
        if operand_flat < 0:
            continue
        update = updates_indices[update_flat]
        if operand_flat in written:
            # Replacement order is unspecified, so retain all possible writers.
            out_indices[operand_flat].update(update)
        else:
            written.add(operand_flat)
            out_indices[operand_flat] = (
                operand_indices[operand_flat] | update if is_combine else update.copy()
            )

    return out_indices


def _prop_scatter(
    eqn: JaxprEqn,
    state_indices: StateIndices,
    state_consts: StateConsts,
    state_bounds: StateBounds,
) -> None:
    """Scatter writes updates into operand at positions given by scatter_indices.

    For static scatter_indices (Literal or tracked const),
    simulates XLA scatter semantics on flat positions
    to determine which operand element each update element targets.
    Handles any ``ScatterDimensionNumbers`` configuration,
    including partial windows, multi-index scatters,
    and ``operand_batching_dims``.
    For bounded dynamic scatter_indices, enumerates all possible index arrays
    and unions the resulting patterns.
    For fully dynamic scatter_indices, falls back to conservative.

    For scatter (replace): out[idx[i]] = updates[i], else out[j] = operand[j]
        Positions NOT in idx: depend on corresponding operand element.
        Positions in idx: depend on every possible replacement writer.

    For scatter-add/mul/min/max: out[idx[i]] = combine(operand[idx[i]], updates[i])
        Positions in idx: depend on BOTH operand AND updates.

    Example: arr = [a, b, c], arr.at[1].set(x) = [a, x, c]
        operand state_indices:  [{0}, {1}, {2}]  (from arr)
        updates state_indices:  [{3}]             (from x, assuming x is input index 3)
        Output state_indices:   [{0}, {3}, {2}]   (index 1 replaced by x)

    Example with dynamic scatter_indices: arr.at[traced_idx].set(x)
        Cannot determine which position receives the update.
        Conservative: all outputs depend on all inputs.

    Jaxpr:
        invars[0]: operand — base array
        invars[1]: scatter_indices — positions to scatter into
        invars[2]: updates — values to write
        dimension_numbers: ScatterDimensionNumbers specifying axis mapping
        update_jaxpr: combination function (e.g., add for scatter-add),
            absent for plain scatter (replace)

    https://docs.jax.dev/en/latest/_autosummary/jax.lax.scatter.html
    """
    mode = eqn.params["mode"]
    if mode not in (
        GatherScatterMode.CLIP,
        GatherScatterMode.FILL_OR_DROP,
        GatherScatterMode.PROMISE_IN_BOUNDS,
    ):
        raise ValueError(f"Unsupported structural scatter mode: {mode!r}.")

    indices_atom = eqn.invars[1]
    _check_no_index_sets(state_indices, indices_atom, eqn.primitive.name)

    store = _native_store(state_indices)
    if store is not None:
        operand_id = _native_get_id(state_indices, eqn.invars[0])
        updates_id = _native_get_id(state_indices, eqn.invars[2])
        if _atom_numel(eqn.invars[2]) == 0:
            _native_set_id(state_indices, eqn.outvars[0], operand_id)
            return
        is_combine = eqn.params.get("update_jaxpr") is not None
        operand_shape = _atom_shape(eqn.invars[0])
        updates_shape = _atom_shape(eqn.invars[2])
        concrete_indices = _atom_const_val(indices_atom, state_consts)
        if concrete_indices is not None:
            flat_map = _scatter_flat_map(
                concrete_indices, eqn, operand_shape, updates_shape
            )
            if flat_map is None:
                raise ValueError(
                    "Scatter window violates the PROMISE_IN_BOUNDS contract."
                )
            _native_set_id(
                state_indices,
                eqn.outvars[0],
                store.scatter(
                    operand_id,
                    updates_id,
                    flat_map.astype(np.int64),
                    is_combine=is_combine,
                ),
            )
            return
        bounds = _atom_value_bounds(indices_atom, state_consts, state_bounds)
        if bounds is not None:
            lo, hi = bounds
            lo_flat, hi_flat = lo.flatten(), hi.flatten()
            si_shape = _atom_shape(indices_atom)
            ranges = [
                range(int(lo_flat[i]), int(hi_flat[i]) + 1) for i in range(len(lo_flat))
            ]
            if (
                all(r.stop - r.start <= _MAX_ENUM_COMBINATIONS for r in ranges)
                and math.prod(len(r) for r in ranges) <= _MAX_ENUM_COMBINATIONS
            ):
                acc_id: int | None = None
                valid_enum = True
                for candidate_values in itertools.product(*ranges):
                    candidate = np.array(candidate_values, dtype=lo.dtype).reshape(
                        si_shape
                    )
                    flat_map = _scatter_flat_map(
                        candidate, eqn, operand_shape, updates_shape
                    )
                    if flat_map is None:
                        valid_enum = False
                        break
                    cand_id = store.scatter(
                        operand_id,
                        updates_id,
                        flat_map.astype(np.int64),
                        is_combine=is_combine,
                    )
                    acc_id = (
                        cand_id if acc_id is None else store.union_pair(acc_id, cand_id)
                    )
                if valid_enum and acc_id is not None:
                    _native_set_id(state_indices, eqn.outvars[0], acc_id)
                    return
        _native_set_id(
            state_indices,
            eqn.outvars[0],
            store.conservative([operand_id, updates_id], _atom_numel(eqn.outvars[0])),
        )
        return

    operand_indices = _index_sets(state_indices, eqn.invars[0])
    updates_indices = _index_sets(state_indices, eqn.invars[2])
    if not updates_indices:
        state_indices[eqn.outvars[0]] = operand_indices
        return

    concrete_indices = _atom_const_val(indices_atom, state_consts)

    if concrete_indices is not None:
        result = _scatter_for_indices(
            concrete_indices,
            eqn,
            operand_indices,
            updates_indices,
        )
        if result is None:
            raise ValueError("Scatter window violates the PROMISE_IN_BOUNDS contract.")
        state_indices[eqn.outvars[0]] = result
        return

    # Try bounded enumeration.
    bounds = _atom_value_bounds(indices_atom, state_consts, state_bounds)
    if bounds is not None:
        lo, hi = bounds
        lo_flat, hi_flat = lo.flatten(), hi.flatten()
        si_shape = _atom_shape(indices_atom)
        out_size = _atom_numel(eqn.outvars[0])
        ranges = [
            range(int(lo_flat[i]), int(hi_flat[i]) + 1) for i in range(len(lo_flat))
        ]

        def _make(vals: tuple[int, ...]) -> list[IndexSet] | None:
            candidate = np.array(vals, dtype=lo.dtype).reshape(si_shape)
            return _scatter_for_indices(candidate, eqn, operand_indices, updates_indices)

        # A full-width interval can exceed the host range length before the
        # enumeration helper gets to apply its total-combinations cap.
        if all(r.stop - r.start <= _MAX_ENUM_COMBINATIONS for r in ranges):
            result = _enumerate_bounded_patterns(ranges, out_size, _make)
            if result is not None:
                state_indices[eqn.outvars[0]] = result
                return

    # Dynamic indices - conservative fallback.
    state_indices[eqn.outvars[0]] = _conservative_indices(
        operand_indices + updates_indices, _atom_numel(eqn.outvars[0])
    )
