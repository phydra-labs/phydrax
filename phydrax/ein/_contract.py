#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# Planning and subscript parsing draw on opt_einsum 3.4.0 (parser.py, paths.py,
# and helpers.py), copyright (c) 2014 Daniel Smith (LICENSES/OPT-EINSUM-MIT.txt).

"""Native Einstein contractions and bounded shape-only path planning."""

from __future__ import annotations

import bisect
import heapq
import itertools
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from math import comb, prod
from numbers import Integral
from time import perf_counter
from typing import Any, assert_never, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.core import Tracer
from jax.typing import DTypeLike

from .._compute._contraction import (
    contraction_compute_available,
    ein_greedy_ssa,
    ein_optimal_dp,
)
from .._compute._runtime import ComputeStatus
from .._validation import finite_real_scalar
from ..typing import parse


type ContractionBackend = Literal["auto", "jax", "numpy"]
type ContractionOptimizer = Literal["greedy", "optimal"]
type _OptimizeName = Literal["auto", "greedy", "optimal", "dp", "dynamic-programming"]
type ContractionPath = tuple[tuple[int, ...], ...]
type ContractionOptimize = str | bool | Sequence[tuple[int, ...]]

_EINSUM_SYMBOLS_BASE = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
_VALID_ASCII_EINSUM_CHARS = frozenset(_EINSUM_SYMBOLS_BASE + ",->. ")
_TIMEOUT_MESSAGE = "Contraction planning exceeded maximum_planning_seconds."


def get_symbol(index: int, /) -> str:
    """Return the canonical einsum symbol for nonnegative integer ``index``."""
    if isinstance(index, bool) or not isinstance(index, Integral):
        raise TypeError("Symbol index must be an integer.")
    offset = int(index)
    if offset < 0:
        raise ValueError("Symbol index must be nonnegative.")
    if offset < 52:
        return _EINSUM_SYMBOLS_BASE[offset]
    codepoint = offset + 140
    if codepoint >= 0xD800:
        codepoint += 0x800  # Skip the UTF-16 surrogate range.
    return chr(codepoint)


def _check_deadline(deadline: float | None, /) -> None:
    if deadline is not None and perf_counter() > deadline:
        raise TimeoutError(_TIMEOUT_MESSAGE)


def _gen_unused_symbols(used: frozenset[str], count: int, /) -> str:
    symbols: list[str] = []
    index = 0
    while len(symbols) < count:
        candidate = get_symbol(index)
        index += 1
        if candidate not in used:
            symbols.append(candidate)
    return "".join(symbols)


def _find_output_subscript(input_terms: Sequence[str], /) -> str:
    counts = Counter("".join(input_terms))
    return "".join(char for char in sorted(counts) if counts[char] == 1)


def _expand_ellipses(
    input_terms: list[str],
    output_sub: str,
    has_explicit_output: bool,
    shapes: tuple[tuple[int, ...], ...],
    /,
) -> tuple[list[str], str]:
    used = frozenset("".join(input_terms) + output_sub) - {"."}
    max_rank = max((len(shape) for shape in shapes), default=0)
    ellipse_symbols = _gen_unused_symbols(used, max_rank)
    longest = 0
    expanded_inputs: list[str] = []

    for term, shape in zip(input_terms, shapes, strict=True):
        if "." not in term:
            expanded_inputs.append(term)
            continue
        if term.count(".") != 3 or term.count("...") != 1:
            raise ValueError("Invalid ellipsis in einsum subscript.")
        ellipsis_rank = len(shape) - (len(term) - 3)
        if ellipsis_rank < 0:
            raise ValueError("Ellipsis rank does not match operand dimensions.")
        if ellipsis_rank > longest:
            longest = ellipsis_rank
        replacement = "" if ellipsis_rank == 0 else ellipse_symbols[-ellipsis_rank:]
        expanded_inputs.append(term.replace("...", replacement))

    out_ellipsis = "" if longest == 0 else ellipse_symbols[-longest:]
    if has_explicit_output:
        if "." in output_sub:
            if output_sub.count(".") != 3 or output_sub.count("...") != 1:
                raise ValueError("Invalid ellipsis in einsum output subscript.")
            expanded_output = output_sub.replace("...", out_ellipsis)
        else:
            expanded_output = output_sub
    else:
        implicit = _find_output_subscript(expanded_inputs)
        ellipsis_set = set(out_ellipsis)
        normal = "".join(char for char in implicit if char not in ellipsis_set)
        expanded_output = out_ellipsis + normal

    return expanded_inputs, expanded_output


def _validate_shapes(
    shapes: Sequence[tuple[int, ...]],
    /,
) -> tuple[tuple[int, ...], ...]:
    normalized: list[tuple[int, ...]] = []
    for operand_index, shape in enumerate(shapes):
        if isinstance(shape, str | bytes) or not isinstance(shape, Sequence):
            raise TypeError(
                f"Shape for operand {operand_index} must be a sequence of integers."
            )
        dims: list[int] = []
        for dim in shape:
            if isinstance(dim, bool) or not isinstance(dim, Integral):
                raise TypeError(
                    f"Shape dimensions for operand {operand_index} must be integers."
                )
            value = int(dim)
            if value < 0:
                raise ValueError(
                    f"Shape dimensions for operand {operand_index} must be nonnegative."
                )
            dims.append(value)
        normalized.append(tuple(dims))
    if not normalized:
        raise ValueError("Contraction requires at least one operand shape.")
    return tuple(normalized)


def _resolve_label_sizes(
    input_terms: Sequence[str],
    shapes: tuple[tuple[int, ...], ...],
    /,
) -> dict[str, int]:
    size_dict: dict[str, int] = {}
    for operand_index, (term, shape) in enumerate(zip(input_terms, shapes, strict=True)):
        if len(shape) != len(term):
            raise ValueError(
                f"Einstein sum subscript {term!r} does not match rank {len(shape)} "
                f"for operand {operand_index}."
            )
        operand_sizes: dict[str, int] = {}
        for char, dim in zip(term, shape, strict=True):
            if operand_sizes.setdefault(char, dim) != dim:
                raise ValueError(
                    f"Repeated label {char!r} must have equal dimensions "
                    f"within operand {operand_index}."
                )
            previous = size_dict.get(char)
            if previous is None or previous == 1:
                size_dict[char] = dim
            elif dim not in (1, previous):
                raise ValueError(
                    f"Size of label {char!r} for operand {operand_index} ({dim}) "
                    f"does not match previous size ({previous})."
                )
    return size_dict


def _parse_equation_shapes(
    equation: str,
    shapes: tuple[tuple[int, ...], ...],
    /,
) -> tuple[tuple[str, ...], str, dict[str, int]]:
    if not isinstance(equation, str):
        raise TypeError("equation must be a string.")
    subscripts = equation.replace(" ", "")
    if "-" in subscripts or ">" in subscripts:
        if (
            subscripts.count("-") > 1
            or subscripts.count(">") > 1
            or subscripts.count("->") != 1
        ):
            raise ValueError("Subscripts can only contain one '->'.")
        input_part, output_sub = subscripts.split("->")
        has_explicit_output = True
    else:
        input_part = subscripts
        output_sub = ""
        has_explicit_output = False

    input_terms = input_part.split(",")
    if len(input_terms) != len(shapes):
        raise ValueError(
            f"Number of einsum subscripts ({len(input_terms)}) must equal "
            f"number of operands ({len(shapes)})."
        )

    if "." in subscripts:
        input_terms, output_sub = _expand_ellipses(
            input_terms, output_sub, has_explicit_output, shapes
        )
    elif not has_explicit_output:
        output_sub = _find_output_subscript(input_terms)

    all_input_chars = frozenset("".join(input_terms))
    seen_output: set[str] = set()
    for char in output_sub:
        if char in seen_output:
            raise ValueError(
                f"Output character {char!r} appeared more than once in the output."
            )
        if char not in all_input_chars:
            raise ValueError(
                f"Output character {char!r} did not appear in any input subscript."
            )
        seen_output.add(char)

    size_dict = _resolve_label_sizes(input_terms, shapes)
    return tuple(input_terms), output_sub, size_dict


def _size_of_indices(indices: Iterable[str], size_dict: Mapping[str, int], /) -> int:
    return prod(size_dict[char] for char in indices)


def _flop_count(
    indices: Iterable[str],
    inner: bool,
    num_terms: int,
    size_dict: Mapping[str, int],
    /,
) -> int:
    overall_size = _size_of_indices(indices, size_dict)
    op_factor = max(1, num_terms - 1)
    if inner:
        op_factor += 1
    return overall_size * op_factor


def _path_flops(
    path: ContractionPath,
    input_sets: Sequence[frozenset[str]],
    output_set: frozenset[str],
    size_dict: Mapping[str, int],
    /,
    *,
    deadline: float | None = None,
) -> int:
    live = list(input_sets)
    total = 0
    for positions in path:
        _check_deadline(deadline)
        selected = [live.pop(index) for index in sorted(positions, reverse=True)]
        idx_contract = frozenset[str]().union(*selected)
        idx_remain = output_set.union(*live)
        new_result = idx_contract & idx_remain
        idx_removed = idx_contract - new_result
        total += _flop_count(idx_contract, bool(idx_removed), len(positions), size_dict)
        live.append(new_result)
    return total


def _ssa_to_linear(
    ssa_path: Sequence[tuple[int, ...]],
    num_inputs: int,
    /,
    *,
    deadline: float | None = None,
) -> ContractionPath:
    ids = list(range(num_inputs))
    linear: list[tuple[int, ...]] = []
    next_ssa = num_inputs
    for ssa_step in ssa_path:
        _check_deadline(deadline)
        positions = sorted(bisect.bisect_left(ids, ssa_id) for ssa_id in ssa_step)
        for position in reversed(positions):
            ids.pop(position)
        ids.append(next_ssa)
        linear.append(tuple(positions))
        next_ssa += 1
    return tuple(linear)


def _greedy_candidate(
    k1: frozenset[str],
    id1: int,
    k2: frozenset[str],
    id2: int,
    output: frozenset[str],
    ref2: set[str],
    ref3: set[str],
    footprints: Mapping[frozenset[str], int],
    size_dict: Mapping[str, int],
    /,
) -> tuple[int, int, int, int]:
    either = k1 | k2
    two = k1 & k2
    one = either - two
    k12 = (either & output) | (two & ref3) | (one & ref2)
    size12 = _size_of_indices(k12, size_dict)
    memory_delta = size12 - footprints[k1] - footprints[k2]
    removed = len(k12) < len(either)
    step_flops = _flop_count(either, removed, 2, size_dict)
    if id1 > id2:
        id1, id2 = id2, id1
    return memory_delta, step_flops, id2, id1


def _update_dim_ref_counts(
    dim_to_keys: Mapping[str, set[frozenset[str]]],
    ref2: set[str],
    ref3: set[str],
    dims: Iterable[str],
    /,
) -> None:
    for dim in dims:
        count = len(dim_to_keys[dim])
        if count <= 1:
            ref2.discard(dim)
            ref3.discard(dim)
        elif count == 2:
            ref2.add(dim)
            ref3.discard(dim)
        else:
            ref2.add(dim)
            ref3.add(dim)


def _push_best_neighbor(
    k1: frozenset[str],
    id1: int,
    neighbors: Iterable[frozenset[str]],
    remaining: Mapping[frozenset[str], int],
    output: frozenset[str],
    ref2: set[str],
    ref3: set[str],
    footprints: Mapping[frozenset[str], int],
    size_dict: Mapping[str, int],
    queue: list[tuple[int, int, int, int]],
    /,
    *,
    deadline: float | None,
) -> None:
    best: tuple[int, int, int, int] | None = None
    for index, k2 in enumerate(neighbors):
        if deadline is not None and (index & 255) == 0:
            _check_deadline(deadline)
        if k2 == k1:
            continue
        id2 = remaining.get(k2)
        if id2 is None:
            continue
        candidate = _greedy_candidate(
            k1, id1, k2, id2, output, ref2, ref3, footprints, size_dict
        )
        if best is None or candidate < best:
            best = candidate
    if best is not None:
        heapq.heappush(queue, best)


def _greedy_neighbors(
    key: frozenset[str],
    effective_output: frozenset[str],
    dim_to_keys: Mapping[str, set[frozenset[str]]],
    /,
) -> set[frozenset[str]]:
    return {other for dim in key - effective_output for other in dim_to_keys[dim]}


def _greedy_outer_products(
    remaining: Mapping[frozenset[str], int],
    ssa_keys: list[frozenset[str]],
    effective_output: frozenset[str],
    size_dict: Mapping[str, int],
    ssa_path: list[tuple[int, int]],
    *,
    deadline: float | None = None,
) -> None:
    final_queue = [
        (_size_of_indices(key & effective_output, size_dict), ssa_id)
        for key, ssa_id in remaining.items()
    ]
    heapq.heapify(final_queue)
    _, first_id = heapq.heappop(final_queue)
    first_key = ssa_keys[first_id]
    while final_queue:
        _check_deadline(deadline)
        _, second_id = heapq.heappop(final_queue)
        second_key = ssa_keys[second_id]
        ssa_path.append((min(first_id, second_id), max(first_id, second_id)))
        combined_key = (first_key | second_key) & effective_output
        combined_id = len(ssa_keys)
        ssa_keys.append(combined_key)
        combined_size = _size_of_indices(combined_key, size_dict)
        _, first_id = heapq.heappushpop(final_queue, (combined_size, combined_id))
        first_key = ssa_keys[first_id]


def _pack_native_contraction(
    input_sets: Sequence[frozenset[str]],
    output_set: frozenset[str],
    size_dict: Mapping[str, int],
    /,
) -> (
    tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]
    | None
):
    int64_max = int(np.iinfo(np.int64).max)
    symbols = tuple(size_dict)
    sizes = np.empty((len(symbols),), dtype=np.int64)
    symbol_to_idx: dict[str, int] = {}
    for idx, sym in enumerate(symbols):
        dim = size_dict[sym]
        if dim > int64_max:
            return None
        sizes[idx] = dim
        symbol_to_idx[sym] = idx
    offsets = np.empty((len(input_sets) + 1,), dtype=np.int64)
    offsets[0] = 0
    total = 0
    for i, term in enumerate(input_sets):
        total += len(term)
        offsets[i + 1] = total
    in_labels = np.empty((total,), dtype=np.int32)
    cursor = 0
    for term in input_sets:
        for sym in term:
            in_labels[cursor] = symbol_to_idx[sym]
            cursor += 1
    out_labels = np.asarray([symbol_to_idx[sym] for sym in output_set], dtype=np.int32)
    return sizes, offsets, in_labels, out_labels


def _native_timeout_seconds(deadline: float | None, /) -> float:
    if deadline is None:
        return -1.0
    remaining = deadline - perf_counter()
    if remaining <= 0.0:
        raise TimeoutError(_TIMEOUT_MESSAGE)
    return remaining


def _greedy_ssa_path(
    input_sets: Sequence[frozenset[str]],
    output_set: frozenset[str],
    size_dict: Mapping[str, int],
    *,
    deadline: float | None = None,
) -> list[tuple[int, int]]:
    if contraction_compute_available():
        timeout = _native_timeout_seconds(deadline)
        packed = _pack_native_contraction(input_sets, output_set, size_dict)
        if packed is not None:
            sizes, offsets, in_labels, out_labels = packed
            status, ssa_l, ssa_r = ein_greedy_ssa(
                len(input_sets), sizes, offsets, in_labels, out_labels, timeout
            )
            if status is ComputeStatus.TIMEOUT:
                raise TimeoutError(_TIMEOUT_MESSAGE)
            if status is ComputeStatus.OK:
                return [
                    (int(left), int(right))
                    for left, right in zip(ssa_l.tolist(), ssa_r.tolist(), strict=True)
                ]
    # Indices present in every operand cannot be eliminated until the final step.
    effective_output = output_set | frozenset.intersection(*input_sets)
    ssa_keys: list[frozenset[str]] = list(input_sets)
    remaining: dict[frozenset[str], int] = {}
    ssa_path: list[tuple[int, int]] = []

    # Stage 1: eagerly fold identical-index-set Hadamard products.
    for ssa_id, key in enumerate(input_sets):
        _check_deadline(deadline)
        existing_id = remaining.get(key)
        if existing_id is not None:
            ssa_path.append((existing_id, ssa_id))
            merged_id = len(ssa_keys)
            ssa_keys.append(key)
            remaining[key] = merged_id
        else:
            remaining[key] = ssa_id

    dim_to_keys: dict[str, set[frozenset[str]]] = defaultdict(set)
    for key in remaining:
        _check_deadline(deadline)
        for dim in key - effective_output:
            dim_to_keys[dim].add(key)

    ref2 = {dim for dim, keys in dim_to_keys.items() if len(keys) >= 2}
    ref3 = {dim for dim, keys in dim_to_keys.items() if len(keys) >= 3}
    footprints = {key: _size_of_indices(key, size_dict) for key in remaining}

    # Stage 2: greedily contract pairs sharing at least one contraction index.
    queue: list[tuple[int, int, int, int]] = []
    for k1, id1 in remaining.items():
        _check_deadline(deadline)
        neighbors = {
            other
            for other in _greedy_neighbors(k1, effective_output, dim_to_keys)
            if remaining[other] > id1
        }
        if neighbors:
            _push_best_neighbor(
                k1,
                id1,
                neighbors,
                remaining,
                effective_output,
                ref2,
                ref3,
                footprints,
                size_dict,
                queue,
                deadline=deadline,
            )

    while queue:
        _check_deadline(deadline)
        _, _, id2, id1 = heapq.heappop(queue)
        k1 = ssa_keys[id1]
        k2 = ssa_keys[id2]
        alive1 = remaining.get(k1) == id1
        alive2 = remaining.get(k2) == id2
        if not (alive1 and alive2):
            survivor = (k1, id1) if alive1 else (k2, id2) if alive2 else None
            if survivor is not None:
                surv_key, surv_id = survivor
                _push_best_neighbor(
                    surv_key,
                    surv_id,
                    _greedy_neighbors(surv_key, effective_output, dim_to_keys),
                    remaining,
                    effective_output,
                    ref2,
                    ref3,
                    footprints,
                    size_dict,
                    queue,
                    deadline=deadline,
                )
            continue

        either = k1 | k2
        two = k1 & k2
        one = either - two
        k12 = (either & effective_output) | (two & ref3) | (one & ref2)

        del remaining[k1]
        del remaining[k2]
        for dim in k1 - effective_output:
            dim_to_keys[dim].discard(k1)
        for dim in k2 - effective_output:
            dim_to_keys[dim].discard(k2)

        ssa_path.append((id1, id2))
        active_key = k12
        active_id = len(ssa_keys)
        ssa_keys.append(active_key)

        while (existing_id := remaining.get(active_key)) is not None:
            del remaining[active_key]
            for dim in active_key - effective_output:
                dim_to_keys[dim].discard(active_key)
            ssa_path.append((min(existing_id, active_id), max(existing_id, active_id)))
            active_key = frozenset(
                dim for dim in active_key if dim in effective_output or dim_to_keys[dim]
            )
            active_id = len(ssa_keys)
            ssa_keys.append(active_key)

        remaining[active_key] = active_id
        for dim in active_key - effective_output:
            dim_to_keys[dim].add(active_key)
        footprints[active_key] = _size_of_indices(active_key, size_dict)

        _update_dim_ref_counts(dim_to_keys, ref2, ref3, either - effective_output)
        neighbors = _greedy_neighbors(active_key, effective_output, dim_to_keys)
        if neighbors:
            _push_best_neighbor(
                active_key,
                active_id,
                neighbors,
                remaining,
                effective_output,
                ref2,
                ref3,
                footprints,
                size_dict,
                queue,
                deadline=deadline,
            )

    # Stage 3: greedily contract remaining disjoint/outer-product components.
    _greedy_outer_products(
        remaining, ssa_keys, effective_output, size_dict, ssa_path, deadline=deadline
    )
    return ssa_path


type _BinaryTree = int | tuple[_BinaryTree, _BinaryTree]


def _tree_to_ssa(tree: _BinaryTree, num_inputs: int, /) -> list[tuple[int, int]]:
    ssa_path: list[tuple[int, int]] = []
    next_id = itertools.count(num_inputs)

    def emit(node: _BinaryTree) -> int:
        if isinstance(node, int):
            return node
        left_id = emit(node[0])
        right_id = emit(node[1])
        if left_id > right_id:
            left_id, right_id = right_id, left_id
        ssa_path.append((left_id, right_id))
        return next(next_id)

    emit(tree)
    return ssa_path


class _BitmaskMetrics:
    """Memoized index-union, external-leg, and tensor-size queries over subset masks."""

    __slots__ = (
        "all_mask",
        "idx_dims",
        "input_masks",
        "legs_cache",
        "output_mask",
        "size_cache",
        "union_cache",
    )

    def __init__(
        self,
        input_masks: tuple[int, ...],
        output_mask: int,
        idx_dims: tuple[int, ...],
        /,
    ) -> None:
        self.input_masks = input_masks
        self.output_mask = output_mask
        self.idx_dims = idx_dims
        self.all_mask = (1 << len(input_masks)) - 1
        self.union_cache: dict[int, int] = {0: 0}
        self.legs_cache: dict[int, int] = {}
        self.size_cache: dict[int, int] = {0: 1}
        for index, mask in enumerate(input_masks):
            bit = 1 << index
            self.union_cache[bit] = mask
            # Singleton subsets retain uncontracted single-operand indices until merged.
            self.legs_cache[bit] = mask

    def union_of(self, subset_mask: int, /) -> int:
        cached = self.union_cache.get(subset_mask)
        if cached is not None:
            return cached
        acc = 0
        pending = subset_mask
        while pending:
            hit = self.union_cache.get(pending)
            if hit is not None:
                acc |= hit
                break
            lsb = pending & -pending
            acc |= self.input_masks[lsb.bit_length() - 1]
            pending ^= lsb
        self.union_cache[subset_mask] = acc
        return acc

    def legs_of(self, subset_mask: int, /) -> int:
        cached = self.legs_cache.get(subset_mask)
        if cached is not None:
            return cached
        value = self.union_of(subset_mask) & (
            self.output_mask | self.union_of(self.all_mask ^ subset_mask)
        )
        self.legs_cache[subset_mask] = value
        return value

    def size_of(self, index_mask: int, /) -> int:
        cached = self.size_cache.get(index_mask)
        if cached is not None:
            return cached
        product = 1
        pending = index_mask
        while pending:
            hit = self.size_cache.get(pending)
            if hit is not None:
                product *= hit
                break
            lsb = pending & -pending
            product *= self.idx_dims[lsb.bit_length() - 1]
            pending ^= lsb
        self.size_cache[index_mask] = product
        return product


def _dp_combine_pair_levels(
    left_level: Mapping[int, tuple[int, _BinaryTree]],
    right_level: Mapping[int, tuple[int, _BinaryTree]],
    *,
    same_size: bool,
    metrics: _BitmaskMetrics,
    target_level: dict[int, tuple[int, _BinaryTree]],
    best_upper: int,
    checks: int,
    deadline: float | None,
) -> tuple[int, int]:
    all_mask = metrics.all_mask
    for s1, (cost1, tree1) in left_level.items():
        _check_deadline(deadline)
        if cost1 >= best_upper:
            continue
        legs1 = metrics.legs_of(s1)
        for s2, (cost2, tree2) in right_level.items():
            checks += 1
            if deadline is not None and (checks & 255) == 0:
                _check_deadline(deadline)
            if (s1 & s2) != 0 or (same_size and s1 >= s2):
                continue
            base_cost = cost1 + cost2
            if base_cost >= best_upper:
                continue
            merged = s1 | s2
            merged_legs = metrics.legs_of(merged)
            either = legs1 | metrics.legs_of(s2)
            total_cost = base_cost + metrics.size_of(either) * (
                2 if either != merged_legs else 1
            )
            if total_cost >= best_upper:
                continue
            existing = target_level.get(merged)
            if existing is None or total_cost < existing[0]:
                target_level[merged] = (total_cost, (tree1, tree2))
                if merged == all_mask:
                    best_upper = total_cost
    return best_upper, checks


def _optimal_dp_path(
    input_sets: Sequence[frozenset[str]],
    output_set: frozenset[str],
    size_dict: Mapping[str, int],
    *,
    deadline: float | None = None,
) -> tuple[ContractionPath, int]:
    num_inputs = len(input_sets)
    if contraction_compute_available() and num_inputs <= 24 and len(size_dict) <= 64:
        timeout = _native_timeout_seconds(deadline)
        packed = _pack_native_contraction(input_sets, output_set, size_dict)
        if packed is not None:
            sizes, offsets, in_labels, out_labels = packed
            status, ssa_l, ssa_r, opt_flops = ein_optimal_dp(
                num_inputs, sizes, offsets, in_labels, out_labels, timeout
            )
            if status is ComputeStatus.TIMEOUT:
                raise TimeoutError(_TIMEOUT_MESSAGE)
            if status is ComputeStatus.OK:
                ssa_pairs = [
                    (int(left), int(right))
                    for left, right in zip(ssa_l.tolist(), ssa_r.tolist(), strict=True)
                ]
                return (
                    _ssa_to_linear(ssa_pairs, num_inputs, deadline=deadline),
                    opt_flops,
                )
    greedy_ssa = _greedy_ssa_path(input_sets, output_set, size_dict, deadline=deadline)
    greedy_path = _ssa_to_linear(greedy_ssa, num_inputs, deadline=deadline)
    best_upper = _path_flops(
        greedy_path, input_sets, output_set, size_dict, deadline=deadline
    )
    if best_upper == 0:
        return greedy_path, best_upper

    all_symbols = tuple(size_dict)
    symbol_bit = {char: 1 << index for index, char in enumerate(all_symbols)}
    metrics = _BitmaskMetrics(
        tuple(sum(symbol_bit[char] for char in term) for term in input_sets),
        sum(symbol_bit[char] for char in output_set),
        tuple(size_dict[char] for char in all_symbols),
    )

    dp: list[dict[int, tuple[int, _BinaryTree]]] = [
        {},
        {1 << index: (0, index) for index in range(num_inputs)},
    ]
    checks = 0
    for cardinality in range(2, num_inputs + 1):
        level: dict[int, tuple[int, _BinaryTree]] = {}
        for left_size in range(1, cardinality // 2 + 1):
            best_upper, checks = _dp_combine_pair_levels(
                dp[left_size],
                dp[cardinality - left_size],
                same_size=left_size == cardinality - left_size,
                metrics=metrics,
                target_level=level,
                best_upper=best_upper,
                checks=checks,
                deadline=deadline,
            )
        _check_deadline(deadline)
        dp.append(level)

    optimal_entry = dp[num_inputs].get(metrics.all_mask)
    if optimal_entry is None:
        return greedy_path, best_upper

    optimal_flops, optimal_tree = optimal_entry
    ssa_path = _tree_to_ssa(optimal_tree, num_inputs)
    return (
        _ssa_to_linear(ssa_path, num_inputs, deadline=deadline),
        optimal_flops,
    )


def _planner_search_state_bound(count: int, optimizer: ContractionOptimizer, /) -> int:
    if count <= 2:
        return 0
    # At startup, each pair can be scored once. After a successful contraction
    # there are at most count-1 queue entries to replace with active pairs,
    # each considering at most (live_count - 1) neighbors.
    greedy = comb(count, 2) + (count - 1) * comb(count - 1, 2)
    if optimizer == "greedy":
        return greedy
    # DP only scores disjoint nonempty subsets. Assign each input to the left
    # subtree, right subtree, or neither, then quotient by left/right symmetry.
    return greedy + (3**count - 2 ** (count + 1) + 1) // 2


def _plan_path(
    input_terms: tuple[str, ...],
    output_sub: str,
    size_dict: dict[str, int],
    optimizer: ContractionOptimizer,
    /,
    *,
    deadline: float | None = None,
) -> tuple[ContractionPath, int]:
    input_sets = tuple(frozenset(term) for term in input_terms)
    output_set = frozenset(output_sub)
    count = len(input_sets)
    if count < 3:
        path: ContractionPath = (tuple(range(count)),)
        return path, _path_flops(
            path, input_sets, output_set, size_dict, deadline=deadline
        )
    if optimizer == "optimal":
        return _optimal_dp_path(input_sets, output_set, size_dict, deadline=deadline)
    ssa = _greedy_ssa_path(input_sets, output_set, size_dict, deadline=deadline)
    path = _ssa_to_linear(ssa, count, deadline=deadline)
    return path, _path_flops(path, input_sets, output_set, size_dict, deadline=deadline)


def contract_path_shapes(
    equation: str,
    shapes: Sequence[tuple[int, ...]],
    /,
    *,
    optimize: ContractionOptimizer = "greedy",
    deadline: float | None = None,
) -> tuple[ContractionPath, int]:
    """Plan a deterministic path and estimate FLOPs with the product/sum cost model."""
    optimizer = parse(optimize, ContractionOptimizer, "optimize")
    if deadline is not None:
        deadline = finite_real_scalar(deadline, "deadline")
        _check_deadline(deadline)

    shapes_ = _validate_shapes(shapes)
    input_terms, output_sub, size_dict = _parse_equation_shapes(equation, shapes_)
    path, flops = _plan_path(
        input_terms, output_sub, size_dict, optimizer, deadline=deadline
    )
    _check_deadline(deadline)
    return path, flops


def _convert_subscript_labels(
    subscripts: Iterable[Any],
    symbol_map: Mapping[Any, str],
    *,
    is_output: bool,
) -> str:
    chars: list[str] = []
    for label in subscripts:
        if label is Ellipsis:
            chars.append("...")
        else:
            symbol = symbol_map.get(label)
            if symbol is None:
                if is_output:
                    raise ValueError(
                        f"Output subscript label {label!r} did not appear in any input."
                    )
                raise ValueError(f"Unknown subscript label {label!r}.")
            chars.append(symbol)
    return "".join(chars)


def _convert_interleaved_args(
    operands: tuple[Any, ...], /
) -> tuple[str, tuple[Any, ...]]:
    if len(operands) < 2:
        raise ValueError(
            "Interleaved contract arguments require at least one operand and subscript."
        )
    pair_count = len(operands) // 2
    array_operands = tuple(operands[2 * index] for index in range(pair_count))
    subscript_lists: list[tuple[Any, ...]] = []
    for index in range(pair_count):
        raw_sub = operands[2 * index + 1]
        if isinstance(raw_sub, str | bytes) or not isinstance(raw_sub, Iterable):
            raise TypeError(
                f"Subscript specification for operand {index} must be an iterable of labels."
            )
        subscript_lists.append(tuple(raw_sub))

    output_list: tuple[Any, ...] | None = None
    if len(operands) % 2 == 1:
        raw_out = operands[-1]
        if isinstance(raw_out, str | bytes) or not isinstance(raw_out, Iterable):
            raise TypeError(
                "Output subscript specification must be an iterable of labels."
            )
        output_list = tuple(raw_out)

    try:
        counts = Counter(
            label for sub in subscript_lists for label in sub if label is not Ellipsis
        )
    except TypeError as error:
        raise TypeError(
            "Interleaved subscript lists must contain Ellipsis or hashable labels."
        ) from error

    try:
        canonical_labels: list[Any] = sorted(counts)
    except TypeError as error:
        if output_list is None:
            raise TypeError(
                "Implicit output interleaved subscripts require mutually comparable labels."
            ) from error
        canonical_labels = list(counts)

    symbol_map = {
        label: get_symbol(index) for index, label in enumerate(canonical_labels)
    }
    input_str = ",".join(
        _convert_subscript_labels(sub, symbol_map, is_output=False)
        for sub in subscript_lists
    )
    if output_list is None:
        output_list = tuple(label for label in canonical_labels if counts[label] == 1)
        if any(any(label is Ellipsis for label in sub) for sub in subscript_lists):
            output_list = (Ellipsis, *output_list)
    output_str = _convert_subscript_labels(output_list, symbol_map, is_output=True)
    return f"{input_str}->{output_str}", array_operands


def _parse_contract_operands(operands: tuple[Any, ...], /) -> tuple[str, tuple[Any, ...]]:
    if not operands:
        raise ValueError("contract requires at least one operand.")
    if isinstance(operands[0], str):
        if len(operands) < 2:
            raise ValueError("contract requires at least one array operand.")
        return operands[0], operands[1:]
    return _convert_interleaved_args(operands)


def _validate_memory_limit(
    memory_limit: int | str | None, /
) -> int | Literal["max_input"] | None:
    if memory_limit is None:
        return None
    if isinstance(memory_limit, str):
        if memory_limit != "max_input":
            raise ValueError(
                "memory_limit must be None, -1, a positive integer, or 'max_input'."
            )
        return "max_input"
    if isinstance(memory_limit, bool) or not isinstance(memory_limit, Integral):
        raise TypeError("memory_limit must be None, an integer, or 'max_input'.")
    limit = int(memory_limit)
    if limit < 1 and limit != -1:
        raise ValueError("memory_limit must be positive or -1.")
    return None if limit == -1 else limit


def _normalize_explicit_path(optimize: Sequence[Any], count: int, /) -> ContractionPath:
    items = list(optimize)
    if items and items[0] == "einsum_path":
        items = items[1:]
    if not items:
        raise ValueError("Contraction path must contain at least one step.")
    steps: list[tuple[int, ...]] = []
    for step in items:
        if isinstance(step, str | bytes) or not isinstance(step, Sequence):
            raise TypeError(
                "Each contraction path step must be a sequence of nonnegative integers."
            )
        indices: list[int] = []
        for index in step:
            if isinstance(index, bool) or not isinstance(index, Integral):
                raise TypeError(
                    "Each contraction path step must contain integer operand indices."
                )
            value = int(index)
            if value < 0:
                raise ValueError("Contraction path operand indices must be nonnegative.")
            indices.append(value)
        if not indices or len(set(indices)) != len(indices):
            raise ValueError(
                "Each contraction path step needs distinct nonnegative integer indices."
            )
        if max(indices) >= count:
            raise ValueError("Contraction path operand index is outside the live list.")
        count += 1 - len(indices)
        steps.append(tuple(indices))
    if count != 1:
        raise ValueError("Contraction path must reduce to one live operand.")
    return tuple(steps)


def _enforce_memory_limit(
    path: ContractionPath,
    input_terms: tuple[str, ...],
    output_sub: str,
    shapes: tuple[tuple[int, ...], ...],
    memory_limit: int | Literal["max_input"],
    /,
) -> None:
    limit = (
        max(prod(shape) for shape in shapes)
        if memory_limit == "max_input"
        else memory_limit
    )
    live = [
        dict(zip(term, shape, strict=True))
        for term, shape in zip(input_terms, shapes, strict=True)
    ]
    output = set(output_sub)
    for positions in path[:-1]:
        merged: dict[str, int] = {}
        for position in sorted(positions, reverse=True):
            for label, dim in live.pop(position).items():
                if merged.get(label, 1) == 1:
                    merged[label] = dim
        keep = output.union(*live)
        result = {label: dim for label, dim in merged.items() if label in keep}
        if prod(result.values()) > limit:
            raise MemoryError("Contraction path exceeds memory_limit in elements.")
        live.append(result)


def _resolve_planner_mode(
    optimize: bool | str,
    num_operands: int,
    /,
) -> ContractionOptimizer:
    if isinstance(optimize, bool):
        return "optimal" if num_operands <= 4 else "greedy"
    mode = parse(optimize, _OptimizeName, "optimize")
    match mode:
        case "auto":
            return "optimal" if num_operands <= 4 else "greedy"
        case "greedy":
            return "greedy"
        case "optimal" | "dp" | "dynamic-programming":
            return "optimal"
        case _:
            assert_never(mode)


def _planning_shape(operand: Any, /, *, require_static: bool = False) -> tuple[int, ...]:
    if isinstance(operand, Array | Tracer):
        if require_static and any(not isinstance(dim, int) for dim in operand.shape):
            raise ValueError("memory_limit requires static operand shapes.")
        return tuple(dim if isinstance(dim, int) else 8 for dim in operand.shape)
    if isinstance(operand, np.ndarray):
        return operand.shape
    if isinstance(operand, bool | int | float | complex | np.generic):
        return ()
    return np.asarray(operand).shape


def _validate_jax_diagonals(equation: str, operands: tuple[Any, ...], /) -> None:
    # JAX can squeeze singleton axes before extracting a diagonal, which
    # must not broadcast within a single operand.
    for term, operand in zip(
        equation.replace(" ", "").partition("->")[0].split(","), operands
    ):
        before, ellipsis, after = term.partition("...")
        labels = before + after
        if len(labels) != len(set(labels)):
            shape = _planning_shape(operand)
            if ellipsis and len(shape) >= len(labels):
                shape = shape[: len(before)] + shape[len(shape) - len(after) :]
            if len(labels) == len(shape):
                _resolve_label_sizes((labels,), (shape,))


def _normalize_jax_operand(operand: Any, /) -> Any:
    if isinstance(
        operand,
        Array | Tracer | np.ndarray | np.generic | bool | int | float | complex,
    ):
        return operand
    return jnp.asarray(operand)


def _has_empty_reduction(output: str, sizes: Mapping[str, int], /) -> bool:
    return any(size == 0 and label not in output for label, size in sizes.items())


def _empty_numpy_reduction(
    shape: tuple[int, ...],
    arrays: tuple[np.ndarray[Any, Any], ...],
    out: np.ndarray[Any, Any] | None,
    dtype: np.dtype[Any] | None,
    /,
) -> np.ndarray[Any, Any]:
    if dtype is None:
        dtype = np.result_type(*arrays) if out is None else np.result_type(*arrays, out)
    if any(not np.can_cast(array.dtype, dtype, casting="safe") for array in arrays):
        raise TypeError("Contraction operands cannot safely cast to the requested dtype.")
    # Delegate output buffer and dtype semantics to unoptimized NumPy.
    # Only the scalar view and final output are needed, even for large paths.
    unit = np.broadcast_to(np.ones((), dtype=dtype), shape)
    result = np.einsum("i,...->...", np.empty(0, dtype=dtype), unit, out=out, dtype=dtype)
    return result if isinstance(result, np.ndarray) else np.asarray(result)


def _has_ascii_einsum_chars_only(equation: str, /) -> bool:
    return all(char in _VALID_ASCII_EINSUM_CHARS for char in equation)


def _to_ascii_equation(
    input_terms: Sequence[str],
    output_sub: str,
    /,
) -> str:
    symbols = tuple(dict.fromkeys("".join(input_terms)))
    if len(symbols) > 52:
        raise ValueError(
            "NumPy single-step einsum supports at most 52 distinct index labels."
        )
    remap = {symbol: _EINSUM_SYMBOLS_BASE[index] for index, symbol in enumerate(symbols)}
    mapped_inputs = ",".join(
        "".join(remap[char] for char in term) for term in input_terms
    )
    mapped_output = "".join(remap[char] for char in output_sub)
    return f"{mapped_inputs}->{mapped_output}"


def _execute_numpy_stepwise(
    input_terms: tuple[str, ...],
    output_sub: str,
    operands: tuple[np.ndarray[Any, Any], ...],
    path: ContractionPath,
    *,
    out: np.ndarray[Any, Any] | None,
    dtype: np.dtype[Any] | None,
    use_blas: bool,
) -> np.ndarray[Any, Any]:
    live_terms = list(input_terms)
    live_values: list[Any] = list(operands)
    output_set = frozenset(output_sub)

    for step_index, positions in enumerate(path):
        is_last = step_index == len(path) - 1
        ordered = sorted(positions, reverse=True)
        selected_terms = [live_terms.pop(pos) for pos in ordered]
        selected_values = [live_values.pop(pos) for pos in ordered]

        if is_last:
            step_out = output_sub
        else:
            keep = output_set.union(*(frozenset(term) for term in live_terms))
            ordered_chars = dict.fromkeys("".join(selected_terms))
            step_out = "".join(char for char in ordered_chars if char in keep)

        step_eq = _to_ascii_equation(selected_terms, step_out)
        kwargs: dict[str, Any] = {
            "optimize": ["einsum_path", (0, 1)]
            if use_blas and len(ordered) == 2
            else False
        }
        if dtype is not None:
            kwargs["dtype"] = dtype
        if is_last and out is not None:
            kwargs["out"] = out
        step_result = np.einsum(step_eq, *selected_values, **kwargs)
        live_terms.append(step_out)
        live_values.append(step_result)

    final_value = live_values[0]
    return final_value if isinstance(final_value, np.ndarray) else np.asarray(final_value)


def _contract_jax(
    equation: str,
    operands: tuple[Any, ...],
    *,
    out: np.ndarray[Any, Any] | None,
    optimize: ContractionOptimize,
    precision: jax.lax.PrecisionLike,
    preferred_element_type: DTypeLike | None,
    memory_limit: int | Literal["max_input"] | None,
) -> Array:
    if out is not None:
        raise ValueError("The 'out' argument is not supported for backend='jax'.")

    normalized_operands = tuple(_normalize_jax_operand(op) for op in operands)
    count = len(normalized_operands)
    mode = None
    if isinstance(optimize, Sequence) and not isinstance(optimize, str | bytes):
        path = _normalize_explicit_path(optimize, count)
        if any(len(step) > 2 for step in path):
            raise NotImplementedError("JAX contraction paths require unary/binary steps.")
    elif isinstance(optimize, bool | str):
        if optimize is not False:
            mode = _resolve_planner_mode(optimize, count)
        path = ((0, 1),) * (count - 1) if count > 1 else ((0,),)
    else:
        raise TypeError(
            "optimize must be a bool, strategy name, or sequence of integer tuples."
        )

    has_zero_extent = any(0 in getattr(op, "shape", ()) for op in normalized_operands)
    if (
        (mode is not None and count > 2)
        or (memory_limit is not None and len(path) > 1)
        or has_zero_extent
    ):
        shapes = tuple(
            _planning_shape(op, require_static=memory_limit is not None)
            for op in normalized_operands
        )
        terms, output, sizes = _parse_equation_shapes(equation, shapes)
        if mode is not None:
            path, _ = _plan_path(terms, output, sizes, mode)
        if memory_limit is not None:
            _enforce_memory_limit(path, terms, output, shapes, memory_limit)
        if has_zero_extent and _has_empty_reduction(output, sizes):
            # An empty sum is zero; factoring it into a product would multiply
            # the identity by unsummed NaNs or infinities.
            for term, op in zip(terms, normalized_operands, strict=True):
                for label, dim in zip(term, getattr(op, "shape", ()), strict=True):
                    if not isinstance(dim, int):
                        sizes[label] = dim
            shape = tuple(sizes[label] for label in output)
            if preferred_element_type is not None:
                return jnp.zeros(shape, dtype=preferred_element_type)
            dtype = jnp.result_type(*normalized_operands)
            if all(
                getattr(op, "weak_type", type(op) in (int, float, complex))
                for op in normalized_operands
            ):
                return jax.lax.full(shape, dtype.type(0).item())
            return jnp.zeros(shape, dtype=dtype)
    else:
        _validate_jax_diagonals(equation, normalized_operands)

    return jnp.einsum(
        equation,
        *normalized_operands,
        optimize=list(path),
        precision=precision,
        preferred_element_type=preferred_element_type,
    )


def _contract_numpy(
    equation: str,
    operands: tuple[Any, ...],
    *,
    out: np.ndarray[Any, Any] | None,
    optimize: ContractionOptimize,
    use_blas: bool,
    precision: jax.lax.PrecisionLike,
    preferred_element_type: DTypeLike | None,
    memory_limit: int | Literal["max_input"] | None,
) -> np.ndarray[Any, Any]:
    if precision is not None:
        raise ValueError("precision is only supported for backend='jax'.")
    dtype = None if preferred_element_type is None else np.dtype(preferred_element_type)
    arrays = tuple(np.asarray(op) for op in operands)
    count = len(arrays)
    shapes = tuple(op.shape for op in arrays)
    input_terms, output_sub, sizes = _parse_equation_shapes(equation, shapes)

    if optimize is False:
        path: ContractionPath = (tuple(range(count)),)
    elif isinstance(optimize, bool | str):
        planner = _resolve_planner_mode(optimize, count)
        path, _ = _plan_path(input_terms, output_sub, sizes, planner)
    elif isinstance(optimize, Sequence) and not isinstance(optimize, bytes):
        path = _normalize_explicit_path(optimize, count)
    else:
        raise TypeError(
            "optimize must be a bool, strategy name, or sequence of integer tuples."
        )
    if memory_limit is not None and len(path) > 1:
        _enforce_memory_limit(path, input_terms, output_sub, shapes, memory_limit)
    if _has_empty_reduction(output_sub, sizes):
        return _empty_numpy_reduction(
            tuple(sizes[label] for label in output_sub), arrays, out, dtype
        )

    # A single c_einsum resolves dtype from all inputs and the output buffer.
    # Optimized NumPy steps otherwise infer only from their local inputs.
    use_blas = use_blas and optimize is not False
    if dtype is None and (len(path) > 1 or (use_blas and count > 1)):
        dtype = np.result_type(*arrays) if out is None else np.result_type(*arrays, out)
    if use_blas and count > 1 and dtype is not None:
        # NumPy's BLAS lowering can reduce input-only axes before its final
        # multiply casts to dtype. Promote before such reductions, not after.
        arrays = tuple(
            array.astype(dtype, casting="safe", copy=False) for array in arrays
        )
    if len(sizes) > 52 or (not use_blas and len(path) > 1):
        return _execute_numpy_stepwise(
            input_terms, output_sub, arrays, path, out=out, dtype=dtype, use_blas=use_blas
        )

    if "." in equation or not _has_ascii_einsum_chars_only(equation):
        equation = _to_ascii_equation(input_terms, output_sub)
    kwargs: dict[str, Any] = {"optimize": ["einsum_path", *path] if use_blas else False}
    if out is not None:
        kwargs["out"] = out
    if dtype is not None:
        kwargs["dtype"] = dtype
    result = np.einsum(equation, *arrays, **kwargs)
    return result if isinstance(result, np.ndarray) else np.asarray(result)


@overload
def contract(
    *operands: Any,
    out: None = None,
    optimize: ContractionOptimize = "auto",
    use_blas: bool = True,
    memory_limit: int | str | None = None,
    backend: Literal["jax"],
    precision: jax.lax.PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
) -> Array: ...


@overload
def contract(
    *operands: Any,
    out: np.ndarray[Any, Any] | None = None,
    optimize: ContractionOptimize = "auto",
    use_blas: bool = True,
    memory_limit: int | str | None = None,
    backend: Literal["numpy"],
    precision: None = None,
    preferred_element_type: DTypeLike | None = None,
) -> np.ndarray[Any, Any]: ...


@overload
def contract(
    *operands: Any,
    out: np.ndarray[Any, Any] | None = None,
    optimize: ContractionOptimize = "auto",
    use_blas: bool = True,
    memory_limit: int | str | None = None,
    backend: Literal["auto"] = "auto",
    precision: jax.lax.PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
) -> Any: ...


def contract(
    *operands: Any,
    out: np.ndarray[Any, Any] | None = None,
    optimize: ContractionOptimize = "auto",
    use_blas: bool = True,
    memory_limit: int | str | None = None,
    backend: ContractionBackend = "auto",
    precision: jax.lax.PrecisionLike = None,
    preferred_element_type: DTypeLike | None = None,
) -> Any:
    """Evaluate an Einstein contraction on JAX or NumPy operands.

    ``memory_limit`` caps nonfinal path results in elements; ``"max_input"``
    uses the largest input size. A path over the limit is rejected rather than
    changed. This is not a bound on total or backend workspace memory.
    """
    backend_ = parse(backend, ContractionBackend, "backend")
    if not isinstance(use_blas, bool):
        raise TypeError("use_blas must be a bool.")
    memory_limit_ = _validate_memory_limit(memory_limit)

    equation, array_operands = _parse_contract_operands(operands)
    match backend_:
        case "jax":
            return _contract_jax(
                equation,
                array_operands,
                out=out,
                optimize=optimize,
                precision=precision,
                preferred_element_type=preferred_element_type,
                memory_limit=memory_limit_,
            )
        case "numpy":
            return _contract_numpy(
                equation,
                array_operands,
                out=out,
                optimize=optimize,
                use_blas=use_blas,
                precision=precision,
                preferred_element_type=preferred_element_type,
                memory_limit=memory_limit_,
            )
        case "auto":
            if any(isinstance(op, Array | Tracer) for op in array_operands):
                return _contract_jax(
                    equation,
                    array_operands,
                    out=out,
                    optimize=optimize,
                    precision=precision,
                    preferred_element_type=preferred_element_type,
                    memory_limit=memory_limit_,
                )
            return _contract_numpy(
                equation,
                array_operands,
                out=out,
                optimize=optimize,
                use_blas=use_blas,
                precision=precision,
                preferred_element_type=preferred_element_type,
                memory_limit=memory_limit_,
            )
        case _:
            assert_never(backend_)


__all__ = [
    "ContractionBackend",
    "ContractionOptimize",
    "ContractionOptimizer",
    "ContractionPath",
    "contract",
    "contract_path_shapes",
    "get_symbol",
]
