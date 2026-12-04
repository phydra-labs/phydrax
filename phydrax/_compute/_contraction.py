#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host C ABI bindings for contraction paths, hypergraph slicing, and PGM elimination."""

from __future__ import annotations

import ctypes
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

from ._runtime import (
    _I32,
    _I64,
    _load_library,
    _P,
    _raise_for_call,
    compute_available,
    ComputeLibrary,
    ComputeStatus,
    register_signatures,
)


_F64 = ctypes.c_double
_U64 = ctypes.c_uint64


class _PgmElimSummary(ctypes.Structure):
    """Mirror of ``struct phx_pgm_elim_summary`` in ``phx_graph_tda.h``."""

    _fields_ = (
        ("treewidth", _I32),
        ("max_workspace_elements", _I64),
        ("total_induced_entries", _I64),
        ("clique_count", _I64),
        ("total_clique_entries", _I64),
        ("total_separator_entries", _I64),
    )


_CONTRACTION_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_ein_greedy_ssa": (
        _I32,
        (_I64, _I64, _P, _P, _P, _I64, _P, _F64, _P, _P),
    ),
    "phx_compute_ein_optimal_dp": (
        _I32,
        (_I64, _I64, _P, _P, _P, _I64, _P, _F64, _P, _P, ctypes.POINTER(_I64)),
    ),
    "phx_compute_tn_hypergraph_path": (
        _I32,
        (
            _I64,
            _I64,
            _P,
            _P,
            _P,
            _I64,
            _P,
            _I32,
            _F64,
            _F64,
            _I32,
            _U64,
            _F64,
            _P,
            _P,
            ctypes.POINTER(_F64),
            ctypes.POINTER(_F64),
        ),
    ),
    "phx_compute_tn_auto_slice": (
        _I32,
        (
            _I64,
            _I64,
            _P,
            _P,
            _P,
            _I64,
            _P,
            _P,
            _P,
            _I64,
            _I64,
            _I32,
            ctypes.POINTER(_I32),
            _P,
            ctypes.POINTER(_I64),
            ctypes.POINTER(_I64),
            ctypes.POINTER(_F64),
        ),
    ),
    "phx_compute_pgm_elimination_order": (
        _I32,
        (
            _I64,
            _I64,
            _P,
            _P,
            _P,
            _I32,
            _P,
            _I32,
            _I32,
            ctypes.POINTER(_PgmElimSummary),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_pgm_elimination_copy": (
        _I32,
        (_P, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_compute_pgm_elimination_free": (None, (_P,)),
    "phx_compute_pgm_junction_tree": (
        _I32,
        (
            _I64,
            _I64,
            _P,
            _P,
            ctypes.POINTER(_PgmElimSummary),
            ctypes.POINTER(_P),
        ),
    ),
}

register_signatures(_CONTRACTION_SIGNATURES)


def _fn(library: ComputeLibrary, name: str, /) -> Any:
    """Resolve a contraction/PGM C ABI symbol, lazily binding if needed."""
    functions: Any = library._functions
    existing = functions.get(name)
    if existing is not None:
        return existing
    restype, argtypes = _CONTRACTION_SIGNATURES[name]
    function: Any = library._library[name]
    function.restype = restype
    function.argtypes = argtypes
    functions[name] = function
    return function


def contraction_compute_available() -> bool:
    """Whether the native compute library exports contraction and PGM symbols."""
    if not compute_available():
        return False
    library = _load_library()
    # ctypes reports an unresolved C symbol only as AttributeError.
    try:
        _fn(library, "phx_compute_ein_greedy_ssa")
    except AttributeError:
        return False
    return True


def _ptr(array: np.ndarray, /) -> int:
    return array.ctypes.data if array.size else 0


def ein_greedy_ssa(
    num_inputs: int,
    label_sizes: npt.NDArray[np.int64],
    input_offsets: npt.NDArray[np.int64],
    input_labels: npt.NDArray[np.int32],
    output_labels: npt.NDArray[np.int32],
    timeout_seconds: float,
) -> tuple[ComputeStatus, npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Run exact SSA greedy contraction planner in native C++."""
    library = _load_library()
    sz_c = np.ascontiguousarray(label_sizes, dtype=np.int64)
    off_c = np.ascontiguousarray(input_offsets, dtype=np.int64)
    in_c = np.ascontiguousarray(input_labels, dtype=np.int32)
    out_c = np.ascontiguousarray(output_labels, dtype=np.int32)
    steps = max(0, num_inputs - 1)
    ssa_l = np.empty((steps,), dtype=np.int32)
    ssa_r = np.empty((steps,), dtype=np.int32)

    raw_status = _fn(library, "phx_compute_ein_greedy_ssa")(
        num_inputs,
        sz_c.shape[0],
        _ptr(sz_c),
        off_c.ctypes.data,
        _ptr(in_c),
        out_c.shape[0],
        _ptr(out_c),
        timeout_seconds,
        _ptr(ssa_l),
        _ptr(ssa_r),
    )
    status = ComputeStatus(raw_status)
    if status in (ComputeStatus.TIMEOUT, ComputeStatus.RANGE_ERROR):
        return status, ssa_l, ssa_r
    _raise_for_call(raw_status, "ein_greedy_ssa")
    return status, ssa_l, ssa_r


def ein_optimal_dp(
    num_inputs: int,
    label_sizes: npt.NDArray[np.int64],
    input_offsets: npt.NDArray[np.int64],
    input_labels: npt.NDArray[np.int32],
    output_labels: npt.NDArray[np.int32],
    timeout_seconds: float,
) -> tuple[ComputeStatus, npt.NDArray[np.int32], npt.NDArray[np.int32], int]:
    """Run exact uint64-bitmask branch-and-bound optimal DP planner in native C++."""
    library = _load_library()
    sz_c = np.ascontiguousarray(label_sizes, dtype=np.int64)
    off_c = np.ascontiguousarray(input_offsets, dtype=np.int64)
    in_c = np.ascontiguousarray(input_labels, dtype=np.int32)
    out_c = np.ascontiguousarray(output_labels, dtype=np.int32)
    steps = max(0, num_inputs - 1)
    ssa_l = np.empty((steps,), dtype=np.int32)
    ssa_r = np.empty((steps,), dtype=np.int32)
    out_flops = _I64(0)

    raw_status = _fn(library, "phx_compute_ein_optimal_dp")(
        num_inputs,
        sz_c.shape[0],
        _ptr(sz_c),
        off_c.ctypes.data,
        _ptr(in_c),
        out_c.shape[0],
        _ptr(out_c),
        timeout_seconds,
        _ptr(ssa_l),
        _ptr(ssa_r),
        ctypes.byref(out_flops),
    )
    status = ComputeStatus(raw_status)
    if status in (ComputeStatus.TIMEOUT, ComputeStatus.RANGE_ERROR):
        return status, ssa_l, ssa_r, 0
    _raise_for_call(raw_status, "ein_optimal_dp")
    return status, ssa_l, ssa_r, out_flops.value


def tn_hypergraph_path(
    num_inputs: int,
    label_sizes: npt.NDArray[np.int64],
    input_offsets: npt.NDArray[np.int64],
    input_labels: npt.NDArray[np.int32],
    output_labels: npt.NDArray[np.int32],
    *,
    max_trials: int = 32,
    imbalance: float = 0.1,
    temperature: float = 0.05,
    reconfig_subtree_size: int = 6,
    seed: int = 0,
    timeout_seconds: float = -1.0,
) -> tuple[ComputeStatus, npt.NDArray[np.int32], npt.NDArray[np.int32], float, float]:
    """Plan a binary SSA contraction path via recursive FM hypergraph bipartitioning."""
    library = _load_library()
    sz_c = np.ascontiguousarray(label_sizes, dtype=np.int64)
    off_c = np.ascontiguousarray(input_offsets, dtype=np.int64)
    in_c = np.ascontiguousarray(input_labels, dtype=np.int32)
    out_c = np.ascontiguousarray(output_labels, dtype=np.int32)
    steps = max(0, num_inputs - 1)
    ssa_l = np.empty((steps,), dtype=np.int32)
    ssa_r = np.empty((steps,), dtype=np.int32)
    log10_flops = _F64(0.0)
    log2_peak = _F64(0.0)

    raw_status = _fn(library, "phx_compute_tn_hypergraph_path")(
        num_inputs,
        sz_c.shape[0],
        _ptr(sz_c),
        off_c.ctypes.data,
        _ptr(in_c),
        out_c.shape[0],
        _ptr(out_c),
        max_trials,
        imbalance,
        temperature,
        reconfig_subtree_size,
        seed,
        timeout_seconds,
        _ptr(ssa_l),
        _ptr(ssa_r),
        ctypes.byref(log10_flops),
        ctypes.byref(log2_peak),
    )
    status = ComputeStatus(raw_status)
    if status is ComputeStatus.TIMEOUT:
        return status, ssa_l, ssa_r, 0.0, 0.0
    _raise_for_call(raw_status, "tn_hypergraph_path")
    return status, ssa_l, ssa_r, log10_flops.value, log2_peak.value


def tn_auto_slice(
    num_inputs: int,
    label_sizes: npt.NDArray[np.int64],
    input_offsets: npt.NDArray[np.int64],
    input_labels: npt.NDArray[np.int32],
    output_labels: npt.NDArray[np.int32],
    ssa_left: npt.NDArray[np.int32],
    ssa_right: npt.NDArray[np.int32],
    *,
    target_max_elements: int,
    max_slices: int,
    max_sliced_labels: int,
) -> tuple[npt.NDArray[np.int32], int, int, float]:
    """Select non-output contraction labels to slice below ``target_max_elements``."""
    library = _load_library()
    sz_c = np.ascontiguousarray(label_sizes, dtype=np.int64)
    off_c = np.ascontiguousarray(input_offsets, dtype=np.int64)
    in_c = np.ascontiguousarray(input_labels, dtype=np.int32)
    out_c = np.ascontiguousarray(output_labels, dtype=np.int32)
    sl_c = np.ascontiguousarray(ssa_left, dtype=np.int32)
    sr_c = np.ascontiguousarray(ssa_right, dtype=np.int32)

    out_count = _I32(0)
    out_labels = np.empty((max_sliced_labels,), dtype=np.int32)
    out_max = _I64(0)
    out_slices = _I64(0)
    out_overhead = _F64(1.0)

    status = _fn(library, "phx_compute_tn_auto_slice")(
        num_inputs,
        sz_c.shape[0],
        _ptr(sz_c),
        off_c.ctypes.data,
        _ptr(in_c),
        out_c.shape[0],
        _ptr(out_c),
        _ptr(sl_c),
        _ptr(sr_c),
        target_max_elements,
        max_slices,
        max_sliced_labels,
        ctypes.byref(out_count),
        out_labels.ctypes.data,
        ctypes.byref(out_max),
        ctypes.byref(out_slices),
        ctypes.byref(out_overhead),
    )
    _raise_for_call(status, "tn_auto_slice")
    return (
        out_labels[: out_count.value].copy(),
        out_max.value,
        out_slices.value,
        out_overhead.value,
    )


class PgmEliminationOutput(NamedTuple):
    """Host elimination order, induced cliques, and optional junction tree."""

    order: tuple[int, ...]
    induced_scopes: tuple[tuple[int, ...], ...]
    treewidth: int
    max_workspace_elements: int
    cliques: tuple[tuple[int, ...], ...]
    separators: tuple[tuple[int, ...], ...]
    parents: tuple[int, ...]


def _unpack_csr_tuples(
    offsets: npt.NDArray[np.int64],
    values: npt.NDArray[np.int32],
) -> tuple[tuple[int, ...], ...]:
    count = offsets.shape[0] - 1
    out: list[tuple[int, ...]] = []
    for index in range(count):
        start = int(offsets[index])
        stop = int(offsets[index + 1])
        out.append(tuple(int(v) for v in values[start:stop]))
    return tuple(out)


def pgm_elimination_order(
    num_vars: int,
    factor_offsets: npt.NDArray[np.int64],
    factor_vars: npt.NDArray[np.int32],
    cardinalities: npt.NDArray[np.int64],
    *,
    ordering_mode: int,
    given_order: npt.NDArray[np.int32] | None = None,
    preserve_multiplicity: bool = False,
    build_junction_tree: bool = False,
) -> tuple[ComputeStatus, PgmEliminationOutput | None]:
    """Compute PGM elimination order, induced scopes, and optional junction tree."""
    library = _load_library()
    fo_c = np.ascontiguousarray(factor_offsets, dtype=np.int64)
    fv_c = np.ascontiguousarray(factor_vars, dtype=np.int32)
    cards_c = np.ascontiguousarray(cardinalities, dtype=np.int64)
    given_c = (
        None
        if given_order is None
        else np.ascontiguousarray(given_order, dtype=np.int32)
    )

    num_factors = max(0, fo_c.shape[0] - 1)
    summary = _PgmElimSummary()
    handle = _P(0)
    raw_status = _fn(library, "phx_compute_pgm_elimination_order")(
        num_vars,
        num_factors,
        _ptr(fo_c),
        _ptr(fv_c),
        _ptr(cards_c),
        ordering_mode,
        0 if given_c is None else _ptr(given_c),
        1 if preserve_multiplicity else 0,
        1 if build_junction_tree else 0,
        ctypes.byref(summary),
        ctypes.byref(handle),
    )
    status = ComputeStatus(raw_status)
    if status in (ComputeStatus.RANGE_ERROR, ComputeStatus.INVALID_INPUT):
        if handle.value:
            _fn(library, "phx_compute_pgm_elimination_free")(handle)
        return status, None
    if status is not ComputeStatus.OK:
        if handle.value:
            _fn(library, "phx_compute_pgm_elimination_free")(handle)
        _raise_for_call(raw_status, "pgm_elimination_order")

    try:
        order_arr = np.empty((num_vars,), dtype=np.int32)
        ind_off = np.empty((num_vars + 1,), dtype=np.int64)
        ind_vars = np.empty((summary.total_induced_entries,), dtype=np.int32)
        clq_off = (
            np.empty((summary.clique_count + 1,), dtype=np.int64)
            if build_junction_tree
            else None
        )
        clq_vars = (
            np.empty((summary.total_clique_entries,), dtype=np.int32)
            if build_junction_tree
            else None
        )
        sep_off = (
            np.empty((summary.clique_count + 1,), dtype=np.int64)
            if build_junction_tree
            else None
        )
        sep_vars = (
            np.empty((summary.total_separator_entries,), dtype=np.int32)
            if build_junction_tree
            else None
        )
        parents_arr = (
            np.empty((summary.clique_count,), dtype=np.int32)
            if build_junction_tree
            else None
        )

        copy_status = _fn(library, "phx_compute_pgm_elimination_copy")(
            handle,
            _ptr(order_arr),
            ind_off.ctypes.data,
            _ptr(ind_vars),
            0 if clq_off is None else clq_off.ctypes.data,
            0 if clq_vars is None else _ptr(clq_vars),
            0 if sep_off is None else sep_off.ctypes.data,
            0 if sep_vars is None else _ptr(sep_vars),
            0 if parents_arr is None else _ptr(parents_arr),
        )
        _raise_for_call(copy_status, "pgm_elimination_copy")
    finally:
        if handle.value:
            _fn(library, "phx_compute_pgm_elimination_free")(handle)

    cliques = (
        _unpack_csr_tuples(clq_off, clq_vars)
        if clq_off is not None and clq_vars is not None
        else ()
    )
    separators = (
        _unpack_csr_tuples(sep_off, sep_vars)
        if sep_off is not None and sep_vars is not None
        else ()
    )
    parents = () if parents_arr is None else tuple(int(v) for v in parents_arr)
    return status, PgmEliminationOutput(
        order=tuple(int(v) for v in order_arr),
        induced_scopes=_unpack_csr_tuples(ind_off, ind_vars),
        treewidth=summary.treewidth,
        max_workspace_elements=summary.max_workspace_elements,
        cliques=cliques,
        separators=separators,
        parents=parents,
    )


def pgm_junction_tree(
    num_vars: int,
    scope_offsets: npt.NDArray[np.int64],
    scope_vars: npt.NDArray[np.int32],
) -> tuple[
    ComputeStatus,
    tuple[tuple[int, ...], ...],
    tuple[tuple[int, ...], ...],
    tuple[int, ...],
]:
    """Extract maximal cliques and build a Kruskal running-intersection tree."""
    library = _load_library()
    so_c = np.ascontiguousarray(scope_offsets, dtype=np.int64)
    sv_c = np.ascontiguousarray(scope_vars, dtype=np.int32)
    num_scopes = max(0, so_c.shape[0] - 1)
    summary = _PgmElimSummary()
    handle = _P(0)

    raw_status = _fn(library, "phx_compute_pgm_junction_tree")(
        num_vars,
        num_scopes,
        _ptr(so_c),
        _ptr(sv_c),
        ctypes.byref(summary),
        ctypes.byref(handle),
    )
    status = ComputeStatus(raw_status)
    if status is ComputeStatus.INVALID_INPUT:
        if handle.value:
            _fn(library, "phx_compute_pgm_elimination_free")(handle)
        return status, (), (), ()
    if status is not ComputeStatus.OK:
        if handle.value:
            _fn(library, "phx_compute_pgm_elimination_free")(handle)
        _raise_for_call(raw_status, "pgm_junction_tree")

    try:
        clq_off = np.empty((summary.clique_count + 1,), dtype=np.int64)
        clq_vars = np.empty((summary.total_clique_entries,), dtype=np.int32)
        sep_off = np.empty((summary.clique_count + 1,), dtype=np.int64)
        sep_vars = np.empty((summary.total_separator_entries,), dtype=np.int32)
        parents_arr = np.empty((summary.clique_count,), dtype=np.int32)

        copy_status = _fn(library, "phx_compute_pgm_elimination_copy")(
            handle,
            0,
            0,
            0,
            clq_off.ctypes.data,
            _ptr(clq_vars),
            sep_off.ctypes.data,
            _ptr(sep_vars),
            _ptr(parents_arr),
        )
        _raise_for_call(copy_status, "pgm_junction_tree_copy")
    finally:
        if handle.value:
            _fn(library, "phx_compute_pgm_elimination_free")(handle)

    return (
        status,
        _unpack_csr_tuples(clq_off, clq_vars),
        _unpack_csr_tuples(sep_off, sep_vars),
        tuple(int(v) for v in parents_arr),
    )


__all__ = [
    "PgmEliminationOutput",
    "contraction_compute_available",
    "ein_greedy_ssa",
    "ein_optimal_dp",
    "pgm_elimination_order",
    "pgm_junction_tree",
    "tn_auto_slice",
    "tn_hypergraph_path",
]
