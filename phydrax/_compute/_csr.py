#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Host C ABI bindings for Layer 1 discrete CSR graph primitives."""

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
    ComputeStatus,
    ComputeUnavailableError,
    register_signatures,
)


_F64 = ctypes.c_double
_U32 = ctypes.c_uint32

SHORTEST_PATH_FIELD_CPU_FFI_TARGET = "phydrax_cpu_shortest_path_field_f64"

_CSR_SIGNATURES: dict[str, tuple[Any, tuple[Any, ...]]] = {
    "phx_compute_tarjan_scc": (
        _I32,
        (_I64, _P, _P, _P, _P, ctypes.POINTER(_I64)),
    ),
    "phx_compute_dae_matching_and_scc": (
        _I32,
        (_I64, _I64, _P, _P, _P, _P, _P, _P, _P, _P, ctypes.POINTER(_I64)),
    ),
    "phx_compute_dist_partition_proposals": (
        _I32,
        (_I64, _I64, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P),
    ),
    "phx_compute_dist_unweighted_cut": (
        _I32,
        (_I64, _P, _P, _P, _P, _P, ctypes.POINTER(_I64)),
    ),
    "phx_compute_wolff_cluster_step": (
        _I32,
        (_I64, _P, _P, _P, _P, _F64, _U32, _U32, _U32, _I32, _P),
    ),
    "phx_compute_shortest_path_field": (
        _I32,
        (
            _I64,
            _I64,
            _I64,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            _P,
            ctypes.POINTER(_I32),
            ctypes.POINTER(_I64),
        ),
    ),
    "phx_compute_spatial_query_pairs_create": (
        _I32,
        (
            _I64,
            _I64,
            _I32,
            _P,
            _P,
            _P,
            _I32,
            _F64,
            _I64,
            _I32,
            _I32,
            ctypes.POINTER(_I64),
            ctypes.POINTER(_P),
        ),
    ),
    "phx_compute_spatial_query_pairs_copy": (
        _I32,
        (_P, _P, _P),
    ),
    "phx_compute_spatial_query_pairs_destroy": (
        None,
        (_P,),
    ),
}

register_signatures(_CSR_SIGNATURES)


def csr_compute_available() -> bool:
    """Whether the native compute library is loaded and exports the CSR ABI."""
    if not compute_available():
        return False
    library = _load_library()
    try:
        _ = library["phx_compute_dae_matching_and_scc"]
    except ComputeUnavailableError:
        return False
    return True


def _ptr(array: np.ndarray, /) -> int:
    return array.ctypes.data if array.size else 0


class DaeMatchingAndSccOutput(NamedTuple):
    """Native DAE bipartite matching and Tarjan SCC output."""

    eq_to_var: npt.NDArray[np.int32]
    var_to_eq: npt.NDArray[np.int32]
    scc_vertices: npt.NDArray[np.int32]
    scc_offsets: npt.NDArray[np.int64]


class ShortestPathFieldOutput(NamedTuple):
    """Native weighted Dijkstra + linear-time tight-BFS output."""

    distance: npt.NDArray[np.float64]
    predecessor: npt.NDArray[np.int32]
    hops: npt.NDArray[np.int32]
    order: npt.NDArray[np.int32]
    root: npt.NDArray[np.int32]
    sweeps: int
    work: int


def tarjan_scc(
    num_vertices: int,
    offsets: npt.NDArray[np.int64],
    neighbors: npt.NDArray[np.int32],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int64]]:
    """Iterative Tarjan strongly connected components on a directed CSR graph."""
    library = _load_library()
    offsets_c = np.ascontiguousarray(offsets, dtype=np.int64)
    neighbors_c = np.ascontiguousarray(neighbors, dtype=np.int32)
    out_vertices = np.empty((num_vertices,), dtype=np.int32)
    out_offsets = np.empty((num_vertices + 1,), dtype=np.int64)
    out_num_sccs = _I64(0)
    status = ComputeStatus(
        library["phx_compute_tarjan_scc"](
            num_vertices,
            _ptr(offsets_c),
            _ptr(neighbors_c),
            _ptr(out_vertices),
            _ptr(out_offsets),
            ctypes.byref(out_num_sccs),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_tarjan_scc")
    num_sccs = out_num_sccs.value
    return out_vertices, out_offsets[: num_sccs + 1].copy()


def dae_matching_and_scc(
    num_equations: int,
    num_variables: int,
    max_deriv_orders: npt.NDArray[np.int32],
    eq_offsets: npt.NDArray[np.int64],
    eq_vars: npt.NDArray[np.int32],
    eq_orders: npt.NDArray[np.int32],
) -> DaeMatchingAndSccOutput:
    """Native Hopcroft-Karp + sparse min-weight matching + iterative Tarjan SCC."""
    library = _load_library()
    max_orders_c = np.ascontiguousarray(max_deriv_orders, dtype=np.int32)
    offsets_c = np.ascontiguousarray(eq_offsets, dtype=np.int64)
    vars_c = np.ascontiguousarray(eq_vars, dtype=np.int32)
    orders_c = np.ascontiguousarray(eq_orders, dtype=np.int32)
    out_eq_to_var = np.empty((num_equations,), dtype=np.int32)
    out_var_to_eq = np.empty((num_variables,), dtype=np.int32)
    out_scc_vertices = np.empty((num_variables,), dtype=np.int32)
    out_scc_offsets = np.empty((num_variables + 1,), dtype=np.int64)
    out_num_sccs = _I64(0)
    status = ComputeStatus(
        library["phx_compute_dae_matching_and_scc"](
            num_equations,
            num_variables,
            _ptr(max_orders_c),
            _ptr(offsets_c),
            _ptr(vars_c),
            _ptr(orders_c),
            _ptr(out_eq_to_var),
            _ptr(out_var_to_eq),
            _ptr(out_scc_vertices),
            _ptr(out_scc_offsets),
            ctypes.byref(out_num_sccs),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_dae_matching_and_scc")
    num_sccs = out_num_sccs.value
    return DaeMatchingAndSccOutput(
        eq_to_var=out_eq_to_var,
        var_to_eq=out_var_to_eq,
        scc_vertices=out_scc_vertices,
        scc_offsets=out_scc_offsets[: num_sccs + 1].copy(),
    )


def dist_partition_proposals(
    part_count: int,
    offsets: npt.NDArray[np.int64],
    entity_ids: npt.NDArray[np.int64],
    labels: npt.NDArray[np.int32],
    edge_labels: npt.NDArray[np.int32],
    edge_weights: npt.NDArray[np.int64] | None,
    vertex_weights: npt.NDArray[np.int64],
    loads: npt.NDArray[np.int64],
    targets: npt.NDArray[np.int64],
    capacities: npt.NDArray[np.int64],
    protected_ids: npt.NDArray[np.int64],
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Compute owner-local distributed FM proposals with exact 128-bit Fraction math."""
    library = _load_library()
    offsets_c = np.ascontiguousarray(offsets, dtype=np.int64)
    entity_ids_c = np.ascontiguousarray(entity_ids, dtype=np.int64)
    labels_c = np.ascontiguousarray(labels, dtype=np.int32)
    edge_labels_c = np.ascontiguousarray(edge_labels, dtype=np.int32)
    edge_weights_c = (
        None
        if edge_weights is None
        else np.ascontiguousarray(edge_weights, dtype=np.int64)
    )
    vertex_weights_c = np.ascontiguousarray(vertex_weights, dtype=np.int64)
    loads_c = np.ascontiguousarray(loads, dtype=np.int64)
    targets_c = np.ascontiguousarray(targets, dtype=np.int64)
    capacities_c = np.ascontiguousarray(capacities, dtype=np.int64)
    protected_c = np.ascontiguousarray(protected_ids, dtype=np.int64)
    num_rows = entity_ids_c.size
    out_proposals = np.empty((num_rows, 5), dtype=np.int64)
    out_target_offsets = np.empty((part_count + 1,), dtype=np.int64)
    status = ComputeStatus(
        library["phx_compute_dist_partition_proposals"](
            num_rows,
            part_count,
            _ptr(offsets_c),
            _ptr(entity_ids_c),
            _ptr(labels_c),
            _ptr(edge_labels_c),
            0 if edge_weights_c is None else _ptr(edge_weights_c),
            _ptr(vertex_weights_c),
            _ptr(loads_c),
            _ptr(targets_c),
            _ptr(capacities_c),
            _ptr(protected_c),
            _ptr(out_proposals),
            _ptr(out_target_offsets),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_dist_partition_proposals")
    total = out_target_offsets[part_count].item()
    return out_proposals[:total].copy(), out_target_offsets


def dist_unweighted_cut(
    offsets: npt.NDArray[np.int64],
    neighbors: npt.NDArray[np.int64],
    entity_ids: npt.NDArray[np.int64],
    labels: npt.NDArray[np.int32],
    edge_labels: npt.NDArray[np.int32],
) -> int:
    """Compute owner-local unweighted cut-edge count for a distributed CSR shard."""
    library = _load_library()
    offsets_c = np.ascontiguousarray(offsets, dtype=np.int64)
    neighbors_c = np.ascontiguousarray(neighbors, dtype=np.int64)
    entity_ids_c = np.ascontiguousarray(entity_ids, dtype=np.int64)
    labels_c = np.ascontiguousarray(labels, dtype=np.int32)
    edge_labels_c = np.ascontiguousarray(edge_labels, dtype=np.int32)
    out_cut = _I64(0)
    status = ComputeStatus(
        library["phx_compute_dist_unweighted_cut"](
            entity_ids_c.size,
            _ptr(offsets_c),
            _ptr(neighbors_c),
            _ptr(entity_ids_c),
            _ptr(labels_c),
            _ptr(edge_labels_c),
            ctypes.byref(out_cut),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_dist_unweighted_cut")
    return out_cut.value


def wolff_cluster_step(
    adj_offsets: npt.NDArray[np.int64],
    adj_neighbors: npt.NDArray[np.int32],
    adj_couplings: npt.NDArray[np.float64],
    state: npt.NDArray[np.int32],
    *,
    beta: float,
    key_k0: int,
    key_k1: int,
    address_token: int,
    use_x64: bool,
) -> npt.NDArray[np.int32]:
    """Execute one exact Threefry2x32 Wolff cluster BFS step on a CSR Ising graph."""
    library = _load_library()
    offsets_c = np.ascontiguousarray(adj_offsets, dtype=np.int64)
    neighbors_c = np.ascontiguousarray(adj_neighbors, dtype=np.int32)
    couplings_c = np.ascontiguousarray(adj_couplings, dtype=np.float64)
    state_c = np.ascontiguousarray(state, dtype=np.int32)
    state_out = np.empty((state_c.size,), dtype=np.int32)
    status = ComputeStatus(
        library["phx_compute_wolff_cluster_step"](
            state_c.size,
            _ptr(offsets_c),
            _ptr(neighbors_c),
            _ptr(couplings_c),
            _ptr(state_c),
            beta,
            key_k0,
            key_k1,
            address_token,
            1 if use_x64 else 0,
            _ptr(state_out),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_wolff_cluster_step")
    return state_out


def shortest_path_field(
    num_vertices: int,
    costs: npt.NDArray[np.float64],
    sources: npt.NDArray[np.int32],
    offsets: npt.NDArray[np.float64],
    edge_sources: npt.NDArray[np.int32],
    edge_targets: npt.NDArray[np.int32],
    edge_valid: npt.NDArray[np.bool_],
) -> ShortestPathFieldOutput:
    """Execute native weighted Dijkstra + linear-time tight-BFS shortest-path field."""
    if costs.ndim != 1 or any(
        array.shape != costs.shape for array in (edge_sources, edge_targets, edge_valid)
    ):
        raise ValueError("Costs, edge endpoints, and validity must be aligned vectors.")
    if sources.ndim != 1 or offsets.shape != sources.shape:
        raise ValueError("Sources and offsets must be aligned vectors.")
    library = _load_library()
    costs_c = np.ascontiguousarray(costs, dtype=np.float64)
    sources_c = np.ascontiguousarray(sources, dtype=np.int32)
    offsets_c = np.ascontiguousarray(offsets, dtype=np.float64)
    edge_sources_c = np.ascontiguousarray(edge_sources, dtype=np.int32)
    edge_targets_c = np.ascontiguousarray(edge_targets, dtype=np.int32)
    valid_c = np.ascontiguousarray(edge_valid, dtype=np.uint8)
    out_distance = np.empty((num_vertices,), dtype=np.float64)
    out_predecessor = np.empty((num_vertices,), dtype=np.int32)
    out_hops = np.empty((num_vertices,), dtype=np.int32)
    out_order = np.empty((num_vertices,), dtype=np.int32)
    out_root = np.empty((num_vertices,), dtype=np.int32)
    out_sweeps = _I32(0)
    out_work = _I64(0)
    status = ComputeStatus(
        library["phx_compute_shortest_path_field"](
            num_vertices,
            costs_c.size,
            sources_c.size,
            _ptr(costs_c),
            _ptr(sources_c),
            _ptr(offsets_c),
            _ptr(edge_sources_c),
            _ptr(edge_targets_c),
            _ptr(valid_c),
            _ptr(out_distance),
            _ptr(out_predecessor),
            _ptr(out_hops),
            _ptr(out_order),
            _ptr(out_root),
            ctypes.byref(out_sweeps),
            ctypes.byref(out_work),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_shortest_path_field")
    return ShortestPathFieldOutput(
        distance=out_distance,
        predecessor=out_predecessor,
        hops=out_hops,
        order=out_order,
        root=out_root,
        sweeps=out_sweeps.value,
        work=out_work.value,
    )


def spatial_query_pairs(
    source_points: npt.NDArray[np.float64],
    target_points: npt.NDArray[np.float64],
    *,
    periodic_box: npt.NDArray[np.float64] | None,
    radius: float | None,
    k: int | None,
    same_points: bool,
    include_self: bool,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Exact Euclidean or periodic KD-tree spatial radius/kNN query."""
    if (
        source_points.ndim != 2
        or target_points.ndim != 2
        or target_points.shape[1] != source_points.shape[1]
    ):
        raise ValueError("Source and target points must have the same coordinate width.")
    if periodic_box is not None and periodic_box.shape != (source_points.shape[1],):
        raise ValueError("Periodic box must have one length per coordinate.")
    library = _load_library()
    src_c = np.ascontiguousarray(source_points, dtype=np.float64)
    dst_c = np.ascontiguousarray(target_points, dtype=np.float64)
    box_c = (
        None
        if periodic_box is None
        else np.ascontiguousarray(periodic_box, dtype=np.float64)
    )
    num_source, dim = src_c.shape
    num_target = dst_c.shape[0]
    out_num_pairs = _I64(0)
    handle = _P(0)
    status = ComputeStatus(
        library["phx_compute_spatial_query_pairs_create"](
            num_source,
            num_target,
            dim,
            _ptr(src_c),
            _ptr(dst_c),
            0 if box_c is None else _ptr(box_c),
            0 if radius is None else 1,
            0.0 if radius is None else radius,
            0 if k is None else k,
            1 if same_points else 0,
            1 if include_self else 0,
            ctypes.byref(out_num_pairs),
            ctypes.byref(handle),
        )
    )
    if status is not ComputeStatus.OK:
        _raise_for_call(status, "phx_compute_spatial_query_pairs_create")
    try:
        num_pairs = out_num_pairs.value
        out_sources = np.empty((num_pairs,), dtype=np.int32)
        out_targets = np.empty((num_pairs,), dtype=np.int32)
        if num_pairs > 0:
            copy_status = ComputeStatus(
                library["phx_compute_spatial_query_pairs_copy"](
                    handle,
                    _ptr(out_sources),
                    _ptr(out_targets),
                )
            )
            if copy_status is not ComputeStatus.OK:
                _raise_for_call(copy_status, "phx_compute_spatial_query_pairs_copy")
        return out_sources, out_targets
    finally:
        if handle.value:
            library["phx_compute_spatial_query_pairs_destroy"](handle)
