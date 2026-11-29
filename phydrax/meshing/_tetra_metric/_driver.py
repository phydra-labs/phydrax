#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Top-level driver, native state execution, edit assembly, and evidence for tetra metric adaptation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import combinations
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..._geometry_predicates import PredicateMode
from ..._meshcore import (
    metric_lengths,
    metric_tetra_quality,
    TetMeshArrays,
    TetMeshEditKind,
    TetMeshMetricAdaptation,
)
from ...discretization import CellMesh
from ...discretization._topology import row_positions, sorted_rows, sorted_unique_rows
from ...typing import ConvertibleToArray
from .._lineage import EntityLineageKind
from .._result import CellMeshingResult
from .._topology_edit import (
    CellTopologyEdit,
    entity_keys,
    EntityRelations,
    source_family_blocks,
)
from ._collapse import _collapse_admitted, _collapse_phase, _source_permits_collapse
from ._periodic_edit import _current_edge_controls, _metric_edge_table
from ._relocation import _invalidate_relocation_searches, _relocation_phase
from ._split import _split_phase
from ._state import (
    _binary64_ancestry,
    _boundary_records,
    _EditCounters,
    _implicit_metric_source,
    _intermediate_relations,
    _LOWER,
    _NativeState,
    _packed_row_edges,
    _prepare_native_state,
    _region_volumes,
    _relation_records,
    _relative_region_error,
    _RelocationCaches,
    _snapshot_boundary_records,
    _state_topology,
    _TETRA_EDGES,
    _TETRA_FACES,
    _UPPER,
    TetraMetricEvidence,
    TetraMetricOutcome,
    TetraMetricStatus,
    TetraMetricUnmetEdge,
    TetraMetricUnmetKind,
)
from ._swap import _replacement_phase, _ReplacementMemo


def _native_metric_measurements(
    state: _NativeState, /
) -> tuple[
    tuple[tuple[int, int], ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[int, float],
    float,
]:
    topology = _state_topology(state)
    points, metrics, lengths = _metric_edge_table(state, topology)
    edge_keys = tuple(topology.edge_cells)
    _, protected_by_key = _current_edge_controls(state, topology)
    protected = np.asarray([protected_by_key[edge] for edge in edge_keys], dtype=np.bool_)
    cells = np.asarray(state.snapshot.tetrahedra, dtype=np.int64)
    qualities = metric_tetra_quality(points, metrics, cells)
    regions = np.asarray(state.snapshot.tetrahedron_regions, dtype=np.int64)
    volumes = _region_volumes(points, cells, regions)
    volume_error = _relative_region_error(state.source_region_volumes, volumes)
    return edge_keys, lengths, protected, qualities, volumes, volume_error


def _unit_metric_status(
    state: _NativeState, /, *, lower: float = _LOWER
) -> tuple[bool, int, float, float, float]:
    _, lengths, protected, qualities, _, _ = _native_metric_measurements(state)
    measured = ~protected
    if not np.any(measured):
        measured = np.ones(protected.shape, dtype=np.bool_)
    values = lengths[measured]
    within = (values >= lower) & (values <= _UPPER)
    return (
        bool(np.all(within)),
        int(np.count_nonzero(~within)),
        float(np.min(values, initial=np.inf)),
        float(np.max(values, initial=0.0)),
        float(np.min(qualities, initial=np.inf)),
    )


def _unmet_edges(
    state: _NativeState,
    edge_keys: tuple[tuple[int, int], ...],
    lengths: np.ndarray,
    /,
) -> tuple[TetraMetricUnmetEdge, ...]:
    """Typed witnesses of the given out-of-band edges (``TetraMetricUnmetKind``)."""
    topology = _state_topology(state)
    records = _boundary_records(state)
    unmet = []
    for edge, length in zip(edge_keys, lengths.tolist(), strict=True):
        if length > _UPPER:
            kind = (
                TetraMetricUnmetKind.UNREPRESENTABLE
                if edge in state.unrepresentable_edges
                else TetraMetricUnmetKind.UNIMPROVED
            )
        elif any(
            _source_permits_collapse(state, topology, records, removed, kept)
            for removed, kept in (edge, edge[::-1])
        ):
            kind = TetraMetricUnmetKind.UNIMPROVED
        else:
            kind = TetraMetricUnmetKind.SOURCE_BOUNDARY
        first, second = (state.vertex_target_ids[vertex] for vertex in edge)
        unmet.append(
            TetraMetricUnmetEdge(kind, (min(first, second), max(first, second)), length)
        )
    return tuple(sorted(unmet, key=lambda row: (row.kind.value, row.vertex_ids)))


def _tetra_evidence(
    state: _NativeState,
    counters: Mapping[str, int],
    passes: int,
    status: TetraMetricStatus,
    /,
    *,
    lower: float = _LOWER,
) -> TetraMetricEvidence:
    edge_keys, lengths, protected, qualities, _, volume_error = (
        _native_metric_measurements(state)
    )
    return _metric_evidence(
        status,
        passes,
        counters,
        lengths,
        protected,
        qualities,
        volume_error,
        lambda rows: _unmet_edges(
            state, tuple(edge_keys[row] for row in rows.tolist()), lengths[rows]
        ),
        state.native.implicit_refusals,
        lower=lower,
    )


def _metric_evidence(
    status: TetraMetricStatus,
    passes: int,
    counters: Mapping[str, int],
    lengths: np.ndarray,
    protected: np.ndarray,
    qualities: np.ndarray,
    volume_error: float,
    unmet: Callable[[np.ndarray], tuple[TetraMetricUnmetEdge, ...]],
    implicit_refusals: tuple[int, int] | None,
    /,
    *,
    lower: float,
) -> TetraMetricEvidence:
    """Evidence of a final mesh: ``unmet`` types the out-of-band edge rows.

    Protected edges are not measured unless every edge is protected; a
    nominally complete run whose measured edges leave ``[lower, sqrt(2)]`` is
    stalled, and an infinite region volume error is a numerical stop.
    """
    measured = ~protected
    if not np.any(measured):
        measured = np.ones(protected.shape, dtype=np.bool_)
    values = lengths if np.all(measured) else lengths[measured]
    inside = (values >= lower) & (values <= _UPPER)
    outside_count = np.count_nonzero(~inside)
    return _metric_evidence_from_stats(
        status,
        passes,
        counters,
        measured_edges=values.size,
        out_of_range_edges=int(outside_count),
        minimum_length=float(np.min(values)),
        maximum_length=float(np.max(values)),
        minimum_quality=float(np.min(qualities)),
        volume_error=volume_error,
        unmet_edges=unmet(np.flatnonzero(measured)[~inside]) if outside_count else (),
        implicit_refusals=implicit_refusals,
    )


def _metric_evidence_from_stats(
    status: TetraMetricStatus,
    passes: int,
    counters: Mapping[str, int],
    /,
    *,
    measured_edges: int,
    out_of_range_edges: int,
    minimum_length: float,
    maximum_length: float,
    minimum_quality: float,
    volume_error: float,
    unmet_edges: tuple[TetraMetricUnmetEdge, ...],
    implicit_refusals: tuple[int, int] | None,
) -> TetraMetricEvidence:
    """Apply terminal status semantics and publish canonical measurements."""
    if status is TetraMetricStatus.COMPLETE and out_of_range_edges:
        status = TetraMetricStatus.STALLED
    if not np.isfinite(volume_error):
        status = TetraMetricStatus.NUMERICAL_STOP
        volume_error = np.finfo(np.float64).max
    return TetraMetricEvidence(
        status=status,
        passes=int(passes),
        splits=int(counters["splits"]),
        collapses=int(counters["collapses"]),
        flips23=int(counters["flips23"]),
        flips32=int(counters["flips32"]),
        ring_reconnections=int(counters["ring_reconnections"]),
        relocations=int(counters["relocations"]),
        rejected_topology=int(counters["rejected_topology"]),
        rejected_protected=int(counters["rejected_protected"]),
        rejected_uncertain=int(counters["rejected_uncertain"]),
        rejected_invalid=int(counters["rejected_invalid"]),
        retriangulations=int(counters["retriangulations"]),
        measured_edges=measured_edges,
        out_of_range_edges=out_of_range_edges,
        minimum_metric_length=minimum_length,
        maximum_metric_length=maximum_length,
        minimum_metric_quality=minimum_quality,
        maximum_region_volume_error=float(volume_error),
        unmet_edges=unmet_edges,
        implicit_refusals=implicit_refusals,
    )


def execute_tetra_metric_adaptation(
    source: CellMeshingResult,
    metric_values: ConvertibleToArray,
    /,
    *,
    cell_classes: ArrayLike,
    facet_classes: ArrayLike,
    edge_classes: ArrayLike,
    protected_edges: ArrayLike,
    fixed_vertices: ArrayLike,
    predicate_mode: PredicateMode,
    topology_operations: bool,
    relocation: bool,
    accepted_minimum_length: float | None = None,
) -> TetraMetricOutcome:
    """Adapt a tetrahedral source toward a unit SPD-metric mesh.

    A nonperiodic source runs the native split/collapse/flip/ring/relocation
    loop (``TetMesh3D.metric_adapt``) in one call; a periodic lift runs the
    host phase schedule. The route accepts an exact P1 source coordinate map,
    keeps source identities
    in the native handle, and returns one generalized topology edit for the
    canonical transfer/certification owner. It never infers source ancestry from
    output samples. ``accepted_minimum_length`` is the request's declared
    completion bound (``MetricMeshAdaptation``); ``None`` is the unit band.
    """
    if not isinstance(predicate_mode, PredicateMode):
        raise TypeError("predicate_mode must be PredicateMode.")
    if not isinstance(topology_operations, bool) or not isinstance(relocation, bool):
        raise TypeError("topology_operations and relocation must be bool.")
    metric_array = np.asarray(metric_values)
    if not isinstance(source, CellMeshingResult):
        raise TypeError("source must be CellMeshingResult.")
    from ..providers._native_sources import NativeImplicitSource

    # An implicit authority remains implicit even when its metric source
    # tube is not admitted for this request.
    report = source.certification
    ordinary_source = report is None or not isinstance(
        report.inputs.feature_source, NativeImplicitSource
    )
    state = _prepare_native_state(
        source.mesh,
        source.geometry,
        source.coordinate_contract,
        metric_array,
        cell_classes=cell_classes,
        facet_classes=facet_classes,
        edge_classes=edge_classes,
        protected_edges=protected_edges,
        fixed_vertices=fixed_vertices,
        implicit_source=_implicit_metric_source(source),
        derive_cartesian_seams=ordinary_source and relocation,
    )
    lower = _LOWER if accepted_minimum_length is None else accepted_minimum_length
    if state.periodic_state is not None:
        return _execute_native_state(
            state,
            predicate_mode,
            topology_operations=topology_operations,
            relocation=relocation,
            lower=lower,
        )
    adaptation = state.native.metric_adapt(
        state.native.generation,
        **_metric_adapt_inputs(state),
        lower=lower,
        topology_operations=topology_operations,
        relocation=relocation,
        source_id=state.source_identity[0],
        source_revision=state.source_identity[1],
        source_map_id=state.source_identity[2],
        frame_id=state.source_identity[3],
    )
    snapshot = state.native.arrays()
    # The native edit owns a private working mesh and uses unsigned IDs.
    # Refuse overflow before any narrowing or publication of its result.
    limit = np.iinfo(np.int64).max
    if any(
        int(np.max(bank, initial=0)) > limit
        for bank in (
            snapshot.vertex_ids,
            snapshot.cell_ids,
            adaptation.vertex_ids,
            adaptation.vertex_target_ids,
            adaptation.cell_ids,
            adaptation.cell_target_ids,
            adaptation.ancestry_ids,
            adaptation.vertex_relations,
            adaptation.unrepresentable_edges,
        )
    ):
        raise OverflowError(
            "Native adaptation IDs exceed the stable int64 identifier range."
        )
    edit, target_metric = _adapted_edit(state, adaptation, snapshot)
    from . import _adapted_evidence as adapted_evidence

    evidence = adapted_evidence(state, adaptation, snapshot, lower)
    return TetraMetricOutcome(edit, target_metric, evidence, state.exact_source)


def _metric_adapt_inputs(state: _NativeState, /) -> dict[str, Any]:
    """``TetMesh3D.metric_adapt`` banks of a freshly prepared source mesh.

    Every live vertex is its own source vertex (stencil ``{itself: 1}``) and
    every live cell its own preserved source cell; native, source and target
    IDs coincide.
    """
    source_ids = state.source_vertex_ids
    if np.all(source_ids[1:] > source_ids[:-1]):
        vertex_ids = source_ids
        vertex_order = np.arange(source_ids.size, dtype=np.int32)
    else:
        order = np.argsort(source_ids, kind="stable")
        vertex_ids = source_ids[order]
        vertex_order = order.astype(np.int32)
    cell_ids = state.source_cell_ids
    return {
        "source_points": state.source_points,
        "source_metrics": state.source_metric,
        "source_logarithms": state.source_metric_log,
        "source_vertex_ids": source_ids,
        "source_cells": state.source_cell_vertices,
        "exact_source_points": (
            state.source_exact_points if state.source_has_authored_rounding else None
        ),
        "vertex_ids": vertex_ids,
        "stencil_offsets": np.arange(vertex_ids.size + 1, dtype=np.int64),
        "stencil_rows": vertex_order,
        "stencil_weights": np.ones(vertex_ids.size, dtype=np.float64),
        "vertex_target_ids": vertex_ids,
        "cell_ids": cell_ids,
        "cell_blocks": state.source_cell_blocks,
        "cell_target_ids": cell_ids,
        "ancestry_offsets": np.arange(cell_ids.size + 1, dtype=np.int64),
        "ancestry_ids": cell_ids,
        "ancestry_kinds": np.full(
            cell_ids.size, int(EntityLineageKind.PRESERVED), dtype=np.int32
        ),
        "protected_edges": state.protected_edge_keys,
        "next_ids": (
            state.next_native_vertex,
            state.next_native_cell,
            state.next_target_vertex,
            state.next_target_cell,
        ),
    }


def _id_relations(
    dimension: int,
    sources: np.ndarray,
    targets: np.ndarray,
    kinds: np.ndarray,
    /,
) -> EntityRelations:
    """Distinct single-ID relations ordered by (source, target, kind)."""
    if np.all(targets[:-1] <= targets[1:]):
        # A stable one-column sort retains the original target order within
        # each source. Distinct pairs need neither kind sorting nor deduplication.
        order = (
            slice(None)
            if np.all(sources[:-1] <= sources[1:])
            else np.argsort(sources, kind="stable")
        )
        source, target = sources[order], targets[order]
        if not np.any((source[:-1] == source[1:]) & (target[:-1] == target[1:])):
            return EntityRelations(
                dimension,
                source.astype(np.int64, copy=False)[:, None],
                target.astype(np.int64, copy=False)[:, None],
                kinds[order].astype(np.int32, copy=False),
            )
    records = sorted_unique_rows(
        np.stack((sources, targets, kinds), axis=1, dtype=np.int64)
    )
    return EntityRelations(
        dimension,
        records[:, :1].copy(),
        records[:, 1:2].copy(),
        records[:, 2].astype(np.int32),
    )


def _tetra_key_records(keys: np.ndarray, /) -> np.ndarray:
    """View fixed-width keys as records ordered by numeric vertex IDs."""
    dtype = np.dtype([(f"v{axis}", np.int64) for axis in range(keys.shape[1])])
    return np.ascontiguousarray(keys).view(dtype).reshape(-1)


def _tetra_incident_key_rows(
    source_keys: np.ndarray, queries: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Join proper supports against the source entities' actual subkeys."""
    size = queries.shape[1]
    projections = tuple(combinations(range(source_keys.shape[1]), size))
    projected = np.take(source_keys, projections, axis=1).reshape(-1, size)
    index = _tetra_key_records(projected)
    order = np.argsort(index, kind="stable")
    records = _tetra_key_records(queries)
    first = np.searchsorted(index, records, sorter=order)
    hits = np.searchsorted(index, records, side="right", sorter=order) - first
    # Expand only the matching ranges, not products of supports and entities.
    query_rows = np.repeat(np.arange(records.size), hits)
    base = first + hits - np.cumsum(hits)
    source_rows = order[base[query_rows] + np.arange(query_rows.size)]
    return source_rows // len(projections), query_rows


def _tetra_intermediate_relations(
    source: CellMesh,
    dimension: int,
    target_rows: np.ndarray,
    target_vertex_ids: np.ndarray,
    stencil_sources: np.ndarray,
    stencil_counts: np.ndarray,
    /,
) -> EntityRelations:
    """Explicit edge or facet lineage from canonical native tetra stencils."""
    width = dimension + 1
    if not target_rows.size:
        empty = np.empty((0, width), dtype=np.int64)
        return EntityRelations(
            dimension, empty, empty.copy(), np.empty(0, dtype=np.int32)
        )
    target_keys = target_vertex_ids[target_rows]
    source_keys = sorted_rows(entity_keys(source, dimension))
    identity = row_positions(source_keys, target_keys)
    preserved = np.flatnonzero(identity >= 0)

    # Terms of a native stencil are distinct. A single over-width stencil
    # rules out refinement, but never an identity relation. Only gather the
    # bounded prefix needed by the remaining rows, even for wide stencils.
    identity_stencil = (stencil_counts == 1) & (
        stencil_sources[:, 0] == target_vertex_ids
    )
    eligible = np.flatnonzero(
        np.all(stencil_counts[target_rows] <= width, axis=1)
        & ~np.all(identity_stencil[target_rows], axis=1)
    )
    gathered = stencil_sources[:, :width][target_rows[eligible]]
    gathered = gathered.reshape(eligible.size, width * gathered.shape[-1])
    gathered.sort(axis=1)
    distinct = gathered >= 0
    distinct[:, 1:] &= gathered[:, 1:] != gathered[:, :-1]
    sizes = np.count_nonzero(distinct, axis=1)
    supported = (sizes > 0) & (sizes <= width)
    support_targets = eligible[supported]
    sizes = sizes[supported]
    support_keys = np.full((sizes.size, width), -1, dtype=np.int64)
    support_keys[np.arange(width) < sizes[:, None]] = gathered[
        distinct & supported[:, None]
    ]

    source_parts = [identity[preserved]]
    target_parts = [preserved]
    for size in range(1, width + 1):
        members = sizes == size
        if not np.any(members):
            continue
        queries = support_keys[members, :size]
        targets = support_targets[members]
        if size == width:
            sources = row_positions(source_keys, queries)
        else:
            sources, query_rows = _tetra_incident_key_rows(source_keys, queries)
            targets = targets[query_rows]
        refined = (sources >= 0) & (sources != identity[targets])
        source_parts.append(sources[refined])
        target_parts.append(targets[refined])

    # Source and target row numbers are lexicographic key ranks. Projection
    # hits are unique and refinement excludes identity pairs.
    source_rows = np.concatenate(source_parts)
    targets = np.concatenate(target_parts)
    order = np.lexsort((targets, source_rows))
    kinds = np.where(
        order < preserved.size,
        int(EntityLineageKind.PRESERVED),
        int(EntityLineageKind.REFINED_FROM),
    )
    return EntityRelations(
        dimension,
        source_keys[source_rows[order]],
        target_keys[targets[order]],
        kinds.astype(np.int32),
    )


def _related_tetra_entities(
    cells: np.ndarray,
    corners: np.ndarray,
    retained: np.ndarray,
    support_sizes: np.ndarray,
    /,
) -> np.ndarray:
    """Enumerate candidate edges/facets from ascending cell and corner rows."""
    width = corners.shape[1]
    eligible = retained | (support_sizes <= width)
    if np.all(eligible):
        return sorted_unique_rows(cells[:, corners].reshape((-1, width)))
    cells = cells[np.count_nonzero(eligible[cells], axis=1) >= width]
    rows = cells[:, corners].reshape((-1, width))
    return sorted_unique_rows(rows[np.all(eligible[rows], axis=1)])


def _adapted_stencils(
    adaptation: TetMeshMetricAdaptation,
    source_vertex_ids: np.ndarray,
    order: np.ndarray,
    rank: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Densify native CSR in target-ID order, sorting only each stencil."""
    starts = adaptation.stencil_offsets
    counts = np.diff(starts)
    owners = np.repeat(np.arange(counts.size), counts)
    columns = np.arange(owners.size) - starts[owners]
    rows = rank[owners]
    width = max(int(np.max(counts, initial=0)), 1)
    sources = np.full((order.size, width), -1, dtype=np.int64)
    weights = np.zeros((order.size, width), dtype=np.float64)
    valid = np.zeros((order.size, width), dtype=np.bool_)
    sources[rows, columns] = source_vertex_ids[adaptation.stencil_rows]
    weights[rows, columns] = adaptation.stencil_weights
    valid[rows, columns] = True
    stencil_counts = counts[order]
    if width > 1:
        # Inactive slots already form a suffix and cannot enter the sort.
        reversed_terms = (sources[:, :-1] > sources[:, 1:]) & valid[:, 1:]
        unordered = np.flatnonzero(np.any(reversed_terms, axis=1))
        if unordered.size:
            keys = sources[unordered]
            permutation = np.argsort(
                np.where(keys >= 0, keys, np.iinfo(np.int64).max), axis=1, kind="stable"
            )
            sources[unordered] = np.take_along_axis(keys, permutation, axis=1)
            weights[unordered] = np.take_along_axis(
                weights[unordered], permutation, axis=1
            )
    return sources, weights, valid, stencil_counts


def _native_rows(ordered: np.ndarray, snapshot_ids: np.ndarray, /) -> np.ndarray:
    """Snapshot slots -> native result rows, with no search for identical banks."""
    if np.array_equal(ordered, snapshot_ids):
        return np.arange(ordered.size, dtype=np.int64)
    return np.searchsorted(ordered, snapshot_ids)


def _adapted_edit(
    state: _NativeState,
    adaptation: TetMeshMetricAdaptation,
    snapshot: TetMeshArrays,
    /,
) -> tuple[CellTopologyEdit, np.ndarray]:
    """Topology edit and target metric of a native ``metric_adapt`` result.

    Vertices are ordered by target ID; each block lists its cells by target
    cell ID; stencils name source vertex IDs in ascending order.
    """
    target_ids = adaptation.vertex_target_ids.astype(np.int64)
    rows = _native_rows(adaptation.vertex_ids, snapshot.vertex_ids)
    order = (
        np.arange(target_ids.size, dtype=np.int64)
        if np.all(target_ids[:-1] < target_ids[1:])
        else np.argsort(target_ids, kind="stable")
    )
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    snapshot_to_target = rank[rows]
    points = np.empty((rows.size, 3), dtype=np.float64)
    points[snapshot_to_target] = snapshot.points
    target_vertex_ids = target_ids[order]

    stencil_sources, stencil_weights, stencil_valid, stencil_counts = _adapted_stencils(
        adaptation, state.source_vertex_ids, order, rank
    )

    cell_target_ids = adaptation.cell_target_ids.astype(np.int64)
    cell_rows = _native_rows(adaptation.cell_ids, snapshot.cell_ids)
    cells = np.empty((cell_target_ids.size, 4), dtype=np.int32)
    cells[cell_rows] = snapshot_to_target[snapshot.tetrahedra]
    blocks = adaptation.cell_blocks
    block_count = len(state.block_families)
    if (
        block_count == 1
        and np.all(blocks == 0)
        and np.all(cell_target_ids[:-1] < cell_target_ids[1:])
    ):
        block_cells, block_ids = (cells,), (cell_target_ids,)
    else:
        by_block = np.lexsort((cell_target_ids, blocks))
        starts = np.searchsorted(blocks[by_block], np.arange(block_count + 1))
        sorted_block_cells, sorted_block_ids = cells[by_block], cell_target_ids[by_block]
        block_cells = tuple(
            sorted_block_cells[start:end]
            for start, end in zip(starts[:-1], starts[1:], strict=True)
        )
        block_ids = tuple(
            sorted_block_ids[start:end]
            for start, end in zip(starts[:-1], starts[1:], strict=True)
        )
    retained = np.isin(target_vertex_ids, state.source_vertex_ids, assume_unique=True)
    sorted_cells = np.sort(cells, axis=1)
    edge_rows = _related_tetra_entities(
        sorted_cells, _TETRA_EDGES, retained, stencil_counts
    )
    face_rows = _related_tetra_entities(
        sorted_cells, np.sort(_TETRA_FACES, axis=1), retained, stencil_counts
    )

    relation_sources = adaptation.vertex_relations[:, 0].astype(np.int64)
    preserved = np.setdiff1d(target_vertex_ids[retained], relation_sources)
    owners = np.repeat(
        np.arange(cell_target_ids.size), np.diff(adaptation.ancestry_offsets)
    )
    ancestors = adaptation.ancestry_ids.astype(np.int64)
    cell_targets = cell_target_ids[owners]
    cell_kinds = adaptation.ancestry_kinds[owners]
    if np.any(adaptation.cell_relocated):
        relocated = adaptation.cell_relocated[owners] != 0
        ancestors = np.concatenate((ancestors, ancestors[relocated]))
        cell_targets = np.concatenate((cell_targets, cell_targets[relocated]))
        cell_kinds = np.concatenate(
            (
                cell_kinds,
                np.full(np.count_nonzero(relocated), int(EntityLineageKind.RELOCATED)),
            )
        )
    relations = (
        _id_relations(
            0,
            np.concatenate((relation_sources, preserved)),
            np.concatenate(
                (adaptation.vertex_relations[:, 1].astype(np.int64), preserved)
            ),
            np.concatenate(
                (
                    adaptation.vertex_relation_kinds,
                    np.full(preserved.size, int(EntityLineageKind.PRESERVED)),
                )
            ),
        ),
        _tetra_intermediate_relations(
            state.source_mesh,
            1,
            edge_rows,
            target_vertex_ids,
            stencil_sources,
            stencil_counts,
        ),
        _tetra_intermediate_relations(
            state.source_mesh,
            2,
            face_rows,
            target_vertex_ids,
            stencil_sources,
            stencil_counts,
        ),
        _id_relations(3, ancestors, cell_targets, cell_kinds),
    )
    edit = CellTopologyEdit(
        coordinates=points,
        vertex_global_ids=target_vertex_ids,
        blocks=source_family_blocks(
            state.block_families, tuple(block_cells), tuple(block_ids)
        ),
        stencil_sources=stencil_sources,
        stencil_weights=stencil_weights,
        stencil_valid=stencil_valid,
        relations=relations,
    )
    return edit, adaptation.metrics[order]


def _row_member(rows: np.ndarray, table: np.ndarray, /) -> np.ndarray:
    """Whether each ``(n, 2)`` integer row occurs in the ``(k, 2)`` table."""

    def keys(values: np.ndarray) -> np.ndarray:
        pairs = np.ascontiguousarray(values, dtype=np.int64).reshape((-1, 2))
        return pairs.view(np.dtype((np.void, 16))).reshape((-1,))

    return np.isin(keys(rows), keys(table))


def _blocked_short_edges(
    state: _NativeState,
    adaptation: TetMeshMetricAdaptation,
    snapshot: TetMeshArrays,
    snapshot_to_native: np.ndarray,
    short_edges: np.ndarray,
    /,
) -> np.ndarray:
    """Only boundary removal needs the exact source carrier and survivor stencil."""
    protected = np.asarray(snapshot.protected_vertices, dtype=np.bool_)
    ids = np.asarray(snapshot.vertex_ids, dtype=np.int64)
    removable = ~protected
    if state.fixed_vertices:
        removable &= ~np.isin(ids, tuple(state.fixed_vertices))
    boundary = np.zeros(ids.size, dtype=np.bool_)
    boundary[snapshot.faces] = boundary[snapshot.segments] = True
    bulk_admitted = np.any((removable & ~boundary)[short_edges], axis=1)
    blocked = ~bulk_admitted
    ambiguous = np.flatnonzero(blocked & np.any(removable[short_edges], axis=1))
    if not ambiguous.size:
        return blocked
    records = _snapshot_boundary_records(
        snapshot, state.source_face_group_rows, state.source_segment_group_rows
    )
    offsets = adaptation.stencil_offsets

    def admitted(removed: int, kept: int) -> bool:
        if not removable[removed]:
            return False
        kept_row = snapshot_to_native[kept]
        support = state.source_vertex_ids[
            adaptation.stencil_rows[offsets[kept_row] : offsets[kept_row + 1]]
        ]
        return _collapse_admitted(
            state,
            records,
            int(ids[removed]),
            int(ids[kept]),
            removed_protected=False,
            kept_protected=bool(protected[kept]),
            kept_support=frozenset(support.tolist()),
        )

    for row, (first, second) in zip(
        ambiguous, short_edges[ambiguous].tolist(), strict=True
    ):
        blocked[row] = not (admitted(first, second) or admitted(second, first))
    return blocked


def _adapted_evidence(
    state: _NativeState,
    adaptation: TetMeshMetricAdaptation,
    snapshot: TetMeshArrays,
    lower: float,
    /,
) -> TetraMetricEvidence:
    """Measured evidence of the final native mesh (``_tetra_evidence`` semantics).

    Out-of-band long edges are unrepresentable when the native reports no
    exact split point for them; out-of-band short edges are source-boundary
    edges when the source boundary forbids their collapse both ways.

    A committed whole-box retessellation can carry its already measured
    extrema and ordered volume; other results need the full edge census.
    """
    match adaptation.status:
        case 0:
            status = TetraMetricStatus.COMPLETE
        case 1:
            status = TetraMetricStatus.STALLED
        case 2:
            status = TetraMetricStatus.NUMERICAL_STOP
        case other:
            raise ValueError(f"The native metric adaptation reported status {other}.")
    counters = dict(zip(_EditCounters._fields, adaptation.counters.tolist(), strict=True))
    implicit_refusals = state.native.implicit_refusals
    closed = adaptation.closed_measurements
    if closed is not None:
        cell_count = snapshot.tetrahedra.shape[0]
        if (
            status is not TetraMetricStatus.COMPLETE
            or counters["retriangulations"] != 1
            or adaptation.unrepresentable_edges.size
            or state.protected_edge_keys.size
            or snapshot.segments.size
            or not 6 <= closed.edge_count <= 6 * cell_count
            or not lower <= closed.minimum_length <= closed.maximum_length <= _UPPER
            or not 0.0 <= closed.total_region_volume < np.inf
            or snapshot.tetrahedron_regions.shape != (cell_count,)
            or not np.all(snapshot.tetrahedron_regions == closed.region)
        ):
            raise ValueError(
                "Native closed metric measurements contradict the committed mesh "
                "or requested band."
            )
        return _metric_evidence_from_stats(
            status,
            adaptation.passes,
            counters,
            measured_edges=closed.edge_count,
            out_of_range_edges=0,
            minimum_length=closed.minimum_length,
            maximum_length=closed.maximum_length,
            minimum_quality=closed.minimum_metric_quality,
            volume_error=_relative_region_error(
                state.source_region_volumes, {closed.region: closed.total_region_volume}
            ),
            unmet_edges=(),
            implicit_refusals=implicit_refusals,
        )

    snapshot_ids = np.asarray(snapshot.vertex_ids, dtype=np.int64)
    rows = _native_rows(adaptation.vertex_ids, snapshot.vertex_ids)
    targets = adaptation.vertex_target_ids.astype(np.int64)[rows]
    points = np.asarray(snapshot.points, dtype=np.float64)
    metrics = adaptation.metrics[rows]
    cells = snapshot.tetrahedra
    ordered_cells = np.sort(cells, axis=1)
    edge_keys = np.unique(
        _packed_row_edges(
            ordered_cells[:, _TETRA_EDGES[:, 0]], ordered_cells[:, _TETRA_EDGES[:, 1]]
        )
    )
    edges = np.stack((edge_keys >> 32, edge_keys & 0xFFFFFFFF), axis=1).astype(np.int32)
    reverse = snapshot_ids[edges[:, 0]] > snapshot_ids[edges[:, 1]]
    measurement_edges = edges
    if np.any(reverse):
        measurement_edges = edges.copy()
        measurement_edges[reverse] = edges[reverse, ::-1]
    lengths = metric_lengths(points, metrics, measurement_edges)
    protected = np.zeros(edges.shape[0], dtype=np.bool_)
    if state.protected_edge_keys.size:
        protected = _row_member(
            np.sort(targets[edges], axis=1), state.protected_edge_keys
        )
    segment_mask = np.asarray(snapshot.protected_segments, dtype=np.bool_)
    if np.any(segment_mask):
        segments = np.asarray(snapshot.segments, dtype=np.int64)
        protected |= _row_member(edges, np.sort(segments[segment_mask], axis=1))
    regions = np.asarray(snapshot.tetrahedron_regions, dtype=np.int64)
    volume_error = _relative_region_error(
        state.source_region_volumes, _region_volumes(points, cells, regions)
    )
    unrepresentable = np.sort(adaptation.unrepresentable_edges.astype(np.int64), axis=1)

    def unmet(outside: np.ndarray) -> tuple[TetraMetricUnmetEdge, ...]:
        if outside.size == 0:
            return ()
        edge_rows = edges[outside]
        pairs = np.sort(targets[edge_rows], axis=1)
        measured = lengths[outside]
        short = np.flatnonzero(measured <= _UPPER)
        kinds = np.full(outside.size, 1, dtype=np.int8)
        if short.size:
            blocked = _blocked_short_edges(
                state, adaptation, snapshot, rows, edge_rows[short]
            )
            kinds[short[blocked]] = 0
        if unrepresentable.size:
            kinds[(measured > _UPPER) & _row_member(pairs, unrepresentable)] = 2
        labels = (
            TetraMetricUnmetKind.SOURCE_BOUNDARY,
            TetraMetricUnmetKind.UNIMPROVED,
            TetraMetricUnmetKind.UNREPRESENTABLE,
        )
        order = np.lexsort((pairs[:, 1], pairs[:, 0], kinds))
        return tuple(
            TetraMetricUnmetEdge(labels[kind], (first, second), length)
            for kind, (first, second), length in zip(
                kinds[order].tolist(),
                pairs[order].tolist(),
                measured[order].tolist(),
                strict=True,
            )
        )

    return _metric_evidence(
        status,
        adaptation.passes,
        counters,
        lengths,
        protected,
        metric_tetra_quality(points, metrics, cells),
        volume_error,
        unmet,
        implicit_refusals,
        lower=lower,
    )


def _execute_native_state(
    state: _NativeState,
    predicate_mode: PredicateMode,
    /,
    *,
    topology_operations: bool,
    relocation: bool,
    lower: float,
) -> TetraMetricOutcome:
    """Run the host phase schedule on one native owner (periodic lift only).

    ``lower`` widens only the completion criterion: every phase still targets
    the unit band, and the evidence counts unmet edges against ``lower``.
    """
    counters = dict(zip(_EditCounters._fields, _EditCounters(), strict=True))
    passes = 0
    status = TetraMetricStatus.COMPLETE
    negative_rings: dict[tuple[int, int], tuple[Any, ...]] = {}
    replacement_memos = {
        kind: _ReplacementMemo()
        for kind in (
            TetMeshEditKind.FLIP23,
            TetMeshEditKind.FLIP32,
            TetMeshEditKind.RECONNECT,
        )
    }
    collapse_cache: dict[
        tuple[int, int], tuple[dict[str, Any] | None, frozenset[int]]
    ] = {}
    # Exhausted searches survive unchanged outer passes; actual topology and
    # closed-star changes invalidate them at their owning commit boundaries.
    relocation_caches: _RelocationCaches = ({}, {}, {}, {}) if relocation else ()
    while True:
        converged, _, _, _, _ = _unit_metric_status(state, lower=lower)
        if converged:
            status = TetraMetricStatus.COMPLETE
            break
        passes += 1
        applied = 0
        if topology_operations:
            split = _split_phase(state, counters, one_batch=True)
            applied += split
            applied += _collapse_phase(state, counters, cache=collapse_cache)
            if split:
                # Revisit the remaining long edges after coarsening the short
                # spokes created by this disjoint split batch. Both edits
                # strictly decrease the same objective; there is no pass cap.
                _invalidate_relocation_searches(relocation_caches)
                continue
            for kind, name in (
                (TetMeshEditKind.FLIP23, "flips23"),
                (TetMeshEditKind.FLIP32, "flips32"),
                (TetMeshEditKind.RECONNECT, "ring_reconnections"),
            ):
                applied += _replacement_phase(
                    state,
                    kind,
                    name,
                    counters,
                    predicate_mode,
                    negative_rings=negative_rings
                    if state.target_mesh.periodic_topology is None
                    else None,
                    memo=replacement_memos[kind],
                )
            if applied:
                _invalidate_relocation_searches(relocation_caches)
        if relocation:
            applied += _relocation_phase(
                state,
                counters,
                topology_operations=topology_operations,
                collapse_cache=collapse_cache,
                caches=relocation_caches,
            )
        if relocation and applied == 0:
            from .._tetra_coupled import _coupled_relocation_phase

            applied = _coupled_relocation_phase(state, counters)
            if applied:
                _invalidate_relocation_searches(relocation_caches)
                collapse_cache.clear()
        if applied == 0:
            status = TetraMetricStatus.STALLED
            break
    edit, target_metric = _assemble_native_edit(state)
    evidence = _tetra_evidence(state, counters, passes, status, lower=lower)
    return TetraMetricOutcome(edit, target_metric, evidence, state.exact_source)


def _assemble_native_edit(state: _NativeState, /) -> tuple[CellTopologyEdit, np.ndarray]:
    snapshot = state.snapshot
    native_vertex_ids = np.asarray(snapshot.vertex_ids, dtype=np.int64)
    vertex_order = np.argsort(
        np.asarray(
            [
                state.vertex_target_ids[int(identifier)]
                for identifier in native_vertex_ids
            ],
            dtype=np.int64,
        ),
        kind="stable",
    )
    target_vertex_ids = np.asarray(
        [state.vertex_target_ids[int(native_vertex_ids[row])] for row in vertex_order],
        dtype=np.int64,
    )
    target_coordinates = np.asarray(snapshot.points, dtype=np.float64)[vertex_order]
    target_row_by_native = {
        int(native_vertex_ids[row]): target_row
        for target_row, row in enumerate(vertex_order.tolist())
    }
    target_stencils = [
        state.vertex_stencils[int(native_vertex_ids[row])]
        for row in vertex_order.tolist()
    ]
    target_stencils_by_id = {
        int(target_id): state.vertex_stencils[int(native_vertex_ids[native_row])]
        for target_id, native_row in zip(
            target_vertex_ids.tolist(), vertex_order.tolist(), strict=True
        )
    }
    width = max((len(stencil) for stencil in target_stencils), default=1)
    stencil_sources = np.full((len(target_stencils), width), -1, dtype=np.int64)
    stencil_weights = np.zeros((len(target_stencils), width), dtype=np.float64)
    stencil_valid = np.zeros((len(target_stencils), width), dtype=np.bool_)
    for row, stencil in enumerate(target_stencils):
        if not stencil:
            continue
        identifiers, weights = _binary64_ancestry(stencil)
        stencil_sources[row, : identifiers.size] = identifiers.astype(np.int64)
        stencil_weights[row, : weights.size] = weights
        stencil_valid[row, : weights.size] = True

    cell_ids = np.asarray(snapshot.cell_ids, dtype=np.int64)
    local_cells = np.asarray(snapshot.tetrahedra, dtype=np.int64)
    cells_native = native_vertex_ids[local_cells]
    cells_target = np.asarray(
        [[target_row_by_native[int(vertex)] for vertex in cell] for cell in cells_native],
        dtype=np.int32,
    )
    target_cell_ids = np.asarray(
        [state.cell_target_ids[int(identifier)] for identifier in cell_ids],
        dtype=np.int64,
    )
    block_ids: list[np.ndarray] = []
    block_cells: list[np.ndarray] = []
    for block_index in range(len(state.block_families)):
        members = np.flatnonzero(
            np.asarray(
                [
                    state.cell_blocks[int(identifier)] == block_index
                    for identifier in cell_ids
                ],
                dtype=np.bool_,
            )
        )
        order = members[np.argsort(target_cell_ids[members], kind="stable")]
        block_cells.append(cells_target[order])
        block_ids.append(target_cell_ids[order])
    target_edge_keys = sorted(
        {
            tuple(sorted(int(target_vertex_ids[vertex]) for vertex in cell[list(edge)]))
            for cell in cells_target
            for edge in _TETRA_EDGES.tolist()
        }
    )
    target_face_keys = sorted(
        {
            tuple(sorted(int(target_vertex_ids[vertex]) for vertex in cell[face]))
            for cell in cells_target
            for face in _TETRA_FACES.tolist()
        }
    )
    vertex_relations: set[tuple[tuple[int, ...], tuple[int, ...], EntityLineageKind]] = {
        ((int(source_id),), (int(target_id),), kind)
        for source_id, target_id, kind in state.history_vertex
    }
    source_vertex_ids = set(int(value) for value in state.source_vertex_ids.tolist())
    target_vertex_id_set = set(int(value) for value in target_vertex_ids.tolist())
    for identifier in source_vertex_ids & target_vertex_id_set:
        if not any(source_key == (identifier,) for source_key, _, _ in vertex_relations):
            vertex_relations.add(
                ((identifier,), (identifier,), EntityLineageKind.PRESERVED)
            )
    vertex_records = sorted(
        vertex_relations, key=lambda row: (row[0], row[1], int(row[2]))
    )
    live_target_cell_ids = set(int(value) for value in target_cell_ids.tolist())
    relations = (
        _relation_records(
            0,
            [row[0] for row in vertex_records],
            [row[1] for row in vertex_records],
            [row[2] for row in vertex_records],
        ),
        _intermediate_relations(
            state.source_mesh, 1, target_edge_keys, target_stencils_by_id
        ),
        _intermediate_relations(
            state.source_mesh, 2, target_face_keys, target_stencils_by_id
        ),
        _relation_records(
            3,
            [
                (source_id,)
                for native_id in cell_ids.tolist()
                for source_id in state.cell_ancestry[int(native_id)]
            ]
            + [
                (source_id,)
                for source_id, target_id, _ in state.history_cells
                if target_id in live_target_cell_ids
            ],
            [
                (state.cell_target_ids[int(native_id)],)
                for native_id in cell_ids.tolist()
                for _ in state.cell_ancestry[int(native_id)]
            ]
            + [
                (target_id,)
                for _, target_id, _ in state.history_cells
                if target_id in live_target_cell_ids
            ],
            [
                state.cell_ancestry[int(native_id)][source_id]
                for native_id in cell_ids.tolist()
                for source_id in state.cell_ancestry[int(native_id)]
            ]
            + [
                kind
                for _, target_id, kind in state.history_cells
                if target_id in live_target_cell_ids
            ],
        ),
    )
    edit = CellTopologyEdit(
        coordinates=target_coordinates,
        vertex_global_ids=target_vertex_ids,
        blocks=source_family_blocks(
            state.block_families, tuple(block_cells), tuple(block_ids)
        ),
        stencil_sources=stencil_sources,
        stencil_weights=stencil_weights,
        stencil_valid=stencil_valid,
        relations=relations,
    )
    target_metric = np.asarray(
        [state.metric_by_vertex[int(native_vertex_ids[row])] for row in vertex_order],
        dtype=np.float64,
    )
    return edit, target_metric
