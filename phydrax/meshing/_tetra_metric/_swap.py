#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Face/edge flips, ring reconnection, and boundary swaps for tetra metric adaptation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from functools import partial
from itertools import combinations
from typing import Any, cast, final

import numpy as np

from ..._geometry_predicates import PredicateMode
from ..._meshcore import (
    metric_relative_determinants,
    metric_tetra_quality,
    TetMeshArrays,
    TetMeshEdit,
    TetMeshEditKind,
    TetMeshEditStatus,
)
from .._lineage import EntityLineageKind
from ._periodic_edit import (
    _commit_periodic_target,
    _count_rejection,
    _current_edge_controls,
    _metric_edge_table,
    _periodic_edge_orbit_groups,
    _periodic_face_orbit_groups,
    _PeriodicCandidateRejected,
    _prepare_periodic_native_edit,
    _raise_fatal_edit_status,
)
from ._state import (
    _best_ring_triangulation,
    _boundary_edit_fields,
    _boundary_records,
    _BoundaryRecords,
    _DETERMINANT_FLOOR,
    _disjoint_candidates,
    _edge_key,
    _edge_ring,
    _edge_set_lengths,
    _face_key,
    _facet_group_map,
    _fresh_ids,
    _IMPROVEMENT,
    _NativeState,
    _objective_decreases,
    _refresh_native_periodic_windings,
    _snapshot_tables,
    _state_topology,
    _TETRA_EDGE_CORNERS,
    _TETRA_FACE_CORNERS,
    _TETRA_FACES,
    _tetra_key,
    _tetra_orientation,
    _TetTopology,
)


def _replacement_edit(
    state: _NativeState,
    kind: TetMeshEditKind,
    groups: list[dict[str, Any]],
    /,
) -> tuple[TetMeshEdit, dict[str, Any]]:
    if kind not in (
        TetMeshEditKind.FLIP23,
        TetMeshEditKind.FLIP32,
        TetMeshEditKind.RECONNECT,
        TetMeshEditKind.RETRIANGULATE,
    ):
        raise ValueError(f"Unsupported tetra replacement kind {kind!r}.")
    retriangulate = kind is TetMeshEditKind.RETRIANGULATE
    if not groups:
        raise ValueError("A tetra replacement edit requires a complete cavity.")
    records: list[
        tuple[
            int,
            int,
            int,
            tuple[int, int, int, int],
            int,
            int,
            tuple[int, ...],
            EntityLineageKind | None,
            tuple[int, ...],
        ]
    ] = []
    removed: set[int] = set()
    for group_index, group in enumerate(groups):
        removed.update(int(value) for value in group["removed_cell_ids"])
        if retriangulate:
            ancestors: tuple[int, ...] = ()
            native_ancestors: tuple[int, ...] = ()
            lineage_kind = None
        else:
            ancestors = tuple(sorted(int(value) for value in group["source_ancestors"]))
            native_ancestors = tuple(
                sorted(int(value) for value in group["removed_cell_ids"])
            )
            lineage_kind = group["lineage_kind"]
            if not isinstance(lineage_kind, EntityLineageKind):
                raise TypeError("Replacement lineage kind must be EntityLineageKind.")
        for local, (vertices, region) in enumerate(
            zip(
                group["replacement_cell_vertices"],
                group["replacement_regions"],
                strict=True,
            )
        ):
            records.append(
                (
                    min(
                        state.cell_target_ids[int(value)]
                        for value in group["removed_cell_ids"]
                    ),
                    group_index,
                    local,
                    _tetra_key(vertices),
                    int(region),
                    int(group["block"]),
                    ancestors,
                    lineage_kind,
                    native_ancestors,
                )
            )
    records.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    replacement_count = len(records)
    native_ids = _fresh_ids(state.next_native_cell, replacement_count, "native cell IDs")
    target_ids = _fresh_ids(state.next_target_cell, replacement_count, "target cell IDs")
    boundary, new_facet_groups, next_facet, next_segment = _boundary_edit_fields(
        state,
        [facet for group in groups for facet in group.get("removed_facet_ids", ())],
        [facet for group in groups for facet in group.get("replacement_facets", ())],
        [],
        [],
    )
    facet_groups = _facet_group_map(state, state.snapshot) | new_facet_groups
    facet_sources = np.full((replacement_count, 4), -1, dtype=np.int32)
    for row, record in enumerate(records):
        for local_face, face in enumerate(_TETRA_FACES):
            key = _face_key(record[3][index] for index in face)
            facet_sources[row, local_face] = facet_groups.get(key, -1)
    regions = np.asarray([record[4] for record in records], dtype=np.int32)
    blocks = np.asarray([record[5] for record in records], dtype=np.int32)
    ancestry_rows = [record[6] for record in records]
    native_ancestry_rows = [record[8] for record in records]
    ancestry_offsets = np.zeros((replacement_count + 1,), dtype=np.int64)
    ancestry_ids: list[int] = []
    for row, ancestors in enumerate(native_ancestry_rows):
        ancestry_ids.extend(ancestors)
        ancestry_offsets[row + 1] = len(ancestry_ids)
    edit = TetMeshEdit(
        kind=kind,
        expected_generation=int(state.snapshot.generation),
        source_id=state.source_identity[0],
        source_revision=state.source_identity[1],
        source_map_id=state.source_identity[2],
        frame_id=state.source_identity[3],
        removed_cell_ids=np.asarray(sorted(removed), dtype=np.uint64),
        replacement_cell_ancestry_offsets=ancestry_offsets,
        replacement_cell_ancestor_ids=np.asarray(ancestry_ids, dtype=np.uint64),
        replacement_cell_ids=native_ids,
        replacement_cell_vertices=np.asarray(
            [record[3] for record in records], dtype=np.uint64
        ).reshape((-1, 4)),
        replacement_cell_facet_sources=facet_sources,
        replacement_regions=regions,
        **boundary,
    )
    return edit, {
        "removed_cells": tuple(sorted(removed)),
        "replacement_native_ids": native_ids,
        "replacement_target_ids": target_ids,
        "replacement_blocks": blocks,
        "replacement_ancestry": ancestry_rows,
        "replacement_parent_native_ids": [record[8] for record in records],
        "replacement_kinds": [record[7] for record in records],
        "next_native_cell": state.next_native_cell + replacement_count,
        "next_target_cell": state.next_target_cell + replacement_count,
        "next_native_facet": next_facet,
        "next_native_segment": next_segment,
    }


def _apply_replacement_batch(
    state: _NativeState,
    kind: TetMeshEditKind,
    groups: list[dict[str, Any]],
    /,
) -> TetMeshEditStatus:
    edit, metadata = _replacement_edit(state, kind, groups)
    try:
        edit, staged = _prepare_periodic_native_edit(state, edit, metadata)
    except _PeriodicCandidateRejected:
        return TetMeshEditStatus.REJECTED_TOPOLOGY
    status = state.native.apply_edit(edit)
    if status is not TetMeshEditStatus.APPLIED:
        return status
    _commit_periodic_target(state, staged)
    state.snapshot = state.native.arrays()
    for native_cell_id in metadata["removed_cells"]:
        state.cell_target_ids.pop(native_cell_id)
        state.cell_blocks.pop(native_cell_id)
        state.cell_ancestry.pop(native_cell_id)
    for native_id, target_id, block, ancestors, lineage_kind in zip(
        metadata["replacement_native_ids"].tolist(),
        metadata["replacement_target_ids"].tolist(),
        metadata["replacement_blocks"].tolist(),
        metadata["replacement_ancestry"],
        metadata["replacement_kinds"],
        strict=True,
    ):
        if lineage_kind is None:
            relation: dict[int, EntityLineageKind] = {}
        elif isinstance(lineage_kind, EntityLineageKind):
            relation = {int(source): lineage_kind for source in ancestors}
        else:
            raise TypeError("Replacement lineage kind must be EntityLineageKind or None.")
        state.cell_target_ids[int(native_id)] = int(target_id)
        state.cell_blocks[int(native_id)] = int(block)
        state.cell_ancestry[int(native_id)] = relation
        if lineage_kind is not None:
            state.history_cells.extend(
                (source, int(target_id), lineage_kind) for source in relation
            )
            state.changed_source_cell_ids.update(relation)
    state.next_native_cell = int(metadata["next_native_cell"])
    state.next_target_cell = int(metadata["next_target_cell"])
    state.next_native_facet = int(metadata["next_native_facet"])
    state.next_native_segment = int(metadata["next_native_segment"])
    _refresh_native_periodic_windings(state)
    return status


@final
@dataclass(slots=True)
class _ReplacementMemo:
    """Replacement proposals (``None``: none) of one edit kind on a
    nonperiodic mesh, kept across batches, phases and passes.

    A proposal for a face or edge reads only the cells around it, their
    vertices' points and metrics, the existence of edges and constrained
    facets among those vertices, and edge controls fixed by target IDs and
    constrained segments. ``_refresh_replacement_memo`` drops every key in
    the closure of the cells incident to a vertex that a commit touched: a
    vertex of a removed or created cell, or one whose point or metric
    changed. Constrained facets and segments change only with the cells of
    their vertices.
    """

    snapshot: TetMeshArrays | None = None
    metrics: np.ndarray | None = None
    interior: dict[tuple[int, ...], dict[str, Any] | None] = field(default_factory=dict)
    boundary: dict[tuple[int, ...], dict[str, Any] | None] = field(default_factory=dict)
    # The proposals (non-``None`` entries) of ``interior`` and ``boundary``.
    interior_found: dict[tuple[int, ...], dict[str, Any]] = field(default_factory=dict)
    boundary_found: dict[tuple[int, ...], dict[str, Any]] = field(default_factory=dict)


def _refresh_replacement_memo(
    state: _NativeState,
    memo: _ReplacementMemo,
    topology: _TetTopology,
    metrics: np.ndarray,
    /,
) -> None:
    previous, previous_metrics = memo.snapshot, memo.metrics
    current = state.snapshot
    memo.snapshot, memo.metrics = current, metrics
    if previous is None or previous_metrics is None or previous is current:
        return
    if not (memo.interior or memo.boundary):
        return
    previous_vertices = np.asarray(previous.vertex_ids, dtype=np.int64)
    current_vertices = np.asarray(current.vertex_ids, dtype=np.int64)
    _, previous_rows, current_rows = np.intersect1d(
        previous_vertices, current_vertices, assume_unique=True, return_indices=True
    )

    def bits(values: object, width: int, /) -> np.ndarray:
        array = np.ascontiguousarray(values, dtype=np.float64)
        return array.reshape((-1, width)).view(np.uint64)

    # Bitwise comparison: a signed zero is a different binary64 input.
    moved = np.any(
        bits(previous.points, 3)[previous_rows] != bits(current.points, 3)[current_rows],
        axis=1,
    ) | np.any(
        bits(previous_metrics, 9)[previous_rows] != bits(metrics, 9)[current_rows],
        axis=1,
    )
    affected = set(current_vertices[current_rows[moved]].tolist())
    previous_ids = np.asarray(previous.cell_ids, dtype=np.int64)
    current_ids = np.asarray(current.cell_ids, dtype=np.int64)
    removed = ~np.isin(previous_ids, current_ids)
    added = ~np.isin(current_ids, previous_ids)
    affected.update(
        previous_vertices[np.asarray(previous.tetrahedra, dtype=np.int64)[removed]]
        .ravel()
        .tolist()
    )
    affected.update(topology.cell_vertex_ids[added].ravel().tolist())
    rows = {row for vertex in affected for row in topology.vertex_cells.get(vertex, ())}
    stale: set[tuple[int, ...]] = set()
    for row in rows:
        cell = topology.cell_vertex_ids[row].tolist()
        stale.update(
            _edge_key((cell[first], cell[second]))
            for first, second in _TETRA_EDGE_CORNERS
        )
        stale.update(
            _face_key((cell[first], cell[second], cell[third]))
            for first, second, third in _TETRA_FACE_CORNERS
        )
    for key in stale:
        memo.interior.pop(key, None)
        memo.interior_found.pop(key, None)
        memo.boundary.pop(key, None)
        memo.boundary_found.pop(key, None)


def _replacement_keys(
    state: _NativeState, topology: _TetTopology, name: str, /
) -> tuple[tuple[tuple[int, ...], ...], frozenset[tuple[int, ...]]]:
    """Faces or edges a replacement kind proposes on, in key order, with their
    set; built once per snapshot. ``flip23``: interior faces of two cells;
    ``flip32`` / ``reconnect``: unconstrained, unprotected, unclassified
    edges of three / at least four cells; ``boundary``: every edge."""
    tables = _snapshot_tables(state)
    if tables.replacement_keys is None:
        tables.replacement_keys = {}
    cached = tables.replacement_keys.get(name)
    if cached is not None:
        return cached
    if name == "flip23":
        ordered: tuple[tuple[int, ...], ...] = tuple(
            face
            for face, rows in topology.face_cells.items()
            if len(rows) == 2 and face not in topology.facet_row
        )
    elif name == "boundary":
        ordered = tuple(topology.edge_cells)
    elif name in ("flip32", "reconnect"):
        classes, protected = _current_edge_controls(state, topology)
        constrained_edges = {
            _edge_key((face[index], face[(index + 1) % 3]))
            for face in topology.facet_row
            for index in range(3)
        }
        ordered = tuple(
            edge
            for edge, rows in topology.edge_cells.items()
            if edge not in constrained_edges
            and not protected[edge]
            and classes[edge] == 0
            and (len(rows) == 3 if name == "flip32" else len(rows) >= 4)
        )
    else:
        raise ValueError(f"Unknown replacement key set {name!r}.")
    cached = (ordered, frozenset(ordered))
    tables.replacement_keys[name] = cached
    return cached


type _QueuedReplacement = tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    int,
    int,
    np.ndarray,
    tuple[tuple[int, ...], tuple[tuple[tuple[int, int, int], int, int], ...]] | None,
]


def _replacement_cell_edge_keys(
    vertex_ids: np.ndarray,
    rows: np.ndarray,
    /,
) -> set[tuple[int, int]]:
    """Extract canonical edge keys of local replacement cells."""
    corners = vertex_ids[rows].tolist()
    return {
        (cell[first], cell[second])
        if cell[first] <= cell[second]
        else (cell[second], cell[first])
        for cell in corners
        for first, second in _TETRA_EDGE_CORNERS
    }


def _admit_batched_tetra_replacements(
    pending: list[_QueuedReplacement],
    points: np.ndarray,
    metrics: np.ndarray,
    cells: np.ndarray,
    mode: PredicateMode,
    protected: dict[tuple[int, int], bool],
    topology: _TetTopology,
    vertex_ids: np.ndarray,
    state: _NativeState,
    candidates: list[dict[str, Any]],
    /,
) -> dict[tuple[int, ...], dict[str, Any]]:
    """Admit batched orientation, relative determinant, quality and metric-edge improvements."""

    def split_rows(values: np.ndarray, counts: list[int]) -> list[np.ndarray]:
        return np.split(values, np.cumsum(counts)[:-1]) if counts else []

    queued = list(pending)
    pending.clear()
    admitted: dict[tuple[int, ...], dict[str, Any]] = {}
    if not queued:
        return admitted
    # Flip cells are listed in one consistent corner order: all positive,
    # or all mirrored (then reversed together); a mixed set is not a flip.
    signs = split_rows(
        _tetra_orientation(
            points, np.concatenate([record[5] for record in queued]), mode
        ),
        [record[5].shape[0] for record in queued],
    )
    oriented_records = []
    for record, sign in zip(queued, signs, strict=True):
        local = record[5]
        if np.all(sign == 1):
            oriented_records.append((record, local))
        elif np.all(sign == -1):
            local = local.copy()
            local[:, [2, 3]] = local[:, [3, 2]]
            oriented_records.append((record, local))
    if not oriented_records:
        return admitted
    before_rows = [
        cells[np.asarray(record[1], dtype=np.int64)] for record, _ in oriented_records
    ]
    after_rows = [oriented for _, oriented in oriented_records]
    before_counts = [rows.shape[0] for rows in before_rows]
    after_counts = [rows.shape[0] for rows in after_rows]
    qualities = metric_tetra_quality(
        points, metrics, np.concatenate([*before_rows, *after_rows])
    )
    before_qualities = split_rows(qualities[: sum(before_counts)], before_counts)
    after_qualities = split_rows(qualities[sum(before_counts) :], after_counts)
    _, relative = metric_relative_determinants(points[np.concatenate(after_rows)])
    floors = split_rows(relative > _DETERMINANT_FLOOR, after_counts)
    survivors = []
    for index, (record, oriented) in enumerate(oriented_records):
        before, after = before_qualities[index], after_qualities[index]
        if (
            before.size == 0
            or after.size == 0
            or not np.all(np.isfinite(after))
            or np.any(after <= 0.0)
            or not bool(np.all(floors[index]))
        ):
            continue
        old_edges = _replacement_cell_edge_keys(vertex_ids, before_rows[index])
        new_edges = _replacement_cell_edge_keys(vertex_ids, oriented)
        removed_edges = sorted(
            edge for edge in old_edges - new_edges if not protected[edge]
        )
        added_edges = sorted(new_edges - old_edges)
        survivors.append((record, oriented, before, after, removed_edges, added_edges))
    if not survivors:
        return admitted
    edge_counts = [
        count
        for *_, removed_edges, added_edges in survivors
        for count in (len(removed_edges), len(added_edges))
    ]
    lengths = split_rows(
        _edge_set_lengths(
            points,
            metrics,
            topology,
            [
                edge
                for *_, removed_edges, added_edges in survivors
                for edge in (*removed_edges, *added_edges)
            ],
        ),
        edge_counts,
    )
    for index, (record, oriented, before, after, _, _) in enumerate(survivors):
        key, _, cavity_ids, region, block, _, boundary = record
        if not _objective_decreases(
            lengths[2 * index],
            lengths[2 * index + 1],
            float(np.min(after)) > float(np.min(before)) + _IMPROVEMENT,
        ):
            continue
        vertices = vertex_ids[oriented]
        ancestors = sorted(
            {
                int(source_id)
                for cell_id in cavity_ids
                for source_id in state.cell_ancestry[cell_id]
            }
        )
        proposal = {
            "candidate_key": key,
            "removed_cell_ids": cavity_ids,
            "replacement_cell_vertices": vertices,
            "replacement_regions": np.full((vertices.shape[0],), region, dtype=np.int32),
            "block": block,
            "source_ancestors": tuple(ancestors),
            "lineage_kind": EntityLineageKind.SWAPPED_FROM,
            "cavity": frozenset(cavity_ids),
            "gain": float(np.min(after) - np.min(before)),
            "removed_facet_ids": () if boundary is None else boundary[0],
            "replacement_facets": () if boundary is None else boundary[1],
        }
        candidates.append(proposal)
        admitted[key] = proposal
    return admitted


def _reconnection_ring_signature(
    state: _NativeState,
    topology: _TetTopology,
    rows: tuple[int, ...],
    ring: tuple[int, ...],
    points: np.ndarray,
    metrics: np.ndarray,
    cell_ids: np.ndarray,
    regions: np.ndarray,
    protected: dict[tuple[int, int], bool],
    classes: dict[tuple[int, int], int],
    /,
) -> tuple[Any, ...]:
    """Fingerprint every relevant closure operand for rejecting an already-seen ring."""
    vertices = tuple(
        sorted({int(v) for row in rows for v in topology.cell_vertex_ids[row]})
    )
    vertex_rows = np.asarray([topology.vertex_row[v] for v in vertices], dtype=np.int64)
    candidate_edges = tuple(
        (
            _edge_key(pair),
            _edge_key(pair) in topology.edge_cells,
            protected.get(_edge_key(pair)),
            classes.get(_edge_key(pair)),
        )
        for pair in combinations(vertices, 2)
    )
    return (
        tuple(sorted(int(cell_ids[row]) for row in rows)),
        tuple((int(regions[row]), state.cell_blocks[int(cell_ids[row])]) for row in rows),
        tuple(tuple(int(v) for v in topology.cell_vertex_ids[row]) for row in rows),
        ring,
        vertices,
        points[vertex_rows].tobytes(),
        metrics[vertex_rows].tobytes(),
        candidate_edges,
    )


def _queue_tetra_face_flip23(
    state: _NativeState,
    topology: _TetTopology,
    propose: Callable[
        [tuple[int, ...], tuple[int, ...], list[tuple[int, int, int, int]]], None
    ],
    face: tuple[int, ...],
    rows: tuple[int, ...],
    /,
) -> None:
    """Require one opposing vertex per incident tetrahedron and an unclaimed new edge."""
    first, second = rows
    first_vertices = topology.cell_vertex_ids[first]
    second_vertices = topology.cell_vertex_ids[second]
    opposite_first = [int(value) for value in first_vertices if int(value) not in face]
    opposite_second = [int(value) for value in second_vertices if int(value) not in face]
    if len(opposite_first) != 1 or len(opposite_second) != 1:
        return
    u, v = opposite_first[0], opposite_second[0]
    new_edge = (min(u, v), max(u, v))
    target_edge = tuple(sorted(state.vertex_target_ids[vertex] for vertex in new_edge))
    if (
        new_edge in topology.edge_cells
        or new_edge in topology.segment_row
        or target_edge in state.protected_edge_ids
        or state.edge_classes.get(target_edge, 0) > 0
    ):
        return
    a, b, c = face
    propose(
        face,
        rows,
        [
            (u, v, a, b),
            (u, v, b, c),
            (u, v, c, a),
        ],
    )


def _scan_tetra_replacement_keys(
    name: str,
    table: dict[tuple[int, ...], dict[str, Any] | None] | None,
    found: dict[tuple[int, ...], dict[str, Any]] | None,
    evaluate: Callable[[tuple[int, ...]], None],
    state: _NativeState,
    topology: _TetTopology,
    blocked: set[tuple[int, ...]],
    candidates: list[dict[str, Any]],
    flush: Callable[[], dict[tuple[int, ...], dict[str, Any]]],
    negative_rings: dict[tuple[int, int], tuple[Any, ...]] | None,
    ring_signatures: dict[tuple[int, int], tuple[Any, ...]],
) -> None:
    """Reuse only closures untouched by the previous commit and update exact rejected-ring witnesses."""
    ordered, members = _replacement_keys(state, topology, name)
    if table is None or found is None:
        missing: list[tuple[int, ...]] = [key for key in ordered if key not in blocked]
    else:
        candidates.extend(
            proposal
            for key, proposal in found.items()
            if key in members and key not in blocked
        )
        missing = sorted(members - blocked - table.keys())
    for key in missing:
        evaluate(key)
    admitted = flush()
    if negative_rings is not None:
        for edge, signature in ring_signatures.items():
            if edge in admitted:
                negative_rings.pop(edge, None)
            else:
                negative_rings[edge] = signature
    ring_signatures.clear()
    if table is not None and found is not None:
        for key in missing:
            proposal = admitted.get(key)
            table[key] = proposal
            if proposal is not None:
                found[key] = proposal


def _queue_tetra_ring_replacement(
    state: _NativeState,
    topology: _TetTopology,
    kind: TetMeshEditKind,
    edge: tuple[int, int],
    rows: tuple[int, ...],
    points: np.ndarray,
    metrics: np.ndarray,
    cell_ids: np.ndarray,
    regions: np.ndarray,
    protected: dict[tuple[int, int], bool],
    classes: dict[tuple[int, int], int],
    mode: PredicateMode,
    negative_rings: dict[tuple[int, int], tuple[Any, ...]] | None,
    ring_signatures: dict[tuple[int, int], tuple[Any, ...]],
    propose: Callable[
        [tuple[int, ...], tuple[int, ...], list[tuple[int, int, int, int]]], None
    ],
    /,
) -> None:
    """Prove an interior ring and preserve the exact rejected-closure memo."""
    ring = _edge_ring(topology, edge, rows)
    if ring is None:
        return
    signature = None
    if negative_rings is not None and kind is TetMeshEditKind.RECONNECT:
        signature = _reconnection_ring_signature(
            state,
            topology,
            rows,
            ring,
            points,
            metrics,
            cell_ids,
            regions,
            protected,
            classes,
        )
        if negative_rings.get(edge) == signature:
            return
    if kind is TetMeshEditKind.FLIP32:
        if len(ring) != 3:
            return
        a, b, c = ring
        raw = [
            (a, b, c, edge[0]),
            (a, c, b, edge[1]),
        ]
    else:
        triangulation = _best_ring_triangulation(
            points, metrics, topology, edge, ring, mode
        )
        if triangulation is None:
            if signature is not None and negative_rings is not None:
                negative_rings[edge] = signature
            return
        raw = list(triangulation[0])
    if signature is not None:
        ring_signatures[edge] = signature
    propose(edge, rows, raw)


def _replacement_candidates(
    state: _NativeState,
    kind: TetMeshEditKind,
    blocked: set[tuple[int, ...]],
    mode: PredicateMode,
    /,
    *,
    negative_rings: dict[tuple[int, int], tuple[Any, ...]] | None = None,
    memo: _ReplacementMemo | None = None,
) -> list[tuple[dict[str, Any], ...]]:
    """Objective-decreasing replacement proposals of one kind, grouped by
    periodic orbit. ``memo`` (nonperiodic meshes, one phase call) reuses the
    proposal of every face or edge whose closure no commit has touched."""
    topology = _state_topology(state)
    points, metrics, _ = _metric_edge_table(state, topology)
    regions = np.asarray(state.snapshot.tetrahedron_regions, dtype=np.int64)
    classes, protected = _current_edge_controls(state, topology)
    candidates: list[dict[str, Any]] = []
    cells = np.asarray(state.snapshot.tetrahedra, dtype=np.int64)
    if negative_rings is not None:
        for old_edge in negative_rings.keys() - topology.edge_cells.keys():
            del negative_rings[old_edge]
    cell_ids = np.asarray(state.snapshot.cell_ids, dtype=np.int64)

    vertex_ids = np.asarray(state.snapshot.vertex_ids, dtype=np.int64)

    # Proposals are queued and evaluated together by ``flush``: every kernel
    # (exact orientation, quality, determinant floor, metric length) is
    # row-independent, so each proposal's values are those of its own call.
    pending: list[_QueuedReplacement] = []

    def propose(
        key: tuple[int, ...],
        cavity_rows: tuple[int, ...],
        raw_cells: list[tuple[int, int, int, int]],
        boundary: tuple[
            tuple[int, ...], tuple[tuple[tuple[int, int, int], int, int], ...]
        ]
        | None = None,
    ) -> None:
        if key in blocked:
            return
        cavity_ids = tuple(sorted(int(cell_ids[row]) for row in cavity_rows))
        cavity_regions = {int(regions[row]) for row in cavity_rows}
        cavity_blocks = {state.cell_blocks[int(cell_ids[row])] for row in cavity_rows}
        if len(cavity_regions) != 1 or len(cavity_blocks) != 1:
            return
        local = np.asarray(
            [[topology.vertex_row[int(vertex)] for vertex in cell] for cell in raw_cells],
            dtype=np.int64,
        ).reshape((-1, 4))
        pending.append(
            (
                key,
                cavity_rows,
                cavity_ids,
                next(iter(cavity_regions)),
                next(iter(cavity_blocks)),
                local,
                boundary,
            )
        )

    flush = partial(
        _admit_batched_tetra_replacements,
        pending,
        points,
        metrics,
        cells,
        mode,
        protected,
        topology,
        vertex_ids,
        state,
        candidates,
    )

    # Edges whose ring proposal awaits ``flush``, with their ring signature.
    ring_signatures: dict[tuple[int, int], tuple[Any, ...]] = {}

    scan = partial(
        _scan_tetra_replacement_keys,
        state=state,
        topology=topology,
        blocked=blocked,
        candidates=candidates,
        flush=flush,
        negative_rings=negative_rings,
        ring_signatures=ring_signatures,
    )

    if memo is not None:
        _refresh_replacement_memo(state, memo, topology, metrics)
    interior = None if memo is None else memo.interior
    interior_found = None if memo is None else memo.interior_found

    if kind is TetMeshEditKind.FLIP23:
        scan(
            "flip23",
            interior,
            interior_found,
            lambda face: _queue_tetra_face_flip23(
                state,
                topology,
                propose,
                face,
                topology.face_cells[cast("tuple[int, int, int]", face)],
            ),
        )
        return _group_periodic_replacement_candidates(state, candidates, 2)

    if kind not in (TetMeshEditKind.FLIP32, TetMeshEditKind.RECONNECT):
        raise ValueError(
            "Replacement candidate kind must be FLIP23, FLIP32, or RECONNECT."
        )

    scan(
        "flip32" if kind is TetMeshEditKind.FLIP32 else "reconnect",
        interior,
        interior_found,
        lambda edge: _queue_tetra_ring_replacement(
            state,
            topology,
            kind,
            cast("tuple[int, int]", edge),
            topology.edge_cells[cast("tuple[int, int]", edge)],
            points,
            metrics,
            cell_ids,
            regions,
            protected,
            classes,
            mode,
            negative_rings,
            ring_signatures,
            propose,
        ),
    )
    if kind is TetMeshEditKind.RECONNECT and state.target_mesh.periodic_topology is None:
        records = _boundary_records(state)

        def boundary_edit(edge: tuple[int, int], rows: tuple[int, ...]) -> None:
            swap = _boundary_swap(
                state, topology, points, records, protected, classes, edge, rows
            )
            if swap is not None:
                ring, boundary = swap
                triangulation = _best_ring_triangulation(
                    points, metrics, topology, edge, ring, mode
                )
                if triangulation is not None:
                    propose(edge, rows, list(triangulation[0]), boundary)

        # ``_boundary_swap`` only reads; a blocked edge is never proposed.
        scan(
            "boundary",
            None if memo is None else memo.boundary,
            None if memo is None else memo.boundary_found,
            lambda edge: boundary_edit(
                cast("tuple[int, int]", edge),
                topology.edge_cells[cast("tuple[int, int]", edge)],
            ),
        )
    return _group_periodic_replacement_candidates(state, candidates, 1)


def _boundary_swap(
    state: _NativeState,
    topology: _TetTopology,
    points: np.ndarray,
    records: _BoundaryRecords,
    protected: dict[tuple[int, int], bool],
    classes: dict[tuple[int, int], int],
    edge: tuple[int, int],
    rows: tuple[int, ...],
    /,
) -> (
    tuple[
        tuple[int, ...],
        tuple[tuple[int, ...], tuple[tuple[tuple[int, int, int], int, int], ...]],
    ]
    | None
):
    """Open edge ring and facet changes of a coplanar boundary edge swap.

    A boundary edge ``ab`` shared by the facets ``abc`` and ``abd`` of one
    source group is replaced by ``cd``: the cells around ``ab`` (an open fan
    from ``c`` to ``d``) are retriangulated by the ring rule and the facets
    become ``acd`` and ``bcd``, each oriented like the facets it replaces.
    """
    if edge in topology.segment_row or protected[edge] or classes[edge] != 0:
        return None
    facets = [
        records.facets[key]
        for key in records.vertex_facets.get(edge[0], ())
        if edge[1] in key
    ]
    if len(facets) != 2 or facets[0][1] != facets[1][1]:
        return None
    if facets[0][4] or facets[1][4] or facets[0][3] != facets[1][3]:
        return None
    first, second = edge
    opposite = [
        next(int(vertex) for vertex in facet[2] if vertex not in edge) for facet in facets
    ]
    c, d = opposite
    if _edge_key((c, d)) in topology.edge_cells or len(rows) < 2:
        return None
    adjacency: dict[int, set[int]] = defaultdict(set)
    for row in rows:
        other = [
            int(vertex)
            for vertex in topology.cell_vertex_ids[row]
            if int(vertex) not in edge
        ]
        if len(other) != 2:
            return None
        adjacency[other[0]].add(other[1])
        adjacency[other[1]].add(other[0])
    if len(adjacency[c]) != 1 or len(adjacency[d]) != 1:
        return None
    ring = [c]
    previous = None
    while ring[-1] != d:
        following = [vertex for vertex in adjacency[ring[-1]] if vertex != previous]
        if len(following) != 1 or following[0] in ring:
            return None
        previous = ring[-1]
        ring.append(following[0])
    if len(ring) != len(adjacency) or len(ring) < 3:
        return None
    # Each new facet keeps the oriented normal of the old facets (coplanar).
    exact = {
        vertex: [Fraction(float(value)) for value in points[topology.vertex_row[vertex]]]
        for vertex in (first, second, c, d)
    }

    def normal(triangle: tuple[int, int, int]) -> list[Fraction]:
        p, q, r = (exact[vertex] for vertex in triangle)
        u = [q[axis] - p[axis] for axis in range(3)]
        v = [r[axis] - p[axis] for axis in range(3)]
        return [
            u[1] * v[2] - u[2] * v[1],
            u[2] * v[0] - u[0] * v[2],
            u[0] * v[1] - u[1] * v[0],
        ]

    reference = normal(facets[0][2])
    new_facets: list[tuple[tuple[int, int, int], int, int]] = []
    for apex in edge:
        triangle = (apex, c, d)
        alignment = sum(
            (
                left * right
                for left, right in zip(normal(triangle), reference, strict=True)
            ),
            Fraction(0),
        )
        if alignment == 0:
            return None
        if alignment < 0:
            triangle = (apex, d, c)
        new_facets.append((triangle, facets[0][1], facets[0][3]))
    return tuple(ring), (
        (facets[0][0], facets[1][0]),
        (new_facets[0], new_facets[1]),
    )


def _group_periodic_replacement_candidates(
    state: _NativeState,
    candidates: list[dict[str, Any]],
    dimension: int,
    /,
) -> list[tuple[dict[str, Any], ...]]:
    by_key: dict[tuple[int, ...], dict[str, Any]] = {}
    for candidate in candidates:
        candidate_key = candidate["candidate_key"]
        key = _edge_key(candidate_key) if dimension == 1 else _face_key(candidate_key)
        by_key[key] = candidate
    if dimension not in (1, 2):
        raise ValueError("Replacement candidates require edge or face orbits.")
    grouped: list[tuple[dict[str, Any], ...]] = []
    if state.target_mesh.periodic_topology is None:
        # Nonperiodic orbits are the single faces or edges of the topology.
        grouped = [(candidate,) for candidate in by_key.values()]
    else:
        orbit_groups = (
            _periodic_edge_orbit_groups(state)
            if dimension == 1
            else _periodic_face_orbit_groups(state)
        )
        for orbit in orbit_groups:
            keys = tuple(orbit)
            if not keys or any(key not in by_key for key in keys):
                continue
            members = tuple(by_key[key] for key in keys)
            cavities = [member["cavity"] for member in members]
            cavity = frozenset().union(*cavities)
            if sum(map(len, cavities)) != len(cavity):
                continue
            grouped.append(members)
    return sorted(
        grouped,
        key=lambda members: (
            -min(float(member["gain"]) for member in members),
            tuple(
                tuple(sorted(int(value) for value in member["candidate_key"]))
                for member in members
            ),
        ),
    )


def _try_replacement_batch(
    state: _NativeState,
    kind: TetMeshEditKind,
    candidate_groups: list[tuple[dict[str, Any], ...]],
    counter_name: str,
    counters: dict[str, int],
    blocked: set[tuple[int, ...]],
    /,
) -> int:
    groups = [candidate for orbit in candidate_groups for candidate in orbit]
    count = len(groups)
    status = _apply_replacement_batch(state, kind, groups)
    if status is TetMeshEditStatus.APPLIED:
        counters[counter_name] += count
        return count
    _raise_fatal_edit_status(status, "replacement")
    if len(candidate_groups) > 1:
        middle = len(candidate_groups) // 2
        return _try_replacement_batch(
            state, kind, candidate_groups[:middle], counter_name, counters, blocked
        ) + _try_replacement_batch(
            state, kind, candidate_groups[middle:], counter_name, counters, blocked
        )
    blocked.update(tuple(candidate["candidate_key"]) for candidate in candidate_groups[0])
    _count_rejection(status, counters, 1)
    return 0


def _replacement_phase(
    state: _NativeState,
    kind: TetMeshEditKind,
    counter_name: str,
    counters: dict[str, int],
    mode: PredicateMode,
    /,
    *,
    negative_rings: dict[tuple[int, int], tuple[Any, ...]] | None = None,
    memo: _ReplacementMemo | None = None,
) -> int:
    """Apply disjoint batches of one replacement kind until none applies.

    ``memo`` (nonperiodic meshes) carries this kind's proposals across calls;
    it is a pure cache and never changes the proposals or their order."""
    applied = 0
    blocked: set[tuple[int, ...]] = set()
    if state.target_mesh.periodic_topology is not None:
        memo = None
    while True:
        candidates = _replacement_candidates(
            state, kind, blocked, mode, negative_rings=negative_rings, memo=memo
        )
        if not candidates:
            return applied
        independent = _disjoint_candidates(
            [
                (
                    (
                        -min(float(candidate["gain"]) for candidate in orbit),
                        tuple(tuple(candidate["candidate_key"]) for candidate in orbit),
                    ),
                    orbit,
                    frozenset().union(*(candidate["cavity"] for candidate in orbit)),
                )
                for orbit in candidates
            ]
        )
        if not independent:
            return applied
        changed = _try_replacement_batch(
            state, kind, independent, counter_name, counters, blocked
        )
        applied += changed
        if changed:
            blocked.clear()
