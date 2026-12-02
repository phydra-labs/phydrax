#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Periodic edit staging, orbit grouping, and edge-control queries for tetra metric adaptation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from fractions import Fraction
from typing import Any

import numpy as np

from ..._meshcore import (
    metric_lengths,
    TetMeshEdit,
    TetMeshEditKind,
    TetMeshEditStatus,
    TetMeshPeriodicEdit,
    TetMeshPeriodicState,
)
from ...discretization import CellMesh
from ...discretization._cell_mesh import CellBlock
from .._lineage import EntityLineageKind
from .._periodic import periodic_entity_orbit_map, stage_periodic_topology_edit
from .._topology_edit import (
    CellTopologyEdit,
    entity_keys,
    source_family_blocks,
    TopologyEditBlock,
)
from ..providers._native_periodic_tet import (
    tet_mesh_periodic_edit,
    tet_mesh_periodic_state,
)
from ._state import (
    _CandidateTetraSnapshot,
    _current_edge_stencil,
    _edge_key,
    _face_key,
    _intermediate_relations,
    _NativeState,
    _relation_records,
    _snapshot_tables,
    _SplitProposal,
    _state_edge_rows,
    _state_topology,
    _tetra_key,
    _TetTopology,
    _validate_periodic_metric_values,
)


class _PeriodicCandidateRejected(Exception):
    """The complete lifted operation does not preserve a periodic quotient."""


def _candidate_tetra_snapshot(
    state: _NativeState, edit: TetMeshEdit, /
) -> _CandidateTetraSnapshot:
    current = state.snapshot
    current_vertex_ids = np.asarray(current.vertex_ids, dtype=np.int64)
    removed_vertices = set(
        map(
            int,
            np.asarray(
                edit.removed_vertex_ids if edit.removed_vertex_ids is not None else (),
                dtype=np.int64,
            ).tolist(),
        )
    )
    points_by_id = {
        int(identifier): np.asarray(point, dtype=np.float64)
        for identifier, point in zip(
            current_vertex_ids.tolist(),
            np.asarray(current.points, dtype=np.float64),
            strict=True,
        )
        if int(identifier) not in removed_vertices
    }
    changed_ids = np.asarray(
        edit.changed_vertex_ids if edit.changed_vertex_ids is not None else (),
        dtype=np.int64,
    )
    changed_points = np.asarray(
        edit.changed_vertex_points
        if edit.changed_vertex_points is not None
        else np.zeros((0, 3), dtype=np.float64),
        dtype=np.float64,
    ).reshape((-1, 3))
    if changed_ids.shape != (changed_points.shape[0],):
        raise ValueError("Native candidate changed vertex records are malformed.")
    for identifier, point in zip(changed_ids.tolist(), changed_points, strict=True):
        if int(identifier) in removed_vertices:
            raise ValueError("A native candidate cannot both remove and change a vertex.")
        points_by_id[int(identifier)] = point
    vertex_ids = np.asarray(sorted(points_by_id), dtype=np.int64)
    points = np.asarray([points_by_id[int(identifier)] for identifier in vertex_ids])
    vertex_row = {
        int(identifier): row for row, identifier in enumerate(vertex_ids.tolist())
    }

    current_cell_ids = np.asarray(current.cell_ids, dtype=np.int64)
    current_cells = np.asarray(current.tetrahedra, dtype=np.int64).reshape((-1, 4))
    current_regions = np.asarray(current.tetrahedron_regions, dtype=np.int32)
    # Relocation carries its complete checked star in removed_cell_ids, but
    # retains those cells. Only topology-changing edits retire the listed cells.
    removed_cells = set(
        map(
            int,
            np.asarray(
                edit.removed_cell_ids
                if edit.kind is not TetMeshEditKind.RELOCATE
                and edit.removed_cell_ids is not None
                else (),
                dtype=np.int64,
            ).tolist(),
        )
    )
    cell_records: dict[int, tuple[tuple[int, int, int, int], int]] = {}
    for row in range(current_cells.shape[0]):
        identifier = int(current_cell_ids[row])
        if identifier not in removed_cells:
            local = (
                int(current_cells[row, 0]),
                int(current_cells[row, 1]),
                int(current_cells[row, 2]),
                int(current_cells[row, 3]),
            )
            vertices = (
                int(current_vertex_ids[local[0]]),
                int(current_vertex_ids[local[1]]),
                int(current_vertex_ids[local[2]]),
                int(current_vertex_ids[local[3]]),
            )
            cell_records[identifier] = (vertices, int(current_regions[row]))
    replacement_ids = np.asarray(
        edit.replacement_cell_ids if edit.replacement_cell_ids is not None else (),
        dtype=np.int64,
    )
    replacement_vertices = np.asarray(
        edit.replacement_cell_vertices
        if edit.replacement_cell_vertices is not None
        else np.zeros((0, 4), dtype=np.int64),
        dtype=np.int64,
    ).reshape((-1, 4))
    replacement_regions = np.asarray(
        edit.replacement_regions
        if edit.replacement_regions is not None
        else np.zeros((replacement_ids.size,), dtype=np.int32),
        dtype=np.int32,
    )
    if (
        replacement_ids.shape != (replacement_vertices.shape[0],)
        or replacement_regions.shape != replacement_ids.shape
    ):
        raise ValueError("Native candidate replacement cell records are malformed.")
    for identifier, vertices, region in zip(
        replacement_ids.tolist(),
        replacement_vertices,
        replacement_regions.tolist(),
        strict=True,
    ):
        if int(identifier) in cell_records:
            raise ValueError("Native candidate replacement cell identity is not fresh.")
        cell_records[int(identifier)] = (
            _tetra_key(vertices),
            int(region),
        )
    cell_ids = np.asarray(sorted(cell_records), dtype=np.int64)
    tetrahedra = np.asarray(
        [
            [vertex_row[int(vertex)] for vertex in cell_records[int(identifier)][0]]
            for identifier in cell_ids.tolist()
        ],
        dtype=np.int32,
    ).reshape((-1, 4))
    regions = np.asarray(
        [cell_records[int(identifier)][1] for identifier in cell_ids.tolist()],
        dtype=np.int32,
    )
    return _CandidateTetraSnapshot(points, tetrahedra, regions, vertex_ids, cell_ids)


def _periodic_edit_target_cell_authority(
    state: _NativeState,
    candidate: _CandidateTetraSnapshot,
    candidate_cell_ids: set[int],
    metadata: dict[str, Any],
    /,
) -> tuple[dict[int, int], dict[int, int]]:
    """Bind every surviving or replacement native cell to its target ID and block."""
    replacement_native = metadata.get(
        "replacement_native_cell_ids", metadata.get("replacement_native_ids")
    )
    replacement_target = metadata.get(
        "replacement_target_cell_ids", metadata.get("replacement_target_ids")
    )
    replacement_blocks = metadata.get("replacement_blocks")
    cell_target_by_native = {
        int(native_id): int(target_id)
        for native_id, target_id in state.cell_target_ids.items()
        if int(native_id) in candidate_cell_ids
    }
    block_by_native = {
        int(native_id): int(block)
        for native_id, block in state.cell_blocks.items()
        if int(native_id) in candidate_cell_ids
    }
    if replacement_native is not None and replacement_target is not None:
        replacement_native = np.asarray(replacement_native, dtype=np.int64)
        replacement_target = np.asarray(replacement_target, dtype=np.int64)
        replacement_blocks = np.asarray(replacement_blocks, dtype=np.int32)
        if not (
            replacement_native.shape
            == replacement_target.shape
            == replacement_blocks.shape
        ):
            raise ValueError("Native candidate target cell maps are malformed.")
        cell_target_by_native.update(
            zip(replacement_native.tolist(), replacement_target.tolist(), strict=True)
        )
        block_by_native.update(
            zip(replacement_native.tolist(), replacement_blocks.tolist(), strict=True)
        )
    if set(cell_target_by_native) != set(map(int, candidate.cell_ids.tolist())):
        raise _PeriodicCandidateRejected(
            "Periodic candidate cell IDs do not close over the native edit."
        )
    return cell_target_by_native, block_by_native


def _periodic_edit_lifted_carrier(
    state: _NativeState,
    candidate: _CandidateTetraSnapshot,
    vertex_target_by_native: dict[int, int],
    cell_target_by_native: dict[int, int],
    block_by_native: dict[int, int],
    split_by_native_id: dict[int, _SplitProposal],
    relocation_by_native_id: dict[int, Any],
    /,
) -> tuple[
    CellMesh,
    tuple[TopologyEditBlock, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    dict[int, dict[int, Fraction]],
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Stage the lifted carrier and its source-vertex and interpolation support."""
    target_order = np.argsort(
        np.asarray(
            [
                vertex_target_by_native[int(identifier)]
                for identifier in candidate.vertex_ids
            ],
            dtype=np.int64,
        ),
        kind="stable",
    )
    target_vertex_ids = np.asarray(
        [
            vertex_target_by_native[int(candidate.vertex_ids[row])]
            for row in target_order.tolist()
        ],
        dtype=np.int64,
    )
    target_points = np.asarray(candidate.points, dtype=np.float64)[target_order]
    target_row_by_native = {
        int(candidate.vertex_ids[row]): target_row
        for target_row, row in enumerate(target_order.tolist())
    }
    target_stencils: dict[int, dict[int, float]] = {}
    relational_stencils: dict[int, dict[int, Fraction]] = {}
    for native_id in candidate.vertex_ids.tolist():
        target_id = vertex_target_by_native[int(native_id)]
        if int(native_id) in split_by_native_id:
            proposal = split_by_native_id[int(native_id)]
            current_stencil = _current_edge_stencil(state, proposal)
            stencil = {
                int(state.vertex_target_ids[int(source_id)]): float(weight)
                for source_id, weight in current_stencil.items()
            }
            relational_stencils[target_id] = {
                source_id: Fraction(1) for source_id in stencil
            }
        elif int(native_id) in state.vertex_target_ids:
            relocation = relocation_by_native_id.get(int(native_id))
            if relocation is None:
                stencil = {int(state.vertex_target_ids[int(native_id)]): 1.0}
            else:
                stencil = {
                    int(state.vertex_target_ids[int(source_id)]): float(weight)
                    for source_id, weight in relocation["current_stencil"].items()
                }
                relational_stencils[target_id] = {
                    source_id: Fraction(1) for source_id in stencil
                }
        else:
            raise _PeriodicCandidateRejected(
                "Periodic candidate has a new vertex without an exact edge operation."
            )
        target_stencils[target_id] = stencil
        relational_stencils.setdefault(
            target_id, {source_id: Fraction(1) for source_id in stencil}
        )

    target_cell_ids = np.asarray(
        [cell_target_by_native[int(identifier)] for identifier in candidate.cell_ids],
        dtype=np.int64,
    )
    target_cells = np.asarray(
        [
            [
                target_row_by_native[int(candidate.vertex_ids[int(vertex)])]
                for vertex in cell
            ]
            for cell in candidate.tetrahedra
        ],
        dtype=np.int32,
    ).reshape((-1, 4))
    target_block_by_native = block_by_native
    block_cells: list[np.ndarray] = []
    block_ids: list[np.ndarray] = []
    for block in range(len(state.block_families)):
        rows = np.flatnonzero(
            np.asarray(
                [
                    target_block_by_native[int(identifier)] == block
                    for identifier in candidate.cell_ids
                ],
                dtype=np.bool_,
            )
        )
        order = rows[np.argsort(target_cell_ids[rows], kind="stable")]
        block_cells.append(target_cells[order])
        block_ids.append(target_cell_ids[order])
    edit_blocks = source_family_blocks(
        state.block_families, tuple(block_cells), tuple(block_ids)
    )
    mesh_blocks = tuple(
        CellBlock(
            block.name,
            block.cell_kind,
            block.cells,
            global_ids=block.cell_ids,
        )
        for block in edit_blocks
    )
    provisional = CellMesh(
        target_points, mesh_blocks, vertex_global_ids=target_vertex_ids
    )

    width = max((len(stencil) for stencil in target_stencils.values()), default=1)
    stencil_sources = np.full((target_vertex_ids.size, width), -1, dtype=np.int64)
    stencil_weights = np.zeros((target_vertex_ids.size, width), dtype=np.float64)
    stencil_valid = np.zeros((target_vertex_ids.size, width), dtype=np.bool_)
    for row, identifier in enumerate(target_vertex_ids.tolist()):
        stencil = target_stencils[int(identifier)]
        ordered_sources = sorted(stencil)
        weights = np.asarray([stencil[key] for key in ordered_sources], dtype=np.float64)
        if (
            not np.isfinite(weights).all()
            or sum(
                (Fraction.from_float(float(weight)) for weight in weights.tolist()),
                Fraction(0),
            )
            != 1
        ):
            raise _PeriodicCandidateRejected(
                "Periodic candidate interpolation weights do not sum to one."
            )
        stencil_sources[row, : len(ordered_sources)] = ordered_sources
        stencil_weights[row, : len(ordered_sources)] = weights
        stencil_valid[row, : len(ordered_sources)] = True
    return (
        provisional,
        edit_blocks,
        target_vertex_ids,
        target_points,
        target_cell_ids,
        relational_stencils,
        stencil_sources,
        stencil_weights,
        stencil_valid,
    )


def _periodic_edit_vertex_relations(
    state: _NativeState,
    source: CellMesh,
    native_edit: TetMeshEdit,
    target_vertex_ids: np.ndarray,
    target_points: np.ndarray,
    proposals: Iterable[Any],
    /,
) -> tuple[list[tuple[tuple[int, ...], tuple[int, ...], EntityLineageKind]], set[int]]:
    """Distinguish preserved, actually relocated and collapsed vertex identities."""
    source_ids = set(map(int, np.asarray(source.vertex_global_ids).tolist()))
    target_ids = set(map(int, target_vertex_ids.tolist()))
    vertex_relations: set[tuple[tuple[int, ...], tuple[int, ...], EntityLineageKind]] = (
        set()
    )
    source_vertex_row = {
        int(identifier): row
        for row, identifier in enumerate(np.asarray(source.vertex_global_ids).tolist())
    }
    target_vertex_row = {
        int(identifier): row for row, identifier in enumerate(target_vertex_ids.tolist())
    }
    changed_native_ids = set(
        map(
            int,
            np.asarray(
                native_edit.changed_vertex_ids
                if native_edit.changed_vertex_ids is not None
                else (),
                dtype=np.int64,
            ).tolist(),
        )
    )
    current_native_by_target = {
        int(target): int(native) for native, target in state.vertex_target_ids.items()
    }
    for identifier in source_ids & target_ids:
        native_id = current_native_by_target.get(identifier)
        if native_id is None:
            raise _PeriodicCandidateRejected(
                "Periodic current vertex identity is absent from the native map."
            )
        changed = native_id in changed_native_ids and not np.array_equal(
            source.coordinates[source_vertex_row[identifier]],
            target_points[target_vertex_row[identifier]],
        )
        vertex_relations.add(
            (
                (identifier,),
                (identifier,),
                EntityLineageKind.RELOCATED if changed else EntityLineageKind.PRESERVED,
            )
        )
    for proposal in proposals:
        if not isinstance(proposal, Mapping):
            continue
        removed = proposal.get("removed")
        kept = proposal.get("kept")
        if removed is not None and kept is not None:
            vertex_relations.add(
                (
                    (int(state.vertex_target_ids[int(removed)]),),
                    (int(state.vertex_target_ids[int(kept)]),),
                    EntityLineageKind.COLLAPSED_INTO,
                )
            )
    ordered_vertex_relations = sorted(
        vertex_relations,
        key=lambda row: (row[0], row[1], int(row[2])),
    )
    return ordered_vertex_relations, changed_native_ids


def _default_periodic_replacement_kind(
    kind: TetMeshEditKind, /
) -> EntityLineageKind | None:
    """Distinguish the native edit families that imply source-cell lineage."""
    if kind in (TetMeshEditKind.SPLIT, TetMeshEditKind.REFINE_CELL):
        return EntityLineageKind.REFINED_FROM
    if kind is TetMeshEditKind.COLLAPSE:
        return EntityLineageKind.COARSENED_INTO
    if kind in (
        TetMeshEditKind.FLIP23,
        TetMeshEditKind.FLIP32,
        TetMeshEditKind.RECONNECT,
    ):
        return EntityLineageKind.SWAPPED_FROM
    if kind in (TetMeshEditKind.RELOCATE, TetMeshEditKind.RETRIANGULATE):
        return None
    raise ValueError(f"Unsupported native tetra edit kind {kind!r}.")


def _periodic_edit_cell_relations(
    state: _NativeState,
    source: CellMesh,
    native_edit: TetMeshEdit,
    metadata: dict[str, Any],
    target_cell_ids: np.ndarray,
    cell_target_by_native: dict[int, int],
    changed_native_ids: set[int],
    /,
) -> list[tuple[tuple[int, ...], tuple[int, ...], EntityLineageKind]]:
    """Resolve replacement-cell lineage and unchanged or relocated retained cells."""
    current_cell_ids = set(
        map(int, np.asarray(source.entity_set(3).entity_ids, dtype=np.int64).tolist())
    )
    target_cell_id_set = set(map(int, target_cell_ids.tolist()))
    replacement_parent_native = metadata.get("replacement_parent_ids")
    replacement_parent_groups = metadata.get("replacement_parent_native_ids")
    replacement_parent_rows: tuple[tuple[int, ...], ...] = ()
    if replacement_parent_groups is not None:
        replacement_parent_rows = tuple(
            tuple(int(parent) for parent in row) for row in replacement_parent_groups
        )
    elif replacement_parent_native is not None:
        replacement_parent_rows = tuple(
            (int(parent),)
            for parent in np.asarray(replacement_parent_native, dtype=np.int64).tolist()
        )
    replacement_kinds = metadata.get("replacement_kinds")
    replacement_kind_default = _default_periodic_replacement_kind(native_edit.kind)
    replacement_target = metadata.get(
        "replacement_target_cell_ids", metadata.get("replacement_target_ids")
    )
    replacement_target_ids = (
        np.asarray(replacement_target, dtype=np.int64)
        if replacement_target is not None
        else np.zeros((0,), dtype=np.int64)
    )
    target_parent_native_by_id = {
        int(target_id): parents
        for target_id, parents in zip(
            replacement_target_ids.tolist(),
            replacement_parent_rows,
            strict=True,
        )
    }
    changed_target_vertices = {
        int(state.vertex_target_ids[native_id])
        for native_id in changed_native_ids
        if native_id in state.vertex_target_ids
    }
    relocated_cells: set[int] = set()
    if changed_target_vertices:
        for block in source.blocks:
            vertices = np.asarray(block.vertices, dtype=np.int64)
            source_block_ids = np.asarray(block.global_ids, dtype=np.int64)
            for cell_id, cell in zip(source_block_ids.tolist(), vertices, strict=True):
                cell_vertex_ids = np.asarray(source.vertex_global_ids, dtype=np.int64)[
                    cell
                ]
                if changed_target_vertices.intersection(
                    map(int, cell_vertex_ids.tolist())
                ):
                    relocated_cells.add(int(cell_id))
    cell_relations: set[tuple[tuple[int, ...], tuple[int, ...], EntityLineageKind]] = (
        set()
    )
    replacement_row_by_id: dict[int, int] = {}
    for row_index, replacement_id in enumerate(replacement_target_ids.tolist()):
        replacement_row_by_id.setdefault(int(replacement_id), row_index)
    for native_id, target_id in cell_target_by_native.items():
        target_id = int(target_id)
        if target_id not in target_cell_id_set:
            continue
        if target_id in current_cell_ids:
            kind = (
                EntityLineageKind.RELOCATED
                if target_id in relocated_cells
                else EntityLineageKind.PRESERVED
            )
            cell_relations.add(((target_id,), (target_id,), kind))
            continue
        parents = target_parent_native_by_id.get(target_id)
        if native_edit.kind is TetMeshEditKind.RETRIANGULATE and not parents:
            continue
        if parents is None:
            parents = tuple(
                int(value)
                for value in np.asarray(
                    native_edit.removed_cell_ids
                    if native_edit.removed_cell_ids is not None
                    else (),
                    dtype=np.int64,
                ).tolist()
            )
        if not parents:
            raise _PeriodicCandidateRejected(
                "Periodic replacement cell has no exact current source ancestry."
            )
        row = replacement_row_by_id.get(target_id, 0)
        kind_value = (
            replacement_kinds[row]
            if replacement_kinds is not None
            else replacement_kind_default
        )
        if kind_value is None:
            if native_edit.kind is TetMeshEditKind.RETRIANGULATE:
                continue
            raise ValueError(
                "Periodic replacement cells require an explicit lineage kind."
            )
        kind = EntityLineageKind(int(kind_value))
        for parent in parents:
            source_id = state.cell_target_ids.get(int(parent))
            if source_id is None:
                raise _PeriodicCandidateRejected(
                    "Periodic replacement cell ancestry is not bound to the current target."
                )
            cell_relations.add(((int(source_id),), (target_id,), kind))
    return sorted(cell_relations, key=lambda row: (row[0], row[1], int(row[2])))


def _seal_periodic_edit_payload(
    state: _NativeState,
    source: CellMesh,
    target: CellMesh,
    transition: CellTopologyEdit,
    candidate: _CandidateTetraSnapshot,
    cell_target_by_native: dict[int, int],
    vertex_target_by_native: dict[int, int],
    proposals: Iterable[Any],
    /,
) -> tuple[TetMeshPeriodicEdit, TetMeshPeriodicState]:
    """Validate each region and metric orbit before binding the native edit payload."""
    source_regions_by_native = {
        int(identifier): int(region)
        for identifier, region in zip(
            np.asarray(state.snapshot.cell_ids, dtype=np.int64).tolist(),
            np.asarray(state.snapshot.tetrahedron_regions, dtype=np.int32).tolist(),
            strict=True,
        )
    }
    source_native_by_target = {
        int(target_id): int(native_id)
        for native_id, target_id in state.cell_target_ids.items()
    }
    source_regions = np.asarray(
        [
            source_regions_by_native[source_native_by_target[int(identifier)]]
            for block in source.blocks
            for identifier in np.asarray(block.global_ids, dtype=np.int64).tolist()
        ],
        dtype=np.int32,
    )
    candidate_regions_by_native = {
        int(identifier): int(region)
        for identifier, region in zip(
            candidate.cell_ids.tolist(),
            candidate.tetrahedron_regions.tolist(),
            strict=True,
        )
    }
    target_native_by_target = {
        int(target_id): int(native_id)
        for native_id, target_id in cell_target_by_native.items()
    }
    target_regions = np.asarray(
        [
            candidate_regions_by_native[target_native_by_target[int(identifier)]]
            for block in target.blocks
            for identifier in np.asarray(block.global_ids, dtype=np.int64).tolist()
        ],
        dtype=np.int32,
    )
    proposal_metric_by_native: dict[int, np.ndarray] = {}
    for proposal in proposals:
        if isinstance(proposal, _SplitProposal):
            proposal_metric_by_native[int(proposal.native_vertex_id)] = np.asarray(
                proposal.metric, dtype=np.float64
            )
        elif (
            isinstance(proposal, Mapping)
            and "vertex" in proposal
            and "metric" in proposal
        ):
            proposal_metric_by_native[int(proposal["vertex"])] = np.asarray(
                proposal["metric"], dtype=np.float64
            )
        elif isinstance(proposal, Mapping) and proposal.get("survivor") is not None:
            # A moved collapse survivor carries the metric of its new carrier.
            proposal_metric_by_native[int(proposal["kept"])] = np.asarray(
                proposal["survivor"]["metric"], dtype=np.float64
            )
    periodic_metrics = {
        int(vertex_target_by_native[int(native_id)]): (
            proposal_metric_by_native[int(native_id)]
            if int(native_id) in proposal_metric_by_native
            else state.metric_by_vertex[int(native_id)]
        )
        for native_id in candidate.vertex_ids.tolist()
    }
    try:
        target_state = tet_mesh_periodic_state(target, target_regions)
        _validate_periodic_metric_values(target, periodic_metrics, target_state)
        periodic = tet_mesh_periodic_edit(
            source,
            target,
            transition,
            source_regions=source_regions,
            target_regions=target_regions,
            source_state=state.periodic_state,
            target_state=target_state,
        )
    except (TypeError, ValueError) as error:
        raise _PeriodicCandidateRejected(str(error)) from error
    return periodic, target_state


def _prepare_periodic_native_edit(
    state: _NativeState,
    native_edit: TetMeshEdit,
    metadata: dict[str, Any],
    /,
) -> tuple[TetMeshEdit, tuple[CellMesh, TetMeshPeriodicState] | None]:
    """Stage one native edit as a complete periodic quotient edit.

    Returns the edit with its periodic payload and, on a periodic lift, the
    staged target mesh with its native quotient state (committed together by
    ``_commit_periodic_target`` once the native edit applies).
    """
    source = state.target_mesh
    if source.periodic_topology is None:
        return native_edit, None
    candidate = _candidate_tetra_snapshot(state, native_edit)
    candidate_vertex_ids = set(map(int, candidate.vertex_ids.tolist()))
    candidate_cell_ids = set(map(int, candidate.cell_ids.tolist()))
    proposals = metadata.get("proposals", ())
    split_by_native_id = {
        int(proposal.native_vertex_id): proposal
        for proposal in proposals
        if isinstance(proposal, _SplitProposal)
    }
    relocation_by_native_id = {
        int(proposal["vertex"]): proposal
        for proposal in proposals
        if isinstance(proposal, Mapping) and "current_stencil" in proposal
    }
    vertex_target_by_native = {
        int(native_id): int(target_id)
        for native_id, target_id in state.vertex_target_ids.items()
        if int(native_id) in candidate_vertex_ids
    }
    for native_id, proposal in split_by_native_id.items():
        vertex_target_by_native[native_id] = int(proposal.target_vertex_id)
    if set(vertex_target_by_native) != set(map(int, candidate.vertex_ids.tolist())):
        raise _PeriodicCandidateRejected(
            "Periodic candidate vertex IDs do not close over the native edit."
        )

    cell_target_by_native, block_by_native = _periodic_edit_target_cell_authority(
        state, candidate, candidate_cell_ids, metadata
    )
    (
        provisional,
        edit_blocks,
        target_vertex_ids,
        target_points,
        target_cell_ids,
        relational_stencils,
        stencil_sources,
        stencil_weights,
        stencil_valid,
    ) = _periodic_edit_lifted_carrier(
        state,
        candidate,
        vertex_target_by_native,
        cell_target_by_native,
        block_by_native,
        split_by_native_id,
        relocation_by_native_id,
    )
    ordered_vertex_relations, changed_native_ids = _periodic_edit_vertex_relations(
        state, source, native_edit, target_vertex_ids, target_points, proposals
    )

    target_edge_keys = entity_keys(provisional, 1)
    target_face_keys = entity_keys(provisional, 2)
    cell_relations = _periodic_edit_cell_relations(
        state,
        source,
        native_edit,
        metadata,
        target_cell_ids,
        cell_target_by_native,
        changed_native_ids,
    )
    relations = (
        _relation_records(
            0,
            [row[0] for row in ordered_vertex_relations],
            [row[1] for row in ordered_vertex_relations],
            [row[2] for row in ordered_vertex_relations],
        ),
        _intermediate_relations(
            source,
            1,
            [tuple(int(v) for v in row if int(v) >= 0) for row in target_edge_keys],
            relational_stencils,
        ),
        _intermediate_relations(
            source,
            2,
            [tuple(int(v) for v in row if int(v) >= 0) for row in target_face_keys],
            relational_stencils,
        ),
        _relation_records(
            3,
            [row[0] for row in cell_relations],
            [row[1] for row in cell_relations],
            [row[2] for row in cell_relations],
        ),
    )
    transition = CellTopologyEdit(
        coordinates=target_points,
        vertex_global_ids=target_vertex_ids,
        blocks=edit_blocks,
        stencil_sources=stencil_sources,
        stencil_weights=stencil_weights,
        stencil_valid=stencil_valid,
        relations=relations,
    )
    try:
        target = stage_periodic_topology_edit(source, transition)
    except (TypeError, ValueError) as error:
        raise _PeriodicCandidateRejected(str(error)) from error
    if target is None:
        raise _PeriodicCandidateRejected(
            "Periodic source edit did not produce a target quotient."
        )

    periodic, target_state = _seal_periodic_edit_payload(
        state,
        source,
        target,
        transition,
        candidate,
        cell_target_by_native,
        vertex_target_by_native,
        proposals,
    )
    return replace(native_edit, periodic=periodic), (target, target_state)


def _commit_periodic_target(
    state: _NativeState, staged: tuple[CellMesh, TetMeshPeriodicState] | None, /
) -> None:
    """Bind the staged periodic target and its quotient state after an applied edit."""
    if staged is not None:
        state.target_mesh, state.periodic_state = staged


def _current_edge_controls(
    state: _NativeState, topology: _TetTopology, /
) -> tuple[dict[tuple[int, int], int], dict[tuple[int, int], bool]]:
    tables = _snapshot_tables(state)
    shared = topology is tables.topology
    if shared and tables.edge_controls is not None:
        return tables.edge_controls
    snapshot = state.snapshot
    vertex_ids = np.asarray(snapshot.vertex_ids, dtype=np.int64)
    segments = vertex_ids[np.asarray(snapshot.segments, dtype=np.int64)]
    segment_sources = np.asarray(snapshot.segment_sources, dtype=np.int64)
    protected_segments = np.asarray(snapshot.protected_segments, dtype=np.bool_)
    segment_data: dict[tuple[int, int], tuple[int, bool]] = {}
    for vertices, source_id, protected in zip(
        segments.tolist(),
        segment_sources.tolist(),
        protected_segments.tolist(),
        strict=True,
    ):
        key = _edge_key(vertices)
        segment_data[key] = (int(source_id), bool(protected))
    source_edge_key_by_id = {
        int(identifier): key for key, identifier in state.source_edge_ids.items()
    }
    target_ids = state.vertex_target_ids
    edge_classes = state.edge_classes
    protected_edge_ids = state.protected_edge_ids
    classes: dict[tuple[int, int], int] = {}
    protected: dict[tuple[int, int], bool] = {}
    for edge in topology.edge_cells:
        first, second = target_ids[edge[0]], target_ids[edge[1]]
        target_key = (first, second) if first <= second else (second, first)
        classes[edge] = int(edge_classes.get(target_key, 0))
        is_protected = target_key in protected_edge_ids
        segment = segment_data.get(edge)
        if segment is not None:
            source_id, segment_protected = segment
            is_protected |= segment_protected
            source_key = source_edge_key_by_id.get(source_id)
            if source_key is not None:
                classes[edge] = int(edge_classes.get(source_key, classes[edge]))
        protected[edge] = is_protected
    if shared:
        tables.edge_controls = (classes, protected)
    return classes, protected


def _metric_edge_table(
    state: _NativeState, topology: _TetTopology, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Snapshot points, vertex metrics and the metric lengths of the
    topology's edges in key order (shared, read-only, per snapshot)."""
    tables = _snapshot_tables(state)
    shared = topology is tables.topology
    if shared and tables.metric_table is not None:
        return tables.metric_table
    vertex_ids = np.asarray(state.snapshot.vertex_ids, dtype=np.int64)
    points = np.asarray(state.snapshot.points, dtype=np.float64)
    metrics = np.asarray(
        [state.metric_by_vertex[identifier] for identifier in vertex_ids.tolist()],
        dtype=np.float64,
    ).reshape((-1, 3, 3))
    if shared:
        edge_rows = _state_edge_rows(state)
    else:
        edge_rows = np.asarray(
            [
                [topology.vertex_row[first], topology.vertex_row[second]]
                for first, second in topology.edge_cells
            ],
            dtype=np.int64,
        ).reshape((-1, 2))
    lengths = metric_lengths(points, metrics, edge_rows)
    if not shared:
        return points, metrics, lengths
    metrics.setflags(write=False)
    lengths.setflags(write=False)
    tables.metric_table = (points, metrics, lengths)
    return tables.metric_table


def _periodic_entity_orbit_groups(
    state: _NativeState, dimension: int, /
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    tables = _snapshot_tables(state)
    if tables.orbit_groups is None:
        tables.orbit_groups = {}
    groups = tables.orbit_groups.get(dimension)
    if groups is None:
        groups = _entity_orbit_groups(state, dimension)
        tables.orbit_groups[dimension] = groups
    return groups


def _entity_orbit_groups(
    state: _NativeState, dimension: int, /
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    mesh = state.target_mesh
    if dimension < 0 or dimension > min(2, mesh.topological_dimension):
        raise ValueError("Metric entity dimension must identify a vertex, edge, or face.")
    if mesh.periodic_topology is None:
        if dimension == 0:
            native_keys = (
                (identifier,) for identifier in sorted(state.vertex_target_ids)
            )
        else:
            topology = _state_topology(state)
            if dimension == 1:
                native_keys = topology.edge_cells
            else:
                native_keys = topology.face_cells
        return tuple((key,) for key in sorted(native_keys))

    target_to_native = {
        int(target): int(native) for native, target in state.vertex_target_ids.items()
    }
    keys = np.asarray(entity_keys(mesh, dimension), dtype=np.int64)
    orbit_map = periodic_entity_orbit_map(mesh, dimension)
    quotient_rows = np.asarray(orbit_map.lifted_to_quotient, dtype=np.int64)
    if quotient_rows.shape != (keys.shape[0],):
        raise ValueError("Periodic quotient rows do not align with target entities.")
    groups: dict[int, list[tuple[int, ...]]] = defaultdict(list)
    for row in range(keys.shape[0]):
        key = keys[row]
        target_vertices = [
            int(key[column]) for column in range(key.shape[0]) if int(key[column]) >= 0
        ]
        try:
            ordered_native = sorted(
                target_to_native[identifier] for identifier in target_vertices
            )
        except KeyError as error:
            raise ValueError(
                "Periodic entity references an absent native vertex."
            ) from error
        if dimension == 0 and len(ordered_native) == 1:
            native_key = (ordered_native[0],)
        elif dimension == 1 and len(ordered_native) == 2:
            native_key = (ordered_native[0], ordered_native[1])
        elif dimension == 2 and len(ordered_native) == 3:
            native_key = (ordered_native[0], ordered_native[1], ordered_native[2])
        else:
            raise ValueError("Periodic native entity key has the wrong arity.")
        groups[int(quotient_rows[row])].append(native_key)
    result: list[tuple[tuple[int, ...], ...]] = []
    for quotient_row in sorted(groups):
        members = tuple(sorted(groups[quotient_row]))
        if len(set(members)) != len(members):
            raise ValueError("A periodic entity orbit repeats a lifted native entity.")
        result.append(members)
    return tuple(result)


def _periodic_edge_orbit_groups(
    state: _NativeState, /
) -> tuple[tuple[tuple[int, int], ...], ...]:
    tables = _snapshot_tables(state)
    if tables.edge_orbits is None:
        tables.edge_orbits = tuple(
            tuple(_edge_key(member) for member in orbit)
            for orbit in _periodic_entity_orbit_groups(state, 1)
        )
    return tables.edge_orbits


def _periodic_face_orbit_groups(
    state: _NativeState, /
) -> tuple[tuple[tuple[int, int, int], ...], ...]:
    tables = _snapshot_tables(state)
    if tables.face_orbits is None:
        tables.face_orbits = tuple(
            tuple(_face_key(member) for member in orbit)
            for orbit in _periodic_entity_orbit_groups(state, 2)
        )
    return tables.face_orbits


def _periodic_vertex_orbit_groups(state: _NativeState, /) -> tuple[tuple[int, ...], ...]:
    tables = _snapshot_tables(state)
    if tables.vertex_orbits is not None:
        return tables.vertex_orbits
    groups = []
    for orbit in _periodic_entity_orbit_groups(state, 0):
        if any(len(member) != 1 for member in orbit):
            raise ValueError("Periodic vertex orbit rows must contain one vertex each.")
        groups.append(tuple(member[0] for member in orbit))
    tables.vertex_orbits = tuple(groups)
    return tables.vertex_orbits


def _periodic_vertex_orbit_members(state: _NativeState, /) -> dict[int, tuple[int, ...]]:
    """Native vertex -> every lifted native member of its vertex orbit."""
    tables = _snapshot_tables(state)
    if tables.vertex_orbit_members is None:
        tables.vertex_orbit_members = {
            vertex: orbit
            for orbit in _periodic_vertex_orbit_groups(state)
            for vertex in orbit
        }
    return tables.vertex_orbit_members


def _periodic_vertex_quotient_ids(state: _NativeState, /) -> dict[int, int]:
    mesh = state.target_mesh
    if mesh.periodic_topology is None:
        return {int(target): int(target) for target in state.vertex_target_ids.values()}
    orbit_map = periodic_entity_orbit_map(mesh, 0)
    lifted = np.asarray(orbit_map.lifted_entity_ids, dtype=np.int64)
    quotient = np.asarray(orbit_map.quotient_entity_ids, dtype=np.int64)
    rows = np.asarray(orbit_map.lifted_to_quotient, dtype=np.int64)
    return {
        int(identifier): int(quotient[rows[row]])
        for row, identifier in enumerate(lifted.tolist())
    }


def _raise_fatal_edit_status(status: TetMeshEditStatus, operation: str, /) -> None:
    if status is TetMeshEditStatus.STALE_GENERATION:
        raise RuntimeError(f"Native tetra {operation} used a stale topology generation.")
    if status is TetMeshEditStatus.ALLOCATION_FAILURE:
        raise MemoryError(f"Native tetra {operation} allocation failed.")
    if status is TetMeshEditStatus.INDEX_OVERFLOW:
        raise OverflowError(
            f"Native tetra {operation} exhausted its exact identifier range."
        )


def _count_rejection(
    status: TetMeshEditStatus | None, counters: dict[str, int], count: int, /
) -> None:
    """Record one refused candidate; a refusal blocks its candidate, never the run.

    ``None`` is a host-side refusal: the candidate has no exact binary64
    realization of its source ancestry.
    """
    if status is TetMeshEditStatus.UNCERTAIN_PREDICATE:
        counters["rejected_uncertain"] += count
    elif status is TetMeshEditStatus.REJECTED_PROTECTED:
        counters["rejected_protected"] += count
    elif status is TetMeshEditStatus.REJECTED_TOPOLOGY:
        counters["rejected_topology"] += count
    else:
        counters["rejected_invalid"] += count
