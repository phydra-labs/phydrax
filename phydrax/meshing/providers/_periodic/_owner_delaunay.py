#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Any, cast, TYPE_CHECKING

import numpy as np
from jax.typing import ArrayLike

from ...._fingerprint import canonical_fingerprint
from ....discretization._cell_mesh import CellMesh
from ....geometry._source_identity import _numeric_entity_ids
from ..._periodic import PeriodicPointOrbits
from ._source import (
    _OwnerLocalPeriodicMeshAuthority,
    _PeriodicGraphCellPayload,
    _PeriodicGraphSourcePointPayload,
    _PeriodicGraphVertexCoordinateAncestryPayload,
    _PeriodicGraphVertexPayload,
    _PeriodicHaloCellPayload,
    NativePeriodicSource,
)


if TYPE_CHECKING:
    from ...._execution_runtime import ExecutionGroup
    from ....discretization._exact_power_geometry import ExactPowerCellGeometrySource
    from ....discretization._periodic_cell import PeriodicCell
    from ....discretization._view_support import OwnerLocalCellGeometry
    from ....lifecycle import CompositionEntry
    from ..._device_adaptation import (
        OwnerLocalAdaptivePartTransition,
        OwnerLocalPeriodicAdaptiveExecution,
    )
    from ..._lineage import VertexInterpolationStencil
    from ..._periodic import OwnerLocalPeriodicCandidate


def _owner_local_source_bank(
    points_value: ArrayLike,
    point_ids_value: ArrayLike,
    point_owner_ranks_value: ArrayLike,
    source_owned_value: ArrayLike,
    rank: int,
    execution_group: ExecutionGroup,
    source_manifest_id: str,
    axis_name: str,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, int]:
    from ...._execution_runtime import ExecutionGroup
    from ..._distribution import (
        _build_sharded_owner_directory,
        _owner_directory_lookup,
        _owner_exchange_message_banks,
        _owner_group_fail_if_any,
    )

    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    points = np.array(points_value, dtype=np.float64, copy=True)
    raw_ids = np.asarray(point_ids_value)
    raw_owners = np.asarray(point_owner_ranks_value)
    raw_owned = np.asarray(source_owned_value)
    members = execution_group.spec.process_indices
    parts = len(members)
    local_error = None
    if (
        points.ndim != 2
        or points.shape[1] not in (2, 3)
        or not np.all(np.isfinite(points))
        or raw_ids.shape != (points.shape[0],)
        or raw_ids.dtype.kind not in "iu"
        or raw_owners.shape != raw_ids.shape
        or raw_owners.dtype.kind not in "iu"
        or raw_owned.shape != raw_ids.shape
        or raw_owned.dtype != np.dtype(np.bool_)
        or isinstance(rank, (bool, np.bool_))
        or not isinstance(rank, (int, np.integer))
        or not 0 <= int(rank) < parts
        or not source_manifest_id
        or not isinstance(axis_name, str)
        or not axis_name.strip()
    ):
        local_error = "Owner-local periodic source banks are malformed."
    if (
        raw_ids.dtype.kind == "u"
        and raw_ids.size
        and int(np.max(raw_ids)) > np.iinfo(np.int64).max
    ):
        local_error = "Owner-local periodic source IDs exceed int64."
    if raw_owners.size and (np.any(raw_owners < 0) or np.any(raw_owners >= parts)):
        local_error = "Owner-local periodic source ranks are outside the group."
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic source bank"
    )
    rank_ = int(rank)
    identifiers = raw_ids.astype(np.int64, copy=False)
    owners = raw_owners.astype(np.int32, copy=False)
    owned = np.asarray(raw_owned, dtype=np.bool_)
    if np.unique(identifiers).size != identifiers.size or np.any(
        owned != (owners == rank_)
    ):
        local_error = "Owner-local periodic source ownership is inconsistent."
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic source ownership"
    )
    order = np.argsort(identifiers, kind="stable")
    identifiers = identifiers[order]
    owners = owners[order]
    owned = owned[order]
    points = points[order]
    source_shard = _build_sharded_owner_directory(
        identifiers[owned],
        rank_,
        parts,
        execution_group,
        axis_name,
        source_manifest_id,
        "source-points",
    )
    shard_ids, shard_owners, source_directory_id, total_count, _ = source_shard
    resolved_owners = _owner_directory_lookup(
        identifiers,
        shard_ids,
        shard_owners,
        rank_,
        parts,
        execution_group,
        axis_name,
        "source-points",
    )
    local_error = (
        None
        if np.array_equal(resolved_owners, owners)
        else "Local periodic source owners differ from the collective directory."
    )
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic source lookup"
    )

    outgoing_requests = []
    for owner in range(parts):
        selected = (owners == owner) & (owner != rank_)
        outgoing_requests.append(
            identifiers[selected, None]
            if np.any(selected)
            else np.zeros((0, 1), dtype=np.int64)
        )
    incoming_requests = _owner_exchange_message_banks(
        tuple(outgoing_requests), rank_, execution_group, axis_name
    )
    owned_rows = {
        int(identifier): row for row, identifier in enumerate(identifiers) if owned[row]
    }
    outgoing_points = [
        np.zeros((0, points.shape[1]), dtype=np.float64) for _ in range(parts)
    ]
    local_error = None
    for requester, requests in incoming_requests.items():
        request_ids = np.asarray(requests, dtype=np.int64)
        if request_ids.ndim != 2 or request_ids.shape[1] != 1:
            local_error = "Periodic source coordinate request rows are malformed."
            continue
        positions = [
            owned_rows.get(int(identifier), -1) for identifier in request_ids[:, 0]
        ]
        if any(position < 0 for position in positions):
            local_error = "A periodic source owner lacks a requested authored site."
            continue
        outgoing_points[requester] = points[np.asarray(positions, dtype=np.int64)]
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic source coordinate request"
    )
    incoming_points = _owner_exchange_message_banks(
        tuple(outgoing_points), rank_, execution_group, axis_name
    )
    local_rows = {int(identifier): row for row, identifier in enumerate(identifiers)}
    local_error = None
    for owner, values in incoming_points.items():
        coordinates = np.asarray(values, dtype=np.float64)
        requested_ids = np.asarray(outgoing_requests[owner], dtype=np.int64)[:, 0]
        if coordinates.shape != (requested_ids.size, points.shape[1]):
            local_error = (
                "Periodic source coordinate replies do not match their requests."
            )
            continue
        for identifier, coordinate in zip(requested_ids, coordinates, strict=True):
            row = local_rows[int(identifier)]
            if not np.array_equal(points[row], coordinate):
                local_error = (
                    "A periodic source ghost coordinate differs from its exact owner."
                )
                continue
            points[row] = coordinate
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic source coordinates"
    )
    return (
        points,
        identifiers,
        owners,
        shard_ids,
        shard_owners,
        source_directory_id,
        total_count,
    )


def _owner_local_periodic_bounds(
    triangulation: Any,
    dimension: int,
    local_owned_sites: bool,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[tuple[tuple[np.ndarray, np.ndarray] | None, ...], float]:
    from ..._distribution import (
        _owner_group_allgather,
        _owner_group_fail_if_any,
    )

    record = np.zeros((2 + 2 * dimension,), dtype=np.float64)
    local_error = None
    has_owned = bool(triangulation.has_owned_sites)
    if has_owned != local_owned_sites:
        local_error = "Native periodic bounds do not match local source ownership."
    if has_owned:
        lower = np.asarray(triangulation.owner_fractional_lower, dtype=np.float64)
        upper = np.asarray(triangulation.owner_fractional_upper, dtype=np.float64)
        margin = float(triangulation.certified_margin)
        if (
            lower.shape != (dimension,)
            or upper.shape != (dimension,)
            or not np.all(np.isfinite(lower))
            or not np.all(np.isfinite(upper))
            or np.any(lower > upper)
            or not np.isfinite(margin)
            or margin <= 0.0
        ):
            local_error = "Native periodic owner bounds or margin are malformed."
        else:
            record[0] = 1.0
            record[1] = margin
            record[2 : 2 + dimension] = lower
            record[2 + dimension :] = upper
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        axis_name,
        "native periodic owner bounds",
    )
    gathered = _owner_group_allgather(record, execution_group, axis_name)
    bounds: list[tuple[np.ndarray, np.ndarray] | None] = []
    margins: list[float] = []
    for row in gathered:
        flag = row[0]
        if flag not in (0.0, 1.0):
            raise ValueError("Collective native owner-bound flags are malformed.")
        if flag == 0.0:
            bounds.append(None)
            continue
        lower = np.asarray(row[2 : 2 + dimension], dtype=np.float64)
        upper = np.asarray(row[2 + dimension :], dtype=np.float64)
        if (
            not np.all(np.isfinite(lower))
            or not np.all(np.isfinite(upper))
            or np.any(lower > upper)
        ):
            raise ValueError("Collective native owner AABBs are malformed.")
        bounds.append((lower, upper))
        margins.append(float(row[1]))
    if not margins:
        raise ValueError("Periodic owner-local generation has no owned source sites.")
    return tuple(bounds), min(margins)


def _owner_local_periodic_support_exchange(
    triangulation: Any,
    points: np.ndarray,
    point_ids: np.ndarray,
    source_owned: np.ndarray,
    owner_bounds: tuple[tuple[np.ndarray, np.ndarray] | None, ...],
    rank: int,
    execution_group: ExecutionGroup,
    candidate_revision: int,
    lattice: np.ndarray,
    axis_name: str,
    /,
) -> tuple[tuple[tuple[int, np.ndarray, np.ndarray], ...], str]:
    from .... import _meshcore as meshcore
    from ..._distribution import (
        _owner_exchange_message_banks,
        _owner_group_fail_if_any,
        _periodic_support_owner_routes,
    )

    dimension = points.shape[1]
    arity = dimension + 1
    local_error = None
    vertices = np.asarray(triangulation.vertices, dtype=np.int64)
    shifts = np.asarray(triangulation.shifts, dtype=np.int32)
    support = np.asarray(triangulation.support_cell_mask, dtype=np.bool_)
    lower = np.asarray(triangulation.support_fractional_lower, dtype=np.float64)
    upper = np.asarray(triangulation.support_fractional_upper, dtype=np.float64)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != arity
        or shifts.shape != (vertices.shape[0], arity, dimension)
        or support.shape != (vertices.shape[0],)
        or lower.shape != (vertices.shape[0], dimension)
        or upper.shape != lower.shape
        or np.any((vertices < 0) | (vertices >= point_ids.size))
        or np.any(~np.isfinite(lower) | ~np.isfinite(upper))
        or np.any(lower > upper)
    ):
        local_error = "Native periodic support candidates are malformed."
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic support candidates"
    )
    support_rows = np.flatnonzero(support)
    routes = _periodic_support_owner_routes(
        lower[support_rows],
        upper[support_rows],
        owner_bounds,
        (True,) * dimension,
    )
    float_width = arity * dimension
    integer_width = 1 + arity + arity * dimension
    outgoing_points = [
        np.zeros((0, float_width), dtype=np.float64) for _ in range(len(owner_bounds))
    ]
    outgoing_identities = [
        np.zeros((0, integer_width), dtype=np.int64) for _ in range(len(owner_bounds))
    ]
    for owner, route_rows in enumerate(routes):
        if owner == rank or route_rows.size == 0:
            continue
        cell_rows = support_rows[route_rows]
        cell_vertices = vertices[cell_rows]
        cell_points = points[cell_vertices]
        cell_ids = point_ids[cell_vertices]
        cell_shifts = shifts[cell_rows]
        outgoing_points[owner] = cell_points.reshape((-1, float_width))
        identities = np.empty((cell_rows.size, integer_width), dtype=np.int64)
        identities[:, 0] = cell_rows
        identities[:, 1 : 1 + arity] = cell_ids
        identities[:, 1 + arity :] = cell_shifts.reshape(
            (cell_rows.size, arity * dimension)
        )
        outgoing_identities[owner] = identities
    incoming_points = _owner_exchange_message_banks(
        tuple(outgoing_points), rank, execution_group, axis_name
    )
    incoming_identities = _owner_exchange_message_banks(
        tuple(outgoing_identities), rank, execution_group, axis_name
    )
    local_error = (
        None
        if set(incoming_points) == set(incoming_identities)
        else "Periodic support query point/identity channels disagree."
    )
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic support request channels"
    )

    owned_points = points[source_owned]
    owned_ids = point_ids[source_owned]
    owned_rows = {int(identifier): row for row, identifier in enumerate(owned_ids)}
    response_ids = [np.zeros((0, 1), dtype=np.int64) for _ in range(len(owner_bounds))]
    response_points = [
        np.zeros((0, dimension), dtype=np.float64) for _ in range(len(owner_bounds))
    ]
    hit_records: list[tuple[int, int, int, tuple[int, ...], int]] = []
    for requester, identity_bank in incoming_identities.items():
        identities = np.asarray(identity_bank, dtype=np.int64)
        coordinate_bank = np.asarray(incoming_points[requester], dtype=np.float64)
        if (
            identities.ndim != 2
            or identities.shape[1] != integer_width
            or coordinate_bank.shape != (identities.shape[0], float_width)
        ):
            local_error = "Periodic support request banks are malformed."
            continue
        cell_points = coordinate_bank.reshape((-1, arity, dimension))
        cell_ids = identities[:, 1 : 1 + arity]
        cell_shifts = (
            identities[:, 1 + arity :]
            .reshape((-1, arity, dimension))
            .astype(np.int32, copy=False)
        )
        try:
            hits = meshcore.periodic_owner_support_query(
                cell_points,
                cell_ids,
                cell_shifts,
                owned_points,
                owned_ids,
                lattice,
                candidate_revision,
            )
        except Exception as error:
            local_error = f"Exact periodic support query failed: {error}"
            continue
        if (
            hits.candidate_revision != candidate_revision
            or np.any(np.asarray(hits.predicate_signs, dtype=np.int8) < 0)
            or np.any(
                (np.asarray(hits.cell_rows, dtype=np.int64) < 0)
                | (np.asarray(hits.cell_rows, dtype=np.int64) >= identities.shape[0])
            )
        ):
            local_error = "Exact periodic support query returned stale or invalid hits."
            continue
        hit_rows = np.asarray(hits.cell_rows, dtype=np.int64)
        hit_ids = np.asarray(hits.point_global_ids, dtype=np.int64)
        hit_shifts = np.asarray(hits.image_shifts, dtype=np.int32)
        hit_signs = np.asarray(hits.predicate_signs, dtype=np.int8)
        hit_records.extend(
            (
                requester,
                int(identities[int(cell_row), 0]),
                int(identifier),
                tuple(
                    int(value)
                    for value in np.asarray(winding, dtype=np.int64)
                    .reshape((-1,))
                    .tolist()
                ),
                int(sign),
            )
            for cell_row, identifier, winding, sign in zip(
                hit_rows, hit_ids, hit_shifts, hit_signs, strict=True
            )
        )
        unique_ids = np.unique(hit_ids)
        positions = [owned_rows.get(int(identifier), -1) for identifier in unique_ids]
        if any(position < 0 for position in positions):
            local_error = "A periodic support owner cannot resolve a returned site ID."
            continue
        response_ids[requester] = unique_ids[:, None]
        response_points[requester] = owned_points[np.asarray(positions, dtype=np.int64)]
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic exact support query"
    )
    incoming_ids = _owner_exchange_message_banks(
        tuple(response_ids), rank, execution_group, axis_name
    )
    incoming_coordinates = _owner_exchange_message_banks(
        tuple(response_points), rank, execution_group, axis_name
    )
    local_error = (
        None
        if set(incoming_ids) == set(incoming_coordinates)
        else "Periodic support reply point/identity channels disagree."
    )
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic support reply channels"
    )
    offers = tuple(
        (
            owner,
            np.asarray(incoming_ids[owner], dtype=np.int64).reshape(-1),
            np.asarray(incoming_coordinates[owner], dtype=np.float64),
        )
        for owner in sorted(incoming_ids)
    )
    query_digest = canonical_fingerprint(
        {
            "candidate_revision": candidate_revision,
            "local_rank": rank,
            "requests": tuple(
                (
                    owner,
                    outgoing_identities[owner],
                    outgoing_points[owner],
                )
                for owner in range(len(owner_bounds))
                if owner != rank and outgoing_identities[owner].shape[0]
            ),
            "hits": tuple(sorted(hit_records)),
        }
    )
    return offers, query_digest


def _owner_local_periodic_delaunay_candidate(
    source: NativePeriodicSource,
    source_owner_ranks: ArrayLike,
    source_owned: ArrayLike,
    rank: int,
    execution_group: ExecutionGroup,
    source_manifest_id: str,
    /,
    *,
    initial_margin: float = 1.0,
    axis_name: str = "periodic_owner_closure",
) -> dict[str, Any]:
    from .... import _meshcore as meshcore
    from ...._execution_runtime import ExecutionGroup
    from ..._distribution import (
        _owner_directory_lookup,
        _owner_group_allgather,
        _owner_group_fail_if_any,
    )
    from ..._periodic import PeriodicPointOrbits

    if not isinstance(source, NativePeriodicSource) or not isinstance(
        source.domain, PeriodicPointOrbits
    ):
        raise TypeError(
            "Owner-local periodic Delaunay requires NativePeriodicSource point orbits."
        )
    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    if (
        isinstance(rank, (bool, np.bool_))
        or not isinstance(rank, (int, np.integer))
        or not source_manifest_id
        or not isinstance(axis_name, str)
        or not axis_name.strip()
    ):
        raise ValueError("Owner-local periodic execution identity is malformed.")
    dimension = source.ambient_dimension
    margin = float(initial_margin)
    if not np.isfinite(margin) or margin <= 0.0:
        raise ValueError("initial_margin must be finite and positive.")
    identity_digest = canonical_fingerprint(
        {
            "source_manifest": source_manifest_id,
            "source_id": source.source_id,
            "source_revision": source.source_revision,
            "periodic_cell": source.domain.cell.cell_id,
            "dimension": dimension,
        }
    )
    identity_records = _owner_group_allgather(
        np.frombuffer(bytes.fromhex(identity_digest), dtype=np.uint8),
        execution_group,
        axis_name,
    )
    if any(
        np.asarray(record, dtype=np.uint8).tobytes().hex() != identity_digest
        for record in identity_records
    ):
        raise ValueError(
            "Owner-local periodic ranks supplied different source authority."
        )
    (
        points,
        point_ids,
        point_owners,
        source_directory_ids,
        source_directory_owners,
        source_directory_id,
        source_count,
    ) = _owner_local_source_bank(
        source.domain.points,
        source.domain.point_ids,
        source_owner_ranks,
        source_owned,
        int(rank),
        execution_group,
        source_manifest_id,
        axis_name,
    )
    if source_count == 0:
        raise ValueError(
            "Owner-local periodic generation requires authored source sites."
        )
    rank_ = int(rank)
    owned = point_owners == rank_
    lattice = np.ascontiguousarray(
        np.asarray(source.domain.cell.vectors, dtype=np.float64)
    )
    inverse = np.ascontiguousarray(
        np.asarray(source.domain.cell.inverse_vectors, dtype=np.float64)
    )
    candidate_revision = 0
    collective_rounds: list[str] = []
    while True:
        fractional = np.ascontiguousarray(
            np.asarray(source.domain.cell.fractional(points), dtype=np.float64)
        )
        triangulation = meshcore.periodic_delaunay_local(
            points,
            fractional,
            point_ids,
            point_owners,
            rank_,
            lattice,
            inverse,
            initial_margin=margin,
        )
        owner_bounds, global_margin = _owner_local_periodic_bounds(
            triangulation,
            dimension,
            bool(np.any(owned)),
            execution_group,
            axis_name,
        )
        if np.any(owned) and np.asarray(triangulation.cell_ids).size == 0:
            local_error = "Native periodic Delaunay omitted cells for an owned site."
        else:
            local_error = None
        _owner_group_fail_if_any(
            local_error, execution_group, axis_name, "periodic local triangulation"
        )
        offers, local_query_digest = _owner_local_periodic_support_exchange(
            triangulation,
            points,
            point_ids,
            owned,
            owner_bounds,
            rank_,
            execution_group,
            candidate_revision,
            lattice,
            axis_name,
        )
        offered_ids = (
            np.concatenate(tuple(ids for _, ids, _ in offers))
            if offers
            else np.zeros((0,), dtype=np.int64)
        )
        offered_owners = (
            np.concatenate(
                tuple(
                    np.full((ids.size,), owner, dtype=np.int32)
                    for owner, ids, _ in offers
                )
            )
            if offers
            else np.zeros((0,), dtype=np.int32)
        )
        resolved_owners = _owner_directory_lookup(
            offered_ids,
            source_directory_ids,
            source_directory_owners,
            rank_,
            len(execution_group.spec.process_indices),
            execution_group,
            axis_name,
            "source-points",
        )
        local_error = (
            None
            if np.array_equal(resolved_owners, offered_owners)
            else "Periodic support replies disagree with source ownership."
        )
        _owner_group_fail_if_any(
            local_error, execution_group, axis_name, "periodic support ownership"
        )
        local_rows = {int(identifier): row for row, identifier in enumerate(point_ids)}
        new_records: dict[int, tuple[int, np.ndarray]] = {}
        local_error = None
        for owner, identifiers, coordinates in offers:
            if coordinates.shape != (identifiers.size, dimension):
                local_error = "Periodic support coordinate replies are malformed."
                continue
            for identifier, coordinate in zip(identifiers, coordinates, strict=True):
                row = local_rows.get(int(identifier))
                if row is not None:
                    if point_owners[row] != owner or not np.array_equal(
                        points[row], coordinate
                    ):
                        local_error = (
                            "Periodic support returned a conflicting authored point."
                        )
                    else:
                        points[row] = coordinate
                else:
                    previous = new_records.get(int(identifier))
                    if previous is not None and (
                        previous[0] != owner
                        or not np.array_equal(previous[1], coordinate)
                    ):
                        local_error = (
                            "Periodic support returned conflicting point owners."
                        )
                    else:
                        new_records[int(identifier)] = (owner, coordinate.copy())
        _owner_group_fail_if_any(
            local_error, execution_group, axis_name, "periodic support point merge"
        )
        new_ids = np.asarray(sorted(new_records), dtype=np.int64)
        new_points = (
            np.asarray([new_records[int(identifier)][1] for identifier in new_ids])
            if new_ids.size
            else np.zeros((0, dimension), dtype=np.float64)
        )
        new_owners = (
            np.asarray(
                [new_records[int(identifier)][0] for identifier in new_ids],
                dtype=np.int32,
            )
            if new_ids.size
            else np.zeros((0,), dtype=np.int32)
        )
        global_new_counts = _owner_group_allgather(
            np.asarray([new_ids.size], dtype=np.int64), execution_group, axis_name
        )
        digest_records = _owner_group_allgather(
            np.frombuffer(bytes.fromhex(local_query_digest), dtype=np.uint8),
            execution_group,
            axis_name,
        )
        collective_rounds.append(
            canonical_fingerprint(
                {
                    "candidate_revision": candidate_revision,
                    "rank_query_digests": tuple(
                        np.asarray(record, dtype=np.uint8).tobytes().hex()
                        for record in digest_records
                    ),
                }
            )
        )
        if int(np.sum(global_new_counts)) == 0:
            break
        if new_ids.size:
            points = np.concatenate((points, new_points), axis=0)
            point_ids = np.concatenate((point_ids, new_ids))
            point_owners = np.concatenate((point_owners, new_owners))
            order = np.argsort(point_ids, kind="stable")
            points, point_ids, point_owners = (
                points[order],
                point_ids[order],
                point_owners[order],
            )
            owned = point_owners == rank_
        candidate_revision += 1
    shell_certificate = {
        "source_manifest_id": source_manifest_id,
        "source_directory_id": source_directory_id,
        "periodic_cell_id": source.domain.cell.cell_id,
        "candidate_revision": candidate_revision,
        "candidate_revision_id": canonical_fingerprint(
            {
                "kind": "owner-local-periodic-candidate",
                "source_manifest": source_manifest_id,
                "source_directory": source_directory_id,
                "periodic_cell": source.domain.cell.cell_id,
                "support_rounds": tuple(collective_rounds),
            }
        ),
        "certified_periodic_margin": global_margin,
        "owner_fractional_bounds": tuple(
            None if bounds is None else (bounds[0].copy(), bounds[1].copy())
            for bounds in owner_bounds
        ),
        "support_rounds": tuple(collective_rounds),
    }
    return {
        "triangulation": triangulation,
        "points": points,
        "point_ids": point_ids,
        "point_owner_ranks": point_owners,
        "source_owned": owned,
        "source_count": source_count,
        "source_directory_id": source_directory_id,
        "source_manifest_id": source_manifest_id,
        "candidate_revision_id": shell_certificate["candidate_revision_id"],
        "certified_periodic_margin": global_margin,
        "source_directory_bucket_ids": source_directory_ids,
        "source_directory_bucket_owners": source_directory_owners,
        "periodic_shell_certificate": shell_certificate,
    }


def _measure_periodic_delaunay_cells(
    point_ids: np.ndarray,
    source_rows: np.ndarray,
    cell_vertex_shifts: np.ndarray,
    vertex_row_by_key: dict[tuple[int, tuple[int, ...]], int],
    exact_vertex_bank: tuple[tuple[Fraction, ...], ...],
    dimension: int,
    /,
) -> tuple[np.ndarray, np.ndarray, tuple[Fraction, ...], np.ndarray]:
    """Bind lifted cell corner routes and prove positive exact simplex measures."""
    cell_count, arity = source_rows.shape
    cells = np.empty((cell_count, arity), dtype=np.int32)
    cell_measures = np.empty((cell_count,), dtype=np.float64)
    exact_cell_measures: list[Fraction] = []
    cell_windings = np.empty((cell_count, dimension), dtype=np.int64)
    for cell in range(cell_count):
        exact_cell_points = []
        anchor_local = min(
            range(arity),
            key=lambda local: (
                int(point_ids[int(source_rows[cell, local])]),
                tuple(int(value) for value in cell_vertex_shifts[cell, local]),
            ),
        )
        cell_windings[cell] = cell_vertex_shifts[cell, anchor_local]
        for local in range(arity):
            key = (
                int(point_ids[int(source_rows[cell, local])]),
                tuple(int(value) for value in cell_vertex_shifts[cell, local]),
            )
            cells[cell, local] = vertex_row_by_key[key]
            exact_cell_points.append(exact_vertex_bank[int(cells[cell, local])])
        origin = exact_cell_points[0]
        edges = tuple(
            tuple(
                exact_cell_points[row][axis] - origin[axis] for axis in range(dimension)
            )
            for row in range(1, arity)
        )
        if dimension == 2:
            determinant = edges[0][0] * edges[1][1] - edges[0][1] * edges[1][0]
            measure = determinant / 2
        else:
            first, second, third = edges
            determinant = (
                first[0] * (second[1] * third[2] - second[2] * third[1])
                - first[1] * (second[0] * third[2] - second[2] * third[0])
                + first[2] * (second[0] * third[1] - second[1] * third[0])
            )
            measure = determinant / 6
        if measure <= 0:
            raise ValueError("Native periodic simplex has nonpositive exact measure.")
        exact_cell_measures.append(measure)
        cell_measures[cell] = float(measure)
    return cells, cell_measures, tuple(exact_cell_measures), cell_windings


def _owner_local_periodic_delaunay_mesh_data(
    source: NativePeriodicSource,
    candidate: dict[str, Any],
    rank: int,
    /,
) -> dict[str, Any]:
    from fractions import Fraction

    from ....discretization._cell_mesh import CellBlock
    from ....discretization._periodic_topology import _entity_vertex_rows
    from ....discretization.fem._reference import lagrange_element

    if not isinstance(source.domain, PeriodicPointOrbits):
        raise TypeError("Owner-local Delaunay output requires periodic point orbits.")
    domain = source.domain
    triangulation = candidate["triangulation"]
    points = np.asarray(candidate["points"], dtype=np.float64)
    point_ids = np.asarray(candidate["point_ids"], dtype=np.int64)
    point_owners = np.asarray(candidate["point_owner_ranks"], dtype=np.int32)
    source_owned = np.asarray(candidate["source_owned"], dtype=np.bool_)
    dimension = domain.ambient_dimension
    arity = dimension + 1
    raw_cells = np.asarray(triangulation.vertices, dtype=np.int64)
    raw_shifts = np.asarray(triangulation.shifts, dtype=np.int64)
    raw_cell_ids = np.asarray(triangulation.cell_ids, dtype=np.int64)
    raw_cell_owners = np.asarray(triangulation.cell_owner_ranks, dtype=np.int32)
    raw_support = np.asarray(triangulation.support_cell_mask, dtype=np.bool_)
    if (
        points.ndim != 2
        or points.shape[1] != dimension
        or point_ids.shape != (points.shape[0],)
        or point_owners.shape != point_ids.shape
        or source_owned.shape != point_ids.shape
        or not np.array_equal(source_owned, point_owners == rank)
        or raw_cells.ndim != 2
        or raw_cells.shape[1] != arity
        or raw_shifts.shape != (raw_cells.shape[0], arity, dimension)
        or raw_cell_ids.shape != (raw_cells.shape[0],)
        or raw_cell_owners.shape != raw_cell_ids.shape
        or raw_support.shape != raw_cell_ids.shape
    ):
        raise ValueError("Owner-local periodic Delaunay output arrays are malformed.")
    if np.any((raw_cell_owners == rank) & ~raw_support):
        raise ValueError("A locally owned periodic cell is absent from support closure.")
    selected = np.flatnonzero(raw_support)
    cell_order = np.argsort(raw_cell_ids[selected], kind="stable")
    selected = selected[cell_order]
    cell_ids = raw_cell_ids[selected]
    cell_owner_ranks = raw_cell_owners[selected]
    source_rows = raw_cells[selected]
    cell_vertex_shifts = raw_shifts[selected]
    raw_key_ids = np.asarray(triangulation.cell_key_ids, dtype=np.int64)[selected]
    raw_relative = np.asarray(triangulation.cell_key_relative_shifts, dtype=np.int64)[
        selected
    ]
    if raw_key_ids.shape != (selected.size, arity) or raw_relative.shape != (
        selected.size,
        arity,
        dimension,
    ):
        raise ValueError("Native periodic quotient cell keys are malformed.")

    vertex_keys = tuple(
        sorted(
            {
                (
                    int(point_ids[int(source_rows[cell, local])]),
                    tuple(int(value) for value in cell_vertex_shifts[cell, local]),
                )
                for cell in range(selected.size)
                for local in range(arity)
            }
        )
    )
    vertex_key_text = tuple(
        canonical_fingerprint(
            {
                "kind": "periodic-delaunay-lifted-vertex",
                "source": source.source_id,
                "revision": source.source_revision,
                "periodic_cell": domain.cell.cell_id,
                "site": identifier,
                "winding": winding,
            }
        )
        for identifier, winding in vertex_keys
    )
    unsorted_vertex_ids = np.asarray(
        _numeric_entity_ids(
            "periodic-delaunay-lifted-vertex",
            vertex_key_text,
            tuple(() for _ in vertex_key_text),
        ),
        dtype=np.int64,
    )
    vertex_order = np.argsort(unsorted_vertex_ids, kind="stable")
    vertex_ids = unsorted_vertex_ids[vertex_order]
    vertex_keys = tuple(vertex_keys[int(row)] for row in vertex_order)
    vertex_row_by_key = {key: row for row, key in enumerate(vertex_keys)}
    source_row_by_id = {int(identifier): row for row, identifier in enumerate(point_ids)}
    lattice = np.asarray(domain.cell.vectors, dtype=np.float64)
    exact_vertex_coordinates: list[tuple[Fraction, ...]] = []
    vertex_coordinates = np.empty((len(vertex_keys), dimension), dtype=np.float64)
    for vertex, (identifier, winding) in enumerate(vertex_keys):
        source_row = source_row_by_id[identifier]
        exact_coordinates = []
        for axis in range(dimension):
            base = Fraction.from_float(float(points[source_row, axis]))
            translation = sum(
                (
                    Fraction.from_float(float(lattice[lattice_axis, axis]))
                    * winding[lattice_axis]
                    for lattice_axis in range(dimension)
                ),
                Fraction(0),
            )
            exact = base + translation
            exact_coordinates.append(exact)
            vertex_coordinates[vertex, axis] = (
                float(points[source_row, axis]) if translation == 0 else float(exact)
            )
        exact_vertex_coordinates.append(tuple(exact_coordinates))
    exact_vertex_bank = tuple(exact_vertex_coordinates)
    vertex_source_ids = np.asarray(
        [identifier for identifier, _ in vertex_keys], dtype=np.int64
    )
    vertex_absolute_windings = np.asarray(
        [winding for _, winding in vertex_keys], dtype=np.int64
    ).reshape((-1, dimension))
    owner_by_point_id = {
        int(identifier): int(owner)
        for identifier, owner in zip(point_ids, point_owners, strict=True)
    }
    vertex_owner_ranks = np.asarray(
        [owner_by_point_id[int(identifier)] for identifier in vertex_source_ids],
        dtype=np.int32,
    )
    vertex_rows = np.arange(vertex_ids.size, dtype=np.int64)
    coordinate_rows = np.arange(vertex_ids.size, dtype=np.int64)
    cells, cell_measures, exact_cell_measures, cell_windings = (
        _measure_periodic_delaunay_cells(
            point_ids,
            source_rows,
            cell_vertex_shifts,
            vertex_row_by_key,
            exact_vertex_bank,
            dimension,
        )
    )

    cell_rows = np.arange(cell_ids.size, dtype=np.int64)
    cell_kind = "triangle" if dimension == 2 else "tetrahedron"
    element = lagrange_element(cell_kind, 1)
    geometry_layout_id = canonical_fingerprint(
        {
            "kind": "owner-local-periodic-simplex-layout",
            "cell_kind": cell_kind,
            "element": element.element_id,
            "dimension": dimension,
        }
    )
    blocks: tuple[dict[str, Any], ...]
    local_entity_ids: dict[int, np.ndarray] = {}
    entity_vertex_offsets: dict[int, np.ndarray] = {}
    entity_vertex_values: dict[int, np.ndarray] = {}
    mesh = None
    if cell_ids.size:
        from ....discretization._cell_mesh import CellMesh

        block = CellBlock("periodic", cell_kind, cells, global_ids=cell_ids)
        mesh = CellMesh(
            vertex_coordinates,
            (block,),
            vertex_global_ids=vertex_ids,
        )
        entity_vertices = _entity_vertex_rows(mesh)
        for degree, rows_at_degree in enumerate(entity_vertices):
            entity_set = mesh.entity_set(degree)
            identifiers = np.asarray(entity_set.entity_ids, dtype=np.int64)
            if degree == 0:
                ordered_rows = np.arange(vertex_ids.size, dtype=np.int64)
            elif degree == dimension:
                ordered_rows = np.arange(cell_ids.size, dtype=np.int64)
                if not np.array_equal(identifiers, cell_ids):
                    raise ValueError(
                        "Local periodic simplex row order changed its cell IDs."
                    )
            else:
                ordered_rows = np.argsort(identifiers, kind="stable")
            local_entity_ids[degree] = identifiers[ordered_rows]
            offsets = np.zeros((ordered_rows.size + 1,), dtype=np.int64)
            values: list[np.ndarray] = []
            for local_row, entity_row in enumerate(ordered_rows):
                vertices_ = np.asarray(rows_at_degree[int(entity_row)], dtype=np.int64)
                values.append(vertices_.astype(np.int32, copy=False))
                offsets[local_row + 1] = offsets[local_row] + vertices_.size
            entity_vertex_offsets[degree] = offsets
            entity_vertex_values[degree] = (
                np.concatenate(values).astype(np.int32, copy=False)
                if values
                else np.zeros((0,), dtype=np.int32)
            )
        blocks = (
            {
                "name": "periodic",
                "cell_kind": cell_kind,
                "cell_rows": cell_rows,
                "cell_ids": cell_ids,
                "vertices": cells,
                "vertex_valid": np.ones(cells.shape, dtype=np.bool_),
                "coordinate_routes": cells,
                "element": element,
                "element_rows": cell_rows.astype(np.int32),
                "source_cell_ids": cell_ids,
                "chart_arguments": None,
                "cell_measures": cell_measures,
                "face_ids": None,
                "cell_face_offsets": None,
                "cell_face_values": None,
                "cell_face_signs": None,
                "face_vertex_offsets": None,
                "face_vertex_values": None,
                "cell_vertex_shifts": cell_vertex_shifts,
            },
        )
    else:
        for degree in range(dimension + 1):
            local_entity_ids[degree] = np.zeros((0,), dtype=np.int64)
            entity_vertex_offsets[degree] = np.zeros((1,), dtype=np.int64)
            entity_vertex_values[degree] = np.zeros((0,), dtype=np.int32)
        blocks = ()
    key_offsets = np.arange(cell_ids.size + 1, dtype=np.int64) * arity
    support_lower = np.asarray(triangulation.support_fractional_lower, dtype=np.float64)[
        selected
    ]
    support_upper = np.asarray(triangulation.support_fractional_upper, dtype=np.float64)[
        selected
    ]
    return {
        "cell_rows": cell_rows,
        "cell_ids": cell_ids,
        "owned": cell_owner_ranks == rank,
        "cell_measures": cell_measures,
        "exact_cell_measures": exact_cell_measures,
        "cell_owner_ranks": cell_owner_ranks,
        "support_cell_mask": np.ones(cell_ids.shape, dtype=np.bool_),
        "vertices": cells,
        "vertex_valid": np.ones(cells.shape, dtype=np.bool_),
        "vertex_rows": vertex_rows,
        "vertex_ids": vertex_ids,
        "vertex_coordinates": vertex_coordinates,
        "exact_vertex_coordinates": exact_vertex_bank,
        "vertex_source_ids": vertex_source_ids,
        "vertex_owner_ranks": vertex_owner_ranks,
        "vertex_absolute_windings": vertex_absolute_windings,
        "coordinate_rows": coordinate_rows,
        "coordinates": vertex_coordinates.copy(),
        "exact_coordinates": exact_vertex_bank,
        "entity_set_ids": {},
        "local_entity_ids": local_entity_ids,
        "entity_vertex_offsets": entity_vertex_offsets,
        "entity_vertex_values": entity_vertex_values,
        "cell_key_offsets": key_offsets,
        "cell_key_source_ids": raw_key_ids.reshape(-1),
        "cell_key_relative_windings": raw_relative.reshape((-1, dimension)),
        "periodic_cell_ids": cell_ids.copy(),
        "vertex_representative_ids": vertex_source_ids.copy(),
        "vertex_windings": vertex_absolute_windings.copy(),
        "cell_windings": cell_windings,
        "support_fractional_lower": support_lower,
        "support_fractional_upper": support_upper,
        "geometry_layout_id": geometry_layout_id,
        "blocks": blocks,
        "local_mesh": mesh,
        "cell_kind": cell_kind,
        "cell_vertex_shifts": cell_vertex_shifts,
        "vertex_keys": vertex_keys,
    }


def _owner_local_periodic_candidate_from_mesh_data(
    source: NativePeriodicSource,
    candidate_revision_id: str,
    mesh_data: dict[str, Any],
    mesh_authority: _OwnerLocalPeriodicMeshAuthority,
    source_entry: CompositionEntry,
    source_content_id: str,
    coordinate_contract_id: str,
    rank: int,
    part_count: int,
    dimension: int,
    periodic_cell: PeriodicCell,
    /,
) -> OwnerLocalPeriodicCandidate:
    from ....discretization._periodic_cell import PeriodicCell
    from ....lifecycle import CompositionEntry
    from ..._periodic import OwnerLocalPeriodicCandidate, PeriodicPointOrbits

    if (
        not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or source.point_owner_ranks is None
        or not isinstance(mesh_authority, _OwnerLocalPeriodicMeshAuthority)
        or not isinstance(source_entry, CompositionEntry)
        or not isinstance(source_content_id, str)
        or not source_content_id
        or not isinstance(periodic_cell, PeriodicCell)
        or periodic_cell.cell_id != source.domain.cell.cell_id
        or source.domain.ambient_dimension != dimension
    ):
        raise TypeError(
            "Owner-local periodic candidate construction is not source-bound."
        )
    point_ids = np.asarray(source.domain.point_ids, dtype=np.int64)
    points = np.asarray(source.domain.points, dtype=np.float64)
    point_owners = np.asarray(source.point_owner_ranks, dtype=np.int32)
    exact_points = tuple(
        tuple(Fraction.from_float(float(value)) for value in row) for row in points
    )
    return OwnerLocalPeriodicCandidate(
        rank,
        part_count,
        dimension,
        mesh_data["local_mesh"],
        periodic_cell,
        source_id=source.source_id,
        source_revision=source.source_revision,
        source_manifest_id=source_content_id,
        source_mesh_id=source_entry.structure_id,
        source_distribution_id=mesh_authority.owner_directory.directory_id,
        source_part_id=mesh_authority.part_id,
        source_geometry_id=mesh_authority.geometry_id,
        coordinate_contract_id=coordinate_contract_id,
        source_topology_id=mesh_authority.topology_id,
        periodic_topology_id=mesh_authority.periodic_topology_id,
        face_coverage_id=mesh_authority.face_coverage_id,
        candidate_revision_id=candidate_revision_id,
        periodic_cell_id=periodic_cell.cell_id,
        source_context_id=source.binding_id,
        geometry_layout_id=mesh_data["geometry_layout_id"],
        source_point_coordinates=points,
        source_point_ids=point_ids,
        source_owner_ranks=point_owners,
        source_owned=point_owners == rank,
        source_point_exact_coordinates=exact_points,
        cell_ids=mesh_data["cell_ids"],
        cell_owner_ranks=mesh_data["cell_owner_ranks"],
        cell_key_offsets=mesh_data["cell_key_offsets"],
        cell_key_source_ids=mesh_data["cell_key_source_ids"],
        cell_key_relative_windings=mesh_data["cell_key_relative_windings"],
        cell_windings=mesh_data["cell_windings"],
        vertex_ids=mesh_data["vertex_ids"],
        vertex_owner_ranks=mesh_data["vertex_owner_ranks"],
        vertex_source_ids=mesh_data["vertex_source_ids"],
        vertex_absolute_windings=mesh_data["vertex_absolute_windings"],
        exact_vertex_coordinates=tuple(mesh_data["exact_vertex_coordinates"]),
        exact_cell_measures=tuple(mesh_data["exact_cell_measures"]),
        owned_cell_ids=mesh_data["graph_cell_ids"],
        owned_cell_owner_ranks=mesh_data["graph_cell_owner_ranks"],
        owned_cell_weights=mesh_data["graph_cell_weights"],
        cell_neighbor_offsets=mesh_data["graph_cell_offsets"],
        cell_neighbor_ids=mesh_data["graph_neighbor_ids"],
        cell_neighbor_owner_ranks=mesh_data["graph_neighbor_owner_ranks"],
        cell_neighbor_weights=mesh_data["graph_neighbor_weights"],
    )


def _owner_local_periodic_adaptive_mesh_data(
    adaptation: OwnerLocalPeriodicAdaptiveExecution,
    periodic_cell: PeriodicCell,
    rank: int,
    /,
) -> dict[str, Any]:
    from ....discretization._periodic_cell import PeriodicCell
    from ....discretization._periodic_topology import _entity_vertex_rows
    from ....discretization.fem._reference import lagrange_element
    from ..._device_adaptation import OwnerLocalPeriodicAdaptiveExecution

    if not isinstance(adaptation, OwnerLocalPeriodicAdaptiveExecution):
        raise TypeError("adaptation must be OwnerLocalPeriodicAdaptiveExecution.")
    if not isinstance(periodic_cell, PeriodicCell):
        raise TypeError("periodic_cell must be PeriodicCell.")
    transition = adaptation.part_transition
    if transition is None:
        raise ValueError("Periodic adaptation has no committed local part transition.")
    dimension = periodic_cell.ambient_dimension
    metadata = adaptation.cell_metadata
    cell_ids = np.asarray(metadata.cell_ids, dtype=np.int64)
    cell_owner_ranks = np.asarray(transition.target_cell_owner_ranks, dtype=np.int32)
    exact_cell_measures = tuple(adaptation.exact_cell_measures)
    if (
        cell_ids.shape != cell_owner_ranks.shape
        or len(exact_cell_measures) != cell_ids.size
        or tuple(int(value) for value in transition.target_cell_ids)
        != tuple(int(value) for value in cell_ids)
    ):
        raise ValueError("Periodic target cell rows disagree with their exact metadata.")
    if np.any(cell_owner_ranks != rank):
        raise ValueError("A local periodic adaptive target contains a remote owned cell.")
    target_mesh = transition.target_mesh
    if (target_mesh is None) != (cell_ids.size == 0):
        raise ValueError("Periodic target mesh emptiness differs from its cell rows.")
    vertex_ids = np.asarray(adaptation.target_vertex_ids, dtype=np.int64)
    vertex_source_ids = np.asarray(adaptation.vertex_source_ids, dtype=np.int64)
    vertex_absolute_windings = np.asarray(
        adaptation.vertex_absolute_windings, dtype=np.int64
    )
    vertex_owner_ranks = np.asarray(adaptation.vertex_owner_ranks, dtype=np.int32)
    exact_vertex_coordinates = tuple(adaptation.exact_vertex_coordinates)
    if (
        vertex_source_ids.shape != vertex_ids.shape
        or vertex_owner_ranks.shape != vertex_ids.shape
        or vertex_absolute_windings.shape != (vertex_ids.size, dimension)
        or len(exact_vertex_coordinates) != vertex_ids.size
        or any(len(point) != dimension for point in exact_vertex_coordinates)
    ):
        raise ValueError("Periodic target vertex rows disagree with exact ancestry.")
    exact_coordinates_shadow = np.asarray(
        tuple(
            tuple(float(value) for value in point) for point in exact_vertex_coordinates
        ),
        dtype=np.float64,
    ).reshape((-1, dimension))
    if target_mesh is not None and (
        target_mesh.topological_dimension != dimension
        or not np.array_equal(
            np.asarray(target_mesh.vertex_global_ids, dtype=np.int64), vertex_ids
        )
        or not np.array_equal(
            np.asarray(target_mesh.coordinates, dtype=np.float64),
            exact_coordinates_shadow,
        )
    ):
        raise ValueError("Periodic target mesh differs from its exact vertex bank.")
    key_offsets = np.asarray(metadata.cell_key_offsets, dtype=np.int64)
    key_source_ids = np.asarray(metadata.cell_key_source_ids, dtype=np.int64)
    key_relative_windings = np.asarray(
        metadata.cell_key_relative_windings, dtype=np.int64
    )
    cell_windings = np.asarray(metadata.cell_windings, dtype=np.int64)
    if (
        key_offsets.shape != (cell_ids.size + 1,)
        or key_offsets[0] != 0
        or key_offsets[-1] != key_source_ids.size
        or key_relative_windings.shape != (key_source_ids.size, dimension)
        or cell_windings.shape != (cell_ids.size, dimension)
    ):
        raise ValueError("Periodic target quotient-cell keys are malformed.")
    cell_rows = np.arange(cell_ids.size, dtype=np.int64)
    cell_kind = "triangle" if dimension == 2 else "tetrahedron"
    element = lagrange_element(cell_kind, 1)
    geometry_layout_id = canonical_fingerprint(
        {
            "kind": "owner-local-periodic-simplex-layout",
            "cell_kind": cell_kind,
            "element": element.element_id,
            "dimension": dimension,
        }
    )
    local_entity_ids: dict[int, np.ndarray] = {}
    entity_vertex_offsets: dict[int, np.ndarray] = {}
    entity_vertex_values: dict[int, np.ndarray] = {}
    blocks: tuple[dict[str, Any], ...] = ()
    vertices = np.zeros((0, dimension + 1), dtype=np.int32)
    vertex_valid = np.zeros(vertices.shape, dtype=np.bool_)
    if target_mesh is not None:
        target_entity_ids = np.asarray(
            target_mesh.entity_set(dimension).entity_ids, dtype=np.int64
        )
        if not np.array_equal(target_entity_ids, cell_ids):
            raise ValueError("Periodic target mesh changed its canonical cell order.")
        row_by_id = {
            int(identifier): row for row, identifier in enumerate(cell_ids.tolist())
        }
        vertices = np.full((cell_ids.size, dimension + 1), -1, dtype=np.int32)
        vertex_valid = np.zeros(vertices.shape, dtype=np.bool_)
        target_blocks: list[dict[str, Any]] = []
        exact_measure_values = np.asarray(
            tuple(float(value) for value in exact_cell_measures), dtype=np.float64
        )
        for block in target_mesh.blocks:
            block_ids = np.asarray(block.global_ids, dtype=np.int64)
            try:
                block_rows = np.asarray(
                    [row_by_id[int(identifier)] for identifier in block_ids],
                    dtype=np.int64,
                )
            except KeyError as error:
                raise ValueError(
                    "Periodic target block contains an unknown cell ID."
                ) from error
            block_vertices = np.asarray(block.vertices, dtype=np.int64)
            if (
                block.cell_kind != cell_kind
                or block_vertices.shape != (block_ids.size, dimension + 1)
                or np.any(block_vertices < 0)
                or np.any(block_vertices >= vertex_ids.size)
            ):
                raise ValueError("Periodic target block is not a canonical simplex.")
            vertices[block_rows] = block_vertices.astype(np.int32)
            vertex_valid[block_rows] = True
            shifts = vertex_absolute_windings[block_vertices]
            target_blocks.append(
                {
                    "name": block.name,
                    "cell_kind": block.cell_kind,
                    "cell_rows": block_rows,
                    "cell_ids": block_ids,
                    "vertices": block_vertices.astype(np.int32),
                    "vertex_valid": np.ones(block_vertices.shape, dtype=np.bool_),
                    "coordinate_routes": block_vertices.astype(np.int32),
                    "element": element,
                    "element_rows": np.arange(block_ids.size, dtype=np.int32),
                    "source_cell_ids": block_ids,
                    "chart_arguments": None,
                    "cell_measures": exact_measure_values[block_rows],
                    "face_ids": None,
                    "cell_face_offsets": None,
                    "cell_face_values": None,
                    "cell_face_signs": None,
                    "face_vertex_offsets": None,
                    "face_vertex_values": None,
                    "cell_vertex_shifts": shifts,
                }
            )
        if not target_blocks or np.any(~vertex_valid) or np.any(vertices < 0):
            raise ValueError("Periodic target blocks do not cover every target cell.")
        blocks = tuple(target_blocks)
        entity_vertices = _entity_vertex_rows(target_mesh)
        for degree, rows_at_degree in enumerate(entity_vertices):
            identifiers = np.asarray(
                target_mesh.entity_set(degree).entity_ids, dtype=np.int64
            )
            if degree == 0:
                order = np.arange(identifiers.size, dtype=np.int64)
                if not np.array_equal(identifiers, vertex_ids):
                    raise ValueError("Periodic target vertex entity order changed.")
            elif degree == dimension:
                order = np.arange(identifiers.size, dtype=np.int64)
                if not np.array_equal(identifiers, cell_ids):
                    raise ValueError("Periodic target cell entity order changed.")
            else:
                order = np.argsort(identifiers, kind="stable")
            local_entity_ids[degree] = identifiers[order]
            offsets = np.zeros((order.size + 1,), dtype=np.int64)
            values: list[np.ndarray] = []
            for local_row, entity_row in enumerate(order):
                values.append(np.asarray(rows_at_degree[int(entity_row)], dtype=np.int32))
                offsets[local_row + 1] = offsets[local_row] + values[-1].size
            entity_vertex_offsets[degree] = offsets
            entity_vertex_values[degree] = (
                np.concatenate(values).astype(np.int32, copy=False)
                if values
                else np.zeros((0,), dtype=np.int32)
            )
    else:
        for degree in range(dimension + 1):
            local_entity_ids[degree] = np.zeros((0,), dtype=np.int64)
            entity_vertex_offsets[degree] = np.zeros((1,), dtype=np.int64)
            entity_vertex_values[degree] = np.zeros((0,), dtype=np.int32)
    coordinates = (
        exact_coordinates_shadow
        if target_mesh is None
        else np.asarray(target_mesh.coordinates, dtype=np.float64)
    )
    return {
        "cell_rows": cell_rows,
        "cell_ids": cell_ids,
        "owned": cell_owner_ranks == rank,
        "cell_measures": np.asarray(
            tuple(float(value) for value in exact_cell_measures), dtype=np.float64
        ),
        "exact_cell_measures": exact_cell_measures,
        "cell_owner_ranks": cell_owner_ranks,
        "support_cell_mask": np.ones(cell_ids.shape, dtype=np.bool_),
        "vertices": vertices,
        "vertex_valid": vertex_valid,
        "vertex_rows": np.arange(vertex_ids.size, dtype=np.int64),
        "vertex_ids": vertex_ids,
        "vertex_coordinates": coordinates,
        "exact_vertex_coordinates": exact_vertex_coordinates,
        "vertex_source_ids": vertex_source_ids,
        "vertex_owner_ranks": vertex_owner_ranks,
        "vertex_absolute_windings": vertex_absolute_windings,
        "coordinate_rows": np.arange(vertex_ids.size, dtype=np.int64),
        "coordinates": coordinates.copy(),
        "exact_coordinates": exact_vertex_coordinates,
        "entity_set_ids": {},
        "local_entity_ids": local_entity_ids,
        "entity_vertex_offsets": entity_vertex_offsets,
        "entity_vertex_values": entity_vertex_values,
        "cell_key_offsets": key_offsets,
        "cell_key_source_ids": key_source_ids,
        "cell_key_relative_windings": key_relative_windings,
        "periodic_cell_ids": cell_ids.copy(),
        "vertex_representative_ids": vertex_source_ids.copy(),
        "vertex_windings": vertex_absolute_windings.copy(),
        "cell_windings": cell_windings,
        "support_fractional_lower": None,
        "support_fractional_upper": None,
        "geometry_layout_id": geometry_layout_id,
        "blocks": blocks,
        "local_mesh": target_mesh,
        "cell_kind": cell_kind,
        "cell_vertex_shifts": (
            vertex_absolute_windings[vertices]
            if vertices.size
            else np.zeros((0, dimension + 1, dimension), dtype=np.int64)
        ),
        "vertex_keys": tuple(
            (
                int(vertex_source_ids[row]),
                tuple(int(value) for value in vertex_absolute_windings[row]),
            )
            for row in range(vertex_ids.size)
        ),
    }


def _compose_owner_local_periodic_coordinate_ancestry(
    source_stencil: VertexInterpolationStencil | None,
    exact_source_offsets: tuple[tuple[Fraction, ...], ...],
    transition: OwnerLocalAdaptivePartTransition,
    /,
) -> tuple[VertexInterpolationStencil | None, tuple[tuple[Fraction, ...], ...]]:
    from ..._device_adaptation import OwnerLocalAdaptivePartTransition
    from ..._lineage import VertexInterpolationStencil

    if not isinstance(transition, OwnerLocalAdaptivePartTransition):
        raise TypeError("transition must be OwnerLocalAdaptivePartTransition.")
    target_mesh = transition.target_mesh
    source_mesh = transition.source_mesh
    if target_mesh is None:
        if transition.target_cell_ids.size or transition.target_vertex_parent_ids.size:
            raise ValueError("Empty periodic target retains source transition rows.")
        if source_stencil is None and exact_source_offsets:
            raise ValueError("An empty periodic source has nonempty coordinate offsets.")
        return None, ()
    if source_mesh is None:
        raise ValueError("A nonempty periodic target lacks its source mesh.")
    if not isinstance(source_stencil, VertexInterpolationStencil):
        raise TypeError(
            "Nonempty periodic transitions require cumulative vertex ancestry."
        )
    if not isinstance(exact_source_offsets, tuple):
        raise TypeError("exact_source_offsets must be an immutable tuple.")
    source_ids = np.asarray(source_stencil.target_global_ids, dtype=np.int64)
    source_global_ids = np.asarray(source_stencil.source_global_ids, dtype=np.int64)
    source_weights = np.asarray(source_stencil.weights, dtype=np.float64)
    source_valid = np.asarray(source_stencil.valid, dtype=np.bool_)
    if (
        source_global_ids.ndim != 2
        or source_weights.shape != source_global_ids.shape
        or source_valid.shape != source_global_ids.shape
        or len(source_stencil.exact_weights) != source_ids.size
        or len(exact_source_offsets) != source_ids.size
        or any(
            any(not isinstance(value, Fraction) for value in point)
            for point in exact_source_offsets
        )
    ):
        raise ValueError("Cumulative periodic source-coordinate ancestry is malformed.")
    ambient_dimension = len(exact_source_offsets[0]) if exact_source_offsets else 0
    if ambient_dimension <= 0 or any(
        len(point) != ambient_dimension for point in exact_source_offsets
    ):
        raise ValueError(
            "Cumulative periodic source offsets have inconsistent dimensions."
        )
    source_row_by_vertex = {
        int(identifier): row for row, identifier in enumerate(source_ids.tolist())
    }
    current_source_ids = np.asarray(source_mesh.vertex_global_ids, dtype=np.int64)
    try:
        source_rows = np.asarray(
            [source_row_by_vertex[int(identifier)] for identifier in current_source_ids],
            dtype=np.int64,
        )
    except KeyError as error:
        raise ValueError(
            "Adaptive source mesh lost cumulative coordinate ancestry."
        ) from error
    current_exact_rows = tuple(
        source_stencil.exact_weights[int(row)] for row in source_rows
    )
    current_offsets = tuple(exact_source_offsets[int(row)] for row in source_rows)
    current_stencil = VertexInterpolationStencil(
        source_stencil.source_entity_set_id,
        source_mesh.entity_set(0).entity_set_id,
        current_source_ids,
        source_global_ids[source_rows],
        source_weights[source_rows],
        source_valid[source_rows],
        exact_weights=current_exact_rows,
    )
    current_row_by_vertex = {
        int(identifier): row for row, identifier in enumerate(current_source_ids.tolist())
    }
    transition_stencil = transition.vertex_stencil
    target_ids = np.asarray(target_mesh.vertex_global_ids, dtype=np.int64)
    if transition_stencil is None:
        try:
            selected = np.asarray(
                [current_row_by_vertex[int(identifier)] for identifier in target_ids],
                dtype=np.int64,
            )
        except KeyError as error:
            raise ValueError(
                "Unchanged periodic target introduced a vertex without ancestry."
            ) from error
        composed_rows = tuple(
            {
                int(current_stencil.source_global_ids[row, column]): exact_weight
                for column, (exact_weight, valid) in enumerate(
                    zip(
                        _rational_stencil_row(current_stencil.exact_weights[row]),
                        np.asarray(current_stencil.valid)[row],
                        strict=True,
                    )
                )
                if valid
            }
            for row in selected
        )
        composed_offsets = tuple(current_offsets[int(row)] for row in selected)
        target_entity_set_id = target_mesh.entity_set(0).entity_set_id
    else:
        if (
            transition_stencil.source_entity_set_id
            != current_stencil.target_entity_set_id
            or transition_stencil.target_entity_set_id
            != target_mesh.entity_set(0).entity_set_id
            or not np.array_equal(
                np.asarray(transition_stencil.target_global_ids, dtype=np.int64),
                target_ids,
            )
        ):
            raise ValueError(
                "Periodic transition stencil does not bind its local meshes."
            )
        intermediate_sources = np.asarray(
            transition_stencil.source_global_ids, dtype=np.int64
        )
        intermediate_valid = np.asarray(transition_stencil.valid, dtype=np.bool_)
        intermediate_exact = transition_stencil.exact_weights
        cumulative_sources: list[dict[int, Fraction]] = []
        cumulative_offsets: list[tuple[Fraction, ...]] = []
        current_global_sources = np.asarray(
            current_stencil.source_global_ids, dtype=np.int64
        )
        current_valid = np.asarray(current_stencil.valid, dtype=np.bool_)
        for target_row in range(target_ids.size):
            coefficients: dict[int, Fraction] = {}
            offset = [Fraction(0) for _ in range(ambient_dimension)]
            for source_vertex_id, exact_weight, valid in zip(
                intermediate_sources[target_row],
                _rational_stencil_row(intermediate_exact[target_row]),
                intermediate_valid[target_row],
                strict=True,
            ):
                if not valid:
                    continue
                source_vertex_row = current_row_by_vertex.get(int(source_vertex_id))
                if source_vertex_row is None:
                    raise ValueError(
                        "Periodic transition stencil references an unknown source vertex."
                    )
                for source_id, source_fraction, source_active in zip(
                    current_global_sources[source_vertex_row],
                    _rational_stencil_row(
                        current_stencil.exact_weights[source_vertex_row]
                    ),
                    current_valid[source_vertex_row],
                    strict=True,
                ):
                    if source_active:
                        key = int(source_id)
                        coefficients[key] = (
                            coefficients.get(key, Fraction(0))
                            + exact_weight * source_fraction
                        )
                for axis, value in enumerate(current_offsets[source_vertex_row]):
                    offset[axis] += exact_weight * value
            coefficients = {
                identifier: value
                for identifier, value in coefficients.items()
                if value != 0
            }
            if not coefficients or sum(coefficients.values(), Fraction(0)) != 1:
                raise ValueError(
                    "Composed periodic source-coordinate rows must preserve constants."
                )
            cumulative_sources.append(coefficients)
            cumulative_offsets.append(tuple(offset))
        composed_rows = tuple(cumulative_sources)
        composed_offsets = tuple(cumulative_offsets)
        target_entity_set_id = transition_stencil.target_entity_set_id
    if len(composed_rows) != target_ids.size or len(composed_offsets) != target_ids.size:
        raise ValueError(
            "Composed periodic coordinate rows do not match target vertices."
        )
    width = max((len(row) for row in composed_rows), default=0)
    if target_ids.size and width == 0:
        raise ValueError("A nonempty periodic target has no source-coordinate ancestry.")
    width = max(width, 1)
    output_sources = np.full((target_ids.size, width), -1, dtype=np.int64)
    output_weights = np.zeros((target_ids.size, width), dtype=np.float64)
    output_valid = np.zeros((target_ids.size, width), dtype=np.bool_)
    exact_rows: list[tuple[Fraction, ...]] = []
    for row, coefficients in enumerate(composed_rows):
        ordered = tuple(sorted(coefficients.items()))
        exact_row = [Fraction(0) for _ in range(width)]
        for column, (identifier, value) in enumerate(ordered):
            output_sources[row, column] = identifier
            output_weights[row, column] = float(value)
            output_valid[row, column] = True
            exact_row[column] = value
        exact_rows.append(tuple(exact_row))
    composed_stencil = VertexInterpolationStencil(
        source_stencil.source_entity_set_id,
        target_entity_set_id,
        target_ids,
        output_sources,
        output_weights,
        output_valid,
        exact_weights=tuple(exact_rows),
    )
    return composed_stencil, composed_offsets


def _initial_owner_local_periodic_coordinate_ancestry(
    source: NativePeriodicSource,
    mesh_data: dict[str, Any],
    periodic_cell: PeriodicCell,
    /,
) -> tuple[VertexInterpolationStencil | None, tuple[tuple[Fraction, ...], ...]]:
    from ....discretization._periodic_cell import PeriodicCell
    from ..._lineage import VertexInterpolationStencil

    if (
        not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or not isinstance(periodic_cell, PeriodicCell)
        or source.domain.cell.cell_id != periodic_cell.cell_id
    ):
        raise TypeError(
            "Initial periodic coordinate ancestry requires typed source operands."
        )
    vertex_ids = np.asarray(mesh_data["vertex_ids"], dtype=np.int64)
    if not vertex_ids.size:
        if mesh_data["local_mesh"] is not None:
            raise ValueError("Empty periodic source vertex bank has a nonempty mesh.")
        return None, ()
    mesh = mesh_data["local_mesh"]
    if not isinstance(mesh, CellMesh):
        raise TypeError("Nonempty periodic coordinate ancestry requires CellMesh.")
    roots = np.asarray(mesh_data["vertex_source_ids"], dtype=np.int64)
    windings = np.asarray(mesh_data["vertex_absolute_windings"], dtype=np.int64)
    exact_vertices = tuple(mesh_data["exact_vertex_coordinates"])
    point_ids = np.asarray(source.domain.point_ids, dtype=np.int64)
    points = np.asarray(source.domain.points, dtype=np.float64)
    if (
        roots.shape != vertex_ids.shape
        or windings.shape != (vertex_ids.size, periodic_cell.vectors.shape[0])
        or len(exact_vertices) != vertex_ids.size
        or point_ids.shape != points.shape[:1]
        or points.shape != (point_ids.size, periodic_cell.ambient_dimension)
        or np.unique(point_ids).size != point_ids.size
    ):
        raise ValueError("Initial periodic coordinate ancestry banks are misaligned.")
    point_row_by_id = {
        int(identifier): row for row, identifier in enumerate(point_ids.tolist())
    }
    exact_points = tuple(
        tuple(Fraction.from_float(float(value)) for value in point) for point in points
    )
    lattice_exact = tuple(
        tuple(Fraction.from_float(float(value)) for value in row)
        for row in np.asarray(periodic_cell.vectors, dtype=np.float64)
    )
    offsets: list[tuple[Fraction, ...]] = []
    for row, root in enumerate(roots):
        source_row = point_row_by_id.get(int(root))
        if source_row is None:
            raise ValueError("Periodic lifted vertex references an unknown source site.")
        offset = tuple(
            sum(
                (
                    int(windings[row, generator]) * lattice_exact[generator][axis]
                    for generator in range(len(lattice_exact))
                ),
                Fraction(0),
            )
            for axis in range(periodic_cell.ambient_dimension)
        )
        expected = tuple(
            exact_points[source_row][axis] + offset[axis]
            for axis in range(periodic_cell.ambient_dimension)
        )
        if tuple(exact_vertices[row]) != expected:
            raise ValueError(
                "Native periodic vertex lost its exact source-site/deck ancestry."
            )
        offsets.append(offset)
    source_ids = roots.reshape((-1, 1))
    weights = np.ones(source_ids.shape, dtype=np.float64)
    valid = np.ones(source_ids.shape, dtype=np.bool_)
    stencil = VertexInterpolationStencil(
        source.scope_entity_set_id(0),
        mesh.entity_set(0).entity_set_id,
        vertex_ids,
        source_ids,
        weights,
        valid,
        exact_weights=tuple((Fraction(1),) for _ in range(vertex_ids.size)),
    )
    return stencil, tuple(offsets)


def _rational_stencil_row(row: tuple[object, ...], /) -> tuple[Fraction, ...]:
    """Owner-local periodic coordinate ancestry is rational; refuse radicals."""
    rational = tuple(value for value in row if isinstance(value, Fraction))
    if len(rational) != len(row):
        raise TypeError("Periodic vertex ancestry requires exact rational rows.")
    return rational


def _evaluate_owner_local_periodic_coordinate_ancestry(
    stencil: VertexInterpolationStencil,
    exact_vertex_coordinate_offsets: tuple[tuple[Fraction, ...], ...],
    exact_root_coordinates: tuple[tuple[int, tuple[Fraction, ...]], ...],
    /,
) -> tuple[tuple[Fraction, ...], ...]:
    from ..._lineage import VertexInterpolationStencil

    if not isinstance(stencil, VertexInterpolationStencil):
        raise TypeError("stencil must be VertexInterpolationStencil.")
    if not stencil.preserves_constants:
        raise ValueError("Periodic source-coordinate ancestry must preserve constants.")
    roots: dict[int, tuple[Fraction, ...]] = {}
    previous_id = -1
    for identifier, point in exact_root_coordinates:
        if (
            isinstance(identifier, (bool, np.bool_))
            or not isinstance(identifier, (int, np.integer))
            or int(identifier) <= previous_id
            or not isinstance(point, tuple)
            or not point
            or any(not isinstance(value, Fraction) for value in point)
        ):
            raise ValueError(
                "Exact periodic root coordinates are not canonically ordered."
            )
        key = int(identifier)
        roots[key] = point
        previous_id = key
    if not roots:
        raise ValueError("Periodic coordinate ancestry requires exact root coordinates.")
    offsets = tuple(tuple(point) for point in exact_vertex_coordinate_offsets)
    if len(offsets) != len(stencil.target_global_ids):
        raise ValueError("Exact periodic coordinate offsets do not match stencil rows.")
    dimension = len(next(iter(roots.values())))
    if any(len(point) != dimension for point in roots.values()) or any(
        len(point) != dimension or any(not isinstance(value, Fraction) for value in point)
        for point in offsets
    ):
        raise ValueError("Exact periodic root/offset dimensions are inconsistent.")
    source_ids = np.asarray(stencil.source_global_ids, dtype=np.int64)
    valid = np.asarray(stencil.valid, dtype=np.bool_)
    if source_ids.shape != valid.shape or source_ids.ndim != 2:
        raise ValueError("Periodic coordinate stencil rows are malformed.")
    coordinates: list[tuple[Fraction, ...]] = []
    for row in range(source_ids.shape[0]):
        exact_weights = _rational_stencil_row(stencil.exact_weights[row])
        if len(exact_weights) != source_ids.shape[1]:
            raise ValueError("Periodic coordinate weights do not align with source rows.")
        if (
            sum(
                (
                    weight
                    for weight, active in zip(exact_weights, valid[row], strict=True)
                    if active
                ),
                Fraction(0),
            )
            != 1
        ):
            raise ValueError(
                "Periodic exact coordinate stencil row does not preserve constants."
            )
        coordinate = list(offsets[row])
        for identifier, weight, active in zip(
            source_ids[row], exact_weights, valid[row], strict=True
        ):
            if not active:
                continue
            source_point = roots.get(int(identifier))
            if source_point is None:
                raise ValueError(
                    "Periodic coordinate stencil references an unknown source root."
                )
            for axis, value in enumerate(source_point):
                coordinate[axis] += weight * value
        coordinates.append(tuple(coordinate))
    return tuple(coordinates)


def _periodic_vertex_ancestry_payload(
    stencil: VertexInterpolationStencil,
    row: int,
    exact_offsets: tuple[Fraction, ...],
    /,
) -> _PeriodicGraphVertexCoordinateAncestryPayload:
    """Encode one vertex's active exact source row, independent of its sender.

    A stencil's target entity set and padded row width belong to the resident
    mesh of one rank, so every rank sharing a vertex must publish only the
    vertex's canonical active row (sorted by source ID) and exact offset.
    """
    source_ids = np.asarray(stencil.source_global_ids, dtype=np.int64)[row]
    valid = np.asarray(stencil.valid, dtype=np.bool_)[row]
    weight_bits = np.asarray(stencil.weights, dtype=np.float64)[row].view(np.uint64)
    exact_weights = _rational_stencil_row(stencil.exact_weights[row])
    if any(not isinstance(value, Fraction) for value in exact_offsets):
        raise TypeError("Periodic vertex ancestry requires exact rational rows.")
    active = sorted(
        (
            (int(identifier), int(bits), exact)
            for identifier, bits, exact, is_valid in zip(
                source_ids, weight_bits, exact_weights, valid, strict=True
            )
            if is_valid
        ),
        key=lambda entry: entry[0],
    )
    return {
        "source_entity_set_id": stencil.source_entity_set_id,
        "preserves_constants": stencil.preserves_constants,
        "source_ids": [identifier for identifier, _, _ in active],
        "weight_bits": [bits for _, bits, _ in active],
        "exact_weights": [
            [int(exact.numerator), int(exact.denominator)] for _, _, exact in active
        ],
        "exact_offsets": [
            [int(value.numerator), int(value.denominator)] for value in exact_offsets
        ],
    }


def _periodic_ancestry_stencil(
    rows: Sequence[_PeriodicGraphVertexCoordinateAncestryPayload],
    target_vertex_ids: np.ndarray,
    target_entity_set_id: str,
    dimension: int,
    /,
) -> tuple[VertexInterpolationStencil, tuple[tuple[Fraction, ...], ...]]:
    """Bind canonical vertex ancestry rows to the receiving rank's resident mesh."""
    from ..._lineage import VertexInterpolationStencil

    def exact_value(raw: object, /) -> Fraction:
        if (
            not isinstance(raw, list)
            or len(raw) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in raw)
            or raw[1] <= 0
        ):
            raise ValueError("Periodic exact ancestry scalar is malformed.")
        return Fraction(raw[0], raw[1])

    if not rows or len(rows) != target_vertex_ids.size:
        raise ValueError("Periodic ancestry rows do not cover the resident vertices.")
    metadata = (rows[0]["source_entity_set_id"], rows[0]["preserves_constants"])
    if any(
        (row["source_entity_set_id"], row["preserves_constants"]) != metadata
        for row in rows
    ):
        raise ValueError("Periodic vertex ancestry rows disagree on source identity.")
    width = max(len(row["source_ids"]) for row in rows)
    if width == 0:
        raise ValueError("Periodic vertex ancestry has no active source rows.")
    source_ids = np.full((len(rows), width), -1, dtype=np.int64)
    weight_bits = np.zeros((len(rows), width), dtype=np.uint64)
    valid = np.zeros((len(rows), width), dtype=np.bool_)
    exact_weights: list[tuple[Fraction, ...]] = []
    exact_offsets: list[tuple[Fraction, ...]] = []
    for index, row in enumerate(rows):
        count = len(row["source_ids"])
        if (
            count == 0
            or len(row["weight_bits"]) != count
            or len(row["exact_weights"]) != count
            or len(row["exact_offsets"]) != dimension
            or any(
                second <= first
                for first, second in zip(
                    row["source_ids"], row["source_ids"][1:], strict=False
                )
            )
        ):
            raise ValueError("Periodic vertex ancestry row is not canonical.")
        source_ids[index, :count] = row["source_ids"]
        weight_bits[index, :count] = row["weight_bits"]
        valid[index, :count] = True
        exact_weights.append(
            tuple(exact_value(value) for value in row["exact_weights"])
            + (Fraction(0),) * (width - count)
        )
        exact_offsets.append(tuple(exact_value(value) for value in row["exact_offsets"]))
    stencil = VertexInterpolationStencil(
        metadata[0],
        target_entity_set_id,
        target_vertex_ids,
        source_ids,
        weight_bits.view(np.float64),
        valid,
        preserves_constants=metadata[1],
        exact_weights=tuple(exact_weights),
    )
    return stencil, tuple(exact_offsets)


def _owner_local_periodic_delaunay_view_mesh_data(
    view: OwnerLocalCellGeometry,
    source_authority: NativePeriodicSource,
    periodic_cell: PeriodicCell,
    /,
) -> dict[str, Any]:
    from ....discretization._periodic_cell import PeriodicCell
    from ....discretization._view_support import (
        _materialize_owner_local_periodic_target,
        OwnerLocalCellGeometry,
    )
    from ..._periodic import PeriodicPointOrbits

    if (
        not isinstance(view, OwnerLocalCellGeometry)
        or not isinstance(source_authority, NativePeriodicSource)
        or not isinstance(source_authority.domain, PeriodicPointOrbits)
        or not isinstance(periodic_cell, PeriodicCell)
        or source_authority.domain.cell.cell_id != periodic_cell.cell_id
    ):
        raise TypeError(
            "Periodic target replay requires typed source/view/lattice values."
        )
    domain = source_authority.domain
    point_ids = np.asarray(domain.point_ids, dtype=np.int64)
    point_coordinates = np.asarray(domain.points, dtype=np.float64)
    point_order = np.argsort(point_ids, kind="stable")
    exact_root_coordinates = tuple(
        (
            int(point_ids[row]),
            tuple(Fraction.from_float(float(value)) for value in point_coordinates[row]),
        )
        for row in point_order
    )
    root_float_coordinates = point_coordinates[point_order]
    materialized = _materialize_owner_local_periodic_target(
        view,
        periodic_cell,
        exact_root_coordinates,
        root_float_coordinates,
        source_authority.scope_entity_set_id(0),
        np.asarray(view.vertex_source_ids, dtype=np.int64),
        np.asarray(view.vertex_absolute_windings, dtype=np.int64),
    )
    mesh = materialized.mesh
    geometry = materialized.geometry
    cell_ids = np.asarray(view.cell_ids, dtype=np.int64)
    vertex_ids = np.asarray(view.vertex_ids, dtype=np.int64)
    dimension = view.topological_dimension
    exact_cell_measures = materialized.exact_cell_measures
    expected_exact_vertices = (
        ()
        if view.exact_vertex_coordinates is None
        else tuple(tuple(point) for point in view.exact_vertex_coordinates)
    )
    # Adaptation transition rows retain their original execution placement;
    # after migration they are not the current owner's cells. Validate the
    # current materialized geometry directly, then validate the live forest
    # independently against this view.
    if len(exact_cell_measures) != cell_ids.size or not np.array_equal(
        np.asarray(view.cell_measures, dtype=np.float64),
        np.asarray(
            tuple(float(value) for value in exact_cell_measures), dtype=np.float64
        ),
    ):
        raise ValueError(
            "Stored periodic target cells differ from their exact cell measures."
        )
    if materialized.exact_vertex_coordinates != expected_exact_vertices or not (
        np.array_equal(
            materialized.vertex_coordinates,
            np.asarray(view.vertex_coordinates),
        )
    ):
        raise ValueError(
            "Stored periodic target vertices differ from their exact coordinates."
        )
    view_stencil = view.source_coordinate_stencil
    view_offsets = view.exact_vertex_coordinate_offsets
    if vertex_ids.size == 0:
        # A real empty owner has vacuous coordinate ancestry: it may store
        # either no ancestry or an ancestry over zero target rows.
        ancestry_matches = (
            materialized.source_coordinate_stencil is None
            and (
                view_stencil is None
                or np.asarray(view_stencil.target_global_ids).size == 0
            )
            and not materialized.exact_vertex_coordinate_offsets
            and not view_offsets
        )
    else:
        ancestry_matches = (
            (materialized.source_coordinate_stencil is None) == (view_stencil is None)
            and (
                view_stencil is None
                or materialized.source_coordinate_stencil is None
                or materialized.source_coordinate_stencil.stencil_id
                == view_stencil.stencil_id
            )
            and materialized.exact_vertex_coordinate_offsets == view_offsets
        )
    if not ancestry_matches:
        raise ValueError(
            "Stored periodic target differs from its exact coordinate ancestry."
        )
    if (mesh is None) != (cell_ids.size == 0) or (geometry is None) != (
        cell_ids.size == 0
    ):
        raise ValueError("Periodic target geometry emptiness differs from its cell bank.")
    if mesh is not None and (
        not np.array_equal(
            np.asarray(mesh.entity_set(dimension).entity_ids, dtype=np.int64),
            cell_ids,
        )
        or not np.array_equal(
            np.asarray(mesh.vertex_global_ids, dtype=np.int64), vertex_ids
        )
    ):
        raise ValueError("Periodic target mesh changed its canonical entity rows.")
    vertex_count = vertex_ids.size
    cell_rows = np.arange(cell_ids.size, dtype=np.int64)
    cell_kind = "triangle" if dimension == 2 else "tetrahedron"
    vertices = np.full((cell_ids.size, dimension + 1), -1, dtype=np.int32)
    vertex_valid = np.zeros(vertices.shape, dtype=np.bool_)
    block_records: list[dict[str, Any]] = []
    row_covered = np.zeros((cell_ids.size,), dtype=np.bool_)
    for block in materialized.blocks:
        block_rows = np.asarray(block.cell_rows, dtype=np.int64)
        block_ids = np.asarray(block.cell_ids, dtype=np.int64)
        block_vertices = np.asarray(block.vertices, dtype=np.int32)
        block_valid = np.asarray(block.vertex_valid, dtype=np.bool_)
        if (
            block.cell_kind != cell_kind
            or block_rows.shape != block_ids.shape
            or block_vertices.shape != (block_ids.size, dimension + 1)
            or block_valid.shape != block_vertices.shape
            or np.any(block_rows < 0)
            or np.any(block_rows >= cell_ids.size)
            or np.any(row_covered[block_rows])
            or not np.array_equal(cell_ids[block_rows], block_ids)
            or not np.all(block_valid)
        ):
            raise ValueError("Adaptive periodic target is not a complete simplex view.")
        vertices[block_rows] = block_vertices
        vertex_valid[block_rows] = block_valid
        row_covered[block_rows] = True
        if block.cell_vertex_shifts is None:
            raise ValueError("Periodic target simplex block lost its lifted image rows.")
        block_records.append(
            {
                "name": block.name,
                "cell_kind": block.cell_kind,
                "cell_rows": block_rows,
                "cell_ids": block_ids,
                "vertices": block_vertices,
                "vertex_valid": block_valid,
                "coordinate_routes": np.asarray(block.coordinate_routes, dtype=np.int32),
                "element": block.element,
                "element_rows": np.asarray(block.element_rows, dtype=np.int32),
                "source_cell_ids": np.asarray(block.source_cell_ids, dtype=np.int64),
                "chart_arguments": block.chart_arguments,
                "cell_measures": np.asarray(block.cell_measures, dtype=np.float64),
                "face_ids": None,
                "cell_face_offsets": None,
                "cell_face_values": None,
                "cell_face_signs": None,
                "face_vertex_offsets": None,
                "face_vertex_values": None,
                "cell_vertex_shifts": np.asarray(
                    block.cell_vertex_shifts, dtype=np.int64
                ),
            }
        )
    if cell_ids.size and (not np.all(row_covered) or not block_records):
        raise ValueError("Adaptive periodic target blocks do not cover all local cells.")
    exact_vertices = materialized.exact_vertex_coordinates
    if len(exact_vertices) != vertex_count:
        raise ValueError("Periodic target exact vertex bank is incomplete.")
    measures = np.asarray(
        tuple(float(value) for value in exact_cell_measures), dtype=np.float64
    )
    return {
        "cell_rows": cell_rows,
        "cell_ids": cell_ids,
        "owned": np.asarray(view.owned, dtype=np.bool_),
        "cell_measures": measures,
        "exact_cell_measures": exact_cell_measures,
        "cell_owner_ranks": np.asarray(view.cell_owner_ranks, dtype=np.int32),
        "support_cell_mask": np.asarray(view.support_cell_mask, dtype=np.bool_),
        "vertices": vertices,
        "vertex_valid": vertex_valid,
        "vertex_rows": np.asarray(view.vertex_rows, dtype=np.int64),
        "vertex_ids": vertex_ids,
        "vertex_coordinates": materialized.vertex_coordinates,
        "exact_vertex_coordinates": materialized.exact_vertex_coordinates,
        "vertex_source_ids": materialized.vertex_source_ids,
        "vertex_owner_ranks": np.asarray(view.vertex_owner_ranks, dtype=np.int32),
        "vertex_absolute_windings": materialized.vertex_absolute_windings,
        "coordinate_rows": np.asarray(view.coordinate_rows, dtype=np.int64),
        "coordinates": materialized.vertex_coordinates.copy(),
        "exact_coordinates": materialized.exact_vertex_coordinates,
        "entity_set_ids": dict(view.entity_set_ids),
        "local_entity_ids": dict(view.local_entity_ids),
        "entity_vertex_offsets": dict(view.entity_vertex_offsets),
        "entity_vertex_values": dict(view.entity_vertex_values),
        "cell_key_offsets": materialized.cell_key_offsets,
        "cell_key_source_ids": materialized.cell_key_source_ids,
        "cell_key_relative_windings": materialized.cell_key_relative_windings,
        "periodic_cell_ids": np.asarray(view.periodic_cell_ids, dtype=np.int64),
        "vertex_representative_ids": materialized.vertex_source_ids.copy(),
        "vertex_windings": materialized.vertex_absolute_windings.copy(),
        "cell_windings": materialized.cell_windings,
        "support_fractional_lower": (
            None
            if view.support_fractional_lower is None
            else np.asarray(view.support_fractional_lower, dtype=np.float64)
        ),
        "support_fractional_upper": (
            None
            if view.support_fractional_upper is None
            else np.asarray(view.support_fractional_upper, dtype=np.float64)
        ),
        "geometry_layout_id": view.geometry_layout_id,
        "graph_cell_ids": np.asarray(view.owned_cell_ids, dtype=np.int64),
        "graph_cell_owner_ranks": np.asarray(view.owned_cell_owner_ranks, dtype=np.int32),
        "graph_cell_weights": np.asarray(view.owned_cell_weights, dtype=np.int64),
        "graph_cell_offsets": np.asarray(view.cell_neighbor_offsets, dtype=np.int64),
        "graph_neighbor_ids": np.asarray(view.cell_neighbor_ids, dtype=np.int64),
        "graph_neighbor_owner_ranks": np.asarray(
            view.cell_neighbor_owner_ranks, dtype=np.int32
        ),
        "graph_neighbor_weights": np.asarray(view.cell_neighbor_weights, dtype=np.int64),
        "source_coordinate_stencil": materialized.source_coordinate_stencil,
        "exact_vertex_coordinate_offsets": (materialized.exact_vertex_coordinate_offsets),
        "blocks": tuple(block_records),
        "local_mesh": mesh,
        "cell_kind": cell_kind,
        "cell_vertex_shifts": (
            materialized.vertex_absolute_windings[vertices]
            if vertices.size
            else np.zeros((0, dimension + 1, dimension), dtype=np.int64)
        ),
        "vertex_keys": tuple(
            (
                int(materialized.vertex_source_ids[row]),
                tuple(int(value) for value in materialized.vertex_absolute_windings[row]),
            )
            for row in range(vertex_count)
        ),
    }


def _exchange_periodic_neighbor_payloads(
    missing_by_owner: dict[int, set[int]],
    local_cell_rows: dict[int, int],
    cell_owners: np.ndarray,
    cell_payload: Callable[[int, int], _PeriodicGraphCellPayload],
    source_point_bank: dict[int, _PeriodicGraphSourcePointPayload],
    dimension: int,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[
    dict[int, _PeriodicGraphCellPayload], dict[int, _PeriodicGraphSourcePointPayload]
]:
    """Complete the neighbor request/response exchange and authenticate its row banks."""
    import json

    from ..._distribution import _owner_exchange_message_banks, _owner_group_fail_if_any

    owner_count = len(execution_group.spec.process_indices)
    arity = dimension + 1

    def referenced_source_points(
        cell: _PeriodicGraphCellPayload, /
    ) -> list[_PeriodicGraphSourcePointPayload]:
        # Adapted vertices are their own quotient keys; their exact source-site
        # roots are the active rows of the cumulative coordinate ancestry. Only
        # ancestry-free (initial) vertices and their cell keys are source sites.
        identifiers: set[int] = set()
        ancestry_free = True
        for vertex in cell["vertices"]:
            ancestry = vertex["coordinate_ancestry"]
            if ancestry is None:
                identifiers.add(int(vertex["source_id"]))
            else:
                ancestry_free = False
                identifiers.update(int(value) for value in ancestry["source_ids"])
        if ancestry_free:
            identifiers.update(int(value) for value in cell["key_source_ids"])
        absent = sorted(identifiers.difference(source_point_bank))
        if absent:
            raise ValueError(
                "Periodic neighbor-cell owner lacks referenced source points "
                f"{absent[:8]}."
            )
        return [source_point_bank[identifier] for identifier in sorted(identifiers)]

    outgoing_requests = [
        np.asarray(sorted(missing_by_owner.get(owner, ())), dtype=np.int64).reshape(
            (-1, 1)
        )
        for owner in range(owner_count)
    ]
    incoming_requests = _owner_exchange_message_banks(
        tuple(outgoing_requests), rank, execution_group, axis_name
    )
    response_banks = [np.zeros((0, 1), dtype=np.uint8) for _ in range(owner_count)]
    local_error = None
    for requester, bank in incoming_requests.items():
        requests = np.asarray(bank, dtype=np.int64)
        if requests.ndim != 2 or requests.shape[1] != 1:
            local_error = "Periodic neighbor-cell requests are malformed."
            continue
        encoded = bytearray()
        for raw_cell_id in requests[:, 0]:
            cell_id = int(raw_cell_id)
            row = local_cell_rows.get(cell_id)
            if row is None or int(cell_owners[row]) != rank:
                local_error = "Periodic neighbor-cell owner lacks its exact cell row."
                continue
            try:
                cell = cell_payload(row, int(requester))
                payload: _PeriodicHaloCellPayload = {
                    "cell": cell,
                    "source_points": referenced_source_points(cell),
                }
                raw = json.dumps(
                    payload,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode("utf-8")
                encoded.extend(len(raw).to_bytes(8, byteorder="big", signed=False))
                encoded.extend(raw)
            except Exception as error:
                local_error = f"{type(error).__name__}: {error}"
        response_banks[requester] = (
            np.frombuffer(bytes(encoded), dtype=np.uint8).reshape((-1, 1)).copy()
            if encoded
            else np.zeros((0, 1), dtype=np.uint8)
        )
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic neighbor-cell packing"
    )
    incoming_payloads = _owner_exchange_message_banks(
        tuple(response_banks), rank, execution_group, axis_name
    )

    def decode_payloads(bank: object, /) -> list[dict[str, Any]]:
        raw = np.asarray(bank, dtype=np.uint8).reshape(-1).tobytes()
        records: list[dict[str, Any]] = []
        cursor = 0
        while cursor < len(raw):
            if cursor + 8 > len(raw):
                raise ValueError("Periodic neighbor-cell byte stream is truncated.")
            size = int.from_bytes(raw[cursor : cursor + 8], "big", signed=False)
            cursor += 8
            if size == 0 or cursor + size > len(raw):
                raise ValueError("Periodic neighbor-cell payload has invalid length.")
            record = json.loads(raw[cursor : cursor + size])
            cursor += size
            if not isinstance(record, dict):
                raise TypeError("Periodic neighbor-cell payload must be an object.")
            records.append(record)
        return records

    expected_cell_fields = {
        "cell_id",
        "source_owner",
        "target_owner",
        "vertices",
        "cell_vertex_shifts",
        "key_source_ids",
        "key_relative_windings",
        "cell_winding",
        "measure",
        "support_lower_bits",
        "support_upper_bits",
        "neighbors",
        "neighbor_owners",
        "neighbor_weights",
    }
    expected_vertex_fields = {
        "vertex_id",
        "coordinate_bits",
        "exact_coordinates",
        "source_id",
        "owner_rank",
        "absolute_winding",
        "representative_id",
        "quotient_winding",
        "coordinate_ancestry",
    }
    incoming_cells: dict[int, _PeriodicGraphCellPayload] = {}
    resident_source_points = dict(source_point_bank)
    local_error = None
    for owner, bank in incoming_payloads.items():
        try:
            responses = decode_payloads(bank)
            if any(
                set(response) != {"cell", "source_points"}
                or not isinstance(response["cell"], dict)
                or not isinstance(response["source_points"], list)
                for response in responses
            ):
                raise ValueError("Neighbor-cell response violates its exact schema.")
            records = [response["cell"] for response in responses]
            expected = set(
                int(value) for value in outgoing_requests[owner].reshape(-1).tolist()
            )
            identifiers = [int(record.get("cell_id", -1)) for record in records]
            if len(set(identifiers)) != len(identifiers) or set(identifiers) != expected:
                raise ValueError("Neighbor-cell payload IDs differ from their requests.")
            for record in records:
                if (
                    set(record) != expected_cell_fields
                    or record["source_owner"] != owner
                    or record["target_owner"] != rank
                    or not isinstance(record["vertices"], list)
                    or len(record["vertices"]) != arity
                    or any(
                        not isinstance(vertex, dict)
                        or set(vertex) != expected_vertex_fields
                        for vertex in record["vertices"]
                    )
                ):
                    raise ValueError("Neighbor-cell payload violates its exact schema.")
                incoming_cells[int(record["cell_id"])] = cast(
                    _PeriodicGraphCellPayload, record
                )
            for response in responses:
                for point in response["source_points"]:
                    if (
                        not isinstance(point, dict)
                        or set(point) != {"point_id", "owner_rank", "coordinate_bits"}
                        or not isinstance(point["coordinate_bits"], list)
                        or len(point["coordinate_bits"]) != dimension
                        or not 0 <= int(point["owner_rank"]) < owner_count
                    ):
                        raise ValueError(
                            "Neighbor-cell source-point row violates its exact schema."
                        )
                    identifier = int(point["point_id"])
                    previous = resident_source_points.get(identifier)
                    if previous is not None and previous != point:
                        raise ValueError(
                            "Periodic neighbor cells disagree on an authored source "
                            f"point ({identifier})."
                        )
                    resident_source_points[identifier] = cast(
                        _PeriodicGraphSourcePointPayload, point
                    )
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic neighbor-cell validation"
    )
    return incoming_cells, resident_source_points


def _owner_local_periodic_delaunay_neighbor_halo(
    mesh_data: dict[str, Any],
    candidate: dict[str, Any],
    source: NativePeriodicSource,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> None:

    from ...._execution_runtime import ExecutionGroup
    from ....discretization._cell_mesh import CellBlock, CellMesh
    from ....discretization._periodic_topology import _entity_vertex_rows
    from ....discretization.fem._reference import lagrange_element
    from ..._distribution import _owner_group_fail_if_any
    from ..._periodic import PeriodicPointOrbits

    if (
        not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or not isinstance(execution_group, ExecutionGroup)
    ):
        raise TypeError("Periodic neighbor closure requires canonical Delaunay inputs.")
    dimension = source.ambient_dimension
    arity = dimension + 1
    cell_ids = np.asarray(mesh_data["cell_ids"], dtype=np.int64)
    cell_owners = np.asarray(mesh_data["cell_owner_ranks"], dtype=np.int32)
    neighbor_ids = np.asarray(mesh_data.get("graph_neighbor_ids"), dtype=np.int64)
    neighbor_owners = np.asarray(
        mesh_data.get("graph_neighbor_owner_ranks"), dtype=np.int32
    )
    owner_count = len(execution_group.spec.process_indices)
    local_error = None
    if (
        dimension not in (2, 3)
        or cell_ids.ndim != 1
        or np.unique(cell_ids).size != cell_ids.size
        or cell_owners.shape != cell_ids.shape
        or neighbor_ids.ndim != 1
        or neighbor_owners.shape != neighbor_ids.shape
    ):
        local_error = "Periodic Delaunay neighbor closure has malformed graph rows."
    local_cell_rows = {
        int(identifier): row for row, identifier in enumerate(cell_ids.tolist())
    }
    missing_by_owner: dict[int, set[int]] = {}
    if local_error is None:
        for identifier, owner in zip(neighbor_ids, neighbor_owners, strict=True):
            cell_id = int(identifier)
            owner_rank = int(owner)
            if owner_rank < 0 or owner_rank >= owner_count:
                local_error = "Periodic face graph names an unknown neighbor owner."
            elif cell_id in local_cell_rows:
                if int(cell_owners[local_cell_rows[cell_id]]) != owner_rank:
                    local_error = "Resident periodic neighbor has conflicting ownership."
            elif owner_rank == rank:
                local_error = (
                    "An owned periodic neighbor cell is absent from its owner view."
                )
            else:
                missing_by_owner.setdefault(owner_rank, set()).add(cell_id)
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic neighbor halo premises"
    )

    if "source_coordinate_stencil" not in mesh_data:
        try:
            if np.asarray(mesh_data["vertex_ids"], dtype=np.int64).size:
                support_source = NativePeriodicSource(
                    PeriodicPointOrbits(
                        source.domain.cell,
                        np.asarray(candidate["points"], dtype=np.float64),
                        np.asarray(candidate["point_ids"], dtype=np.int64),
                    ),
                    source.source_id,
                    source.source_revision,
                    point_owner_ranks=np.asarray(
                        candidate["point_owner_ranks"], dtype=np.int32
                    ),
                )
            else:
                support_source = source
            stencil, offsets = _initial_owner_local_periodic_coordinate_ancestry(
                support_source, mesh_data, source.domain.cell
            )
            mesh_data["source_coordinate_stencil"] = stencil
            mesh_data["exact_vertex_coordinate_offsets"] = (
                offsets if stencil is not None else None
            )
            local_error = None
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
    else:
        local_error = None
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic neighbor coordinate ancestry"
    )
    vertex_ids = np.asarray(mesh_data["vertex_ids"], dtype=np.int64)
    source_stencil = mesh_data["source_coordinate_stencil"]
    exact_offsets = mesh_data["exact_vertex_coordinate_offsets"]
    stencil_row_by_id: dict[int, int] = {}
    if source_stencil is not None:
        target_ids = np.asarray(source_stencil.target_global_ids, dtype=np.int64)
        if (
            target_ids.ndim != 1
            or target_ids.size != vertex_ids.size
            or not np.array_equal(target_ids, vertex_ids)
            or exact_offsets is None
            or len(exact_offsets) != vertex_ids.size
        ):
            local_error = "Periodic neighbor interpolation ancestry is not vertex-bound."
        else:
            stencil_row_by_id = {
                int(identifier): row for row, identifier in enumerate(target_ids)
            }
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic neighbor ancestry binding"
    )
    if source_stencil is not None and exact_offsets is None:
        raise ValueError("Periodic neighbor exact interpolation offsets are missing.")

    def exact_pair(value: object, /) -> list[int]:
        if not isinstance(value, Fraction):
            raise TypeError("Periodic neighbor exact payloads require Fractions.")
        return [int(value.numerator), int(value.denominator)]

    vertex_source_ids = np.asarray(mesh_data["vertex_source_ids"], dtype=np.int64)
    vertex_owner_ranks = np.asarray(mesh_data["vertex_owner_ranks"], dtype=np.int32)
    vertex_absolute_windings = np.asarray(
        mesh_data["vertex_absolute_windings"], dtype=np.int64
    )
    vertex_representatives = np.asarray(
        mesh_data["vertex_representative_ids"], dtype=np.int64
    )
    vertex_windings = np.asarray(mesh_data["vertex_windings"], dtype=np.int64)
    vertex_bits = np.asarray(mesh_data["vertex_coordinates"], dtype=np.float64).view(
        np.uint64
    )
    exact_vertex_coordinates = mesh_data["exact_vertex_coordinates"]
    cells = np.asarray(mesh_data["vertices"], dtype=np.int64)
    cell_vertex_shifts = np.asarray(mesh_data["cell_vertex_shifts"], dtype=np.int64)
    key_offsets = np.asarray(mesh_data["cell_key_offsets"], dtype=np.int64)
    key_source_ids = np.asarray(mesh_data["cell_key_source_ids"], dtype=np.int64)
    key_relative = np.asarray(mesh_data["cell_key_relative_windings"], dtype=np.int64)
    exact_cell_measures = tuple(mesh_data["exact_cell_measures"])
    cell_windings = np.asarray(mesh_data["cell_windings"], dtype=np.int64)
    raw_support_lower = mesh_data["support_fractional_lower"]
    raw_support_upper = mesh_data["support_fractional_upper"]
    local_error = None
    if raw_support_lower is None and raw_support_upper is None:
        support_lower = None
        support_upper = None
    elif raw_support_lower is None or raw_support_upper is None:
        local_error = "Periodic cell support bounds are only partially present."
        support_lower = None
        support_upper = None
    else:
        support_lower = np.asarray(raw_support_lower, dtype=np.float64).view(np.uint64)
        support_upper = np.asarray(raw_support_upper, dtype=np.float64).view(np.uint64)
        if (
            support_lower.shape != (cell_ids.size, dimension)
            or support_upper.shape != support_lower.shape
        ):
            local_error = "Periodic cell support bound rows are malformed."
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic neighbor support bounds"
    )

    def cell_payload(cell_row: int, target_owner: int, /) -> _PeriodicGraphCellPayload:
        vertex_payloads: list[_PeriodicGraphVertexPayload] = []
        for vertex_row_value in cells[cell_row].tolist():
            vertex_row = int(vertex_row_value)
            vertex_id = int(vertex_ids[vertex_row])
            ancestry: _PeriodicGraphVertexCoordinateAncestryPayload | None = None
            if source_stencil is not None:
                if exact_offsets is None:
                    raise ValueError(
                        "Periodic neighbor exact interpolation offsets are missing."
                    )
                stencil_row = stencil_row_by_id[vertex_id]
                ancestry = _periodic_vertex_ancestry_payload(
                    source_stencil, stencil_row, exact_offsets[stencil_row]
                )
            vertex_payloads.append(
                {
                    "vertex_id": vertex_id,
                    "coordinate_bits": [
                        int(value) for value in vertex_bits[vertex_row].tolist()
                    ],
                    "exact_coordinates": [
                        exact_pair(value)
                        for value in exact_vertex_coordinates[vertex_row]
                    ],
                    "source_id": int(vertex_source_ids[vertex_row]),
                    "owner_rank": int(vertex_owner_ranks[vertex_row]),
                    "absolute_winding": [
                        int(value)
                        for value in vertex_absolute_windings[vertex_row].tolist()
                    ],
                    "representative_id": int(vertex_representatives[vertex_row]),
                    "quotient_winding": [
                        int(value) for value in vertex_windings[vertex_row].tolist()
                    ],
                    "coordinate_ancestry": ancestry,
                }
            )
        key_start, key_stop = map(int, key_offsets[cell_row : cell_row + 2])
        return {
            "cell_id": int(cell_ids[cell_row]),
            "source_owner": int(cell_owners[cell_row]),
            "target_owner": int(target_owner),
            "vertices": vertex_payloads,
            "cell_vertex_shifts": [
                [int(value) for value in row.tolist()]
                for row in cell_vertex_shifts[cell_row]
            ],
            "key_source_ids": [
                int(value) for value in key_source_ids[key_start:key_stop].tolist()
            ],
            "key_relative_windings": [
                [int(value) for value in row.tolist()]
                for row in key_relative[key_start:key_stop]
            ],
            "cell_winding": [int(value) for value in cell_windings[cell_row].tolist()],
            "measure": exact_pair(exact_cell_measures[cell_row]),
            "support_lower_bits": (
                []
                if support_lower is None
                else [int(value) for value in support_lower[cell_row].tolist()]
            ),
            "support_upper_bits": (
                []
                if support_upper is None
                else [int(value) for value in support_upper[cell_row].tolist()]
            ),
            "neighbors": [],
            "neighbor_owners": [],
            "neighbor_weights": [],
        }

    # Halo cells reference authored sites outside a receiver's support bank
    # (for example after graph migration); each response carries their
    # canonical sender-independent rows with the authored owner rank.
    bank_point_ids = np.asarray(candidate["point_ids"], dtype=np.int64)
    bank_points = np.ascontiguousarray(
        np.asarray(candidate["points"], dtype=np.float64).reshape(
            (bank_point_ids.size, dimension)
        )
    )
    bank_owner_ranks = np.asarray(candidate["point_owner_ranks"], dtype=np.int32)
    source_point_bank: dict[int, _PeriodicGraphSourcePointPayload] = {
        int(identifier): {
            "point_id": int(identifier),
            "owner_rank": int(owner),
            "coordinate_bits": [int(value) for value in bits],
        }
        for identifier, owner, bits in zip(
            bank_point_ids.tolist(),
            bank_owner_ranks.tolist(),
            bank_points.view(np.uint64).tolist(),
            strict=True,
        )
    }

    incoming_cells, resident_source_points = _exchange_periodic_neighbor_payloads(
        missing_by_owner,
        local_cell_rows,
        cell_owners,
        cell_payload,
        source_point_bank,
        dimension,
        rank,
        execution_group,
        axis_name,
    )

    try:
        cell_records: dict[int, _PeriodicGraphCellPayload] = {
            int(identifier): cell_payload(row, rank)
            for row, identifier in enumerate(cell_ids.tolist())
        }
        if set(cell_records).intersection(incoming_cells):
            raise ValueError("Periodic neighbor request returned a resident cell twice.")
        cell_records.update(incoming_cells)
        vertex_records: dict[int, _PeriodicGraphVertexPayload] = {}
        for cell in cell_records.values():
            for vertex in cell["vertices"]:
                vertex_id = int(vertex["vertex_id"])
                previous = vertex_records.get(vertex_id)
                if previous is not None and previous != vertex:
                    differing = sorted(
                        name
                        for name, value in vertex.items()
                        if dict(previous.items()).get(name) != value
                    )
                    raise ValueError(
                        "Periodic neighbor cells disagree on shared vertex geometry "
                        f"(vertex {vertex_id}, fields {differing})."
                    )
                vertex_records[vertex_id] = vertex

        def exact_fraction(raw: object, /) -> Fraction:
            if (
                not isinstance(raw, list)
                or len(raw) != 2
                or any(
                    isinstance(value, bool) or not isinstance(value, int) for value in raw
                )
                or raw[1] <= 0
            ):
                raise ValueError("Periodic exact scalar payload is malformed.")
            return Fraction(raw[0], raw[1])

        cell_order = np.asarray(sorted(cell_records), dtype=np.int64)
        vertex_order = np.asarray(sorted(vertex_records), dtype=np.int64)
        vertex_row_by_id = {
            int(identifier): row for row, identifier in enumerate(vertex_order.tolist())
        }
        cells = np.asarray(
            [
                [
                    vertex_row_by_id[int(vertex["vertex_id"])]
                    for vertex in cell_records[int(identifier)]["vertices"]
                ]
                for identifier in cell_order.tolist()
            ],
            dtype=np.int32,
        ).reshape((-1, arity))
        cell_vertex_shifts_ = np.asarray(
            [
                cell_records[int(identifier)]["cell_vertex_shifts"]
                for identifier in cell_order.tolist()
            ],
            dtype=np.int64,
        ).reshape((-1, arity, dimension))
        cell_owner_ranks_ = np.asarray(
            [
                int(cell_records[int(identifier)]["source_owner"])
                for identifier in cell_order.tolist()
            ],
            dtype=np.int32,
        )
        exact_vertex_bank = tuple(
            tuple(
                exact_fraction(value)
                for value in vertex_records[int(identifier)]["exact_coordinates"]
            )
            for identifier in vertex_order.tolist()
        )
        vertex_coordinate_bits = np.asarray(
            [
                vertex_records[int(identifier)]["coordinate_bits"]
                for identifier in vertex_order.tolist()
            ],
            dtype=np.uint64,
        ).reshape((-1, dimension))
        vertex_coordinates_ = vertex_coordinate_bits.view(np.float64)
        vertex_source_ids_ = np.asarray(
            [
                int(vertex_records[int(identifier)]["source_id"])
                for identifier in vertex_order.tolist()
            ],
            dtype=np.int64,
        )
        vertex_owner_ranks_ = np.asarray(
            [
                int(vertex_records[int(identifier)]["owner_rank"])
                for identifier in vertex_order.tolist()
            ],
            dtype=np.int32,
        )
        vertex_absolute_windings_ = np.asarray(
            [
                vertex_records[int(identifier)]["absolute_winding"]
                for identifier in vertex_order.tolist()
            ],
            dtype=np.int64,
        ).reshape((-1, dimension))
        vertex_representatives_ = np.asarray(
            [
                int(vertex_records[int(identifier)]["representative_id"])
                for identifier in vertex_order.tolist()
            ],
            dtype=np.int64,
        )
        vertex_windings_ = np.asarray(
            [
                vertex_records[int(identifier)]["quotient_winding"]
                for identifier in vertex_order.tolist()
            ],
            dtype=np.int64,
        ).reshape((-1, dimension))
        exact_cell_measures_ = tuple(
            exact_fraction(cell_records[int(identifier)]["measure"])
            for identifier in cell_order.tolist()
        )
        for cell_row, identifier in enumerate(cell_order.tolist()):
            cell = cell_records[int(identifier)]
            if (
                len(cell["key_source_ids"]) != arity
                or len(cell["key_relative_windings"]) != arity
                or len(cell["cell_winding"]) != dimension
                or len(cell["support_lower_bits"]) != len(cell["support_upper_bits"])
                or len(cell["support_lower_bits"]) not in (0, dimension)
            ):
                raise ValueError("Periodic neighbor cell has malformed exact keys.")
            exact_points = tuple(exact_vertex_bank[int(row)] for row in cells[cell_row])
            origin = exact_points[0]
            edges = tuple(
                tuple(
                    exact_points[edge + 1][axis] - origin[axis]
                    for axis in range(dimension)
                )
                for edge in range(dimension)
            )
            if dimension == 2:
                determinant = edges[0][0] * edges[1][1] - edges[0][1] * edges[1][0]
                measure = determinant / 2
            else:
                first, second, third = edges
                determinant = (
                    first[0] * (second[1] * third[2] - second[2] * third[1])
                    - first[1] * (second[0] * third[2] - second[2] * third[0])
                    + first[2] * (second[0] * third[1] - second[1] * third[0])
                )
                measure = determinant / 6
            if measure <= 0 or measure != exact_cell_measures_[cell_row]:
                raise ValueError("Periodic neighbor cell exact measure is inconsistent.")
        support_widths = {
            len(cell_records[int(identifier)]["support_lower_bits"])
            for identifier in cell_order.tolist()
        }
        support_upper_widths = {
            len(cell_records[int(identifier)]["support_upper_bits"])
            for identifier in cell_order.tolist()
        }
        if support_widths != support_upper_widths or len(support_widths) > 1:
            raise ValueError("Periodic neighbor support-bound rows are inconsistent.")
        if support_widths == {dimension}:
            support_lower_ = (
                np.asarray(
                    [
                        cell_records[int(identifier)]["support_lower_bits"]
                        for identifier in cell_order.tolist()
                    ],
                    dtype=np.uint64,
                )
                .reshape((-1, dimension))
                .view(np.float64)
            )
            support_upper_ = (
                np.asarray(
                    [
                        cell_records[int(identifier)]["support_upper_bits"]
                        for identifier in cell_order.tolist()
                    ],
                    dtype=np.uint64,
                )
                .reshape((-1, dimension))
                .view(np.float64)
            )
            if (
                np.any(~np.isfinite(support_lower_))
                or np.any(~np.isfinite(support_upper_))
                or np.any(support_lower_ > support_upper_)
            ):
                raise ValueError("Periodic neighbor support bounds are invalid.")
        elif support_widths == {0}:
            support_lower_ = None
            support_upper_ = None
        elif not support_widths and not cell_order.size:
            support_lower_ = (
                None if support_lower is None else support_lower.view(np.float64)
            )
            support_upper_ = (
                None if support_upper is None else support_upper.view(np.float64)
            )
        else:
            raise ValueError("Periodic neighbor support-bound rows are inconsistent.")
        key_source_ids_ = np.asarray(
            [
                cell_records[int(identifier)]["key_source_ids"]
                for identifier in cell_order.tolist()
            ],
            dtype=np.int64,
        ).reshape((-1, arity))
        key_relative_ = np.asarray(
            [
                cell_records[int(identifier)]["key_relative_windings"]
                for identifier in cell_order.tolist()
            ],
            dtype=np.int64,
        ).reshape((-1, arity, dimension))
        cell_windings_ = np.asarray(
            [
                cell_records[int(identifier)]["cell_winding"]
                for identifier in cell_order.tolist()
            ],
            dtype=np.int64,
        ).reshape((-1, dimension))
        ancestry_rows: list[_PeriodicGraphVertexCoordinateAncestryPayload] = []
        for identifier in vertex_order.tolist():
            ancestry_row = vertex_records[int(identifier)]["coordinate_ancestry"]
            if ancestry_row is not None:
                ancestry_rows.append(ancestry_row)
        if ancestry_rows and len(ancestry_rows) != vertex_order.size:
            raise ValueError("Periodic neighbor vertices have incomplete ancestry.")
        source_stencil_: VertexInterpolationStencil | None = None
        exact_offsets_: tuple[tuple[Fraction, ...], ...] | None = None
        cell_kind = str(mesh_data["cell_kind"])
        element = lagrange_element(cell_kind, 1)
        cell_rows_ = np.arange(cell_order.size, dtype=np.int64)
        vertex_rows_ = np.arange(vertex_order.size, dtype=np.int64)
        cell_measures_ = np.asarray(
            [float(value) for value in exact_cell_measures_], dtype=np.float64
        )
        local_entity_ids: dict[int, np.ndarray] = {}
        entity_vertex_offsets: dict[int, np.ndarray] = {}
        entity_vertex_values: dict[int, np.ndarray] = {}
        local_mesh = None
        blocks: tuple[dict[str, Any], ...]
        if cell_order.size:
            block = CellBlock("periodic", cell_kind, cells, global_ids=cell_order)
            local_mesh = CellMesh(
                vertex_coordinates_,
                (block,),
                vertex_global_ids=vertex_order,
            )
            if ancestry_rows:
                source_stencil_, exact_offsets_ = _periodic_ancestry_stencil(
                    ancestry_rows,
                    vertex_order,
                    local_mesh.entity_set(0).entity_set_id,
                    dimension,
                )
            entity_vertices = _entity_vertex_rows(local_mesh)
            for degree, rows_at_degree in enumerate(entity_vertices):
                identifiers = np.asarray(
                    local_mesh.entity_set(degree).entity_ids, dtype=np.int64
                )
                if degree == 0:
                    ordered_rows = np.arange(vertex_order.size, dtype=np.int64)
                elif degree == dimension:
                    ordered_rows = np.arange(cell_order.size, dtype=np.int64)
                    if not np.array_equal(identifiers, cell_order):
                        raise ValueError("Periodic neighbor cell row order changed.")
                else:
                    ordered_rows = np.argsort(identifiers, kind="stable")
                local_entity_ids[degree] = identifiers[ordered_rows]
                offsets = np.zeros((ordered_rows.size + 1,), dtype=np.int64)
                values: list[np.ndarray] = []
                for local_row, entity_row in enumerate(ordered_rows):
                    vertices_ = np.asarray(
                        rows_at_degree[int(entity_row)], dtype=np.int64
                    )
                    values.append(vertices_.astype(np.int32, copy=False))
                    offsets[local_row + 1] = offsets[local_row] + vertices_.size
                entity_vertex_offsets[degree] = offsets
                entity_vertex_values[degree] = (
                    np.concatenate(values).astype(np.int32, copy=False)
                    if values
                    else np.zeros((0,), dtype=np.int32)
                )
            blocks = (
                {
                    "name": "periodic",
                    "cell_kind": cell_kind,
                    "cell_rows": cell_rows_,
                    "cell_ids": cell_order,
                    "vertices": cells,
                    "vertex_valid": np.ones(cells.shape, dtype=np.bool_),
                    "coordinate_routes": cells,
                    "element": element,
                    "element_rows": cell_rows_.astype(np.int32),
                    "source_cell_ids": cell_order,
                    "chart_arguments": None,
                    "cell_measures": cell_measures_,
                    "face_ids": None,
                    "cell_face_offsets": None,
                    "cell_face_values": None,
                    "cell_face_signs": None,
                    "face_vertex_offsets": None,
                    "face_vertex_values": None,
                    "cell_vertex_shifts": cell_vertex_shifts_,
                },
            )
        else:
            for degree in range(dimension + 1):
                local_entity_ids[degree] = np.zeros((0,), dtype=np.int64)
                entity_vertex_offsets[degree] = np.zeros((1,), dtype=np.int64)
                entity_vertex_values[degree] = np.zeros((0,), dtype=np.int32)
            blocks = ()
        graph_fields = (
            "graph_cell_ids",
            "graph_cell_offsets",
            "graph_neighbor_ids",
            "graph_neighbor_owner_ranks",
            "graph_neighbor_weights",
            "graph_cell_owner_ranks",
            "graph_cell_weights",
        )
        expanded_mesh_data = {
            "cell_rows": cell_rows_,
            "cell_ids": cell_order,
            "owned": cell_owner_ranks_ == rank,
            "cell_measures": cell_measures_,
            "exact_cell_measures": exact_cell_measures_,
            "cell_owner_ranks": cell_owner_ranks_,
            "support_cell_mask": np.ones(cell_order.shape, dtype=np.bool_),
            "vertices": cells,
            "vertex_valid": np.ones(cells.shape, dtype=np.bool_),
            "vertex_rows": vertex_rows_,
            "vertex_ids": vertex_order,
            "vertex_coordinates": vertex_coordinates_,
            "exact_vertex_coordinates": exact_vertex_bank,
            "vertex_source_ids": vertex_source_ids_,
            "vertex_owner_ranks": vertex_owner_ranks_,
            "vertex_absolute_windings": vertex_absolute_windings_,
            "coordinate_rows": vertex_rows_,
            "coordinates": vertex_coordinates_.copy(),
            "exact_coordinates": exact_vertex_bank,
            "entity_set_ids": {},
            "local_entity_ids": local_entity_ids,
            "entity_vertex_offsets": entity_vertex_offsets,
            "entity_vertex_values": entity_vertex_values,
            "cell_key_offsets": np.arange(cell_order.size + 1, dtype=np.int64) * arity,
            "cell_key_source_ids": key_source_ids_.reshape(-1),
            "cell_key_relative_windings": key_relative_.reshape((-1, dimension)),
            "periodic_cell_ids": cell_order.copy(),
            "vertex_representative_ids": vertex_representatives_,
            "vertex_windings": vertex_windings_,
            "cell_windings": cell_windings_,
            "support_fractional_lower": support_lower_,
            "support_fractional_upper": support_upper_,
            "geometry_layout_id": mesh_data["geometry_layout_id"],
            "blocks": blocks,
            "local_mesh": local_mesh,
            "cell_kind": cell_kind,
            "cell_vertex_shifts": cell_vertex_shifts_,
            "vertex_keys": tuple(
                (
                    int(vertex_source_ids_[row]),
                    tuple(int(value) for value in vertex_absolute_windings_[row]),
                )
                for row in range(vertex_order.size)
            ),
            "source_coordinate_stencil": source_stencil_,
            "exact_vertex_coordinate_offsets": exact_offsets_,
        }
        for field in graph_fields:
            expanded_mesh_data[field] = mesh_data[field]
        graph_neighbor_ids = np.asarray(
            expanded_mesh_data["graph_neighbor_ids"], dtype=np.int64
        )
        graph_neighbor_owners = np.asarray(
            expanded_mesh_data["graph_neighbor_owner_ranks"], dtype=np.int32
        )
        expanded_rows = {
            int(identifier): row for row, identifier in enumerate(cell_order.tolist())
        }
        neighbor_rows = np.asarray(
            [expanded_rows.get(int(identifier), -1) for identifier in graph_neighbor_ids],
            dtype=np.int64,
        )
        if np.any(neighbor_rows < 0) or not np.array_equal(
            cell_owner_ranks_[neighbor_rows], graph_neighbor_owners
        ):
            raise ValueError("Periodic owner-local view omits a face-neighbor cell.")
        mesh_data.update(expanded_mesh_data)
        local_error = None
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "periodic neighbor halo materialization"
    )
    from .._native_periodic_power import _owner_local_periodic_site_weights_for_support

    union_ids = np.asarray(sorted(resident_source_points), dtype=np.int64)
    union_owner_ranks = np.asarray(
        [resident_source_points[int(value)]["owner_rank"] for value in union_ids],
        dtype=np.int32,
    )
    union_site_weights = _owner_local_periodic_site_weights_for_support(
        source,
        union_ids,
        union_owner_ranks,
        rank,
        execution_group,
        axis_name=f"{axis_name}_halo_site_weights",
    )
    if union_ids.size == bank_point_ids.size:
        return
    union_points = (
        np.asarray(
            [
                resident_source_points[int(value)]["coordinate_bits"]
                for value in union_ids
            ],
            dtype=np.uint64,
        )
        .reshape((-1, dimension))
        .view(np.float64)
    )
    # Halo-only sites are non-owned support of this view; their owner ranks are
    # the authored owners carried by the sending cell owner.
    mesh_data["expanded_source_authority"] = NativePeriodicSource(
        PeriodicPointOrbits(source.domain.cell, union_points, union_ids),
        source.source_id,
        source.source_revision,
        site_weights=union_site_weights,
        point_owner_ranks=union_owner_ranks,
    )
    # The published view binds its source rows to this same unioned bank.
    candidate["points"] = union_points
    candidate["point_ids"] = union_ids
    candidate["point_owner_ranks"] = union_owner_ranks
    candidate["source_owned"] = union_owner_ranks == rank


def _owner_local_periodic_candidate_from_accepted_view(
    view: OwnerLocalCellGeometry,
    source: NativePeriodicSource,
    mesh_data: dict[str, Any],
    source_content_id: str,
    rank: int,
    part_count: int,
    /,
) -> OwnerLocalPeriodicCandidate:
    from ....discretization._view_support import OwnerLocalCellGeometry
    from ..._periodic import OwnerLocalPeriodicCandidate, PeriodicPointOrbits

    if (
        not isinstance(view, OwnerLocalCellGeometry)
        or not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or source.point_owner_ranks is None
        or not isinstance(source_content_id, str)
        or not source_content_id
        or source_content_id != view.owner_directory_data.source_manifest_id
        or view.source_map_id is not None
        or view.source_context_id != source.binding_id
        or view.source_id != source.source_id
        or view.source_revision != source.source_revision
        or view.owner_directory_data.part_count != part_count
        or view.candidate_revision_id is None
        or view.periodic_topology_id is None
        or view.periodic_face_coverage_id is None
    ):
        raise TypeError("Accepted Delaunay graph source is not a current typed view.")
    source_ids = np.asarray(source.domain.point_ids, dtype=np.int64)
    source_owners = np.asarray(source.point_owner_ranks, dtype=np.int32)
    source_points = np.asarray(source.domain.points, dtype=np.float64)
    view_source_ids = np.asarray(view.source_point_ids, dtype=np.int64)
    view_source_owners = np.asarray(view.source_owner_ranks, dtype=np.int32)
    view_owner_by_id = {
        int(identifier): int(owner)
        for identifier, owner in zip(
            view_source_ids.tolist(), view_source_owners.tolist(), strict=True
        )
    }
    if (
        source_owners.shape != source_ids.shape
        or source_points.shape != (source_ids.size, source.ambient_dimension)
        or set(view_owner_by_id) != set(source_ids.tolist())
        or any(
            view_owner_by_id[int(identifier)] != int(owner)
            for identifier, owner in zip(
                source_ids.tolist(), source_owners.tolist(), strict=True
            )
        )
    ):
        raise ValueError("Accepted Delaunay source rows differ from their local view.")
    exact_source_points = tuple(
        tuple(Fraction.from_float(float(value)) for value in row) for row in source_points
    )
    local_mesh = mesh_data["local_mesh"]
    if (
        None if local_mesh is None else local_mesh.mesh_id
    ) != view.local_mesh_id or not np.array_equal(
        np.asarray(mesh_data["cell_ids"], dtype=np.int64),
        np.asarray(view.cell_ids, dtype=np.int64),
    ):
        raise ValueError("Accepted Delaunay mesh data changed the local carrier.")
    # Adapted views key midpoint vertices by themselves; their exact roots are
    # the cumulative coordinate ancestry carried with the accepted mesh data. A
    # fixed-topology motion of an adapted view keeps that ancestry without being
    # the adaptation's target. An owner without resident vertices has none.
    stencil = (
        mesh_data["source_coordinate_stencil"]
        if (
            view.adaptive_result is not None or view.source_coordinate_stencil is not None
        )
        and np.asarray(view.vertex_ids).size
        else None
    )
    return OwnerLocalPeriodicCandidate(
        rank,
        part_count,
        source.ambient_dimension,
        local_mesh,
        source.domain.cell,
        source_id=view.source_id,
        source_revision=view.source_revision,
        source_manifest_id=source_content_id,
        source_mesh_id=view.source_mesh_id,
        source_distribution_id=view.distribution_id,
        source_part_id=view.part_id,
        source_geometry_id=view.source_geometry_id,
        coordinate_contract_id=view.coordinate_contract_id,
        source_topology_id=view.source_topology_id,
        periodic_topology_id=view.periodic_topology_id,
        face_coverage_id=view.periodic_face_coverage_id,
        candidate_revision_id=view.candidate_revision_id,
        periodic_cell_id=source.domain.cell.cell_id,
        source_context_id=source.binding_id,
        geometry_layout_id=view.geometry_layout_id,
        source_point_coordinates=source_points,
        source_point_ids=source_ids,
        source_owner_ranks=source_owners,
        source_owned=source_owners == rank,
        source_point_exact_coordinates=exact_source_points,
        cell_ids=mesh_data["cell_ids"],
        cell_owner_ranks=mesh_data["cell_owner_ranks"],
        cell_key_offsets=mesh_data["cell_key_offsets"],
        cell_key_source_ids=mesh_data["cell_key_source_ids"],
        cell_key_relative_windings=mesh_data["cell_key_relative_windings"],
        cell_windings=mesh_data["cell_windings"],
        vertex_ids=mesh_data["vertex_ids"],
        vertex_owner_ranks=mesh_data["vertex_owner_ranks"],
        vertex_source_ids=mesh_data["vertex_source_ids"],
        vertex_absolute_windings=mesh_data["vertex_absolute_windings"],
        exact_vertex_coordinates=tuple(mesh_data["exact_vertex_coordinates"]),
        exact_cell_measures=tuple(mesh_data["exact_cell_measures"]),
        owned_cell_ids=mesh_data["graph_cell_ids"],
        owned_cell_owner_ranks=mesh_data["graph_cell_owner_ranks"],
        owned_cell_weights=mesh_data["graph_cell_weights"],
        cell_neighbor_offsets=mesh_data["graph_cell_offsets"],
        cell_neighbor_ids=mesh_data["graph_neighbor_ids"],
        cell_neighbor_owner_ranks=mesh_data["graph_neighbor_owner_ranks"],
        cell_neighbor_weights=mesh_data["graph_neighbor_weights"],
        vertex_coordinate_stencil=stencil,
        exact_vertex_coordinate_offsets=(
            None
            if stencil is None
            else tuple(mesh_data["exact_vertex_coordinate_offsets"])
        ),
    )


def _owner_local_periodic_source_from_view(
    view: OwnerLocalCellGeometry,
    /,
) -> tuple[NativePeriodicSource, ExactPowerCellGeometrySource | None]:
    from fractions import Fraction

    from ....discretization._exact_power_geometry import (
        ExactPowerCellGeometrySource,
    )
    from ....discretization._view_support import OwnerLocalCellGeometry
    from ..._periodic import PeriodicPointOrbits

    if not isinstance(view, OwnerLocalCellGeometry):
        raise TypeError("view must be OwnerLocalCellGeometry.")
    source = view.source_value
    source_geometry = view.source_geometry_authority
    if (
        not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or source.source_id != view.source_id
        or source.source_revision != view.source_revision
    ):
        raise TypeError("Periodic local view lacks its typed authored source operands.")
    source.validate_restored()
    view_ids = np.asarray(view.source_point_ids, dtype=np.int64)
    view_owners = np.asarray(view.source_owner_ranks, dtype=np.int32)
    view_owned = np.asarray(view.source_owned, dtype=np.bool_)
    parts = view.owner_directory_data.part_count

    def require_view_bank(
        domain: PeriodicPointOrbits,
        owners: np.ndarray,
        /,
    ) -> None:
        domain_ids = np.asarray(domain.point_ids, dtype=np.int64)
        if (
            domain.cell.cell_id != source.domain.cell.cell_id
            or domain_ids.ndim != 1
            or owners.shape != domain_ids.shape
            or view_ids.shape != view_owners.shape
            or view_ids.shape != view_owned.shape
            or np.unique(domain_ids).size != domain_ids.size
            or np.unique(view_ids).size != view_ids.size
            or set(domain_ids.tolist()) != set(view_ids.tolist())
            or np.any(owners < 0)
            or np.any(owners >= parts)
            or np.any(view_owners < 0)
            or np.any(view_owners >= parts)
            or not np.array_equal(view_owned, view_owners == view.owner_rank)
        ):
            raise ValueError("Periodic local source owner banks are malformed.")
        owner_by_id = {
            int(identifier): int(owner)
            for identifier, owner in zip(
                view_ids.tolist(), view_owners.tolist(), strict=True
            )
        }
        if any(
            owner_by_id[int(identifier)] != int(owner)
            for identifier, owner in zip(
                domain_ids.tolist(), owners.tolist(), strict=True
            )
        ):
            raise ValueError("Periodic local source owners differ from the view.")

    def require_authored_rows(
        domain: PeriodicPointOrbits,
        owners: np.ndarray,
        weights: np.ndarray | None,
        /,
    ) -> None:
        if domain.cell.cell_id != source.domain.cell.cell_id:
            raise ValueError("Periodic authored source uses a different lattice.")
        domain_ids = np.asarray(domain.point_ids, dtype=np.int64)
        domain_points = np.asarray(domain.points, dtype=np.float64)
        authored_ids = np.asarray(source.domain.point_ids, dtype=np.int64)
        authored_points = np.asarray(source.domain.points, dtype=np.float64)
        if (
            domain_points.shape != (domain_ids.size, source.ambient_dimension)
            or authored_points.shape != (authored_ids.size, source.ambient_dimension)
            or owners.shape != domain_ids.shape
        ):
            raise ValueError("Periodic authored source arrays are malformed.")
        domain_row_by_id = {
            int(identifier): row for row, identifier in enumerate(domain_ids.tolist())
        }
        authored_owner_by_id = (
            None
            if source.point_owner_ranks is None
            else {
                int(identifier): int(owner)
                for identifier, owner in zip(
                    authored_ids.tolist(),
                    np.asarray(source.point_owner_ranks, dtype=np.int32).tolist(),
                    strict=True,
                )
            }
        )
        owner_by_id = {
            int(identifier): int(owner)
            for identifier, owner in zip(
                domain_ids.tolist(), owners.tolist(), strict=True
            )
        }
        authored_weight_values = (
            None
            if source.site_weights is None
            else np.asarray(source.site_weights, dtype=np.float64)
        )
        if (
            authored_weight_values is not None
            and authored_weight_values.shape != authored_ids.shape
        ):
            raise ValueError("Periodic authored site weights differ from site IDs.")
        if authored_weight_values is None and weights is not None:
            raise ValueError("Periodic source authority introduced site weights.")
        if (
            authored_weight_values is not None
            and weights is None
            and np.any(authored_weight_values != 0.0)
        ):
            raise ValueError("Periodic source authority dropped nonzero site weights.")
        authority_weights = (
            None if weights is None else np.asarray(weights, dtype=np.float64)
        )
        if authority_weights is not None and authority_weights.shape != domain_ids.shape:
            raise ValueError("Periodic source authority weights differ from site IDs.")
        for row, identifier_value in enumerate(authored_ids.tolist()):
            identifier = int(identifier_value)
            domain_row = domain_row_by_id.get(identifier)
            if domain_row is None:
                raise ValueError("Periodic source authority omitted an authored site.")
            if not np.array_equal(
                authored_points[row].view(np.uint64),
                domain_points[domain_row].view(np.uint64),
            ):
                raise ValueError("Periodic source authority changed an authored site.")
            if (
                authored_owner_by_id is not None
                and authored_owner_by_id[identifier] != owner_by_id[identifier]
            ):
                raise ValueError(
                    "Periodic source authority changed authored site ownership."
                )
            if authored_weight_values is not None and authority_weights is not None:
                if int(
                    np.asarray(authored_weight_values[row], dtype=np.float64).view(
                        np.uint64
                    )
                ) != int(
                    np.asarray(authority_weights[domain_row], dtype=np.float64).view(
                        np.uint64
                    )
                ):
                    raise ValueError(
                        "Periodic source authority changed an authored weight."
                    )

    if source_geometry is None:
        if (
            view.source_map_id is not None
            or view.source_context_id != source.binding_id
            or source.point_owner_ranks is None
        ):
            raise ValueError("Periodic source view map/context binding is stale.")
        owners = np.asarray(source.point_owner_ranks, dtype=np.int32)
        require_view_bank(source.domain, owners)
        require_authored_rows(source.domain, owners, source.site_weights)
        return source, None

    if isinstance(source_geometry, NativePeriodicSource):
        source_geometry.validate_restored()
        if (
            not isinstance(source_geometry.domain, PeriodicPointOrbits)
            or source_geometry.source_id != source.source_id
            or source_geometry.source_revision != source.source_revision
            or source_geometry.point_owner_ranks is None
            or view.source_map_id is not None
            or source_geometry.binding_id != view.source_context_id
        ):
            raise ValueError(
                "Periodic support source differs from its compact local view."
            )
        owners = np.asarray(source_geometry.point_owner_ranks, dtype=np.int32)
        require_view_bank(source_geometry.domain, owners)
        require_authored_rows(
            source_geometry.domain,
            owners,
            None
            if source_geometry.site_weights is None
            else np.asarray(source_geometry.site_weights, dtype=np.float64),
        )
        return source_geometry, None

    if type(source_geometry) is not ExactPowerCellGeometrySource:
        raise TypeError(
            "Periodic local geometry authority must be a native source or exact power map."
        )
    context = source_geometry.periodic_source_context
    if (
        context is None
        or not isinstance(context.periodic_source, PeriodicPointOrbits)
        or source_geometry.source_id != source.source_id
        or source_geometry.source_revision != source.source_revision
        or source_geometry.source_map_id != view.source_map_id
        or context.context_id != view.source_context_id
        or context.periodic_source.cell.cell_id != source.domain.cell.cell_id
        or type(context.weights_present) is not bool
    ):
        raise ValueError(
            "Exact power source operands differ from the compact local view."
        )
    periodic_source = context.periodic_source
    context_ids = np.asarray(periodic_source.point_ids, dtype=np.int64)
    exact_weights = tuple(context.exact_source_weights)
    if len(exact_weights) != context_ids.size or any(
        not isinstance(value, Fraction) for value in exact_weights
    ):
        raise ValueError("Exact periodic power weights differ from the source site bank.")
    sorted_ids = np.sort(context_ids, kind="stable")
    weight_by_id = {
        int(identifier): float(weight)
        for identifier, weight in zip(sorted_ids.tolist(), exact_weights, strict=True)
    }
    weights = (
        None
        if not context.weights_present
        else np.asarray(
            [weight_by_id[int(identifier)] for identifier in context_ids.tolist()],
            dtype=np.float64,
        )
    )
    view_owner_by_id = {
        int(identifier): int(owner)
        for identifier, owner in zip(view_ids.tolist(), view_owners.tolist(), strict=True)
    }
    try:
        owners = np.asarray(
            [view_owner_by_id[int(identifier)] for identifier in context_ids.tolist()],
            dtype=np.int32,
        )
    except KeyError as error:
        raise ValueError(
            "Exact power context site is absent from its local owner bank."
        ) from error
    require_view_bank(periodic_source, owners)
    require_authored_rows(periodic_source, owners, weights)
    expanded_source = NativePeriodicSource(
        periodic_source,
        source.source_id,
        source.source_revision,
        site_weights=weights,
        point_owner_ranks=owners,
    )
    expanded_source.validate_restored()
    return expanded_source, source_geometry
