#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from fractions import Fraction
from numbers import Integral
from typing import Any, TYPE_CHECKING

import numpy as np
from jax.typing import ArrayLike

from ...._fingerprint import canonical_fingerprint
from ....discretization._cell_mesh import CellMesh
from ..._periodic import PeriodicPointOrbits
from ._owner_delaunay import (
    _evaluate_owner_local_periodic_coordinate_ancestry,
    _periodic_ancestry_stencil,
    _periodic_vertex_ancestry_payload,
)
from ._source import (
    _PeriodicGraphCellPayload,
    _PeriodicGraphMigrationPayload,
    _PeriodicGraphSourcePointPayload,
    _PeriodicGraphVertexCoordinateAncestryPayload,
    _PeriodicGraphVertexPayload,
    NativePeriodicSource,
)


if TYPE_CHECKING:
    from ...._execution_runtime import ExecutionGroup
    from ....discretization._periodic_cell import PeriodicCell
    from ....graph._distributed_partition import DistributedGraphPartitionResult
    from ....graph._partition import GraphPartitionPlan
    from ..._lineage import VertexInterpolationStencil
    from ..._periodic import OwnerLocalPeriodicCandidate


def _owner_local_periodic_exchange_json_messages(
    outgoing_by_owner: tuple[bytes | None, ...],
    local_rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> dict[int, bytes]:
    from ...._execution_runtime import ExecutionGroup
    from ..._distribution import (
        _owner_exchange_message_banks,
        _owner_group_allgather,
        _owner_group_fail_if_any,
    )

    if (
        not isinstance(execution_group, ExecutionGroup)
        or not isinstance(local_rank, Integral)
        or isinstance(local_rank, bool)
        or not 0 <= int(local_rank) < len(execution_group.spec.process_indices)
        or len(outgoing_by_owner) != len(execution_group.spec.process_indices)
        or outgoing_by_owner[int(local_rank)] is not None
        or not isinstance(axis_name, str)
        or not axis_name.strip()
    ):
        raise ValueError("Periodic owner messages do not match their execution group.")
    rank = int(local_rank)
    local_width = max(
        (len(message) for message in outgoing_by_owner if message is not None),
        default=0,
    )
    widths = np.asarray(
        _owner_group_allgather(
            np.asarray([local_width], dtype=np.int64),
            execution_group,
            f"{axis_name}_width",
        ),
        dtype=np.int64,
    ).reshape(-1)
    if widths.shape != (len(outgoing_by_owner),) or np.any(widths < 0):
        raise ValueError("Periodic owner message widths are malformed.")
    width = max(1, int(np.max(widths, initial=0)))
    outgoing = []
    for message in outgoing_by_owner:
        if message is None:
            outgoing.append(np.zeros((0, width), dtype=np.uint8))
            continue
        if not message:
            raise ValueError("Periodic owner messages cannot be empty.")
        bank = np.zeros((1, width), dtype=np.uint8)
        bank[0, : len(message)] = np.frombuffer(message, dtype=np.uint8)
        outgoing.append(bank)
    incoming = _owner_exchange_message_banks(
        tuple(outgoing),
        rank,
        execution_group,
        f"{axis_name}_payload",
    )
    messages: dict[int, bytes] = {}
    local_error = None
    try:
        for sender, rows in incoming.items():
            values = np.asarray(rows, dtype=np.uint8)
            if values.ndim != 2 or values.shape[1] != width:
                raise ValueError("Periodic owner message rows have the wrong width.")
            decoded = tuple(bytes(row).rstrip(b"\0") for row in values)
            if any(not value for value in decoded):
                raise ValueError("Periodic owner message payload is empty.")
            if sender in messages:
                raise ValueError("Periodic owner sent duplicate directed messages.")
            if len(decoded) != 1:
                raise ValueError("Periodic owner sent an unexpected message count.")
            messages[sender] = decoded[0]
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_decode",
        "periodic owner message decoding",
    )
    return messages


def _owner_local_periodic_vertex_owners_from_cells(
    mesh_data: dict[str, Any],
    target_cell_ids: ArrayLike,
    target_cell_owner_ranks: ArrayLike,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> dict[int, int]:
    from ...._execution_runtime import ExecutionGroup
    from ..._distribution import (
        _owner_group_fail_if_any,
        _owner_group_minimum_owner_ranks,
    )

    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    parts = len(execution_group.spec.process_indices)
    local_error = None
    query_ids = np.zeros((0,), dtype=np.int64)
    owner_candidates = np.zeros((0, 2), dtype=np.int64)
    try:
        cell_ids = np.asarray(mesh_data["cell_ids"])
        cells = np.asarray(mesh_data["vertices"])
        vertex_ids = np.asarray(mesh_data["vertex_ids"])
        selected_cells = np.asarray(target_cell_ids)
        selected_owners = np.asarray(target_cell_owner_ranks)
        if (
            not 0 <= rank < parts
            or cell_ids.ndim != 1
            or cell_ids.dtype.kind not in "iu"
            or np.unique(cell_ids).size != cell_ids.size
            or cells.ndim != 2
            or cells.shape[0] != cell_ids.size
            or cells.dtype.kind not in "iu"
            or vertex_ids.ndim != 1
            or vertex_ids.dtype.kind not in "iu"
            or np.unique(vertex_ids).size != vertex_ids.size
            or np.any(cells < 0)
            or np.any(cells >= vertex_ids.size)
            or selected_cells.ndim != 1
            or selected_cells.dtype.kind not in "iu"
            or np.unique(selected_cells).size != selected_cells.size
            or selected_owners.shape != selected_cells.shape
            or selected_owners.dtype.kind not in "iu"
            or np.any(selected_owners < 0)
            or np.any(selected_owners >= parts)
        ):
            raise ValueError("Periodic cell/vertex incidence owner rows are malformed.")
        cell_ids = cell_ids.astype(np.int64, copy=False)
        cells = cells.astype(np.int64, copy=False)
        vertex_ids = vertex_ids.astype(np.int64, copy=False)
        selected_cells = selected_cells.astype(np.int64, copy=False)
        selected_owners = selected_owners.astype(np.int32, copy=False)
        row_by_id = {
            int(identifier): row for row, identifier in enumerate(cell_ids.tolist())
        }
        candidate_rows: list[tuple[int, int]] = []
        query_values: set[int] = set()
        for cell_id, owner in zip(
            selected_cells.tolist(), selected_owners.tolist(), strict=True
        ):
            if int(cell_id) not in row_by_id:
                raise ValueError("Periodic owner cell row is absent from its local mesh.")
            for vertex_row in cells[row_by_id[int(cell_id)]].tolist():
                identifier = int(vertex_ids[int(vertex_row)])
                query_values.add(identifier)
                candidate_rows.append((identifier, int(owner)))
        query_ids = np.asarray(sorted(query_values), dtype=np.int64)
        owner_candidates = np.asarray(candidate_rows, dtype=np.int64).reshape((-1, 2))
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_incidence",
        "periodic vertex-owner incidence",
    )
    owners = _owner_group_minimum_owner_ranks(
        query_ids,
        owner_candidates,
        rank,
        execution_group,
        f"{axis_name}_reduction",
    )
    return {
        int(identifier): int(owner)
        for identifier, owner in zip(query_ids.tolist(), owners.tolist(), strict=True)
    }


def _owner_local_periodic_graph_vertex_owners(
    mesh_data: dict[str, Any],
    result: DistributedGraphPartitionResult,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> dict[int, int]:
    from ....graph._distributed_partition import DistributedGraphPartitionResult

    if not isinstance(result, DistributedGraphPartitionResult):
        raise TypeError("result must be DistributedGraphPartitionResult.")
    return _owner_local_periodic_vertex_owners_from_cells(
        mesh_data,
        result.entity_ids,
        result.owners,
        rank,
        execution_group,
        axis_name,
    )


def _owner_local_periodic_graph_neighbor_owners(
    query_ids_by_old_owner: tuple[tuple[int, ...], ...],
    result: DistributedGraphPartitionResult,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> dict[int, int]:
    from ...._execution_runtime import ExecutionGroup
    from ....graph._distributed_partition import DistributedGraphPartitionResult
    from ..._distribution import _owner_exchange_message_banks, _owner_group_fail_if_any

    if (
        not isinstance(result, DistributedGraphPartitionResult)
        or not isinstance(execution_group, ExecutionGroup)
        or len(query_ids_by_old_owner) != len(execution_group.spec.process_indices)
        or not 0 <= rank < len(query_ids_by_old_owner)
    ):
        raise ValueError("Periodic graph neighbor owner lookup is not group-bound.")
    parts = len(query_ids_by_old_owner)
    local_labels = {
        int(identifier): int(owner)
        for identifier, owner in zip(
            np.asarray(result.entity_ids, dtype=np.int64).tolist(),
            np.asarray(result.owners, dtype=np.int32).tolist(),
            strict=True,
        )
    }
    local_error = None
    requests: list[np.ndarray] = []
    expected: dict[int, set[int]] = {}
    try:
        for old_owner, identifiers in enumerate(query_ids_by_old_owner):
            unique_ids = tuple(sorted(set(int(value) for value in identifiers)))
            expected[old_owner] = set(unique_ids)
            if old_owner == rank:
                continue
            if unique_ids and any(value < 0 for value in unique_ids):
                raise ValueError("Periodic graph neighbor IDs must be nonnegative.")
        requests = [
            (
                np.asarray(sorted(values), dtype=np.int64).reshape((-1, 1))
                if owner != rank and values
                else np.zeros((0, 1), dtype=np.int64)
            )
            for owner, values in enumerate(expected.values())
        ]
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_request_validation",
        "periodic graph neighbor owner request",
    )
    incoming = _owner_exchange_message_banks(
        tuple(requests),
        rank,
        execution_group,
        f"{axis_name}_requests",
    )
    local_error = None
    replies: list[tuple[int, np.ndarray]] = []
    try:
        for sender, rows in incoming.items():
            values = np.asarray(rows, dtype=np.int64)
            if values.ndim != 2 or values.shape[1] != 1:
                raise ValueError("Periodic graph neighbor owner requests are malformed.")
            labels = []
            for identifier_value in values[:, 0].tolist():
                identifier = int(identifier_value)
                if identifier not in local_labels:
                    raise ValueError(
                        "Periodic graph neighbor request names an unknown cell."
                    )
                labels.append((identifier, local_labels[identifier]))
            replies_for_sender = np.asarray(labels, dtype=np.int64).reshape((-1, 2))
            replies.append((sender, replies_for_sender))
        reply_banks = [np.zeros((0, 2), dtype=np.int64) for _ in range(parts)]
        for sender, rows in replies:
            reply_banks[sender] = rows
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        reply_banks = [np.zeros((0, 2), dtype=np.int64) for _ in range(parts)]
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_reply_validation",
        "periodic graph neighbor owner response",
    )
    received = _owner_exchange_message_banks(
        tuple(reply_banks),
        rank,
        execution_group,
        f"{axis_name}_replies",
    )
    local_error = None
    owner_by_cell: dict[int, int] = {}
    try:
        for identifier in expected.get(rank, set()):
            if identifier not in local_labels:
                raise ValueError(
                    "Local periodic graph neighbor is not owned by this rank."
                )
            owner_by_cell[identifier] = local_labels[identifier]
        for sender, rows in received.items():
            values = np.asarray(rows, dtype=np.int64)
            if values.ndim != 2 or values.shape[1] != 2:
                raise ValueError("Periodic graph neighbor owner replies are malformed.")
            actual = set()
            for identifier_value, owner_value in values.tolist():
                identifier, owner = int(identifier_value), int(owner_value)
                if identifier in owner_by_cell or not 0 <= owner < parts:
                    raise ValueError(
                        "Periodic graph neighbor owner replies are inconsistent."
                    )
                owner_by_cell[identifier] = owner
                actual.add(identifier)
            if actual != expected.get(sender, set()):
                raise ValueError(
                    "Periodic graph neighbor owner replies omit requested cells."
                )
        if set(owner_by_cell) != set().union(*expected.values()):
            raise ValueError("Periodic graph neighbor owner lookup is incomplete.")
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_verify",
        "periodic graph neighbor owner verification",
    )
    return owner_by_cell


def _periodic_graph_pair(value: Fraction, /) -> list[int]:
    if not isinstance(value, Fraction):
        raise TypeError("Periodic graph migration requires exact rational coordinates.")
    return [int(value.numerator), int(value.denominator)]


def _periodic_graph_exact_pair(value: object, /) -> Fraction:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or any(
            isinstance(component, bool) or not isinstance(component, int)
            for component in value
        )
        or value[1] <= 0
    ):
        raise ValueError("Periodic graph rational payload is malformed.")
    exact = Fraction(value[0], value[1])
    if (exact.numerator, exact.denominator) != (value[0], value[1]):
        raise ValueError("Periodic graph rational payload is not canonical.")
    return exact


def _periodic_graph_json_object(value: object, /) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("Periodic graph message must be a string-keyed object.")
    return value


def _periodic_graph_json_list(value: object, /) -> list[object]:
    if not isinstance(value, list):
        raise ValueError("Periodic graph message field must be a list.")
    return value


def _periodic_graph_json_integer(value: object, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("Periodic graph message integer is malformed.")
    return value


def _periodic_graph_json_integers(value: object, /) -> list[int]:
    return [
        _periodic_graph_json_integer(item) for item in _periodic_graph_json_list(value)
    ]


def _periodic_graph_json_uint64s(value: object, /) -> list[int]:
    values = _periodic_graph_json_integers(value)
    if any(item < 0 or item > np.iinfo(np.uint64).max for item in values):
        raise ValueError("Periodic graph bit payload is outside uint64.")
    return values


def _periodic_graph_json_fraction_rows(
    value: object, row_count: int, dimension: int, /
) -> list[list[list[int]]]:
    rows = []
    for row in _periodic_graph_json_list(value):
        exact_row = []
        for item in _periodic_graph_json_list(row):
            _periodic_graph_exact_pair(item)
            exact_row.append(_periodic_graph_json_integers(item))
        rows.append(exact_row)
    if len(rows) != row_count or any(len(row) != dimension for row in rows):
        raise ValueError("Periodic graph exact coordinate rows are malformed.")
    return rows


def _decode_periodic_vertex_ancestry(
    raw_ancestry: object, dimension: int, /
) -> _PeriodicGraphVertexCoordinateAncestryPayload | None:
    """Decode the canonical root IDs, binary64 weights and exact affine ancestry."""
    if raw_ancestry is None:
        return None
    ancestry = _periodic_graph_json_object(raw_ancestry)
    if set(ancestry) != {
        "source_entity_set_id",
        "preserves_constants",
        "source_ids",
        "weight_bits",
        "exact_weights",
        "exact_offsets",
    }:
        raise ValueError("Periodic graph coordinate ancestry fields are malformed.")
    source_entity_set_id = ancestry["source_entity_set_id"]
    preserves_constants = ancestry["preserves_constants"]
    source_ids = _periodic_graph_json_integers(ancestry["source_ids"])
    if (
        not isinstance(source_entity_set_id, str)
        or not source_entity_set_id
        or type(preserves_constants) is not bool
    ):
        raise ValueError("Periodic graph coordinate ancestry identity is invalid.")
    weight_bits = _periodic_graph_json_uint64s(ancestry["weight_bits"])
    exact_weight_rows = _periodic_graph_json_list(ancestry["exact_weights"])
    exact_weights: list[list[int]] = []
    for exact_value in exact_weight_rows:
        exact = _periodic_graph_exact_pair(exact_value)
        exact_weights.append([int(exact.numerator), int(exact.denominator)])
    exact_offset_rows = _periodic_graph_json_list(ancestry["exact_offsets"])
    exact_offsets: list[list[int]] = []
    for exact_value in exact_offset_rows:
        exact = _periodic_graph_exact_pair(exact_value)
        exact_offsets.append([int(exact.numerator), int(exact.denominator)])
    if (
        len(source_ids) == 0
        or any(value < 0 for value in source_ids)
        or any(
            second <= first
            for first, second in zip(source_ids, source_ids[1:], strict=False)
        )
        or len(weight_bits) != len(source_ids)
        or len(exact_weights) != len(source_ids)
        or len(exact_offsets) != dimension
    ):
        raise ValueError("Periodic graph coordinate ancestry rows are misaligned.")
    return {
        "source_entity_set_id": source_entity_set_id,
        "preserves_constants": preserves_constants,
        "source_ids": source_ids,
        "weight_bits": weight_bits,
        "exact_weights": exact_weights,
        "exact_offsets": exact_offsets,
    }


def _decode_periodic_graph_vertex(
    raw_vertex_value: object, dimension: int, parts: int, /
) -> _PeriodicGraphVertexPayload:
    """Decode one quotient vertex with its exact coordinate and winding record."""
    raw_vertex = _periodic_graph_json_object(raw_vertex_value)
    if set(raw_vertex) != {
        "vertex_id",
        "coordinate_bits",
        "exact_coordinates",
        "source_id",
        "owner_rank",
        "absolute_winding",
        "representative_id",
        "quotient_winding",
        "coordinate_ancestry",
    }:
        raise ValueError("Periodic graph vertex fields differ from its canonical schema.")
    vertex_id = _periodic_graph_json_integer(raw_vertex["vertex_id"])
    exact_coordinates = _periodic_graph_json_fraction_rows(
        [raw_vertex["exact_coordinates"]], 1, dimension
    )[0]
    coordinate_bits = _periodic_graph_json_uint64s(raw_vertex["coordinate_bits"])
    absolute_winding = _periodic_graph_json_integers(raw_vertex["absolute_winding"])
    quotient_winding = _periodic_graph_json_integers(raw_vertex["quotient_winding"])
    source_id = _periodic_graph_json_integer(raw_vertex["source_id"])
    owner_rank = _periodic_graph_json_integer(raw_vertex["owner_rank"])
    representative_id = _periodic_graph_json_integer(raw_vertex["representative_id"])
    raw_ancestry = raw_vertex["coordinate_ancestry"]
    coordinate_ancestry = _decode_periodic_vertex_ancestry(raw_ancestry, dimension)
    if (
        vertex_id < 0
        or source_id < 0
        or representative_id < 0
        or not 0 <= owner_rank < parts
        or len(coordinate_bits) != dimension
        or len(absolute_winding) != dimension
        or len(quotient_winding) != dimension
    ):
        raise ValueError("Periodic graph vertex payload is malformed.")
    return {
        "vertex_id": vertex_id,
        "coordinate_bits": coordinate_bits,
        "exact_coordinates": exact_coordinates,
        "source_id": source_id,
        "owner_rank": owner_rank,
        "absolute_winding": absolute_winding,
        "representative_id": representative_id,
        "quotient_winding": quotient_winding,
        "coordinate_ancestry": coordinate_ancestry,
    }


def _decode_periodic_graph_migration_message(
    payload: bytes, dimension: int, parts: int, /
) -> _PeriodicGraphMigrationPayload:
    """Decode the exact periodic migration wire schema before accepting owner data."""
    import json

    raw_value: object = json.loads(payload)
    raw = _periodic_graph_json_object(raw_value)
    if set(raw) != {"cells", "source_points"}:
        raise ValueError(
            "Periodic graph message fields differ from the canonical schema."
        )
    decoded_cells: list[_PeriodicGraphCellPayload] = []
    for raw_cell_value in _periodic_graph_json_list(raw["cells"]):
        raw_cell = _periodic_graph_json_object(raw_cell_value)
        cell_id = _periodic_graph_json_integer(raw_cell.get("cell_id"))
        source_owner = _periodic_graph_json_integer(raw_cell.get("source_owner"))
        target_owner = _periodic_graph_json_integer(raw_cell.get("target_owner"))
        vertices: list[_PeriodicGraphVertexPayload] = []
        for raw_vertex_value in _periodic_graph_json_list(raw_cell.get("vertices")):
            vertices.append(
                _decode_periodic_graph_vertex(raw_vertex_value, dimension, parts)
            )
        cell_vertex_shifts = [
            _periodic_graph_json_integers(row)
            for row in _periodic_graph_json_list(raw_cell.get("cell_vertex_shifts"))
        ]
        key_source_ids = _periodic_graph_json_integers(raw_cell.get("key_source_ids"))
        key_relative_windings = [
            _periodic_graph_json_integers(row)
            for row in _periodic_graph_json_list(raw_cell.get("key_relative_windings"))
        ]
        cell_winding = _periodic_graph_json_integers(raw_cell.get("cell_winding"))
        measure_payload = _periodic_graph_json_list(raw_cell.get("measure"))
        exact_measure = _periodic_graph_exact_pair(measure_payload)
        support_lower_bits = _periodic_graph_json_uint64s(
            raw_cell.get("support_lower_bits")
        )
        support_upper_bits = _periodic_graph_json_uint64s(
            raw_cell.get("support_upper_bits")
        )
        neighbors = _periodic_graph_json_integers(raw_cell.get("neighbors"))
        neighbor_owners = _periodic_graph_json_integers(raw_cell.get("neighbor_owners"))
        neighbor_weights = _periodic_graph_json_integers(raw_cell.get("neighbor_weights"))
        if (
            cell_id < 0
            or source_owner < 0
            or source_owner >= parts
            or target_owner < 0
            or target_owner >= parts
            or len(vertices) != dimension + 1
            or len({value["vertex_id"] for value in vertices}) != dimension + 1
            or len(cell_vertex_shifts) != dimension + 1
            or any(len(row) != dimension for row in cell_vertex_shifts)
            or len(key_source_ids) != dimension + 1
            or len(key_relative_windings) != dimension + 1
            or any(len(row) != dimension for row in key_relative_windings)
            or len(cell_winding) != dimension
            or exact_measure <= 0
            or len(support_lower_bits) not in (0, dimension)
            or len(support_upper_bits) != len(support_lower_bits)
            or len(neighbors) != len(neighbor_owners)
            or len(neighbors) != len(neighbor_weights)
            or len(set(neighbors)) != len(neighbors)
            or cell_id in neighbors
            or any(value < 0 for value in neighbors)
            or any(not 0 <= value < parts for value in neighbor_owners)
            or any(value <= 0 for value in neighbor_weights)
        ):
            raise ValueError("Periodic graph cell payload is malformed.")
        decoded_cells.append(
            {
                "cell_id": cell_id,
                "source_owner": source_owner,
                "target_owner": target_owner,
                "vertices": vertices,
                "cell_vertex_shifts": cell_vertex_shifts,
                "key_source_ids": key_source_ids,
                "key_relative_windings": key_relative_windings,
                "cell_winding": cell_winding,
                "measure": [exact_measure.numerator, exact_measure.denominator],
                "support_lower_bits": support_lower_bits,
                "support_upper_bits": support_upper_bits,
                "neighbors": neighbors,
                "neighbor_owners": neighbor_owners,
                "neighbor_weights": neighbor_weights,
            }
        )
    decoded_points: list[_PeriodicGraphSourcePointPayload] = []
    for raw_point_value in _periodic_graph_json_list(raw["source_points"]):
        raw_point = _periodic_graph_json_object(raw_point_value)
        point_id = _periodic_graph_json_integer(raw_point.get("point_id"))
        owner_rank = _periodic_graph_json_integer(raw_point.get("owner_rank"))
        coordinate_bits = _periodic_graph_json_uint64s(raw_point.get("coordinate_bits"))
        if (
            point_id < 0
            or not 0 <= owner_rank < parts
            or len(coordinate_bits) != dimension
        ):
            raise ValueError("Periodic graph source-point payload is malformed.")
        decoded_points.append(
            {
                "point_id": point_id,
                "owner_rank": owner_rank,
                "coordinate_bits": coordinate_bits,
            }
        )
    return {"cells": decoded_cells, "source_points": decoded_points}


def _periodic_graph_source_point_payloads(
    candidate: OwnerLocalPeriodicCandidate, /
) -> dict[int, _PeriodicGraphSourcePointPayload]:
    """Bind each source point's binary64 row to its exact represented coordinates."""
    point_ids = np.asarray(candidate.source_point_ids, dtype=np.int64)
    point_coordinates = np.asarray(candidate.source_point_coordinates, dtype=np.float64)
    point_owners = np.asarray(candidate.source_owner_ranks, dtype=np.int32)
    point_bits = point_coordinates.view(np.uint64)
    source_point_payloads_by_id: dict[int, _PeriodicGraphSourcePointPayload] = {}
    for row, identifier in enumerate(point_ids.tolist()):
        if any(
            Fraction.from_float(float(point_coordinates[row, axis])) != exact_value
            for axis, exact_value in enumerate(
                candidate.source_point_exact_coordinates[row]
            )
        ):
            raise ValueError("Graph source point exact/float shadows differ.")
        source_point_payloads_by_id[int(identifier)] = {
            "point_id": int(identifier),
            "owner_rank": int(point_owners[row]),
            "coordinate_bits": [int(value) for value in point_bits[row].tolist()],
        }
    return source_point_payloads_by_id


def _periodic_graph_source_stencil(
    mesh_data: dict[str, Any], vertex_ids: np.ndarray, dimension: int, /
) -> tuple[
    VertexInterpolationStencil | None,
    dict[int, int],
    tuple[tuple[Fraction, ...], ...],
]:
    """Admit the exact source ancestry of the outgoing vertex bank."""
    from ..._lineage import VertexInterpolationStencil

    source_stencil = mesh_data.get("source_coordinate_stencil")
    source_offsets_value = mesh_data.get("exact_vertex_coordinate_offsets")
    stencil_row_by_vertex_id: dict[int, int] = {}
    exact_stencil_offsets: tuple[tuple[Fraction, ...], ...] = ()
    if source_stencil is None:
        if vertex_ids.size or source_offsets_value is not None:
            raise ValueError("Periodic graph vertices require exact coordinate ancestry.")
    else:
        if (
            not isinstance(source_stencil, VertexInterpolationStencil)
            or source_offsets_value is None
        ):
            raise TypeError("Periodic graph coordinate ancestry is incomplete.")
        stencil_vertex_ids = np.asarray(source_stencil.target_global_ids, dtype=np.int64)
        stencil_source_ids = np.asarray(source_stencil.source_global_ids, dtype=np.int64)
        stencil_valid = np.asarray(source_stencil.valid, dtype=np.bool_)
        stencil_weights = np.asarray(source_stencil.weights, dtype=np.float64)
        exact_stencil_offsets = tuple(tuple(row) for row in source_offsets_value)
        if (
            not np.array_equal(stencil_vertex_ids, vertex_ids)
            or stencil_source_ids.ndim != 2
            or stencil_source_ids.shape != stencil_valid.shape
            or stencil_source_ids.shape != stencil_weights.shape
            or len(source_stencil.exact_weights) != vertex_ids.size
            or len(exact_stencil_offsets) != vertex_ids.size
            or any(
                len(source_stencil.exact_weights[row]) != stencil_source_ids.shape[1]
                for row in range(vertex_ids.size)
            )
            or any(
                len(offset) != dimension
                or any(not isinstance(value, Fraction) for value in offset)
                for offset in exact_stencil_offsets
            )
        ):
            raise ValueError(
                "Periodic graph coordinate ancestry rows do not align with vertices."
            )
        stencil_row_by_vertex_id = {
            int(identifier): row
            for row, identifier in enumerate(stencil_vertex_ids.tolist())
        }
    return source_stencil, stencil_row_by_vertex_id, exact_stencil_offsets


def _periodic_graph_vertex_payloads(
    cell_vertices: np.ndarray,
    vertex_ids: np.ndarray,
    vertex_bits: np.ndarray,
    exact_vertices: tuple[tuple[Fraction, ...], ...],
    vertex_sources: np.ndarray,
    vertex_absolute_windings: np.ndarray,
    vertex_representatives: np.ndarray,
    vertex_windings: np.ndarray,
    vertex_target_owners: dict[int, int],
    source_stencil: VertexInterpolationStencil | None,
    stencil_row_by_vertex_id: dict[int, int],
    exact_stencil_offsets: tuple[tuple[Fraction, ...], ...],
    /,
) -> list[_PeriodicGraphVertexPayload]:
    """Encode the cell's lifted vertices with their migrated owners and ancestry."""
    vertex_payloads: list[_PeriodicGraphVertexPayload] = []
    for vertex_row_value in cell_vertices.tolist():
        vertex_row = int(vertex_row_value)
        vertex_id = int(vertex_ids[vertex_row])
        if vertex_id not in vertex_target_owners:
            raise ValueError("Graph vertex owner proof omits a local cell vertex.")
        coordinate_ancestry: _PeriodicGraphVertexCoordinateAncestryPayload | None = None
        if source_stencil is not None:
            stencil_row = stencil_row_by_vertex_id[vertex_id]
            coordinate_ancestry = _periodic_vertex_ancestry_payload(
                source_stencil,
                stencil_row,
                exact_stencil_offsets[stencil_row],
            )
        vertex_payloads.append(
            {
                "vertex_id": vertex_id,
                "coordinate_bits": [
                    int(value) for value in vertex_bits[vertex_row].tolist()
                ],
                "exact_coordinates": [
                    _periodic_graph_pair(value) for value in exact_vertices[vertex_row]
                ],
                "source_id": int(vertex_sources[vertex_row]),
                "owner_rank": int(vertex_target_owners[vertex_id]),
                "absolute_winding": [
                    int(value) for value in vertex_absolute_windings[vertex_row].tolist()
                ],
                "representative_id": int(vertex_representatives[vertex_row]),
                "quotient_winding": [
                    int(value) for value in vertex_windings[vertex_row].tolist()
                ],
                "coordinate_ancestry": coordinate_ancestry,
            }
        )
    return vertex_payloads


def _serialize_periodic_graph_owner_messages(
    cell_payloads_by_owner: list[list[_PeriodicGraphCellPayload]],
    source_points_by_owner: list[dict[int, _PeriodicGraphSourcePointPayload]],
    outgoing_by_owner: list[bytes | None],
    rank: int,
    /,
) -> bytes | None:
    """Serialize the canonical per-owner wire payload and keep this rank's locally."""
    import json

    local_message = None
    for owner, cell_payloads in enumerate(cell_payloads_by_owner):
        if not cell_payloads:
            continue
        payload: _PeriodicGraphMigrationPayload = {
            "cells": cell_payloads,
            "source_points": [
                source_points_by_owner[owner][identifier]
                for identifier in sorted(source_points_by_owner[owner])
            ],
        }
        message = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "ascii"
        )
        if owner == rank:
            local_message = message
        else:
            outgoing_by_owner[owner] = message
    return local_message


def _encode_periodic_graph_migration_rows(
    source_periodic_cell_id: str,
    candidate: OwnerLocalPeriodicCandidate,
    mesh_data: dict[str, Any],
    graph_result: DistributedGraphPartitionResult,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    outgoing_by_owner: list[bytes | None],
    /,
) -> tuple[bytes | None, int]:
    """Stage graph-cell messages after preserving the target vertex-owner collective."""
    parts, dimension = candidate.part_count, candidate.dimension
    if source_periodic_cell_id != candidate.periodic_cell_id:
        raise ValueError("Periodic graph source cell differs from its candidate.")
    source_point_payloads_by_id = _periodic_graph_source_point_payloads(candidate)
    cell_ids = np.asarray(mesh_data["cell_ids"], dtype=np.int64)
    cell_owners = np.asarray(mesh_data["cell_owner_ranks"], dtype=np.int32)
    cells = np.asarray(mesh_data["vertices"], dtype=np.int64)
    vertex_ids = np.asarray(mesh_data["vertex_ids"], dtype=np.int64)
    vertex_coordinates = np.asarray(mesh_data["vertex_coordinates"], dtype=np.float64)
    vertex_bits = vertex_coordinates.view(np.uint64)
    exact_vertices = tuple(mesh_data["exact_vertex_coordinates"])
    vertex_sources = np.asarray(mesh_data["vertex_source_ids"], dtype=np.int64)
    vertex_absolute_windings = np.asarray(
        mesh_data["vertex_absolute_windings"], dtype=np.int64
    )
    vertex_representatives = np.asarray(
        mesh_data["vertex_representative_ids"], dtype=np.int64
    )
    vertex_windings = np.asarray(mesh_data["vertex_windings"], dtype=np.int64)
    source_stencil, stencil_row_by_vertex_id, exact_stencil_offsets = (
        _periodic_graph_source_stencil(mesh_data, vertex_ids, dimension)
    )
    cell_vertex_shifts = np.asarray(mesh_data["cell_vertex_shifts"], dtype=np.int64)
    key_offsets = np.asarray(mesh_data["cell_key_offsets"], dtype=np.int64)
    key_sources = np.asarray(mesh_data["cell_key_source_ids"], dtype=np.int64)
    key_windings = np.asarray(mesh_data["cell_key_relative_windings"], dtype=np.int64)
    cell_windings = np.asarray(mesh_data["cell_windings"], dtype=np.int64)
    exact_measures = tuple(mesh_data["exact_cell_measures"])
    raw_support_lower = mesh_data["support_fractional_lower"]
    raw_support_upper = mesh_data["support_fractional_upper"]
    if (raw_support_lower is None) != (raw_support_upper is None):
        raise ValueError("Periodic cell support bounds are only partially present.")
    support_lower = (
        None
        if raw_support_lower is None
        else np.asarray(raw_support_lower, dtype=np.float64).view(np.uint64)
    )
    support_upper = (
        None
        if raw_support_upper is None
        else np.asarray(raw_support_upper, dtype=np.float64).view(np.uint64)
    )
    support_width = 0 if support_lower is None else dimension
    if support_lower is not None and (
        support_upper is None
        or support_lower.shape != (cell_ids.size, dimension)
        or support_upper.shape != support_lower.shape
    ):
        raise ValueError("Periodic cell support bound rows are malformed.")
    graph_ids = np.asarray(mesh_data["graph_cell_ids"], dtype=np.int64)
    graph_offsets = np.asarray(mesh_data["graph_cell_offsets"], dtype=np.int64)
    graph_neighbors = np.asarray(mesh_data["graph_neighbor_ids"], dtype=np.int64)
    graph_neighbor_owners = np.asarray(
        mesh_data["graph_neighbor_owner_ranks"], dtype=np.int32
    )
    graph_neighbor_weights = np.asarray(
        mesh_data["graph_neighbor_weights"], dtype=np.int64
    )
    cell_row_by_id = {
        int(identifier): row for row, identifier in enumerate(cell_ids.tolist())
    }
    graph_row_by_id = {
        int(identifier): row for row, identifier in enumerate(graph_ids.tolist())
    }
    vertex_target_owners = _owner_local_periodic_graph_vertex_owners(
        mesh_data,
        graph_result,
        rank,
        execution_group,
        f"{axis_name}_vertex_owners",
    )
    cell_payloads_by_owner: list[list[_PeriodicGraphCellPayload]] = [
        [] for _ in range(parts)
    ]
    source_points_by_owner: list[dict[int, _PeriodicGraphSourcePointPayload]] = [
        {} for _ in range(parts)
    ]
    for graph_row, cell_id_value in enumerate(
        np.asarray(graph_result.entity_ids, dtype=np.int64).tolist()
    ):
        cell_id = int(cell_id_value)
        target_owner = int(np.asarray(graph_result.owners)[graph_row])
        if cell_id not in cell_row_by_id or cell_id not in graph_row_by_id:
            raise ValueError("Graph partition cell row is absent from local mesh data.")
        cell_row = cell_row_by_id[cell_id]
        row_owner = int(cell_owners[cell_row])
        if row_owner != rank:
            raise ValueError("Graph result contains a nonowned source cell.")
        graph_index = graph_row_by_id[cell_id]
        vertex_payloads = _periodic_graph_vertex_payloads(
            cells[cell_row],
            vertex_ids,
            vertex_bits,
            exact_vertices,
            vertex_sources,
            vertex_absolute_windings,
            vertex_representatives,
            vertex_windings,
            vertex_target_owners,
            source_stencil,
            stencil_row_by_vertex_id,
            exact_stencil_offsets,
        )
        key_start, key_stop = map(int, key_offsets[cell_row : cell_row + 2])
        neighbor_start, neighbor_stop = map(
            int, graph_offsets[graph_index : graph_index + 2]
        )
        record: _PeriodicGraphCellPayload = {
            "cell_id": cell_id,
            "source_owner": rank,
            "target_owner": target_owner,
            "vertices": vertex_payloads,
            "cell_vertex_shifts": [
                [int(value) for value in row.tolist()]
                for row in cell_vertex_shifts[cell_row]
            ],
            "key_source_ids": [
                int(value) for value in key_sources[key_start:key_stop].tolist()
            ],
            "key_relative_windings": [
                [int(value) for value in row.tolist()]
                for row in key_windings[key_start:key_stop]
            ],
            "cell_winding": [int(value) for value in cell_windings[cell_row].tolist()],
            "measure": _periodic_graph_pair(exact_measures[cell_row]),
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
            "neighbors": [
                int(value)
                for value in graph_neighbors[neighbor_start:neighbor_stop].tolist()
            ],
            "neighbor_owners": [
                int(value)
                for value in graph_neighbor_owners[neighbor_start:neighbor_stop].tolist()
            ],
            "neighbor_weights": [
                int(value)
                for value in graph_neighbor_weights[neighbor_start:neighbor_stop].tolist()
            ],
        }
        cell_payloads_by_owner[target_owner].append(record)
        for vertex in vertex_payloads:
            # An adapted birth keys itself; its source points are the roots
            # of its exact coordinate ancestry.
            ancestry = vertex["coordinate_ancestry"]
            source_ids = (
                {vertex["source_id"]} if ancestry is None else set(ancestry["source_ids"])
            )
            for source_id in source_ids:
                if source_id not in source_point_payloads_by_id:
                    raise ValueError(
                        "Graph coordinate ancestry root is absent from its local source bank."
                    )
                source_points_by_owner[target_owner][source_id] = (
                    source_point_payloads_by_id[source_id]
                )
    local_message = _serialize_periodic_graph_owner_messages(
        cell_payloads_by_owner, source_points_by_owner, outgoing_by_owner, rank
    )
    return local_message, support_width


def _merge_periodic_graph_migration_messages(
    payload_messages: list[tuple[int, bytes]],
    candidate: OwnerLocalPeriodicCandidate,
    rank: int,
    cell_records: dict[int, _PeriodicGraphCellPayload],
    source_point_records: dict[int, _PeriodicGraphSourcePointPayload],
    /,
) -> None:
    """Verify sender/target ownership and preserve the rank's exact owned source points."""
    dimension, parts = candidate.dimension, candidate.part_count
    for sender, message in payload_messages:
        payload = _decode_periodic_graph_migration_message(message, dimension, parts)
        for point in payload["source_points"]:
            point_id = point["point_id"]
            previous = source_point_records.get(point_id)
            if previous is not None and previous != point:
                raise ValueError(
                    "Graph migration received conflicting source point rows."
                )
            source_point_records[point_id] = point
        for cell in payload["cells"]:
            if (
                cell["source_owner"] != sender
                or cell["target_owner"] != rank
                or cell["cell_id"] in cell_records
            ):
                raise ValueError(
                    "Graph migration received a duplicate or misrouted cell."
                )
            cell_records[cell["cell_id"]] = cell
    for point_id_value, owner_value, coordinate_row in zip(
        np.asarray(candidate.source_point_ids, dtype=np.int64).tolist(),
        np.asarray(candidate.source_owner_ranks, dtype=np.int32).tolist(),
        np.asarray(candidate.source_point_coordinates, dtype=np.float64)
        .view(np.uint64)
        .tolist(),
        strict=True,
    ):
        if owner_value != rank:
            continue
        owned_point: _PeriodicGraphSourcePointPayload = {
            "point_id": int(point_id_value),
            "owner_rank": int(owner_value),
            "coordinate_bits": [int(value) for value in coordinate_row],
        }
        previous = source_point_records.get(int(point_id_value))
        if previous is not None and previous != owned_point:
            raise ValueError("Graph migration changed an owned source point.")
        source_point_records[int(point_id_value)] = owned_point


def _reconcile_periodic_graph_target_records(
    graph_result: DistributedGraphPartitionResult,
    cell_records: dict[int, _PeriodicGraphCellPayload],
    source_point_records: dict[int, _PeriodicGraphSourcePointPayload],
    rank: int,
    parts: int,
    dimension: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[
    dict[int, _PeriodicGraphVertexPayload],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Fence migrated owner counts, neighbor replies and complete exact source roots."""
    from ..._distribution import _owner_group_allgather, _owner_group_fail_if_any

    counts = np.asarray(
        _owner_group_allgather(
            np.asarray(
                (np.asarray(graph_result.entity_ids).size, len(cell_records)),
                dtype=np.int64,
            ),
            execution_group,
            f"{axis_name}_cell_counts",
        ),
        dtype=np.int64,
    )
    if (
        counts.shape != (parts, 2)
        or np.any(counts < 0)
        or int(np.sum(counts[:, 0])) != int(np.sum(counts[:, 1]))
    ):
        _owner_group_fail_if_any(
            "Graph migration did not preserve the global owned-cell count.",
            execution_group,
            f"{axis_name}_cell_count_failure",
            "periodic graph migration cell coverage",
        )
    query_ids_by_owner: list[set[int]] = [set() for _ in range(parts)]
    for cell in cell_records.values():
        for identifier, owner in zip(
            cell["neighbors"], cell["neighbor_owners"], strict=True
        ):
            query_ids_by_owner[owner].add(identifier)
    neighbor_owner_by_id = _owner_local_periodic_graph_neighbor_owners(
        tuple(tuple(sorted(values)) for values in query_ids_by_owner),
        graph_result,
        rank,
        execution_group,
        f"{axis_name}_neighbor_owners",
    )
    vertex_records: dict[int, _PeriodicGraphVertexPayload] = {}
    local_error = None
    try:
        for cell in cell_records.values():
            for vertex in cell["vertices"]:
                previous = vertex_records.get(vertex["vertex_id"])
                if previous is not None and previous != vertex:
                    raise ValueError(
                        "Graph migration received conflicting quotient vertices."
                    )
                vertex_records[vertex["vertex_id"]] = vertex
                ancestry = vertex["coordinate_ancestry"]
                source_ids = (
                    {vertex["source_id"]}
                    if ancestry is None
                    else set(ancestry["source_ids"])
                )
                if not source_ids.issubset(source_point_records):
                    raise ValueError(
                        "Graph migration omitted an exact coordinate ancestry root."
                    )
            cell["neighbor_owners"] = [
                neighbor_owner_by_id[identifier] for identifier in cell["neighbors"]
            ]
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_geometry",
        "periodic graph migrated source/vertex binding",
    )
    target_cell_ids = np.asarray(sorted(cell_records), dtype=np.int64)
    target_vertex_ids = np.asarray(sorted(vertex_records), dtype=np.int64)
    empty_vertex_error = (
        "An empty graph owner received unowned vertex rows."
        if target_cell_ids.size == 0 and target_vertex_ids.size
        else None
    )
    _owner_group_fail_if_any(
        empty_vertex_error,
        execution_group,
        f"{axis_name}_empty_vertices",
        "periodic graph vertex owner coverage",
    )
    point_ids = np.asarray(sorted(source_point_records), dtype=np.int64)
    point_bits = np.asarray(
        [
            source_point_records[int(identifier)]["coordinate_bits"]
            for identifier in point_ids.tolist()
        ],
        dtype=np.uint64,
    ).reshape((-1, dimension))
    points = point_bits.view(np.float64)
    point_owner_ranks = np.asarray(
        [
            source_point_records[int(identifier)]["owner_rank"]
            for identifier in point_ids.tolist()
        ],
        dtype=np.int32,
    )
    # The site-weight exchange is collective; first validate every owner's keys.
    # Quotient keys name the vertices' represented source IDs, which need not
    # equal resident vertex IDs after refinement or deck-image migration.
    # Check each cell's complete key multiset against its own vertex payload;
    # exact coordinate ancestry roots were checked above.
    local_error = None
    if any(
        sorted(map(int, cell["key_source_ids"]))
        != sorted(int(vertex["source_id"]) for vertex in cell["vertices"])
        for cell in cell_records.values()
    ):
        local_error = "ValueError: Graph migration changed a cell's quotient vertex keys."
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_key_sources",
        "periodic graph migrated cell-key source sites",
    )
    return (
        vertex_records,
        target_cell_ids,
        target_vertex_ids,
        point_ids,
        points,
        point_owner_ranks,
    )


def _rebuild_periodic_graph_vertex_rows(
    cell_records: dict[int, _PeriodicGraphCellPayload],
    vertex_records: dict[int, _PeriodicGraphVertexPayload],
    target_cell_ids: np.ndarray,
    target_vertex_ids: np.ndarray,
    dimension: int,
    arity: int,
    /,
) -> tuple[
    np.ndarray,
    tuple[tuple[Fraction, ...], ...],
    list[_PeriodicGraphVertexCoordinateAncestryPayload],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Rehydrate quotient vertices and check their exact versus binary64 coordinates."""
    vertex_row_by_id = {
        int(identifier): row for row, identifier in enumerate(target_vertex_ids.tolist())
    }
    cells = np.asarray(
        [
            [
                vertex_row_by_id[vertex["vertex_id"]]
                for vertex in cell_records[int(cell_id)]["vertices"]
            ]
            for cell_id in target_cell_ids.tolist()
        ],
        dtype=np.int32,
    ).reshape((-1, arity))
    exact_vertex_coordinates = tuple(
        tuple(
            _periodic_graph_exact_pair(pair_value)
            for pair_value in vertex_records[int(identifier)]["exact_coordinates"]
        )
        for identifier in target_vertex_ids.tolist()
    )
    target_ancestry_rows: list[_PeriodicGraphVertexCoordinateAncestryPayload] = []
    for identifier in target_vertex_ids.tolist():
        ancestry_row = vertex_records[int(identifier)]["coordinate_ancestry"]
        if ancestry_row is None:
            raise ValueError(
                "Migrated periodic vertices lost exact source interpolation ancestry."
            )
        target_ancestry_rows.append(ancestry_row)
    vertex_coordinate_bits = np.asarray(
        [
            vertex_records[int(identifier)]["coordinate_bits"]
            for identifier in target_vertex_ids.tolist()
        ],
        dtype=np.uint64,
    ).reshape((-1, dimension))
    vertex_coordinates = vertex_coordinate_bits.view(np.float64)
    expected_vertex_coordinates = np.asarray(
        tuple(
            tuple(float(value) for value in point) for point in exact_vertex_coordinates
        ),
        dtype=np.float64,
    ).reshape((-1, dimension))
    if not np.array_equal(vertex_coordinates, expected_vertex_coordinates):
        raise ValueError(
            "Migrated periodic vertex binary64 shadows differ from exact coordinates."
        )
    vertex_source_ids = np.asarray(
        [
            vertex_records[int(identifier)]["source_id"]
            for identifier in target_vertex_ids.tolist()
        ],
        dtype=np.int64,
    )
    vertex_owner_ranks = np.asarray(
        [
            vertex_records[int(identifier)]["owner_rank"]
            for identifier in target_vertex_ids.tolist()
        ],
        dtype=np.int32,
    )
    vertex_absolute_windings = np.asarray(
        [
            vertex_records[int(identifier)]["absolute_winding"]
            for identifier in target_vertex_ids.tolist()
        ],
        dtype=np.int64,
    ).reshape((-1, dimension))
    vertex_representative_ids = np.asarray(
        [
            vertex_records[int(identifier)]["representative_id"]
            for identifier in target_vertex_ids.tolist()
        ],
        dtype=np.int64,
    )
    vertex_windings = np.asarray(
        [
            vertex_records[int(identifier)]["quotient_winding"]
            for identifier in target_vertex_ids.tolist()
        ],
        dtype=np.int64,
    ).reshape((-1, dimension))
    return (
        cells,
        exact_vertex_coordinates,
        target_ancestry_rows,
        vertex_coordinates,
        vertex_source_ids,
        vertex_owner_ranks,
        vertex_absolute_windings,
        vertex_representative_ids,
        vertex_windings,
    )


def _rebuild_periodic_graph_cell_rows(
    cell_records: dict[int, _PeriodicGraphCellPayload],
    target_cell_ids: np.ndarray,
    dimension: int,
    arity: int,
    support_width: int,
    /,
) -> tuple[
    tuple[Fraction, ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Restore exact measures, quotient and support banks, and ordered CSR rows."""
    exact_cell_measures = tuple(
        _periodic_graph_exact_pair(cell_records[int(identifier)]["measure"])
        for identifier in target_cell_ids.tolist()
    )
    cell_measures = np.asarray(
        [float(value) for value in exact_cell_measures], dtype=np.float64
    )
    cell_vertex_shifts = np.asarray(
        [
            cell_records[int(identifier)]["cell_vertex_shifts"]
            for identifier in target_cell_ids.tolist()
        ],
        dtype=np.int64,
    ).reshape((-1, arity, dimension))
    cell_windings = np.asarray(
        [
            cell_records[int(identifier)]["cell_winding"]
            for identifier in target_cell_ids.tolist()
        ],
        dtype=np.int64,
    ).reshape((-1, dimension))
    cell_key_offsets = np.zeros((target_cell_ids.size + 1,), dtype=np.int64)
    cell_key_sources: list[int] = []
    cell_key_windings: list[list[int]] = []
    for row, identifier in enumerate(target_cell_ids.tolist()):
        record = cell_records[int(identifier)]
        cell_key_sources.extend(record["key_source_ids"])
        cell_key_windings.extend(record["key_relative_windings"])
        cell_key_offsets[row + 1] = cell_key_offsets[row] + arity
    cell_key_source_ids = np.asarray(cell_key_sources, dtype=np.int64)
    cell_key_relative_windings = np.asarray(cell_key_windings, dtype=np.int64).reshape(
        (-1, dimension)
    )
    if any(
        len(cell_records[int(identifier)]["support_lower_bits"]) != support_width
        for identifier in target_cell_ids.tolist()
    ):
        raise ValueError(
            "Periodic graph migration support-bound rows disagree with the "
            "source mesh support contract."
        )
    support_fractional_lower = (
        None
        if support_width == 0
        else np.asarray(
            [
                cell_records[int(identifier)]["support_lower_bits"]
                for identifier in target_cell_ids.tolist()
            ],
            dtype=np.uint64,
        )
        .reshape((-1, dimension))
        .view(np.float64)
    )
    support_fractional_upper = (
        None
        if support_width == 0
        else np.asarray(
            [
                cell_records[int(identifier)]["support_upper_bits"]
                for identifier in target_cell_ids.tolist()
            ],
            dtype=np.uint64,
        )
        .reshape((-1, dimension))
        .view(np.float64)
    )
    graph_cell_offsets = np.zeros((target_cell_ids.size + 1,), dtype=np.int64)
    graph_neighbor_ids: list[int] = []
    graph_neighbor_owners: list[int] = []
    graph_neighbor_weights: list[int] = []
    for row, identifier in enumerate(target_cell_ids.tolist()):
        record = cell_records[int(identifier)]
        order = np.argsort(np.asarray(record["neighbors"], dtype=np.int64), kind="stable")
        graph_neighbor_ids.extend(
            np.asarray(record["neighbors"], dtype=np.int64)[order].tolist()
        )
        graph_neighbor_owners.extend(
            np.asarray(record["neighbor_owners"], dtype=np.int32)[order].tolist()
        )
        graph_neighbor_weights.extend(
            np.asarray(record["neighbor_weights"], dtype=np.int64)[order].tolist()
        )
        graph_cell_offsets[row + 1] = len(graph_neighbor_ids)
    graph_neighbor_id_array = np.asarray(graph_neighbor_ids, dtype=np.int64)
    graph_neighbor_owner_array = np.asarray(graph_neighbor_owners, dtype=np.int32)
    graph_neighbor_weight_array = np.asarray(graph_neighbor_weights, dtype=np.int64)
    return (
        exact_cell_measures,
        cell_measures,
        cell_vertex_shifts,
        cell_windings,
        cell_key_offsets,
        cell_key_source_ids,
        cell_key_relative_windings,
        support_fractional_lower,
        support_fractional_upper,
        graph_cell_offsets,
        graph_neighbor_id_array,
        graph_neighbor_owner_array,
        graph_neighbor_weight_array,
    )


def _build_migrated_periodic_carrier(
    target_cell_ids: np.ndarray,
    target_vertex_ids: np.ndarray,
    cells: np.ndarray,
    cell_measures: np.ndarray,
    cell_vertex_shifts: np.ndarray,
    vertex_coordinates: np.ndarray,
    exact_vertex_coordinates: tuple[tuple[Fraction, ...], ...],
    target_ancestry_rows: list[_PeriodicGraphVertexCoordinateAncestryPayload],
    point_ids: np.ndarray,
    points: np.ndarray,
    dimension: int,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    CellMesh | None,
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    str,
    tuple[dict[str, Any], ...],
    VertexInterpolationStencil | None,
    tuple[tuple[Fraction, ...], ...] | None,
]:
    """Bind migrated incidence and replay coordinate ancestry on the local carrier."""
    from ....discretization._cell_mesh import CellBlock
    from ....discretization._periodic_topology import _entity_vertex_rows
    from ....discretization.fem._reference import lagrange_element

    cell_rows = np.arange(target_cell_ids.size, dtype=np.int64)
    vertex_rows = np.arange(target_vertex_ids.size, dtype=np.int64)
    local_mesh: CellMesh | None = None
    local_entity_ids: dict[int, np.ndarray] = {}
    entity_vertex_offsets: dict[int, np.ndarray] = {}
    entity_vertex_values: dict[int, np.ndarray] = {}
    cell_kind = "triangle" if dimension == 2 else "tetrahedron"
    element = lagrange_element(cell_kind, 1)
    blocks: tuple[dict[str, Any], ...] = ()
    if target_cell_ids.size:
        if target_vertex_ids.size == 0:
            raise ValueError("Nonempty graph cells require local quotient vertices.")
        block = CellBlock("periodic", cell_kind, cells, global_ids=target_cell_ids)
        local_mesh = CellMesh(
            vertex_coordinates,
            (block,),
            vertex_global_ids=target_vertex_ids,
            numeric_version="0",
        )
        entity_vertices = _entity_vertex_rows(local_mesh)
        for degree, rows_at_degree in enumerate(entity_vertices):
            entity_set = local_mesh.entity_set(degree)
            identifiers = np.asarray(entity_set.entity_ids, dtype=np.int64)
            if degree == 0:
                ordered_rows = np.arange(target_vertex_ids.size, dtype=np.int64)
            elif degree == dimension:
                ordered_rows = np.arange(target_cell_ids.size, dtype=np.int64)
                if not np.array_equal(identifiers, target_cell_ids):
                    raise ValueError("Migrated graph cell IDs changed local row order.")
            else:
                ordered_rows = np.argsort(identifiers, kind="stable")
            local_entity_ids[degree] = identifiers[ordered_rows]
            offsets = np.zeros((ordered_rows.size + 1,), dtype=np.int64)
            values: list[np.ndarray] = []
            for local_row, entity_row in enumerate(ordered_rows):
                vertices = np.asarray(rows_at_degree[int(entity_row)], dtype=np.int64)
                values.append(vertices.astype(np.int32, copy=False))
                offsets[local_row + 1] = offsets[local_row] + vertices.size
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
                "cell_ids": target_cell_ids,
                "vertices": cells,
                "vertex_valid": np.ones(cells.shape, dtype=np.bool_),
                "coordinate_routes": cells,
                "element": element,
                "element_rows": cell_rows.astype(np.int32),
                "source_cell_ids": target_cell_ids,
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
        if target_vertex_ids.size:
            raise ValueError("Empty graph owners cannot retain quotient vertices.")
        for degree in range(dimension + 1):
            local_entity_ids[degree] = np.zeros((0,), dtype=np.int64)
            entity_vertex_offsets[degree] = np.zeros((1,), dtype=np.int64)
            entity_vertex_values[degree] = np.zeros((0,), dtype=np.int32)
    target_coordinate_stencil: VertexInterpolationStencil | None = None
    target_exact_coordinate_offsets: tuple[tuple[Fraction, ...], ...] | None = None
    if local_mesh is not None:
        target_coordinate_stencil, target_exact_coordinate_offsets = (
            _periodic_ancestry_stencil(
                target_ancestry_rows,
                target_vertex_ids,
                local_mesh.entity_set(0).entity_set_id,
                dimension,
            )
        )
        target_root_coordinates = tuple(
            (
                int(point_ids[row]),
                tuple(Fraction.from_float(float(value)) for value in points[row]),
            )
            for row in np.argsort(point_ids, kind="stable")
        )
        if (
            _evaluate_owner_local_periodic_coordinate_ancestry(
                target_coordinate_stencil,
                target_exact_coordinate_offsets,
                target_root_coordinates,
            )
            != exact_vertex_coordinates
        ):
            raise ValueError(
                "Migrated exact periodic coordinate ancestry does not reproduce target vertices."
            )
    return (
        cell_rows,
        vertex_rows,
        local_mesh,
        local_entity_ids,
        entity_vertex_offsets,
        entity_vertex_values,
        cell_kind,
        blocks,
        target_coordinate_stencil,
        target_exact_coordinate_offsets,
    )


def _materialize_migrated_periodic_graph(
    source: NativePeriodicSource,
    periodic_cell: PeriodicCell,
    mesh_data: dict[str, Any],
    cell_records: dict[int, _PeriodicGraphCellPayload],
    vertex_records: dict[int, _PeriodicGraphVertexPayload],
    target_cell_ids: np.ndarray,
    target_vertex_ids: np.ndarray,
    points: np.ndarray,
    point_ids: np.ndarray,
    point_owner_ranks: np.ndarray,
    migrated_site_weights: np.ndarray | None,
    rank: int,
    dimension: int,
    support_width: int,
    /,
) -> tuple[NativePeriodicSource, dict[str, Any]]:
    """Build a local accepted geometry payload from previously checked wire data."""
    arity = dimension + 1
    new_source = NativePeriodicSource(
        PeriodicPointOrbits(periodic_cell, points, point_ids),
        source.source_id,
        source.source_revision,
        site_weights=migrated_site_weights,
        point_owner_ranks=point_owner_ranks,
    )
    (
        cells,
        exact_vertex_coordinates,
        target_ancestry_rows,
        vertex_coordinates,
        vertex_source_ids,
        vertex_owner_ranks,
        vertex_absolute_windings,
        vertex_representative_ids,
        vertex_windings,
    ) = _rebuild_periodic_graph_vertex_rows(
        cell_records, vertex_records, target_cell_ids, target_vertex_ids, dimension, arity
    )
    (
        exact_cell_measures,
        cell_measures,
        cell_vertex_shifts,
        cell_windings,
        cell_key_offsets,
        cell_key_source_ids,
        cell_key_relative_windings,
        support_fractional_lower,
        support_fractional_upper,
        graph_cell_offsets,
        graph_neighbor_id_array,
        graph_neighbor_owner_array,
        graph_neighbor_weight_array,
    ) = _rebuild_periodic_graph_cell_rows(
        cell_records, target_cell_ids, dimension, arity, support_width
    )
    (
        cell_rows,
        vertex_rows,
        local_mesh,
        local_entity_ids,
        entity_vertex_offsets,
        entity_vertex_values,
        cell_kind,
        blocks,
        target_coordinate_stencil,
        target_exact_coordinate_offsets,
    ) = _build_migrated_periodic_carrier(
        target_cell_ids,
        target_vertex_ids,
        cells,
        cell_measures,
        cell_vertex_shifts,
        vertex_coordinates,
        exact_vertex_coordinates,
        target_ancestry_rows,
        point_ids,
        points,
        dimension,
    )
    new_mesh_data = dict(mesh_data)
    new_mesh_data.update(
        {
            "cell_rows": cell_rows,
            "cell_ids": target_cell_ids,
            "owned": np.ones(target_cell_ids.shape, dtype=np.bool_),
            "cell_measures": cell_measures,
            "exact_cell_measures": exact_cell_measures,
            "cell_owner_ranks": np.full(target_cell_ids.shape, rank, dtype=np.int32),
            "support_cell_mask": np.ones(target_cell_ids.shape, dtype=np.bool_),
            "vertices": cells,
            "vertex_valid": np.ones(cells.shape, dtype=np.bool_),
            "vertex_rows": vertex_rows,
            "vertex_ids": target_vertex_ids,
            "vertex_coordinates": vertex_coordinates,
            "exact_vertex_coordinates": exact_vertex_coordinates,
            "source_coordinate_stencil": target_coordinate_stencil,
            "exact_vertex_coordinate_offsets": (target_exact_coordinate_offsets),
            "vertex_source_ids": vertex_source_ids,
            "vertex_owner_ranks": vertex_owner_ranks,
            "vertex_absolute_windings": vertex_absolute_windings,
            "coordinate_rows": vertex_rows.copy(),
            "coordinates": vertex_coordinates.copy(),
            "exact_coordinates": exact_vertex_coordinates,
            "local_entity_ids": local_entity_ids,
            "entity_vertex_offsets": entity_vertex_offsets,
            "entity_vertex_values": entity_vertex_values,
            "cell_key_offsets": cell_key_offsets,
            "cell_key_source_ids": cell_key_source_ids,
            "cell_key_relative_windings": cell_key_relative_windings,
            "periodic_cell_ids": target_cell_ids.copy(),
            "vertex_representative_ids": vertex_representative_ids,
            "vertex_windings": vertex_windings,
            "cell_windings": cell_windings,
            "support_fractional_lower": support_fractional_lower,
            "support_fractional_upper": support_fractional_upper,
            "blocks": blocks,
            "local_mesh": local_mesh,
            "cell_kind": cell_kind,
            "cell_vertex_shifts": cell_vertex_shifts,
            "vertex_keys": tuple(
                (
                    int(vertex_source_ids[row]),
                    tuple(int(value) for value in vertex_absolute_windings[row].tolist()),
                )
                for row in range(target_vertex_ids.size)
            ),
            "graph_cell_ids": target_cell_ids.copy(),
            "graph_cell_owner_ranks": np.full(
                target_cell_ids.shape, rank, dtype=np.int32
            ),
            "graph_cell_weights": np.ones(target_cell_ids.shape, dtype=np.int64),
            "graph_cell_offsets": graph_cell_offsets,
            "graph_neighbor_ids": graph_neighbor_id_array,
            "graph_neighbor_owner_ranks": graph_neighbor_owner_array,
            "graph_neighbor_weights": graph_neighbor_weight_array,
        }
    )
    new_domain = PeriodicPointOrbits(periodic_cell, points, point_ids)
    new_source = NativePeriodicSource(
        new_domain,
        source.source_id,
        source.source_revision,
        point_owner_ranks=point_owner_ranks,
    )
    return new_source, new_mesh_data


def _migrate_owner_local_periodic_delaunay_data(
    source: NativePeriodicSource,
    candidate: OwnerLocalPeriodicCandidate,
    mesh_data: dict[str, Any],
    graph_result: DistributedGraphPartitionResult,
    rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[NativePeriodicSource, dict[str, Any], np.ndarray]:
    from ...._execution_runtime import ExecutionGroup
    from ....graph._distributed_partition import DistributedGraphPartitionResult
    from ..._distribution import _owner_group_fail_if_any
    from ..._periodic import OwnerLocalPeriodicCandidate, PeriodicPointOrbits

    if (
        not isinstance(source, NativePeriodicSource)
        or not isinstance(source.domain, PeriodicPointOrbits)
        or not isinstance(candidate, OwnerLocalPeriodicCandidate)
        or not isinstance(graph_result, DistributedGraphPartitionResult)
        or not isinstance(execution_group, ExecutionGroup)
        or source.point_owner_ranks is None
        or candidate.rank != rank
        or candidate.part_count != len(execution_group.spec.process_indices)
        or not graph_result.feasible
        or graph_result.plan_id == ""
        or not isinstance(axis_name, str)
        or not axis_name.strip()
    ):
        raise TypeError("Periodic graph migration requires a current Delaunay candidate.")
    parts = candidate.part_count
    dimension = candidate.dimension
    if source.site_weights is not None and np.any(
        np.asarray(source.site_weights, dtype=np.float64) != 0.0
    ):
        raise ValueError("Weighted periodic sites cannot enter Delaunay graph migration.")

    local_error = None
    local_message: bytes | None = None
    outgoing_by_owner: list[bytes | None] = [None] * parts
    try:
        local_message, support_width = _encode_periodic_graph_migration_rows(
            source.domain.cell.cell_id,
            candidate,
            mesh_data,
            graph_result,
            rank,
            execution_group,
            axis_name,
            outgoing_by_owner,
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_encode",
        "periodic graph cell migration encoding",
    )
    incoming_messages = _owner_local_periodic_exchange_json_messages(
        tuple(outgoing_by_owner),
        rank,
        execution_group,
        f"{axis_name}_cells",
    )
    payload_messages: list[tuple[int, bytes]] = []
    if local_message is not None:
        payload_messages.append((rank, local_message))
    payload_messages.extend(
        (sender, payload) for sender, payload in incoming_messages.items()
    )
    cell_records: dict[int, _PeriodicGraphCellPayload] = {}
    source_point_records: dict[int, _PeriodicGraphSourcePointPayload] = {}
    local_error = None
    try:
        _merge_periodic_graph_migration_messages(
            payload_messages, candidate, rank, cell_records, source_point_records
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_decode",
        "periodic graph cell migration decoding",
    )
    (
        vertex_records,
        target_cell_ids,
        target_vertex_ids,
        point_ids,
        points,
        point_owner_ranks,
    ) = _reconcile_periodic_graph_target_records(
        graph_result,
        cell_records,
        source_point_records,
        rank,
        parts,
        dimension,
        execution_group,
        axis_name,
    )
    from .._native_periodic_power import (
        _owner_local_periodic_site_weights_for_support,
    )

    migrated_site_weights = _owner_local_periodic_site_weights_for_support(
        source,
        point_ids,
        point_owner_ranks,
        rank,
        execution_group,
        axis_name=f"{axis_name}_site_weights",
    )
    try:
        new_source, new_mesh_data = _materialize_migrated_periodic_graph(
            source,
            source.domain.cell,
            mesh_data,
            cell_records,
            vertex_records,
            target_cell_ids,
            target_vertex_ids,
            points,
            point_ids,
            point_owner_ranks,
            migrated_site_weights,
            rank,
            dimension,
            support_width,
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        new_source = source
        new_mesh_data = mesh_data
        target_cell_ids = np.empty((0,), dtype=np.int64)
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_materialize",
        "periodic graph migrated geometry",
    )
    return new_source, new_mesh_data, target_cell_ids


def _migrate_owner_local_periodic_power_source(
    source: NativePeriodicSource,
    point_ids: ArrayLike,
    point_owner_ranks: ArrayLike,
    source_owned: ArrayLike,
    graph_result: DistributedGraphPartitionResult,
    rank: int,
    execution_group: ExecutionGroup,
    /,
    *,
    axis_name: str,
) -> tuple[NativePeriodicSource, np.ndarray, np.ndarray]:
    import jax

    from ...._execution_runtime import ExecutionGroup
    from ....graph._distributed_partition import DistributedGraphPartitionResult
    from ..._distribution import (
        _owner_exchange_message_banks,
        _owner_group_allgather,
        _owner_group_fail_if_any,
        _owner_local_multiset_identity,
    )
    from ..._periodic import PeriodicPointOrbits

    members = execution_group.spec.process_indices
    parts = len(members)
    dimension = source.ambient_dimension
    local_error = None
    ids = np.empty((0,), dtype=np.int64)
    owners = np.empty((0,), dtype=np.int32)
    owned = np.empty((0,), dtype=np.bool_)
    points = np.empty((0, dimension), dtype=np.float64)
    weights: np.ndarray | None = None
    graph_ids = np.empty((0,), dtype=np.int64)
    graph_owners = np.empty((0,), dtype=np.int32)
    owned_ids = np.empty((0,), dtype=np.int64)
    domain: PeriodicPointOrbits | None = None
    try:
        if (
            not isinstance(source, NativePeriodicSource)
            or source.point_owner_ranks is None
            or not isinstance(graph_result, DistributedGraphPartitionResult)
            or not isinstance(execution_group, ExecutionGroup)
            or not execution_group.is_member
            or not 0 <= rank < parts
            or members[rank] != int(jax.process_index())
            or not isinstance(axis_name, str)
            or not axis_name.strip()
        ):
            raise TypeError(
                "Periodic power source migration requires current typed owners."
            )
        domain_candidate = source.domain
        if not isinstance(domain_candidate, PeriodicPointOrbits):
            raise TypeError("Periodic power source migration requires point orbits.")
        domain = domain_candidate
        raw_ids = np.asarray(point_ids)
        raw_owners = np.asarray(point_owner_ranks)
        raw_owned = np.asarray(source_owned)
        if (
            raw_ids.dtype.kind not in "iu"
            or raw_ids.ndim != 1
            or (
                raw_ids.dtype.kind == "u"
                and raw_ids.size
                and int(np.max(raw_ids)) > np.iinfo(np.int64).max
            )
            or raw_owners.dtype.kind not in "iu"
            or raw_owned.dtype != np.dtype(np.bool_)
        ):
            raise TypeError("Periodic power source site identity arrays are invalid.")
        ids = raw_ids.astype(np.int64, copy=False)
        owners = raw_owners.astype(np.int32, copy=False)
        owned = raw_owned.astype(np.bool_, copy=False)
        points = np.asarray(domain.points, dtype=np.float64)
        if source.site_weights is not None:
            weights = np.asarray(source.site_weights, dtype=np.float64)
        graph_ids = np.asarray(graph_result.entity_ids, dtype=np.int64)
        graph_owners = np.asarray(graph_result.owners, dtype=np.int32)
        owned_ids = np.sort(ids[owned], kind="stable")
        if (
            np.unique(ids).size != ids.size
            or owners.shape != ids.shape
            or owned.shape != ids.shape
            or not np.array_equal(owned, owners == rank)
            or not np.array_equal(
                np.asarray(source.point_owner_ranks, dtype=np.int32), owners
            )
            or points.shape != (ids.size, dimension)
            or np.any(~np.isfinite(points))
            or weights is not None
            and (weights.shape != ids.shape or np.any(~np.isfinite(weights)))
            or graph_ids.ndim != 1
            or graph_owners.shape != graph_ids.shape
            or np.unique(graph_ids).size != graph_ids.size
            or np.setdiff1d(graph_ids, owned_ids).size
            or np.any((graph_owners < 0) | (graph_owners >= parts))
            or not graph_result.feasible
        ):
            raise ValueError(
                "Periodic power graph labels differ from owned source sites."
            )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_input",
        "periodic power source ownership",
    )
    if domain is None:
        raise RuntimeError("Periodic power source validation lost its typed point bank.")

    weights_present = weights is not None
    schema_id = canonical_fingerprint(
        {
            "source": source.source_id,
            "revision": source.source_revision,
            "periodic_cell": domain.cell.cell_id,
            "dimension": dimension,
            "weights_present": weights_present,
            "graph_plan": graph_result.plan_id,
        }
    )
    schema_rows = _owner_group_allgather(
        np.frombuffer(bytes.fromhex(schema_id), dtype=np.uint8),
        execution_group,
        f"{axis_name}_schema",
    )
    if any(
        np.asarray(value, dtype=np.uint8).tobytes().hex() != schema_id
        for value in schema_rows
    ):
        raise ValueError("Periodic power source migration schemas differ across ranks.")

    source_row_by_id = {
        int(identifier): row for row, identifier in enumerate(ids.tolist())
    }
    point_bits = points.view(np.uint64)
    weight_bits = None if weights is None else weights.view(np.uint64)
    graph_target_owner_by_id = {
        int(identifier): int(owner)
        for identifier, owner in zip(
            graph_ids.tolist(), graph_owners.tolist(), strict=True
        )
    }
    target_owner_by_id: dict[int, tuple[int, bool]] = {}
    for identifier_value in owned_ids.tolist():
        identifier = int(identifier_value)
        target_owner = graph_target_owner_by_id.get(identifier)
        active = target_owner is not None
        if target_owner is None:
            digest = bytes.fromhex(
                canonical_fingerprint(("periodic-source-point-owner", identifier))
            )
            target_owner = digest[0] % parts
        target_owner_by_id[identifier] = (target_owner, active)

    width = 1 + dimension + int(weights_present) + 1
    outgoing_rows: list[list[np.ndarray]] = [[] for _ in range(parts)]
    local_records: dict[int, tuple[tuple[int, ...], int | None, bool]] = {}
    local_error = None
    try:
        for identifier_value in owned_ids.tolist():
            identifier = int(identifier_value)
            source_row = source_row_by_id[identifier]
            target_owner, active = target_owner_by_id[identifier]
            coordinate_bits = tuple(int(value) for value in point_bits[source_row])
            weight_bit = None if weight_bits is None else int(weight_bits[source_row])
            record = (coordinate_bits, weight_bit, active)
            message = np.empty((width,), dtype=np.int64)
            message[0] = identifier
            message[1 : 1 + dimension] = np.asarray(
                coordinate_bits, dtype=np.uint64
            ).view(np.int64)
            if weight_bit is not None:
                message[1 + dimension] = np.asarray(weight_bit, dtype=np.uint64).view(
                    np.int64
                )
            message[-1] = int(active)
            if target_owner == rank:
                local_records[identifier] = record
            else:
                outgoing_rows[target_owner].append(message)
        outgoing = tuple(
            np.stack(rows) if rows else np.zeros((0, width), dtype=np.int64)
            for rows in outgoing_rows
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        outgoing = tuple(np.zeros((0, width), dtype=np.int64) for _ in range(parts))
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_encode",
        "periodic power source rows",
    )
    incoming = _owner_exchange_message_banks(
        outgoing, rank, execution_group, f"{axis_name}_rows"
    )
    local_error = None
    target_ids = np.empty((0,), dtype=np.int64)
    target_owners = np.empty((0,), dtype=np.int32)
    target_active_cell_ids = np.empty((0,), dtype=np.int64)
    target_points = np.empty((0, dimension), dtype=np.float64)
    target_weights = None if not weights_present else np.empty((0,), dtype=np.float64)
    try:
        for messages in incoming.values():
            bank = np.asarray(messages, dtype=np.int64)
            if bank.ndim != 2 or bank.shape[1] != width:
                raise ValueError(
                    "Periodic power site migration messages have wrong layout."
                )
            for message in bank:
                identifier = int(message[0])
                coordinate_bits = tuple(
                    int(value)
                    for value in message[1 : 1 + dimension].view(np.uint64).tolist()
                )
                weight_bit = (
                    None
                    if not weights_present
                    else int(
                        np.asarray(message[1 + dimension], dtype=np.int64).view(np.uint64)
                    )
                )
                active_value = int(message[-1])
                if active_value not in (0, 1) or identifier in local_records:
                    raise ValueError(
                        "Periodic power site migration duplicated or malformed a source ID."
                    )
                local_records[identifier] = (
                    coordinate_bits,
                    weight_bit,
                    bool(active_value),
                )
        target_ids = np.asarray(sorted(local_records), dtype=np.int64)
        target_owners = np.full(target_ids.shape, rank, dtype=np.int32)
        target_active_cell_ids = np.asarray(
            sorted(
                identifier for identifier, record in local_records.items() if record[2]
            ),
            dtype=np.int64,
        )
        target_points = (
            np.asarray(
                [local_records[int(identifier)][0] for identifier in target_ids.tolist()],
                dtype=np.uint64,
            )
            .reshape((-1, dimension))
            .view(np.float64)
        )
        if weights_present:
            target_weights = np.asarray(
                [local_records[int(identifier)][1] for identifier in target_ids.tolist()],
                dtype=np.uint64,
            ).view(np.float64)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        target_ids = np.empty((0,), dtype=np.int64)
        target_owners = np.empty((0,), dtype=np.int32)
        target_active_cell_ids = np.empty((0,), dtype=np.int64)
        target_points = np.empty((0, dimension), dtype=np.float64)
        target_weights = np.empty((0,), dtype=np.float64) if weights_present else None
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_decode",
        "periodic power source row coverage",
    )

    source_owner_records = tuple(
        (int(identifier), int(target_owner_by_id[int(identifier)][0]))
        for identifier in owned_ids.tolist()
    )
    target_owner_records = tuple(
        (int(identifier), rank) for identifier in target_ids.tolist()
    )
    source_value_records = tuple(
        (
            int(identifier),
            (
                tuple(
                    int(value) for value in point_bits[source_row_by_id[int(identifier)]]
                ),
                None
                if weight_bits is None
                else int(weight_bits[source_row_by_id[int(identifier)]]),
            ),
        )
        for identifier in owned_ids.tolist()
    )
    target_value_records = tuple(
        (
            int(identifier),
            (record[0], record[1]),
        )
        for identifier, record in sorted(local_records.items())
    )
    identity_header = {
        "periodic_cell": domain.cell.cell_id,
        "weights_present": weights_present,
        "dimension": dimension,
    }
    source_owner_id = _owner_local_multiset_identity(
        "periodic-power-site-owner-map",
        identity_header,
        source_owner_records,
        source.source_id,
        source.source_revision,
        execution_group,
        f"{axis_name}_source_owners",
    )
    target_owner_id = _owner_local_multiset_identity(
        "periodic-power-site-owner-map",
        identity_header,
        target_owner_records,
        source.source_id,
        source.source_revision,
        execution_group,
        f"{axis_name}_target_owners",
    )
    source_content_id = _owner_local_multiset_identity(
        "periodic-power-site-content",
        identity_header,
        source_value_records,
        source.source_id,
        source.source_revision,
        execution_group,
        f"{axis_name}_source_content",
    )
    target_content_id = _owner_local_multiset_identity(
        "periodic-power-site-content",
        identity_header,
        target_value_records,
        source.source_id,
        source.source_revision,
        execution_group,
        f"{axis_name}_target_content",
    )
    local_error = (
        None
        if source_owner_id == target_owner_id and source_content_id == target_content_id
        else "Periodic power repartition changed site ownership or exact source bits."
    )
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_identity",
        "periodic power source migration identity",
    )
    local_error = None
    try:
        migrated_source = NativePeriodicSource(
            PeriodicPointOrbits(domain.cell, target_points, target_ids),
            source.source_id,
            source.source_revision,
            site_weights=target_weights,
            point_owner_ranks=target_owners,
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        migrated_source = source
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_source_build",
        "periodic power migrated source",
    )
    return migrated_source, target_ids, target_active_cell_ids


def _partition_owner_local_periodic_power_cells(
    mesh_data: dict[str, Any],
    plan: GraphPartitionPlan,
    execution_group: ExecutionGroup,
    /,
    *,
    axis_name: str,
) -> DistributedGraphPartitionResult:
    import jax

    from ...._execution_runtime import ExecutionGroup
    from ....graph._distributed_partition import (
        DistributedGraphPartitionResult,
        DistributedWeightedCSRGraph,
        partition_graph_distributed,
    )
    from ....graph._partition import GraphPartitionPlan
    from ..._distribution import _owner_group_fail_if_any

    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    members = execution_group.spec.process_indices
    try:
        rank = members.index(jax.process_index())
    except ValueError as error:
        raise ValueError(
            "The current process is outside the power graph group."
        ) from error
    local_error = None
    graph = None
    try:
        if (
            not execution_group.is_member
            or tuple(device.process_index for device in execution_group.devices)
            != members
            or not isinstance(plan, GraphPartitionPlan)
            or plan.part_count != len(members)
            or not isinstance(axis_name, str)
            or not axis_name.strip()
        ):
            raise ValueError("Periodic power graph plan and owner group differ.")
        graph = DistributedWeightedCSRGraph(
            mesh_data["graph_cell_offsets"],
            mesh_data["graph_neighbor_ids"],
            entity_ids=mesh_data["graph_cell_ids"],
            owner_ranks=mesh_data["graph_cell_owner_ranks"],
            neighbor_owner_ranks=mesh_data["graph_neighbor_owner_ranks"],
            edge_weights=mesh_data["graph_neighbor_weights"],
            vertex_weights=mesh_data["graph_cell_weights"],
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_input",
        "periodic power graph inputs",
    )
    if graph is None:
        raise RuntimeError("Periodic power graph construction returned no graph.")
    result = partition_graph_distributed(
        graph, plan, execution_group, axis_name=axis_name
    )
    local_error = None
    try:
        if (
            not isinstance(result, DistributedGraphPartitionResult)
            or not result.feasible
            or result.plan_id != plan.plan_id
            or not np.array_equal(
                np.asarray(result.entity_ids, dtype=np.int64),
                np.asarray(mesh_data["graph_cell_ids"], dtype=np.int64),
            )
            or np.asarray(result.owners).shape
            != np.asarray(mesh_data["graph_cell_ids"]).shape
        ):
            raise ValueError("Periodic power labels do not bind local owned cells.")
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_result",
        "periodic power graph partition",
    )
    del rank
    return result
