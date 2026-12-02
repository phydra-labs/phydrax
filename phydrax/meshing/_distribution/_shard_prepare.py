#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Owner-local graph partitioning, keyed state transfer, and cell-shard publication."""

from __future__ import annotations

from fractions import Fraction
from math import prod
from typing import Any, final, NamedTuple, TYPE_CHECKING

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._execution_runtime import ExecutionGroup
from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...graph._partition import GraphPartitionPlan
from ...typing import parse
from .._assembly import MeshPart
from ._collective_transport import (
    _owner_directory_bucket,
    _owner_exchange_message_banks,
    _owner_group_allgather,
    _owner_group_differing_declarations,
    _owner_group_fail_if_any,
    _owner_group_fail_with_reasons,
    _owner_local_multiset_identity,
)
from ._owner_directory import (
    _owner_group_minimum_owner_ranks,
    ShardedOwnerDirectoryWitness,
)
from ._shard_geometry import (
    _OWNER_LOCAL_SHARD_SIMPLICES,
    _shard_entity_keys,
    _shard_simplex_measure,
    OwnerLocalCellShardRows,
    OwnerLocalCoordinateMap,
)


if TYPE_CHECKING:
    from ...discretization.fem._reference import FiniteElementSpec
    from ...graph._distributed_partition import DistributedGraphPartitionResult
    from ...lifecycle import (
        Composition,
        CompositionEntry,
        CompositionRole,
        CompositionTransport,
    )
    from .._assembly import MeshAssembly
    from .._periodic import OwnerLocalPeriodicCandidate


@final
class OwnerLocalGraphPartitionEvidence(StrictModule, NonTrainableState):
    """Graph labels bound to one accepted owner-local periodic view."""

    result: DistributedGraphPartitionResult
    source_view_id: str = eqx.field(static=True)
    periodic_face_coverage_id: str = eqx.field(static=True)
    owner_directory_id: str = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        result: DistributedGraphPartitionResult,
        source_view_id: str,
        periodic_face_coverage_id: str,
        owner_directory_id: str,
        /,
    ) -> None:
        from ...graph._distributed_partition import DistributedGraphPartitionResult

        identities = (
            source_view_id,
            periodic_face_coverage_id,
            owner_directory_id,
        )
        if not isinstance(result, DistributedGraphPartitionResult) or any(
            not isinstance(identity, str) or not identity for identity in identities
        ):
            raise TypeError(
                "Owner-local graph evidence requires typed result and view identities."
            )
        self.result = result
        self.source_view_id = source_view_id
        self.periodic_face_coverage_id = periodic_face_coverage_id
        self.owner_directory_id = owner_directory_id
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "owner-local-periodic-graph-partition",
                "source_view": source_view_id,
                "periodic_face_coverage": periodic_face_coverage_id,
                "owner_directory": owner_directory_id,
                "graph": result.graph_id,
                "plan": result.plan_id,
                "migration": result.migration_id,
                "result": result.result_id,
            }
        )


def _partition_owner_local_periodic_candidate(
    candidate: OwnerLocalPeriodicCandidate,
    plan: GraphPartitionPlan,
    execution_group: ExecutionGroup,
    /,
    *,
    axis_name: str,
) -> DistributedGraphPartitionResult:
    """Partition the exact owned CSR rows of a periodic Delaunay candidate."""
    import jax

    from ..._execution_runtime import ExecutionGroup
    from ...graph._distributed_partition import (
        DistributedGraphPartitionResult,
        DistributedWeightedCSRGraph,
        partition_graph_distributed,
    )
    from ...graph._partition import GraphPartitionPlan
    from .._periodic import OwnerLocalPeriodicCandidate

    if (
        not isinstance(candidate, OwnerLocalPeriodicCandidate)
        or not isinstance(plan, GraphPartitionPlan)
        or not isinstance(execution_group, ExecutionGroup)
    ):
        raise TypeError(
            "Periodic graph partition requires a typed candidate, plan, and group."
        )
    members = execution_group.spec.process_indices
    try:
        rank = members.index(jax.process_index())
    except ValueError as error:
        raise ValueError(
            "The current process is outside the periodic graph group."
        ) from error
    if (
        not execution_group.is_member
        or tuple(device.process_index for device in execution_group.devices) != members
        or rank != candidate.rank
        or len(members) != candidate.part_count
        or plan.part_count != candidate.part_count
        or not isinstance(axis_name, str)
        or not axis_name.strip()
    ):
        raise ValueError("Periodic candidate, graph plan, and execution group differ.")
    # No heterogeneous cell-work model is declared; balance one integer unit per owned cell.
    owned_cell_work_weights = np.ones(
        np.asarray(candidate.owned_cell_ids).shape, dtype=np.int64
    )
    graph = DistributedWeightedCSRGraph(
        candidate.cell_neighbor_offsets,
        candidate.cell_neighbor_ids,
        entity_ids=candidate.owned_cell_ids,
        owner_ranks=candidate.owned_cell_owner_ranks,
        neighbor_owner_ranks=candidate.cell_neighbor_owner_ranks,
        edge_weights=candidate.cell_neighbor_weights,
        vertex_weights=owned_cell_work_weights,
    )
    result = partition_graph_distributed(
        graph, plan, execution_group, axis_name=axis_name
    )
    if (
        not isinstance(result, DistributedGraphPartitionResult)
        or not np.array_equal(
            np.asarray(result.entity_ids, dtype=np.int64),
            np.asarray(candidate.owned_cell_ids, dtype=np.int64),
        )
        or np.asarray(result.owners).shape != np.asarray(candidate.owned_cell_ids).shape
        or result.plan_id != plan.plan_id
        or not result.feasible
    ):
        raise ValueError(
            "Periodic graph partition did not produce feasible owner labels."
        )
    return result


def _validate_keyed_owner_buckets(
    target_owners: dict[tuple[int, ...], int],
    source_queries: dict[tuple[int, ...], list[tuple[int, int]]],
    local_target_rows: list[np.ndarray],
    target_incoming: dict[int, np.ndarray],
    local_source_rows: list[np.ndarray],
    source_incoming: dict[int, np.ndarray],
    /,
    *,
    parts: int,
    rank: int,
    message_width: int,
    source_count: int,
    require_exact_coverage: bool,
    allow_duplicate_queries: bool,
) -> None:
    """Decode target declarations before requests and verify the bucket's key coverage."""
    for row in local_target_rows:
        key = tuple(int(value) for value in row[:-1])
        owner = int(row[-1])
        if not 0 <= owner < parts or key in target_owners:
            raise ValueError(
                "Keyed target owner directory has duplicate or invalid rows."
            )
        target_owners[key] = owner
    for rows in target_incoming.values():
        bank = np.asarray(rows, dtype=np.int64)
        if bank.ndim != 2 or bank.shape[1] != message_width:
            raise ValueError("Keyed target owner messages have the wrong layout.")
        for row in bank:
            key = tuple(int(value) for value in row[:-1])
            owner = int(row[-1])
            if not 0 <= owner < parts or key in target_owners:
                raise ValueError(
                    "Keyed target owner directory has duplicate or invalid rows."
                )
            target_owners[key] = owner
    for row in local_source_rows:
        key = tuple(int(value) for value in row[:-1])
        source_row = int(row[-1])
        if not 0 <= source_row < source_count:
            raise ValueError("Keyed source lookup contains an invalid local row.")
        requests = source_queries.setdefault(key, [])
        if requests and not allow_duplicate_queries:
            raise ValueError("Keyed source lookup contains duplicate entity keys.")
        requests.append((rank, source_row))
    for sender, rows in source_incoming.items():
        bank = np.asarray(rows, dtype=np.int64)
        if bank.ndim != 2 or bank.shape[1] != message_width:
            raise ValueError("Keyed source lookup messages have the wrong layout.")
        for row in bank:
            key = tuple(int(value) for value in row[:-1])
            source_row = int(row[-1])
            if source_row < 0:
                raise ValueError("Keyed source lookup contains an invalid local row.")
            requests = source_queries.setdefault(key, [])
            if requests and not allow_duplicate_queries:
                raise ValueError("Keyed source lookup contains duplicate entity keys.")
            requests.append((int(sender), source_row))
    if require_exact_coverage:
        if target_owners.keys() != source_queries.keys():
            raise ValueError(
                "Keyed source and target owner maps do not cover the same entity IDs."
            )
    elif not source_queries.keys() <= target_owners.keys():
        raise ValueError("A requested keyed owner is absent from the target directory.")


def _owner_local_keyed_target_owners(
    source_keys: np.ndarray,
    target_keys: np.ndarray,
    target_owner_ranks: np.ndarray,
    rank: int,
    execution_group: ExecutionGroup,
    key_identity_id: str,
    axis_name: str,
    /,
    *,
    require_exact_coverage: bool = True,
    allow_duplicate_queries: bool = False,
) -> np.ndarray:
    """Resolve target owners for local source keys through sharded key buckets."""
    parts = len(execution_group.spec.process_indices)
    key_width = source_keys.shape[1]
    message_width = key_width + 1
    target_outgoing_rows: list[list[np.ndarray]] = [[] for _ in range(parts)]
    local_target_rows: list[np.ndarray] = []
    local_error = None
    try:
        for key_row, owner_value in zip(target_keys, target_owner_ranks, strict=True):
            key = tuple(int(value) for value in key_row)
            bucket = int(
                canonical_fingerprint({"key_identity": key_identity_id, "key": key})[:2],
                16,
            )
            message = np.empty((message_width,), dtype=np.int64)
            message[:-1] = key_row
            message[-1] = int(owner_value)
            destination = bucket % parts
            if destination == rank:
                local_target_rows.append(message)
            else:
                target_outgoing_rows[destination].append(message)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_target_encode",
        "keyed target owner directory",
    )
    target_outgoing = tuple(
        np.stack(rows) if rows else np.zeros((0, message_width), dtype=np.int64)
        for rows in target_outgoing_rows
    )
    target_incoming = _owner_exchange_message_banks(
        target_outgoing, rank, execution_group, f"{axis_name}_target_directory"
    )

    source_outgoing_rows: list[list[np.ndarray]] = [[] for _ in range(parts)]
    local_source_rows: list[np.ndarray] = []
    local_error = None
    try:
        for row, key_row in enumerate(source_keys):
            key = tuple(int(value) for value in key_row)
            bucket = int(
                canonical_fingerprint({"key_identity": key_identity_id, "key": key})[:2],
                16,
            )
            message = np.empty((message_width,), dtype=np.int64)
            message[:-1] = key_row
            message[-1] = row
            destination = bucket % parts
            if destination == rank:
                local_source_rows.append(message)
            else:
                source_outgoing_rows[destination].append(message)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_source_encode",
        "keyed source owner lookup",
    )
    source_outgoing = tuple(
        np.stack(rows) if rows else np.zeros((0, message_width), dtype=np.int64)
        for rows in source_outgoing_rows
    )
    source_incoming = _owner_exchange_message_banks(
        source_outgoing, rank, execution_group, f"{axis_name}_source_queries"
    )

    target_owners: dict[tuple[int, ...], int] = {}
    source_queries: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    local_error = None
    try:
        _validate_keyed_owner_buckets(
            target_owners,
            source_queries,
            local_target_rows,
            target_incoming,
            local_source_rows,
            source_incoming,
            parts=parts,
            rank=rank,
            message_width=message_width,
            source_count=source_keys.shape[0],
            require_exact_coverage=require_exact_coverage,
            allow_duplicate_queries=allow_duplicate_queries,
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_lookup",
        "keyed source/target owner bijection",
    )

    reply_rows: list[list[np.ndarray]] = [[] for _ in range(parts)]
    owners = np.full((source_keys.shape[0],), -1, dtype=np.int32)
    local_error = None
    try:
        # Query rows index the requesting rank's key list, so only local rows
        # index ``owners``; remote rows are unique per requesting rank.
        remote_rows: set[tuple[int, int]] = set()
        for key, requests in source_queries.items():
            owner = target_owners[key]
            for source_rank, source_row in requests:
                if source_rank == rank:
                    if not 0 <= source_row < owners.size or owners[source_row] >= 0:
                        raise ValueError(
                            "Keyed target owner query rows are duplicated or invalid."
                        )
                    owners[source_row] = owner
                    continue
                if source_row < 0 or (source_rank, source_row) in remote_rows:
                    raise ValueError(
                        "Keyed target owner query rows are duplicated or invalid."
                    )
                remote_rows.add((source_rank, source_row))
                reply_rows[source_rank].append(
                    np.asarray((source_row, owner), dtype=np.int64)
                )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        reply_rows = [[] for _ in range(parts)]
        owners.fill(-1)
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_reply_encode",
        "keyed target owner replies",
    )
    replies_outgoing = tuple(
        np.stack(rows) if rows else np.zeros((0, 2), dtype=np.int64)
        for rows in reply_rows
    )
    replies_incoming = _owner_exchange_message_banks(
        replies_outgoing, rank, execution_group, f"{axis_name}_owner_replies"
    )
    local_error = None
    try:
        for rows in replies_incoming.values():
            bank = np.asarray(rows, dtype=np.int64)
            if bank.ndim != 2 or bank.shape[1] != 2:
                raise ValueError("Keyed target owner replies have the wrong layout.")
            for source_row_value, target_owner_value in bank:
                source_row = int(source_row_value)
                target_owner = int(target_owner_value)
                if (
                    not 0 <= source_row < owners.size
                    or owners[source_row] >= 0
                    or not 0 <= target_owner < parts
                ):
                    raise ValueError(
                        "Keyed target owner replies are duplicated or invalid."
                    )
                owners[source_row] = target_owner
        if np.any(owners < 0):
            raise ValueError("Keyed target owner lookup omitted source rows.")
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_owner_validation",
        "keyed target owner lookup",
    )
    return owners


def _owner_local_state_payload(
    value: ArrayLike, /
) -> tuple[Array | np.ndarray, np.ndarray, str | None, object | None]:
    """Return exact storage rows and preserve typed PRNG implementation metadata."""
    import jax

    if isinstance(value, jax.Array) and jax.dtypes.issubdtype(
        value.dtype, jax.dtypes.prng_key
    ):
        implementation = jax.random.key_impl(value)
        implementation_id = str(implementation)
        data = np.asarray(jax.random.key_data(value))
        if data.dtype.kind not in "iu" or not data.dtype.isnative:
            raise TypeError("Typed PRNG key data must be native integer words.")
        return value, data, implementation_id, implementation
    data = np.asarray(value)
    return data, data, None, None


def _owner_local_state_value_identity(value: ArrayLike, /) -> str:
    array, payload, implementation_id, _ = _owner_local_state_payload(value)
    if implementation_id is not None:
        return canonical_fingerprint(
            {
                "kind": "typed-prng-key-array",
                "shape": array.shape,
                "implementation": implementation_id,
                "key_data": array_tree_fingerprint(payload),
            }
        )
    return canonical_fingerprint(array_tree_fingerprint(payload))


@final
class OwnerLocalGraphMigrationEvidence(StrictModule, NonTrainableState):
    """Bind an applied graph partition to its source and migrated local cells."""

    source_candidate_id: str = eqx.field(static=True)
    source_part_id: str = eqx.field(static=True)
    periodic_face_coverage_id: str = eqx.field(static=True)
    source_directory_id: str = eqx.field(static=True)
    target_part_id: str = eqx.field(static=True)
    target_directory_id: str = eqx.field(static=True)
    group_id: str = eqx.field(static=True)
    local_rank: int = eqx.field(static=True)
    part_count: int = eqx.field(static=True)
    result: DistributedGraphPartitionResult
    target_cell_ids: Array
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        result: DistributedGraphPartitionResult,
        source_candidate_id: str,
        source_part_id: str,
        periodic_face_coverage_id: str,
        source_directory_id: str,
        target_part_id: str,
        target_directory_id: str,
        group_id: str,
        local_rank: int,
        part_count: int,
        target_cell_ids: ArrayLike,
        /,
    ) -> None:
        from ...graph._distributed_partition import DistributedGraphPartitionResult

        if not isinstance(result, DistributedGraphPartitionResult):
            raise TypeError("result must be DistributedGraphPartitionResult.")
        identities = (
            source_candidate_id,
            source_part_id,
            periodic_face_coverage_id,
            source_directory_id,
            target_part_id,
            target_directory_id,
            group_id,
        )
        raw_ids = np.asarray(target_cell_ids)
        result_ids = np.asarray(result.entity_ids, dtype=np.int64)
        result_owners = np.asarray(result.owners, dtype=np.int64)
        if (
            any(not isinstance(value, str) or not value for value in identities)
            or isinstance(local_rank, bool)
            or not isinstance(local_rank, (int, np.integer))
            or isinstance(part_count, bool)
            or not isinstance(part_count, (int, np.integer))
            or part_count < 1
            or not 0 <= local_rank < part_count
            or not result.feasible
            or result_ids.ndim != 1
            or result_owners.shape != result_ids.shape
            or np.unique(result_ids).size != result_ids.size
            or np.any(result_owners < 0)
            or np.any(result_owners >= part_count)
            or raw_ids.dtype.kind not in "iu"
            or raw_ids.ndim != 1
            or (
                raw_ids.dtype.kind == "u"
                and raw_ids.size
                and int(np.max(raw_ids)) > np.iinfo(np.int64).max
            )
            or (
                raw_ids.size
                and (np.any(raw_ids < 0) or np.unique(raw_ids).size != raw_ids.size)
            )
        ):
            raise ValueError("Owner-local graph migration evidence is malformed.")
        canonical_ids = tuple(int(value) for value in np.sort(raw_ids))
        self.source_candidate_id = source_candidate_id
        self.source_part_id = source_part_id
        self.periodic_face_coverage_id = periodic_face_coverage_id
        self.source_directory_id = source_directory_id
        self.target_part_id = target_part_id
        self.target_directory_id = target_directory_id
        self.group_id = group_id
        self.local_rank = int(local_rank)
        self.part_count = int(part_count)
        self.result = result
        self.target_cell_ids = jnp.asarray(canonical_ids, dtype=jnp.int64)
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "owner-local-graph-migration",
                "source_candidate": source_candidate_id,
                "source_part": source_part_id,
                "source_face_coverage": periodic_face_coverage_id,
                "source_directory": source_directory_id,
                "target_part": target_part_id,
                "target_directory": target_directory_id,
                "group": group_id,
                "local_rank": int(local_rank),
                "part_count": int(part_count),
                "graph_result": result.result_id,
                "target_cell_ids": canonical_ids,
            }
        )

    @classmethod
    def from_stored_fields(
        cls, value: OwnerLocalGraphMigrationEvidence, /
    ) -> OwnerLocalGraphMigrationEvidence:
        """Rebuild stored migration evidence and require its recomputed identity."""
        if type(value) is not cls:
            raise TypeError("Stored graph migration evidence has the wrong type.")
        rebuilt = cls(
            value.result,
            value.source_candidate_id,
            value.source_part_id,
            value.periodic_face_coverage_id,
            value.source_directory_id,
            value.target_part_id,
            value.target_directory_id,
            value.group_id,
            value.local_rank,
            value.part_count,
            value.target_cell_ids,
        )
        if rebuilt.evidence_id != value.evidence_id:
            raise ValueError(
                "Stored graph migration evidence differs from its recomputed identity."
            )
        return rebuilt

    def collective_status(
        self,
        local_success: ArrayLike,
        execution_group: ExecutionGroup,
        /,
        *,
        axis_name: str,
        phase: str,
        failure_reason: str = "Owner-local graph state preparation failed.",
    ) -> bool:
        import jax

        if not isinstance(execution_group, ExecutionGroup):
            raise TypeError("execution_group must be ExecutionGroup.")
        members = execution_group.spec.process_indices
        try:
            rank = members.index(jax.process_index())
        except ValueError as error:
            raise ValueError(
                "The current process is outside the graph migration group."
            ) from error
        local_error = None
        try:
            success = np.asarray(local_success)
            if (
                execution_group.spec.group_id != self.group_id
                or len(members) != self.part_count
                or rank != self.local_rank
                or success.shape != ()
                or success.dtype != np.dtype(np.bool_)
                or not isinstance(axis_name, str)
                or not axis_name.strip()
                or not isinstance(phase, str)
                or not phase.strip()
                or not isinstance(failure_reason, str)
                or not failure_reason.strip()
            ):
                raise ValueError("Owner-local graph collective status is malformed.")
            if not bool(success):
                local_error = failure_reason
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            axis_name,
            phase,
        )
        return True

    def transfer_keyed_values(
        self,
        source_entry: CompositionEntry,
        source_entity_keys: ArrayLike,
        source_owner_ranks: ArrayLike,
        source_values: ArrayLike,
        target_entity_keys: ArrayLike,
        target_owner_ranks: ArrayLike,
        execution_group: ExecutionGroup,
        /,
        *,
        target_structure_id: str,
        key_identity_id: str,
        axis_name: str = "owner_local_graph_keyed_state",
        value_fiber_shape: tuple[int, ...] | None = None,
    ) -> OwnerLocalGraphKeyedStateTransfer:
        """Migrate exact owner rows over the keyed graph directory.

        ``value_fiber_shape`` declares the logical trailing shape of each row;
        use ``()`` for a scalar row, whose wire fiber has width one. If omitted,
        the source payload's declared array tail is preserved.
        """
        return _transfer_owner_local_graph_keyed_values(
            self,
            source_entry,
            source_entity_keys,
            source_owner_ranks,
            source_values,
            target_entity_keys,
            target_owner_ranks,
            execution_group,
            target_structure_id=target_structure_id,
            key_identity_id=key_identity_id,
            axis_name=axis_name,
            value_fiber_shape=value_fiber_shape,
        )


@final
class OwnerLocalTopologyTransferRoute(StrictModule, NonTrainableState):
    """Current owner directories for a topology edit without graph migration."""

    source_directory_id: str = eqx.field(static=True)
    target_directory_id: str = eqx.field(static=True)
    group_id: str = eqx.field(static=True)
    local_rank: int = eqx.field(static=True)
    part_count: int = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        source_directory_id: str,
        target_directory_id: str,
        group_id: str,
        local_rank: int,
        part_count: int,
        /,
    ) -> None:
        if (
            not source_directory_id
            or not target_directory_id
            or not group_id
            or not 0 <= local_rank < part_count
        ):
            raise ValueError(
                "Topology transfer route requires current owner directories."
            )
        self.source_directory_id = source_directory_id
        self.target_directory_id = target_directory_id
        self.group_id = group_id
        self.local_rank = local_rank
        self.part_count = part_count
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "owner-local-topology-transfer-route",
                "source_directory": source_directory_id,
                "target_directory": target_directory_id,
                "group": group_id,
            }
        )

    def transfer_keyed_values(
        self,
        source_entry: CompositionEntry,
        source_entity_keys: ArrayLike,
        source_owner_ranks: ArrayLike,
        source_values: ArrayLike,
        target_entity_keys: ArrayLike,
        target_owner_ranks: ArrayLike,
        execution_group: ExecutionGroup,
        /,
        *,
        target_structure_id: str,
        key_identity_id: str,
        axis_name: str = "owner_local_topology_keyed_state",
        value_fiber_shape: tuple[int, ...] | None = None,
    ) -> OwnerLocalGraphKeyedStateTransfer:
        return _transfer_owner_local_graph_keyed_values(
            self,
            source_entry,
            source_entity_keys,
            source_owner_ranks,
            source_values,
            target_entity_keys,
            target_owner_ranks,
            execution_group,
            target_structure_id=target_structure_id,
            key_identity_id=key_identity_id,
            axis_name=axis_name,
            value_fiber_shape=value_fiber_shape,
        )


def _require_target_keyed_value_layout(
    transfer: OwnerLocalGraphKeyedStateTransfer,
    request_keys: np.ndarray,
    target_array: Array | np.ndarray,
    storage_values: np.ndarray,
    implementation_id: str | None,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[tuple[int, ...], int]:
    """Agree on the logical values and exact wire layout before owner lookup."""
    value_kind = "typed-prng-key" if implementation_id is not None else "array"
    storage_tail_shape = storage_values.shape[1:]
    logical_tail_shape = target_array.shape[1:]
    row_width = prod(storage_tail_shape) * storage_values.dtype.itemsize
    header_id = canonical_fingerprint(
        {
            "kind": "owner-local-target-local-keyed-values",
            "transfer": transfer.transfer_id,
            "target_directory": transfer.target_directory_id,
            "key_identity": transfer.key_identity_id,
            "key_width": request_keys.shape[1],
            "value_kind": value_kind,
            "value_implementation": implementation_id,
            "logical_tail_shape": logical_tail_shape,
            "storage_dtype": storage_values.dtype.str,
            "storage_tail_shape": storage_tail_shape,
        }
    )
    header_rows = _owner_group_allgather(
        np.frombuffer(bytes.fromhex(header_id), dtype=np.uint8),
        execution_group,
        f"{axis_name}_layout",
    )
    if any(
        np.asarray(row, dtype=np.uint8).tobytes().hex() != header_id
        for row in header_rows
    ):
        raise ValueError("Target-local keyed value declarations differ across ranks.")
    return storage_tail_shape, row_width


def _encode_target_keyed_value_requests(
    request_keys: np.ndarray,
    owner_by_request: np.ndarray,
    values_by_key: dict[tuple[int, ...], bytes],
    local_results: list[bytes | None],
    /,
    *,
    rank: int,
    parts: int,
    request_width: int,
) -> tuple[np.ndarray, ...]:
    """Fulfill locally owned slots and build remote key/row requests."""
    outgoing_requests: list[list[np.ndarray]] = [[] for _ in range(parts)]
    for row, key_row in enumerate(request_keys):
        key = tuple(int(value) for value in key_row)
        owner = int(owner_by_request[row])
        if owner == rank:
            try:
                local_results[row] = values_by_key[key]
            except KeyError as error:
                raise ValueError(
                    "Local target owner lacks a requested keyed value."
                ) from error
        else:
            key_bytes = np.asarray(key, dtype="<i8").view(np.uint8)
            row_bytes = np.asarray([row], dtype="<i8").view(np.uint8)
            outgoing_requests[owner].append(np.concatenate((key_bytes, row_bytes)))
    return tuple(
        np.stack(rows) if rows else np.zeros((0, request_width), dtype=np.uint8)
        for rows in outgoing_requests
    )


def _serve_target_keyed_value_requests(
    incoming_requests: dict[int, np.ndarray],
    values_by_key: dict[tuple[int, ...], bytes],
    replies: list[list[np.ndarray]],
    key_byte_width: int,
    request_width: int,
    /,
) -> None:
    """Append replies from this owner, retaining the requester's row numbers."""
    for requester, messages in incoming_requests.items():
        bank = np.asarray(messages, dtype=np.uint8)
        if bank.ndim != 2 or bank.shape[1] != request_width:
            raise ValueError("Target-local value request layout is invalid.")
        for message in bank:
            key = tuple(
                int(value)
                for value in np.frombuffer(
                    message[:key_byte_width].tobytes(), dtype="<i8"
                )
            )
            row = int(np.frombuffer(message[key_byte_width:].tobytes(), dtype="<i8")[0])
            if row < 0 or key not in values_by_key:
                raise ValueError("A target value owner lacks a requested entity key.")
            row_bytes = np.asarray([row], dtype="<i8").view(np.uint8)
            value_bytes = np.frombuffer(values_by_key[key], dtype=np.uint8)
            replies[int(requester)].append(np.concatenate((row_bytes, value_bytes)))


def _decode_target_keyed_value_replies(
    incoming_replies: dict[int, np.ndarray],
    local_results: list[bytes | None],
    reply_width: int,
    storage_values: np.ndarray,
    /,
) -> np.ndarray:
    """Fill remote slots and restore storage rows in the original request order."""
    row_width = reply_width - 8
    storage_tail_shape = storage_values.shape[1:]
    for messages in incoming_replies.values():
        bank = np.asarray(messages, dtype=np.uint8)
        if bank.ndim != 2 or bank.shape[1] != reply_width:
            raise ValueError("Target-local value reply layout is invalid.")
        for message in bank:
            row = int(np.frombuffer(message[:8].tobytes(), dtype="<i8")[0])
            if not 0 <= row < len(local_results) or local_results[row] is not None:
                raise ValueError("Target-local value replies are duplicated or invalid.")
            local_results[row] = bytes(message[8:])
    if any(value is None for value in local_results):
        raise ValueError("Target-local keyed value requests were not fully answered.")
    if row_width and local_results:
        result_bytes = np.stack(
            [
                np.frombuffer(value, dtype=np.uint8)
                for value in local_results
                if value is not None
            ]
        )
        result_storage = (
            result_bytes.reshape(-1)
            .view(storage_values.dtype)
            .reshape((len(local_results), *storage_tail_shape))
        )
    else:
        result_storage = np.empty(
            (len(local_results), *storage_tail_shape),
            dtype=storage_values.dtype,
        )
    return result_storage


@final
class OwnerLocalGraphKeyedStateTransfer(StrictModule, NonTrainableState):
    """Exact owner-local keyed-row migration and lifecycle ownership evidence."""

    migration_evidence_id: str = eqx.field(static=True)
    group_id: str = eqx.field(static=True)
    local_rank: int = eqx.field(static=True)
    part_count: int = eqx.field(static=True)
    target_directory_id: str = eqx.field(static=True)
    source_entry_id: str = eqx.field(static=True)
    source_entry_record_id: str = eqx.field(static=True)
    source_structure_id: str = eqx.field(static=True)
    source_owner_id: str = eqx.field(static=True)
    source_role: CompositionRole = eqx.field(static=True)
    source_revision_id: str = eqx.field(static=True)
    source_semantics_id: str = eqx.field(static=True)
    target_structure_id: str = eqx.field(static=True)
    key_identity_id: str = eqx.field(static=True)
    route_identity_id: str = eqx.field(static=True)
    source_key_set_id: str = eqx.field(static=True)
    target_key_set_id: str = eqx.field(static=True)
    source_owner_map_id: str = eqx.field(static=True)
    target_owner_map_id: str = eqx.field(static=True)
    source_value_id: str = eqx.field(static=True)
    target_value_id: str = eqx.field(static=True)
    source_content_root: str = eqx.field(static=True)
    target_content_root: str = eqx.field(static=True)
    transfer_id: str = eqx.field(static=True)
    target_entity_keys: Array
    target_values: Array
    successful: Array

    def __init__(
        self,
        migration_evidence_id: str,
        group_id: str,
        local_rank: int,
        part_count: int,
        target_directory_id: str,
        source_entry_id: str,
        source_entry_record_id: str,
        source_structure_id: str,
        source_owner_id: str,
        source_role: CompositionRole,
        source_revision_id: str,
        source_semantics_id: str,
        target_structure_id: str,
        key_identity_id: str,
        route_identity_id: str,
        source_key_set_id: str,
        target_key_set_id: str,
        source_owner_map_id: str,
        target_owner_map_id: str,
        source_value_id: str,
        target_value_id: str,
        source_content_root: str,
        target_content_root: str,
        transfer_id: str,
        target_entity_keys: ArrayLike,
        target_values: ArrayLike,
        successful: ArrayLike,
        /,
    ) -> None:
        from ...lifecycle import CompositionRole

        source_role = parse(source_role, CompositionRole, "source_role")

        identities = (
            migration_evidence_id,
            group_id,
            target_directory_id,
            source_entry_id,
            source_entry_record_id,
            source_structure_id,
            source_owner_id,
            source_revision_id,
            source_semantics_id,
            target_structure_id,
            key_identity_id,
            route_identity_id,
            source_key_set_id,
            target_key_set_id,
            source_owner_map_id,
            target_owner_map_id,
            source_value_id,
            target_value_id,
            source_content_root,
            target_content_root,
            transfer_id,
        )
        keys = np.asarray(target_entity_keys)
        target_array, target_payload, _, _ = _owner_local_state_payload(target_values)
        accepted = np.asarray(successful)
        if (
            any(not isinstance(value, str) or not value for value in identities)
            or source_key_set_id != target_key_set_id
            or isinstance(local_rank, bool)
            or not isinstance(local_rank, (int, np.integer))
            or isinstance(part_count, bool)
            or not isinstance(part_count, (int, np.integer))
            or part_count < 1
            or not 0 <= local_rank < part_count
            or keys.dtype.kind not in "iu"
            or keys.ndim != 2
            or keys.shape[1] < 1
            or (
                keys.dtype.kind == "u"
                and keys.size
                and int(np.max(keys)) > np.iinfo(np.int64).max
            )
            or (keys.size and np.any(keys < 0))
            or len({tuple(int(value) for value in row) for row in keys.tolist()})
            != keys.shape[0]
            or target_array.ndim == 0
            or target_array.shape[0] != keys.shape[0]
            or target_payload.ndim == 0
            or target_payload.shape[0] != keys.shape[0]
            or target_payload.dtype.hasobject
            or target_payload.dtype.kind not in "biufc"
            or not target_payload.dtype.isnative
            or accepted.shape != ()
            or accepted.dtype != np.dtype(np.bool_)
        ):
            raise ValueError("Owner-local keyed state transfer evidence is malformed.")
        self.migration_evidence_id = migration_evidence_id
        self.group_id = group_id
        self.local_rank = int(local_rank)
        self.part_count = int(part_count)
        self.target_directory_id = target_directory_id
        self.source_entry_id = source_entry_id
        self.source_entry_record_id = source_entry_record_id
        self.source_structure_id = source_structure_id
        self.source_owner_id = source_owner_id
        self.source_role = source_role
        self.source_revision_id = source_revision_id
        self.source_semantics_id = source_semantics_id
        self.target_structure_id = target_structure_id
        self.key_identity_id = key_identity_id
        self.route_identity_id = route_identity_id
        self.source_key_set_id = source_key_set_id
        self.target_key_set_id = target_key_set_id
        self.source_owner_map_id = source_owner_map_id
        self.target_owner_map_id = target_owner_map_id
        self.source_value_id = source_value_id
        self.target_value_id = target_value_id
        self.source_content_root = source_content_root
        self.target_content_root = target_content_root
        self.transfer_id = transfer_id
        self.target_entity_keys = jnp.asarray(keys, dtype=jnp.int64)
        self.target_values = jnp.asarray(target_array)
        self.successful = jnp.asarray(accepted, dtype=jnp.bool_)

    def composition_transport(
        self,
        source: CompositionEntry,
        target: CompositionEntry,
        /,
        *,
        target_revision_id: str | None = None,
    ) -> CompositionTransport:
        from ...lifecycle import CompositionEntry, CompositionTransport

        if not isinstance(source, CompositionEntry) or not isinstance(
            target, CompositionEntry
        ):
            raise TypeError("Graph state transport requires CompositionEntry values.")
        expected_target_revision = (
            self.source_revision_id if target_revision_id is None else target_revision_id
        )
        if not isinstance(expected_target_revision, str) or not expected_target_revision:
            raise ValueError("Graph state transport target revision must be non-empty.")
        if (
            source.entry_id != self.source_entry_id
            or source.record_id != self.source_entry_record_id
            or source.structure_id != self.source_structure_id
            or source.owner_id != self.source_owner_id
            or source.role != self.source_role
            or source.revision_id != self.source_revision_id
            or source.semantics_id != self.source_semantics_id
            or target.entry_id != self.source_entry_id
            or target.structure_id != self.target_structure_id
            or target.owner_id != self.source_owner_id
            or target.role != self.source_role
            or target.revision_id != expected_target_revision
            or target.semantics_id != self.source_semantics_id
            or _owner_local_state_value_identity(source.value) != self.source_value_id
            or _owner_local_state_value_identity(target.value) != self.target_value_id
        ):
            raise ValueError(
                "Graph state transport entries differ from their exact rows."
            )
        return CompositionTransport(
            "ownership-migration",
            (source.entry_id,),
            (target,),
            source_structure_ids=(source.structure_id,),
            route_id=canonical_fingerprint(
                {
                    "kind": "owner-local-graph-keyed-state-transport",
                    "transfer": self.transfer_id,
                    "target_entry": target.record_id,
                    "target_revision": target.revision_id,
                }
            ),
            successful=self.successful,
            source_content_root=self.source_content_root,
            target_content_root=self.target_content_root,
        )

    def gather_target_local_values(
        self,
        target_local_keys: ArrayLike,
        execution_group: ExecutionGroup,
        /,
        *,
        axis_name: str = "owner_local_graph_target_values",
    ) -> Array:
        """Fetch target-owned rows for a local FE/overset key list.

        Requests are resolved by the target's sharded key directory and values
        return directly from their current owners. Repeated local keys are
        preserved in the returned row order.
        """
        import jax

        if not isinstance(execution_group, ExecutionGroup):
            raise TypeError("execution_group must be ExecutionGroup.")
        members = execution_group.spec.process_indices
        try:
            rank = members.index(jax.process_index())
        except ValueError as error:
            raise ValueError(
                "The current process is outside the graph migration group."
            ) from error
        local_error = None
        request_keys = np.empty((0, self.target_entity_keys.shape[1]), dtype=np.int64)
        target_array: Array | np.ndarray = self.target_values
        implementation_id: str | None = None
        implementation: object | None = None
        try:
            raw_keys = np.asarray(target_local_keys)
            if raw_keys.dtype.kind not in "iu" or raw_keys.ndim not in (1, 2):
                raise ValueError("target_local_keys must be fixed-width integer keys.")
            if raw_keys.ndim == 1:
                raw_keys = raw_keys.reshape((-1, 1))
            if (
                raw_keys.shape[1] < 1
                or (
                    raw_keys.dtype.kind == "u"
                    and raw_keys.size
                    and int(np.max(raw_keys)) > np.iinfo(np.int64).max
                )
                or (raw_keys.size and np.any(raw_keys < 0))
            ):
                raise ValueError("target_local_keys contain invalid entity keys.")
            request_keys = np.asarray(raw_keys, dtype=np.int64)
            target_array, storage_values, implementation_id, implementation = (
                _owner_local_state_payload(self.target_values)
            )
            if (
                execution_group.spec.group_id != self.group_id
                or len(members) != self.part_count
                or rank != self.local_rank
                or not isinstance(axis_name, str)
                or not axis_name.strip()
                or request_keys.shape[1] != self.target_entity_keys.shape[1]
                or not bool(np.asarray(self.successful))
                or _owner_local_state_value_identity(target_array) != self.target_value_id
                or storage_values.ndim == 0
                or storage_values.shape[0] != self.target_entity_keys.shape[0]
                or storage_values.dtype.hasobject
                or storage_values.dtype.kind not in "biufc"
                or not storage_values.dtype.isnative
            ):
                raise ValueError(
                    "Target-local keyed value request is stale or malformed."
                )
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis_name}_input",
            "target-local keyed values",
        )

        storage_tail_shape, row_width = _require_target_keyed_value_layout(
            self,
            request_keys,
            target_array,
            storage_values,
            implementation_id,
            execution_group,
            axis_name,
        )

        owned_keys = np.asarray(self.target_entity_keys, dtype=np.int64)
        owner_by_request = _owner_local_keyed_target_owners(
            request_keys,
            owned_keys,
            np.full((owned_keys.shape[0],), rank, dtype=np.int32),
            rank,
            execution_group,
            self.key_identity_id,
            f"{axis_name}_directory",
            require_exact_coverage=False,
            allow_duplicate_queries=True,
        )
        owned_bytes = (
            np.ascontiguousarray(storage_values)
            .view(np.uint8)
            .reshape((owned_keys.shape[0], row_width))
            if row_width
            else np.zeros((owned_keys.shape[0], 0), dtype=np.uint8)
        )
        values_by_key = {
            tuple(int(value) for value in key): bytes(owned_bytes[row])
            for row, key in enumerate(owned_keys.tolist())
        }
        key_byte_width = 8 * owned_keys.shape[1]
        request_width = key_byte_width + 8
        local_results: list[bytes | None] = [None] * request_keys.shape[0]
        local_error = None
        try:
            request_banks = _encode_target_keyed_value_requests(
                request_keys,
                owner_by_request,
                values_by_key,
                local_results,
                rank=rank,
                parts=self.part_count,
                request_width=request_width,
            )
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
            request_banks = tuple(
                np.zeros((0, request_width), dtype=np.uint8)
                for _ in range(self.part_count)
            )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis_name}_request_encode",
            "target-local keyed value requests",
        )
        incoming_requests = _owner_exchange_message_banks(
            request_banks, rank, execution_group, f"{axis_name}_requests"
        )
        replies: list[list[np.ndarray]] = [[] for _ in range(self.part_count)]
        local_error = None
        try:
            _serve_target_keyed_value_requests(
                incoming_requests, values_by_key, replies, key_byte_width, request_width
            )
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis_name}_request_service",
            "target-local keyed value owner lookup",
        )
        reply_width = 8 + row_width
        reply_banks = tuple(
            np.stack(rows) if rows else np.zeros((0, reply_width), dtype=np.uint8)
            for rows in replies
        )
        incoming_replies = _owner_exchange_message_banks(
            reply_banks, rank, execution_group, f"{axis_name}_replies"
        )
        local_error = None
        try:
            result_storage = _decode_target_keyed_value_replies(
                incoming_replies, local_results, reply_width, storage_values
            )
        except Exception as error:
            local_error = f"{type(error).__name__}: {error}"
            result_storage = np.empty(
                (request_keys.shape[0], *storage_tail_shape),
                dtype=storage_values.dtype,
            )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis_name}_reply_decode",
            "target-local keyed value coverage",
        )
        if implementation is not None:
            return jax.random.wrap_key_data(
                jnp.asarray(result_storage), impl=implementation
            )
        return jnp.asarray(result_storage)


def _admit_owner_local_keyed_state(
    evidence: OwnerLocalGraphMigrationEvidence | OwnerLocalTopologyTransferRoute,
    source_entry: CompositionEntry,
    source_entity_keys: ArrayLike,
    source_owner_ranks: ArrayLike,
    source_values: ArrayLike,
    target_entity_keys: ArrayLike,
    target_owner_ranks: ArrayLike,
    execution_group: ExecutionGroup,
    /,
    *,
    rank: int,
    parts: int,
    target_structure_id: str,
    key_identity_id: str,
    axis_name: str,
    value_fiber_shape: tuple[int, ...] | None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Array | np.ndarray,
    np.ndarray,
    str | None,
    tuple[int, ...],
    object | None,
]:
    """Collectively admit the exact owned keys and logical/storage value rows."""
    from ...lifecycle import CompositionEntry

    def key_rows(value: ArrayLike, name: str, /) -> np.ndarray:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iu" or raw.ndim not in (1, 2):
            raise ValueError(f"{name} must contain fixed-width integer entity keys.")
        if raw.ndim == 1:
            raw = raw.reshape((-1, 1))
        if (
            raw.shape[1] < 1
            or (
                raw.dtype.kind == "u"
                and raw.size
                and int(np.max(raw)) > np.iinfo(np.int64).max
            )
            or (raw.size and np.any(raw < 0))
        ):
            raise ValueError(f"{name} contains invalid integer entity keys.")
        return np.asarray(raw, dtype=np.int64)

    local_error = None
    source_keys = np.empty((0, 1), dtype=np.int64)
    target_keys = np.empty((0, 1), dtype=np.int64)
    source_owners = np.empty((0,), dtype=np.int32)
    target_owners = np.empty((0,), dtype=np.int32)
    source_value_array: Array | np.ndarray = np.empty((0,), dtype=np.float64)
    values = np.empty((0,), dtype=np.float64)
    value_implementation_id: str | None = None
    logical_tail_shape: tuple[int, ...] = ()
    value_implementation: object | None = None
    try:
        if not isinstance(
            evidence, (OwnerLocalGraphMigrationEvidence, OwnerLocalTopologyTransferRoute)
        ):
            raise TypeError("evidence must be a current owner-local transfer route.")
        if not isinstance(source_entry, CompositionEntry):
            raise TypeError("source_entry must be CompositionEntry.")
        source_keys = key_rows(source_entity_keys, "source_entity_keys")
        target_keys = key_rows(target_entity_keys, "target_entity_keys")
        source_owners_raw = np.asarray(source_owner_ranks)
        target_owners_raw = np.asarray(target_owner_ranks)
        (
            source_value_array,
            values,
            value_implementation_id,
            value_implementation,
        ) = _owner_local_state_payload(source_values)
        if value_fiber_shape is None:
            logical_tail_shape = source_value_array.shape[1:]
        else:
            if type(value_fiber_shape) is not tuple or any(
                isinstance(size, (bool, np.bool_))
                or not isinstance(size, (int, np.integer))
                or int(size) <= 0
                for size in value_fiber_shape
            ):
                raise ValueError("Declared keyed value fiber shape is malformed.")
            logical_tail_shape = tuple(int(size) for size in value_fiber_shape)
        if source_value_array.shape != (
            source_keys.shape[0],
            *logical_tail_shape,
        ):
            raise ValueError(
                "Keyed state rows differ from their declared logical value fiber."
            )
        if (
            execution_group.spec.group_id != evidence.group_id
            or parts != evidence.part_count
            or rank != evidence.local_rank
            or not isinstance(axis_name, str)
            or not axis_name.strip()
            or not isinstance(target_structure_id, str)
            or not target_structure_id.strip()
            or not isinstance(key_identity_id, str)
            or not key_identity_id.strip()
            or source_keys.shape[1] != target_keys.shape[1]
            or source_owners_raw.dtype.kind not in "iu"
            or target_owners_raw.dtype.kind not in "iu"
            or source_owners_raw.shape != (source_keys.shape[0],)
            or target_owners_raw.shape != (target_keys.shape[0],)
            or source_value_array.ndim == 0
            or source_value_array.shape[0] != source_keys.shape[0]
            or values.ndim == 0
            or values.shape[0] != source_keys.shape[0]
            or (
                value_implementation_id is None and values.shape[1:] != logical_tail_shape
            )
            or values.dtype.hasobject
            or values.dtype.kind not in "biufc"
            or not values.dtype.isnative
            or _owner_local_state_value_identity(source_entry.value)
            != _owner_local_state_value_identity(source_value_array)
            or not np.array_equal(
                source_owners_raw.astype(np.int64, copy=False),
                np.full(source_keys.shape[0], rank, dtype=np.int64),
            )
            or not np.array_equal(
                target_owners_raw.astype(np.int64, copy=False),
                np.full(target_keys.shape[0], rank, dtype=np.int64),
            )
            or len({tuple(int(value) for value in row) for row in source_keys.tolist()})
            != source_keys.shape[0]
            or len({tuple(int(value) for value in row) for row in target_keys.tolist()})
            != target_keys.shape[0]
        ):
            raise ValueError(
                "Keyed state rows do not match their owned source/target maps."
            )
        source_owners = source_owners_raw.astype(np.int32, copy=False)
        target_owners = target_owners_raw.astype(np.int32, copy=False)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_input",
        "owner-local keyed state input",
    )
    return (
        source_keys,
        target_keys,
        source_owners,
        target_owners,
        source_value_array,
        values,
        value_implementation_id,
        logical_tail_shape,
        value_implementation,
    )


def _owner_local_keyed_layout_identity(
    evidence: OwnerLocalGraphMigrationEvidence | OwnerLocalTopologyTransferRoute,
    source_entry: CompositionEntry,
    execution_group: ExecutionGroup,
    /,
    *,
    target_structure_id: str,
    key_identity_id: str,
    axis_name: str,
    key_width: int,
    value_kind: str,
    value_implementation_id: str | None,
    logical_tail_shape: tuple[int, ...],
    values: np.ndarray,
) -> tuple[str, str]:
    """Require all ranks to agree on the route, source entry and wire layout."""
    storage_tail_shape = values.shape[1:]
    common_migration_id = (
        evidence.evidence_id
        if isinstance(evidence, OwnerLocalTopologyTransferRoute)
        else canonical_fingerprint(
            {
                "source_part": evidence.source_part_id,
                "source_face_coverage": evidence.periodic_face_coverage_id,
                "source_directory": evidence.source_directory_id,
                "target_part": evidence.target_part_id,
                "target_directory": evidence.target_directory_id,
                "group": evidence.group_id,
                "graph_plan": evidence.result.plan_id,
            }
        )
    )
    route_identity_id = canonical_fingerprint(
        {
            "kind": "owner-local-graph-keyed-state-route",
            "migration": common_migration_id,
            "source_entry": source_entry.record_id,
            "source_structure": source_entry.structure_id,
            "target_structure": target_structure_id,
            "key_identity": key_identity_id,
        }
    )
    layout_declaration = {
        "kind": "owner-local-graph-keyed-state-layout",
        "migration": common_migration_id,
        "source_entry": source_entry.record_id,
        "source_structure": source_entry.structure_id,
        "target_structure": target_structure_id,
        "source_owner": source_entry.owner_id,
        "role": source_entry.role,
        "revision": source_entry.revision_id,
        "semantics": source_entry.semantics_id,
        "key_identity": key_identity_id,
        "route_identity": route_identity_id,
        "key_width": key_width,
        "value_kind": value_kind,
        "value_implementation": value_implementation_id,
        "logical_tail_shape": logical_tail_shape,
        "storage_dtype": values.dtype.str,
        "storage_tail_shape": storage_tail_shape,
    }
    layout_id = canonical_fingerprint(layout_declaration)
    layout_rows = _owner_group_allgather(
        np.frombuffer(bytes.fromhex(layout_id), dtype=np.uint8),
        execution_group,
        f"{axis_name}_layout",
    )
    if any(
        np.asarray(value, dtype=np.uint8).tobytes().hex() != layout_id
        for value in layout_rows
    ):
        differing = _owner_group_differing_declarations(
            layout_declaration, execution_group, f"{axis_name}_layout_parts"
        )
        raise ValueError(
            "Owner-local keyed state declarations differ across ranks: "
            f"{', '.join(differing)}."
        )
    return common_migration_id, route_identity_id


def _owner_local_keyed_map_identities(
    source_entry: CompositionEntry,
    source_keys: np.ndarray,
    target_keys: np.ndarray,
    source_owners: np.ndarray,
    target_owners: np.ndarray,
    execution_group: ExecutionGroup,
    /,
    *,
    common_migration_id: str,
    key_identity_id: str,
    axis_name: str,
) -> tuple[str, str, str, str]:
    """Bind both owner maps after proving an identical global key set."""
    key_width = source_keys.shape[1]
    key_set_header = {
        "migration": common_migration_id,
        "key_identity": key_identity_id,
        "key_width": key_width,
    }
    source_key_records = tuple(
        (tuple(int(value) for value in row), None) for row in source_keys.tolist()
    )
    target_key_records = tuple(
        (tuple(int(value) for value in row), None) for row in target_keys.tolist()
    )
    source_key_set_id = _owner_local_multiset_identity(
        "owner-local-graph-keyed-row-key-set",
        key_set_header,
        source_key_records,
        source_entry.entry_id,
        source_entry.revision_id,
        execution_group,
        f"{axis_name}_source_key_set",
    )
    target_key_set_id = _owner_local_multiset_identity(
        "owner-local-graph-keyed-row-key-set",
        key_set_header,
        target_key_records,
        source_entry.entry_id,
        source_entry.revision_id,
        execution_group,
        f"{axis_name}_target_key_set",
    )
    local_error = (
        None
        if source_key_set_id == target_key_set_id
        else "Source and target keyed state maps do not have the same exact key set."
    )
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_key_set",
        "owner-local keyed state key bijection",
    )

    source_owner_records = tuple(
        (
            tuple(int(value) for value in row),
            int(owner),
        )
        for row, owner in zip(source_keys.tolist(), source_owners, strict=True)
    )
    target_owner_records = tuple(
        (
            tuple(int(value) for value in row),
            int(owner),
        )
        for row, owner in zip(target_keys.tolist(), target_owners, strict=True)
    )
    source_owner_map_id = _owner_local_multiset_identity(
        "owner-local-graph-keyed-row-owner-map",
        {**key_set_header, "side": "source"},
        source_owner_records,
        source_entry.entry_id,
        source_entry.revision_id,
        execution_group,
        f"{axis_name}_source_owners",
    )
    target_owner_map_id = _owner_local_multiset_identity(
        "owner-local-graph-keyed-row-owner-map",
        {**key_set_header, "side": "target"},
        target_owner_records,
        source_entry.entry_id,
        source_entry.revision_id,
        execution_group,
        f"{axis_name}_target_owners",
    )
    return source_key_set_id, target_key_set_id, source_owner_map_id, target_owner_map_id


def _exchange_owner_local_keyed_state(
    source_keys: np.ndarray,
    target_keys: np.ndarray,
    target_owner_by_source_row: np.ndarray,
    values: np.ndarray,
    execution_group: ExecutionGroup,
    /,
    *,
    rank: int,
    parts: int,
    axis_name: str,
    row_width: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Exchange keyed row bytes and require exact target coverage before returning."""
    key_width = source_keys.shape[1]
    storage_tail_shape = values.shape[1:]
    values = np.ascontiguousarray(values)
    byte_rows = (
        values.view(np.uint8).reshape((source_keys.shape[0], row_width))
        if row_width
        else np.zeros((source_keys.shape[0], 0), dtype=np.uint8)
    )
    key_byte_width = 8 * key_width
    message_width = key_byte_width + row_width
    outgoing_rows: list[list[np.ndarray]] = [[] for _ in range(parts)]
    local_values_by_key: dict[tuple[int, ...], bytes] = {}
    local_error = None
    try:
        for row, key_row in enumerate(source_keys):
            key = tuple(int(value) for value in key_row)
            owner = int(target_owner_by_source_row[row])
            key_bytes = np.asarray(key, dtype="<i8").view(np.uint8)
            payload = np.concatenate((key_bytes, byte_rows[row]))
            if owner == rank:
                if key in local_values_by_key:
                    raise ValueError("Keyed state migration duplicated a local row.")
                local_values_by_key[key] = bytes(byte_rows[row])
            else:
                outgoing_rows[owner].append(payload)
        outgoing = tuple(
            np.stack(rows) if rows else np.zeros((0, message_width), dtype=np.uint8)
            for rows in outgoing_rows
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        outgoing = tuple(
            np.zeros((0, message_width), dtype=np.uint8) for _ in range(parts)
        )
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_encode",
        "owner-local keyed state messages",
    )
    incoming = _owner_exchange_message_banks(
        outgoing, rank, execution_group, f"{axis_name}_values"
    )
    local_error = None
    try:
        for messages in incoming.values():
            bank = np.asarray(messages, dtype=np.uint8)
            if bank.ndim != 2 or bank.shape[1] != message_width:
                raise ValueError(
                    "Owner-local keyed state messages have the wrong layout."
                )
            for message in bank:
                key = tuple(
                    int(value)
                    for value in np.frombuffer(
                        message[:key_byte_width].tobytes(), dtype="<i8"
                    )
                )
                if key in local_values_by_key:
                    raise ValueError("Keyed state migration duplicated an entity row.")
                local_values_by_key[key] = bytes(message[key_byte_width:])
        expected_keys = tuple(
            tuple(int(value) for value in row) for row in target_keys.tolist()
        )
        if set(local_values_by_key) != set(expected_keys):
            raise ValueError("Keyed state migration did not cover target entity rows.")
        if row_width and expected_keys:
            target_bytes = np.stack(
                [
                    np.frombuffer(local_values_by_key[key], dtype=np.uint8)
                    for key in expected_keys
                ]
            )
            target_storage_values = (
                target_bytes.reshape(-1)
                .view(values.dtype)
                .reshape((target_keys.shape[0], *storage_tail_shape))
            )
        else:
            target_storage_values = np.empty(
                (target_keys.shape[0], *storage_tail_shape), dtype=values.dtype
            )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
        target_storage_values = np.empty(
            (target_keys.shape[0], *storage_tail_shape), dtype=values.dtype
        )
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_decode",
        "owner-local keyed state values",
    )
    return values, target_storage_values


def _owner_local_keyed_content_roots(
    source_entry: CompositionEntry,
    source_keys: np.ndarray,
    target_keys: np.ndarray,
    values: np.ndarray,
    target_storage_values: np.ndarray,
    execution_group: ExecutionGroup,
    /,
    *,
    common_migration_id: str,
    route_identity_id: str,
    key_identity_id: str,
    axis_name: str,
    row_width: int,
    value_kind: str,
    value_implementation_id: str | None,
    logical_tail_shape: tuple[int, ...],
) -> tuple[str, str]:
    """Fingerprint the source and target key-to-bytes relation, not row placement."""
    storage_tail_shape = values.shape[1:]
    source_value_rows = (
        values.view(np.uint8).reshape((source_keys.shape[0], row_width))
        if row_width
        else np.zeros((source_keys.shape[0], 0), dtype=np.uint8)
    )
    target_value_rows = (
        target_storage_values.view(np.uint8).reshape((target_keys.shape[0], row_width))
        if row_width
        else np.zeros((target_keys.shape[0], 0), dtype=np.uint8)
    )
    source_records = tuple(
        (
            tuple(int(value) for value in key),
            bytes(source_value_rows[row]).hex(),
        )
        for row, key in enumerate(source_keys)
    )
    target_records = tuple(
        (
            tuple(int(value) for value in key),
            bytes(target_value_rows[row]).hex(),
        )
        for row, key in enumerate(target_keys)
    )
    content_header = {
        "migration": common_migration_id,
        "key_identity": key_identity_id,
        "route_identity": route_identity_id,
        "entry_record": source_entry.record_id,
        "owner": source_entry.owner_id,
        "role": source_entry.role,
        "revision": source_entry.revision_id,
        "semantics": source_entry.semantics_id,
        "value_kind": value_kind,
        "value_implementation": value_implementation_id,
        "logical_tail_shape": logical_tail_shape,
        "storage_dtype": values.dtype.str,
        "storage_tail_shape": storage_tail_shape,
    }
    source_content_root = _owner_local_multiset_identity(
        "owner-local-graph-keyed-state-content",
        content_header,
        source_records,
        source_entry.entry_id,
        source_entry.revision_id,
        execution_group,
        f"{axis_name}_source_content",
    )
    target_content_root = _owner_local_multiset_identity(
        "owner-local-graph-keyed-state-content",
        content_header,
        target_records,
        source_entry.entry_id,
        source_entry.revision_id,
        execution_group,
        f"{axis_name}_target_content",
    )
    return source_content_root, target_content_root


def _transfer_owner_local_graph_keyed_values(
    evidence: OwnerLocalGraphMigrationEvidence | OwnerLocalTopologyTransferRoute,
    source_entry: CompositionEntry,
    source_entity_keys: ArrayLike,
    source_owner_ranks: ArrayLike,
    source_values: ArrayLike,
    target_entity_keys: ArrayLike,
    target_owner_ranks: ArrayLike,
    execution_group: ExecutionGroup,
    /,
    *,
    target_structure_id: str,
    key_identity_id: str,
    axis_name: str,
    value_fiber_shape: tuple[int, ...] | None = None,
) -> OwnerLocalGraphKeyedStateTransfer:
    import jax

    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    members = execution_group.spec.process_indices
    try:
        rank = members.index(jax.process_index())
    except ValueError as error:
        raise ValueError(
            "The current process is outside the graph migration group."
        ) from error

    parts = len(members)
    (
        source_keys,
        target_keys,
        source_owners,
        target_owners,
        source_value_array,
        values,
        value_implementation_id,
        logical_tail_shape,
        value_implementation,
    ) = _admit_owner_local_keyed_state(
        evidence,
        source_entry,
        source_entity_keys,
        source_owner_ranks,
        source_values,
        target_entity_keys,
        target_owner_ranks,
        execution_group,
        rank=rank,
        parts=parts,
        target_structure_id=target_structure_id,
        key_identity_id=key_identity_id,
        axis_name=axis_name,
        value_fiber_shape=value_fiber_shape,
    )
    key_width = source_keys.shape[1]
    storage_tail_shape = values.shape[1:]
    logical_fiber_width = prod(logical_tail_shape) if logical_tail_shape else 1
    storage_fiber_width = prod(storage_tail_shape) if storage_tail_shape else 1
    row_width = (
        storage_fiber_width
        if value_implementation_id is not None
        else logical_fiber_width
    ) * values.dtype.itemsize
    value_kind = "typed-prng-key" if value_implementation_id is not None else "array"
    common_migration_id, route_identity_id = _owner_local_keyed_layout_identity(
        evidence,
        source_entry,
        execution_group,
        target_structure_id=target_structure_id,
        key_identity_id=key_identity_id,
        axis_name=axis_name,
        key_width=key_width,
        value_kind=value_kind,
        value_implementation_id=value_implementation_id,
        logical_tail_shape=logical_tail_shape,
        values=values,
    )
    (
        source_key_set_id,
        target_key_set_id,
        source_owner_map_id,
        target_owner_map_id,
    ) = _owner_local_keyed_map_identities(
        source_entry,
        source_keys,
        target_keys,
        source_owners,
        target_owners,
        execution_group,
        common_migration_id=common_migration_id,
        key_identity_id=key_identity_id,
        axis_name=axis_name,
    )
    target_owner_by_source_row = _owner_local_keyed_target_owners(
        source_keys,
        target_keys,
        target_owners,
        rank,
        execution_group,
        key_identity_id,
        f"{axis_name}_directory",
    )

    values, target_storage_values = _exchange_owner_local_keyed_state(
        source_keys,
        target_keys,
        target_owner_by_source_row,
        values,
        execution_group,
        rank=rank,
        parts=parts,
        axis_name=axis_name,
        row_width=row_width,
    )
    target_storage_values = np.ascontiguousarray(target_storage_values)
    source_content_root, target_content_root = _owner_local_keyed_content_roots(
        source_entry,
        source_keys,
        target_keys,
        values,
        target_storage_values,
        execution_group,
        common_migration_id=common_migration_id,
        route_identity_id=route_identity_id,
        key_identity_id=key_identity_id,
        axis_name=axis_name,
        row_width=row_width,
        value_kind=value_kind,
        value_implementation_id=value_implementation_id,
        logical_tail_shape=logical_tail_shape,
    )
    target_value_array = (
        jax.random.wrap_key_data(
            jnp.asarray(target_storage_values), impl=value_implementation
        )
        if value_implementation is not None
        else jnp.asarray(target_storage_values)
    )
    source_value_id = _owner_local_state_value_identity(source_value_array)
    target_value_id = _owner_local_state_value_identity(target_value_array)
    transfer_id = canonical_fingerprint(
        {
            "kind": "owner-local-graph-keyed-state-transfer",
            "migration": common_migration_id,
            "entry": source_entry.record_id,
            "source_structure": source_entry.structure_id,
            "target_structure": target_structure_id,
            "key_identity": key_identity_id,
            "route_identity": route_identity_id,
            "source_key_set": source_key_set_id,
            "target_key_set": target_key_set_id,
            "source_owner_map": source_owner_map_id,
            "target_owner_map": target_owner_map_id,
            "source_content": source_content_root,
            "target_content": target_content_root,
        }
    )
    return OwnerLocalGraphKeyedStateTransfer(
        evidence.evidence_id,
        evidence.group_id,
        rank,
        parts,
        evidence.target_directory_id,
        source_entry.entry_id,
        source_entry.record_id,
        source_entry.structure_id,
        source_entry.owner_id,
        source_entry.role,
        source_entry.revision_id,
        source_entry.semantics_id,
        target_structure_id,
        key_identity_id,
        route_identity_id,
        source_key_set_id,
        target_key_set_id,
        source_owner_map_id,
        target_owner_map_id,
        source_value_id,
        target_value_id,
        source_content_root,
        target_content_root,
        transfer_id,
        target_keys,
        target_value_array,
        source_content_root == target_content_root,
    )


def partition_owner_local_graph(
    assembly: MeshAssembly,
    plan: GraphPartitionPlan,
    execution_group: ExecutionGroup,
    /,
    *,
    axis_name: str = "owner_local_graph",
) -> OwnerLocalGraphPartitionEvidence:
    """Partition an exact periodic local view without gathering its graph or mesh.

    The result is an owner-label/evidence record. Geometry migration remains a
    separate accepted-state transaction and is never implied by label production.
    """

    import jax

    from ..._execution_runtime import ExecutionGroup
    from ...discretization._view_support import OwnerLocalCellGeometry
    from ...graph._distributed_partition import (
        DistributedWeightedCSRGraph,
        partition_graph_distributed,
    )
    from .._assembly import MeshAssembly

    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be the current ExecutionGroup.")
    if not isinstance(assembly, MeshAssembly):
        raise TypeError("assembly must be MeshAssembly.")
    if not isinstance(plan, GraphPartitionPlan):
        raise TypeError("plan must be GraphPartitionPlan.")
    if not isinstance(axis_name, str) or not axis_name.strip():
        raise ValueError("axis_name must be a non-empty string.")
    members = execution_group.spec.process_indices
    devices = execution_group.devices
    try:
        rank = members.index(jax.process_index())
    except ValueError as error:
        raise ValueError("The current process is outside the execution group.") from error
    if (
        not execution_group.is_member
        or tuple(device.process_index for device in devices) != members
        or not assembly.owner_local
        or assembly.local_rank != rank
        or len(assembly.parts) != 1
        or plan.part_count != len(members)
    ):
        raise ValueError(
            "Owner-local graph partition inputs do not match the current group."
        )
    view = assembly.parts[0].carrier
    if not isinstance(view, OwnerLocalCellGeometry):
        raise TypeError("Owner-local graph partition requires OwnerLocalCellGeometry.")
    if (
        view.owner_rank != rank
        or view.owner_directory_data.rank != rank
        or view.owner_directory_data.part_count != len(members)
        or view.periodic_topology_id is None
        or view.periodic_face_coverage_id is None
    ):
        raise ValueError(
            "Owner-local graph source lacks its exact periodic owner/facet proof."
        )
    view.require_owner_directory_current(
        execution_group,
        axis_name=f"{axis_name}_directory",
    )
    # No heterogeneous cell-work model is declared; balance one integer unit per owned cell.
    owned_cell_work_weights = np.ones(
        np.asarray(view.owned_cell_ids).shape, dtype=np.int64
    )
    graph = DistributedWeightedCSRGraph(
        view.cell_neighbor_offsets,
        view.cell_neighbor_ids,
        entity_ids=view.owned_cell_ids,
        owner_ranks=view.owned_cell_owner_ranks,
        neighbor_owner_ranks=view.cell_neighbor_owner_ranks,
        edge_weights=view.cell_neighbor_weights,
        vertex_weights=owned_cell_work_weights,
    )
    result = partition_graph_distributed(
        graph,
        plan,
        execution_group,
        axis_name=axis_name,
    )
    if (
        not np.array_equal(
            np.asarray(result.entity_ids, dtype=np.int64),
            np.asarray(view.owned_cell_ids, dtype=np.int64),
        )
        or np.asarray(result.owners).shape != np.asarray(view.owned_cell_ids).shape
        or result.plan_id != plan.plan_id
    ):
        raise ValueError("Distributed graph labels do not bind the local owner rows.")
    return OwnerLocalGraphPartitionEvidence(
        result,
        view.local_view_id,
        view.periodic_face_coverage_id,
        view.distribution_id,
    )


class _OwnedSimplexRows(NamedTuple):
    dimension: int
    arity: int
    owned_ids: np.ndarray
    owned_vertices: np.ndarray
    vertex_ids: np.ndarray
    vertex_points: np.ndarray
    entity_tables: list[dict[tuple[int, ...], int]]


def _admit_owned_simplex_rows(
    part_name: str,
    source_id: str,
    source_revision: str,
    coordinate_contract: Any,
    block_name: str,
    cell_kind: str,
    rows: OwnerLocalCellShardRows,
    /,
) -> _OwnedSimplexRows:
    """Validate the simplex rows and exact IDs for their owned subentities."""
    from ..._physical import SpatialCoordinateContract

    if (
        not isinstance(coordinate_contract, SpatialCoordinateContract)
        or any(
            not isinstance(value, str) or not value.strip()
            for value in (part_name, source_id, source_revision, block_name)
        )
        or cell_kind not in _OWNER_LOCAL_SHARD_SIMPLICES
        or not isinstance(rows, OwnerLocalCellShardRows)
    ):
        raise TypeError(
            "Owner-local shards need typed simplex rows and full source identities."
        )
    dimension = _OWNER_LOCAL_SHARD_SIMPLICES[cell_kind]
    arity = dimension + 1
    owned_ids = np.asarray(rows.cell_ids)
    owned_vertices = np.asarray(rows.cell_vertex_ids)
    vertex_ids = np.asarray(rows.vertex_ids)
    vertex_points = np.asarray(rows.vertex_coordinates)
    if (
        owned_ids.ndim != 1
        or owned_ids.dtype.kind not in "iu"
        or np.any(owned_ids < 0)
        or np.unique(owned_ids).size != owned_ids.size
        or owned_vertices.shape != (owned_ids.size, arity)
        or owned_vertices.dtype.kind not in "iu"
        or vertex_ids.ndim != 1
        or vertex_ids.dtype.kind not in "iu"
        or np.any(vertex_ids < 0)
        or np.unique(vertex_ids).size != vertex_ids.size
        or vertex_points.shape != (vertex_ids.size, dimension)
        or vertex_points.dtype != np.float64
        or not np.all(np.isfinite(vertex_points))
        or set(owned_vertices.reshape(-1).tolist()) != set(vertex_ids.tolist())
        or any(np.unique(row).size != arity for row in owned_vertices.astype(np.int64))
        or len(rows.entity_keys) != dimension - 1
        or len(rows.entity_ids) != dimension - 1
    ):
        raise ValueError("Owner-local shard rows are malformed.")
    owned_ids = owned_ids.astype(np.int64)
    owned_vertices = owned_vertices.astype(np.int64)
    vertex_ids = vertex_ids.astype(np.int64)
    entity_tables: list[dict[tuple[int, ...], int]] = []
    for degree, (keys_value, ids_value) in enumerate(
        zip(rows.entity_keys, rows.entity_ids, strict=True), start=1
    ):
        keys = np.asarray(keys_value)
        ids = np.asarray(ids_value)
        if (
            keys.ndim != 2
            or keys.shape[1] != degree + 1
            or keys.dtype.kind not in "iu"
            or ids.shape != (keys.shape[0],)
            or ids.dtype.kind not in "iu"
            or np.any(ids < 0)
            or np.unique(ids).size != ids.size
            or np.any(np.diff(keys, axis=1) <= 0)
        ):
            raise ValueError("Owner-local shard entity tables are malformed.")
        table = {
            tuple(int(value) for value in key): int(identifier)
            for key, identifier in zip(keys, ids, strict=True)
        }
        if len(table) != keys.shape[0] or any(
            key not in table for key in _shard_entity_keys(owned_vertices, degree)
        ):
            raise ValueError("Owner-local shard entity tables omit an owned-cell entity.")
        entity_tables.append(table)
    return _OwnedSimplexRows(
        dimension,
        arity,
        owned_ids,
        owned_vertices,
        vertex_ids,
        vertex_points,
        entity_tables,
    )


def _resolve_shard_facet_neighbors(
    owned_rows: _OwnedSimplexRows,
    rank: int,
    parts: int,
    execution_group: ExecutionGroup,
    axis: str,
    /,
) -> dict[int, dict[int, int]]:
    """Pair manifold facet rows at their hash owners before addressing halo cells."""
    dimension = owned_rows.dimension
    owned_ids = owned_rows.owned_ids
    owned_vertices = owned_rows.owned_vertices
    # Facet records route to a hash bucket by their smallest vertex ID; the
    # bucket pairs the (at most two) incident cells and answers each owner.
    facet_rows = np.asarray(
        [
            (*key, int(owned_ids[row]), rank)
            for row in range(owned_ids.size)
            for key in _shard_entity_keys(owned_vertices[row : row + 1], dimension - 1)
        ],
        dtype=np.int64,
    ).reshape((-1, dimension + 2))
    facet_buckets = _owner_directory_bucket(facet_rows[:, 0], parts)
    incoming_facets = _owner_exchange_message_banks(
        tuple(
            facet_rows[facet_buckets == destination]
            if destination != rank
            else np.zeros((0, dimension + 2), dtype=np.int64)
            for destination in range(parts)
        ),
        rank,
        execution_group,
        f"{axis}_facets",
    )
    incident: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for bank in (facet_rows[facet_buckets == rank], *incoming_facets.values()):
        for row in np.asarray(bank, dtype=np.int64).tolist():
            incident.setdefault(tuple(row[:dimension]), []).append(
                (int(row[dimension]), int(row[dimension + 1]))
            )
    local_error = (
        "ValueError: Owner-local shard facets are shared by more than two cells."
        if any(len(cells) > 2 for cells in incident.values())
        else None
    )
    _owner_group_fail_if_any(
        local_error, execution_group, f"{axis}_manifold", "shard facet manifold"
    )
    replies: list[list[tuple[int, ...]]] = [[] for _ in range(parts)]
    for key, cells in incident.items():
        for index, (cell, owner) in enumerate(cells):
            neighbor, neighbor_owner = cells[1 - index] if len(cells) == 2 else (-1, -1)
            replies[owner].append((cell, neighbor, neighbor_owner, *key))
    reply_banks = tuple(
        np.asarray(values, dtype=np.int64).reshape((-1, dimension + 3))
        for values in replies
    )
    incoming_replies = _owner_exchange_message_banks(
        tuple(
            bank if destination != rank else np.zeros((0, dimension + 3), np.int64)
            for destination, bank in enumerate(reply_banks)
        ),
        rank,
        execution_group,
        f"{axis}_facet_replies",
    )
    neighbors: dict[int, dict[int, int]] = {int(cell): {} for cell in owned_ids}
    boundary_facets: set[tuple[int, ...]] = set()
    for bank in (reply_banks[rank], *incoming_replies.values()):
        for row in np.asarray(bank, dtype=np.int64).tolist():
            cell, neighbor, neighbor_owner = (int(value) for value in row[:3])
            if neighbor < 0:
                boundary_facets.add(tuple(int(value) for value in row[3:]))
            else:
                neighbors[cell][neighbor] = neighbor_owner
    return neighbors


def _exchange_simplex_shard_halo(
    owned_rows: _OwnedSimplexRows,
    neighbors: dict[int, dict[int, int]],
    point_by_id: dict[int, np.ndarray],
    rank: int,
    parts: int,
    execution_group: ExecutionGroup,
    axis: str,
    /,
) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """Fetch halo cells from their owners and verify shared point and entity rows."""
    from itertools import combinations

    dimension = owned_rows.dimension
    arity = owned_rows.arity
    owned_ids = owned_rows.owned_ids
    owned_vertices = owned_rows.owned_vertices
    entity_tables = owned_rows.entity_tables
    # Halo rows (vertices, exact coordinate bits, and closure entity IDs) come
    # only from each halo cell's owner.
    halo_owner = {
        neighbor: owner
        for cell_neighbors in neighbors.values()
        for neighbor, owner in cell_neighbors.items()
        if owner != rank
    }
    request_banks = tuple(
        np.asarray(
            sorted(cell for cell, owner in halo_owner.items() if owner == destination),
            dtype=np.int64,
        ).reshape((-1, 1))
        if destination != rank
        else np.zeros((0, 1), dtype=np.int64)
        for destination in range(parts)
    )
    incoming_requests = _owner_exchange_message_banks(
        request_banks, rank, execution_group, f"{axis}_halo_requests"
    )
    entity_widths = tuple(
        len(tuple(combinations(range(arity), degree + 1)))
        for degree in range(1, dimension)
    )
    response_width = 1 + arity + arity * dimension + sum(entity_widths)
    owned_row_by_id = {int(cell): row for row, cell in enumerate(owned_ids)}
    local_error = None
    responses: list[np.ndarray] = [
        np.zeros((0, response_width), dtype=np.int64) for _ in range(parts)
    ]
    try:
        for requester, requested in incoming_requests.items():
            packed = []
            for cell in np.asarray(requested, dtype=np.int64)[:, 0].tolist():
                row = owned_row_by_id.get(int(cell))
                if row is None:
                    raise ValueError(
                        "A halo request names a cell this rank does not own."
                    )
                cell_vertices = owned_vertices[row]
                bits = np.stack([point_by_id[int(vertex)] for vertex in cell_vertices])
                entities = [
                    entity_tables[degree - 1][key]
                    for degree in range(1, dimension)
                    for key in _shard_entity_keys(cell_vertices[None, :], degree)
                ]
                packed.append(
                    np.concatenate(
                        (
                            np.asarray((int(cell),), dtype=np.int64),
                            cell_vertices,
                            bits.reshape(-1).view(np.int64),
                            np.asarray(entities, dtype=np.int64),
                        )
                    )
                )
            responses[int(requester)] = np.asarray(packed, dtype=np.int64).reshape(
                (-1, response_width)
            )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error, execution_group, f"{axis}_halo_rows", "shard halo rows"
    )
    incoming_halo = _owner_exchange_message_banks(
        tuple(responses), rank, execution_group, f"{axis}_halo_responses"
    )

    local_error = None
    try:
        cell_vertex_by_id = {
            int(cell): owned_vertices[row] for row, cell in enumerate(owned_ids)
        }
        cell_owner_by_id = {int(cell): rank for cell in owned_ids}
        for owner, bank in incoming_halo.items():
            for row in np.asarray(bank, dtype=np.int64):
                cell = int(row[0])
                if halo_owner.get(cell) != int(owner) or cell in cell_vertex_by_id:
                    raise ValueError("A halo response names an unrequested cell.")
                cell_vertices = row[1 : 1 + arity].astype(np.int64)
                bits = row[1 + arity : 1 + arity + arity * dimension]
                points = bits.view(np.float64).reshape((arity, dimension))
                for vertex, point in zip(cell_vertices.tolist(), points, strict=True):
                    previous = point_by_id.setdefault(int(vertex), point)
                    if not np.array_equal(previous, point):
                        raise ValueError("Halo vertex coordinates disagree with owners.")
                cursor = 1 + arity + arity * dimension
                for degree in range(1, dimension):
                    keys = _shard_entity_keys(cell_vertices[None, :], degree)
                    for key, identifier in zip(
                        keys, row[cursor : cursor + len(keys)].tolist(), strict=True
                    ):
                        previous_id = entity_tables[degree - 1].setdefault(
                            key, int(identifier)
                        )
                        if previous_id != int(identifier):
                            raise ValueError("Halo entity IDs disagree with owners.")
                    cursor += len(keys)
                cell_vertex_by_id[cell] = cell_vertices
                cell_owner_by_id[cell] = int(owner)
        if set(cell_vertex_by_id) != set(owned_row_by_id) | set(halo_owner):
            raise ValueError("Owner-local shard halo responses are incomplete.")
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error, execution_group, f"{axis}_halo_merge", "shard halo merge"
    )
    return cell_vertex_by_id, cell_owner_by_id


class _ResidentSimplexRows(NamedTuple):
    cell_ids: np.ndarray
    cell_owner_ranks: np.ndarray
    owned: np.ndarray
    resident_vertex_ids: np.ndarray
    vertex_row: dict[int, int]
    vertex_owner_ranks: np.ndarray
    coordinates: np.ndarray
    exact_coordinates: tuple[tuple[Fraction, ...], ...]
    local_cells: np.ndarray
    cell_measures: np.ndarray


def _compact_simplex_shard_residency(
    owned_rows: _OwnedSimplexRows,
    cell_vertex_by_id: dict[int, np.ndarray],
    cell_owner_by_id: dict[int, int],
    point_by_id: dict[int, np.ndarray],
    rank: int,
    execution_group: ExecutionGroup,
    axis: str,
    /,
) -> _ResidentSimplexRows:
    """Elect vertex owners, then build compact coordinate rows and simplex measures."""
    dimension = owned_rows.dimension
    arity = owned_rows.arity
    vertex_ids = owned_rows.vertex_ids
    cell_ids = np.asarray(sorted(cell_vertex_by_id), dtype=np.int64)
    cell_owner_ranks = np.asarray(
        [cell_owner_by_id[int(cell)] for cell in cell_ids], dtype=np.int32
    )
    owned = cell_owner_ranks == rank
    resident_vertex_ids = np.asarray(
        sorted(
            {int(vertex) for cell in cell_ids for vertex in cell_vertex_by_id[int(cell)]}
        ),
        dtype=np.int64,
    )
    vertex_row = {int(vertex): row for row, vertex in enumerate(resident_vertex_ids)}
    vertex_owner_ranks = _owner_group_minimum_owner_ranks(
        resident_vertex_ids,
        np.asarray(
            [(int(vertex), rank) for vertex in vertex_ids.tolist()], dtype=np.int64
        ).reshape((-1, 2)),
        rank,
        execution_group,
        f"{axis}_vertex_owners",
    ).astype(np.int32)
    coordinates = np.asarray(
        [point_by_id[int(vertex)] for vertex in resident_vertex_ids], dtype=np.float64
    ).reshape((-1, dimension))
    exact_coordinates = tuple(
        tuple(Fraction.from_float(float(value)) for value in point)
        for point in coordinates
    )
    local_cells = np.asarray(
        [
            [vertex_row[int(vertex)] for vertex in cell_vertex_by_id[int(cell)]]
            for cell in cell_ids
        ],
        dtype=np.int32,
    ).reshape((-1, arity))
    cell_measures = np.asarray(
        [_shard_simplex_measure(coordinates[row]) for row in local_cells],
        dtype=np.float64,
    )
    return _ResidentSimplexRows(
        cell_ids,
        cell_owner_ranks,
        owned,
        resident_vertex_ids,
        vertex_row,
        vertex_owner_ranks,
        coordinates,
        exact_coordinates,
        local_cells,
        cell_measures,
    )


class _SimplexShardAuthority(NamedTuple):
    topology_id: str
    map_id: str
    geometry_layout_id: str
    geometry_id: str
    source_mesh_id: str
    part_id: str
    element: FiniteElementSpec
    vertex_owned: np.ndarray
    bound_directory: ShardedOwnerDirectoryWitness
    part_authority: CompositionEntry
    accepted_composition: Composition


def _bind_simplex_shard_authority(
    part_name: str,
    source_id: str,
    source_revision: str,
    coordinate_contract: Any,
    block_name: str,
    cell_kind: str,
    owned_rows: _OwnedSimplexRows,
    resident: _ResidentSimplexRows,
    rank: int,
    execution_group: ExecutionGroup,
    axis: str,
    /,
) -> _SimplexShardAuthority:
    """Bind global topology and exact coordinates, then issue accepted local authority."""
    from ...discretization.fem._reference import lagrange_element
    from ...lifecycle import Composition, CompositionEntry
    from .._assembly import MeshPartManifest

    dimension = owned_rows.dimension
    owned_ids = owned_rows.owned_ids
    owned_vertices = owned_rows.owned_vertices
    entity_tables = owned_rows.entity_tables
    resident_vertex_ids = resident.resident_vertex_ids
    vertex_owner_ranks = resident.vertex_owner_ranks
    coordinates = resident.coordinates
    exact_coordinates = resident.exact_coordinates
    cell_ids = resident.cell_ids
    cell_owner_ranks = resident.cell_owner_ranks
    topology_id = _owner_local_multiset_identity(
        "owner-local-shard-topology",
        {"cell_kind": cell_kind, "block": block_name},
        tuple(
            (
                int(cell),
                (
                    tuple(int(value) for value in owned_vertices[row]),
                    tuple(
                        entity_tables[degree - 1][key]
                        for degree in range(1, dimension)
                        for key in _shard_entity_keys(
                            owned_vertices[row : row + 1], degree
                        )
                    ),
                ),
            )
            for row, cell in enumerate(owned_ids.tolist())
        ),
        source_id,
        source_revision,
        execution_group,
        f"{axis}_topology",
    )
    map_id = _owner_local_multiset_identity(
        "owner-local-shard-coordinate-map",
        {"topology": topology_id, "coordinate_contract": coordinate_contract.spatial_id},
        tuple(
            (
                int(vertex),
                tuple(int(bits) for bits in coordinates[row].view(np.uint64)),
            )
            for row, vertex in enumerate(resident_vertex_ids.tolist())
            if int(vertex_owner_ranks[row]) == rank
        ),
        source_id,
        source_revision,
        execution_group,
        f"{axis}_coordinate_map",
    )
    element = lagrange_element(cell_kind, 1)
    geometry_layout_id = canonical_fingerprint(
        {
            "kind": "owner-local-shard-geometry-layout",
            "topology": topology_id,
            "block": block_name,
            "element": element.element_id,
        }
    )
    geometry_id = canonical_fingerprint(
        {
            "kind": "owner-local-shard-geometry",
            "topology": topology_id,
            "coordinate_map": map_id,
            "layout": geometry_layout_id,
            "coordinate_contract": coordinate_contract.spatial_id,
        }
    )
    source_mesh_id = canonical_fingerprint(
        {
            "kind": "owner-local-shard-source-mesh",
            "topology": topology_id,
            "coordinate_map": map_id,
        }
    )
    part_id = canonical_fingerprint(
        {
            "kind": "owner-local-shard-part",
            "source": source_id,
            "revision": source_revision,
            "topology": topology_id,
            "geometry": geometry_id,
        }
    )
    coordinate_map = OwnerLocalCoordinateMap(
        source_id,
        source_revision,
        map_id,
        tuple(range(resident_vertex_ids.size)),
        exact_coordinates,
    )
    source_manifest = MeshPartManifest(
        part_name,
        part_id,
        coordinate_contract,
        dimension,
        dimension,
        source_topology_id=topology_id,
        source_geometry_id=geometry_id,
    )
    vertex_owned = vertex_owner_ranks == rank
    directory = ShardedOwnerDirectoryWitness(
        execution_group,
        rank,
        source_manifest.manifest_id,
        f"{part_name}/owner-directory",
        resident_vertex_ids,
        vertex_owner_ranks,
        vertex_owned,
        cell_ids,
        cell_owner_ranks,
        resident_vertex_ids,
        vertex_owner_ranks,
        source_map_id=map_id,
        source_context_id=None,
        axis_name=f"{axis}_directory",
    )
    source_entry = CompositionEntry(
        coordinate_map,
        entry_id=f"{part_name}/source",
        role="topology",
        owner_id="phydrax.meshing.distribution.owner_local_shard",
        structure_id=source_mesh_id,
        revision_id=source_revision,
        semantics_id=map_id,
    )
    directory_entry = directory.composition_entry()
    part_authority = CompositionEntry(
        coordinate_map,
        entry_id=f"{part_name}/part",
        role="topology",
        owner_id="phydrax.meshing.distribution.owner_local_shard",
        structure_id=topology_id,
        revision_id=part_id,
        semantics_id=geometry_id,
        dependencies=(
            source_entry.binding("structure"),
            source_entry.binding("revision"),
            source_entry.binding("semantics"),
            directory_entry.binding("structure"),
        ),
    )
    bound_directory = directory.bind_source_authority(
        part_authority.record_id,
        execution_group,
        axis_name=f"{axis}_directory_binding",
    )
    accepted_composition = Composition(
        (source_entry, bound_directory.composition_entry(), part_authority),
        boundary_id=part_id,
    )
    return _SimplexShardAuthority(
        topology_id,
        map_id,
        geometry_layout_id,
        geometry_id,
        source_mesh_id,
        part_id,
        element,
        vertex_owned,
        bound_directory,
        part_authority,
        accepted_composition,
    )


def _simplex_shard_graph_and_closure(
    owned_rows: _OwnedSimplexRows,
    resident: _ResidentSimplexRows,
    topology_id: str,
    cell_vertex_by_id: dict[int, np.ndarray],
    neighbors: dict[int, dict[int, int]],
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[int],
    list[int],
    dict[int, str],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
    dict[int, np.ndarray],
]:
    """Build the owned CSR graph and the canonical vertex closure of resident cells."""
    dimension, arity = owned_rows.dimension, owned_rows.arity
    owned_ids, entity_tables = owned_rows.owned_ids, owned_rows.entity_tables
    cell_ids, local_cells = resident.cell_ids, resident.local_cells
    resident_vertex_ids, vertex_row = resident.resident_vertex_ids, resident.vertex_row
    graph_ids = np.asarray(sorted(int(cell) for cell in owned_ids), dtype=np.int64)
    graph_offsets = np.zeros((graph_ids.size + 1,), dtype=np.int64)
    graph_neighbors: list[int] = []
    graph_neighbor_owners: list[int] = []
    for row, cell in enumerate(graph_ids.tolist()):
        for neighbor in sorted(neighbors[int(cell)]):
            graph_neighbors.append(neighbor)
            graph_neighbor_owners.append(neighbors[int(cell)][neighbor])
        graph_offsets[row + 1] = len(graph_neighbors)

    entity_set_ids = {
        degree: canonical_fingerprint(
            {
                "kind": "owner-local-shard-entity-set",
                "topology": topology_id,
                "dimension": degree,
            }
        )
        for degree in range(dimension + 1)
    }
    local_entity_ids: dict[int, np.ndarray] = {0: resident_vertex_ids.copy()}
    entity_vertex_offsets: dict[int, np.ndarray] = {
        0: np.arange(resident_vertex_ids.size + 1, dtype=np.int64)
    }
    entity_vertex_values: dict[int, np.ndarray] = {
        0: np.arange(resident_vertex_ids.size, dtype=np.int32)
    }
    for degree in range(1, dimension):
        closure = sorted(
            {
                key
                for cell in cell_ids.tolist()
                for key in _shard_entity_keys(cell_vertex_by_id[cell][None, :], degree)
            },
            key=lambda key, table=entity_tables[degree - 1]: table[key],
        )
        local_entity_ids[degree] = np.asarray(
            [entity_tables[degree - 1][key] for key in closure], dtype=np.int64
        )
        entity_vertex_offsets[degree] = np.arange(
            0, (degree + 1) * (len(closure) + 1), degree + 1, dtype=np.int64
        )
        entity_vertex_values[degree] = np.asarray(
            [vertex_row[vertex] for key in closure for vertex in key], dtype=np.int32
        )
    local_entity_ids[dimension] = cell_ids.copy()
    entity_vertex_offsets[dimension] = np.arange(
        0, arity * (cell_ids.size + 1), arity, dtype=np.int64
    )
    entity_vertex_values[dimension] = local_cells.reshape(-1).astype(np.int32)
    return (
        graph_ids,
        graph_offsets,
        graph_neighbors,
        graph_neighbor_owners,
        entity_set_ids,
        local_entity_ids,
        entity_vertex_offsets,
        entity_vertex_values,
    )


def _publish_simplex_shard(
    part_name: str,
    source_id: str,
    source_revision: str,
    coordinate_contract: Any,
    block_name: str,
    cell_kind: str,
    owned_rows: _OwnedSimplexRows,
    resident: _ResidentSimplexRows,
    authority: _SimplexShardAuthority,
    cell_vertex_by_id: dict[int, np.ndarray],
    neighbors: dict[int, dict[int, int]],
    rank: int,
    execution_group: ExecutionGroup,
    axis: str,
    /,
) -> MeshAssembly:
    """Publish exact graph/closure records with the accepted shard authority."""
    from ...discretization._view_support import OwnerLocalCellGeometry
    from .._assembly import MeshAssembly, MeshPartManifest

    dimension = owned_rows.dimension
    (
        cell_ids,
        cell_owner_ranks,
        owned,
        resident_vertex_ids,
        _,
        vertex_owner_ranks,
        coordinates,
        exact_coordinates,
        local_cells,
        cell_measures,
    ) = resident
    (
        topology_id,
        map_id,
        geometry_layout_id,
        geometry_id,
        source_mesh_id,
        part_id,
        element,
        vertex_owned,
        bound_directory,
        part_authority,
        accepted_composition,
    ) = authority
    (
        graph_ids,
        graph_offsets,
        graph_neighbors,
        graph_neighbor_owners,
        entity_set_ids,
        local_entity_ids,
        entity_vertex_offsets,
        entity_vertex_values,
    ) = _simplex_shard_graph_and_closure(
        owned_rows, resident, topology_id, cell_vertex_by_id, neighbors
    )
    cell_rows = np.arange(cell_ids.size, dtype=np.int64)
    blocks: tuple[dict[str, Any], ...] = ()
    if cell_ids.size:
        blocks = (
            {
                "name": block_name,
                "cell_kind": cell_kind,
                "cell_rows": cell_rows,
                "cell_ids": cell_ids,
                "vertices": local_cells,
                "vertex_valid": np.ones(local_cells.shape, dtype=np.bool_),
                "coordinate_routes": local_cells,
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
                "cell_vertex_shifts": None,
            },
        )
    record: dict[str, Any] = {
        "part_name": part_name,
        "part_id": part_id,
        "distribution_id": bound_directory.directory_id,
        "source_id": source_id,
        "source_revision": source_revision,
        "source_mesh_id": source_mesh_id,
        "source_topology_id": topology_id,
        "source_geometry_id": geometry_id,
        "source_map_id": map_id,
        "source_context_id": None,
        "geometry_layout_id": geometry_layout_id,
        "coordinate_contract_id": coordinate_contract.spatial_id,
        "coordinate_contract": coordinate_contract,
        "topological_dimension": dimension,
        "cell_rows": cell_rows,
        "cell_ids": cell_ids,
        "owned": owned,
        "cell_measures": cell_measures,
        "cell_owner_ranks": cell_owner_ranks,
        "owned_cell_ids": graph_ids,
        "owned_cell_owner_ranks": np.full(graph_ids.shape, rank, dtype=np.int32),
        "owned_cell_weights": np.ones(graph_ids.shape, dtype=np.int64),
        "cell_neighbor_offsets": graph_offsets,
        "cell_neighbor_ids": np.asarray(graph_neighbors, dtype=np.int64),
        "cell_neighbor_owner_ranks": np.asarray(graph_neighbor_owners, dtype=np.int32),
        "cell_neighbor_weights": np.ones((len(graph_neighbors),), dtype=np.int64),
        # An owned cell's closure and its exact face halo are resident.
        "support_cell_mask": owned.copy(),
        "vertex_rows": np.arange(resident_vertex_ids.size, dtype=np.int64),
        "vertex_ids": resident_vertex_ids,
        "vertex_coordinates": coordinates,
        "exact_vertex_coordinates": exact_coordinates if exact_coordinates else None,
        "coordinate_rows": np.arange(resident_vertex_ids.size, dtype=np.int64),
        "coordinates": coordinates.copy(),
        "exact_coordinates": exact_coordinates,
        "entity_set_ids": entity_set_ids,
        "local_entity_ids": local_entity_ids,
        "entity_vertex_offsets": entity_vertex_offsets,
        "entity_vertex_values": entity_vertex_values,
        "cell_key_offsets": np.arange(cell_ids.size + 1, dtype=np.int64),
        "cell_key_source_ids": cell_ids.copy(),
        "cell_key_relative_windings": np.empty((cell_ids.size, 0), dtype=np.int64),
        "vertex_source_ids": resident_vertex_ids.copy(),
        "source_point_ids": resident_vertex_ids.copy(),
        "source_owner_ranks": vertex_owner_ranks,
        "source_owned": vertex_owned,
        "vertex_owner_ranks": vertex_owner_ranks,
        "vertex_absolute_windings": np.empty(
            (resident_vertex_ids.size, 0), dtype=np.int64
        ),
        # The published shard is its own accepted candidate revision.
        "candidate_revision_id": canonical_fingerprint(
            {"kind": "owner-local-shard-candidate", "part": part_id}
        ),
        "certified_periodic_margin": None,
        "periodic_shell_certificate": None,
        "periodic_topology_id": None,
        "periodic_cell_ids": None,
        "vertex_representative_ids": None,
        "vertex_windings": None,
        "cell_windings": None,
        "periodic_lift_id": None,
        "periodic_lift_matrix": None,
        "coordinates_are_lifted": True,
        "blocks": blocks,
        "rank": rank,
        "serial_source_view": False,
        "part_authority": part_authority,
        "accepted_composition": accepted_composition,
        "owner_directory_witness": bound_directory,
    }
    local_error = None
    assembly: MeshAssembly | None = None
    try:
        view = OwnerLocalCellGeometry.from_owner_local_result(record)
        part = MeshPart(part_name, view, coordinate_contract=coordinate_contract)
        manifest = MeshPartManifest(
            part_name,
            part_id,
            coordinate_contract,
            dimension,
            dimension,
            source_topology_id=topology_id,
            source_geometry_id=geometry_id,
            distribution_id=bound_directory.directory_id,
        )
        assembly = MeshAssembly((part,), global_parts=(manifest,), local_rank=rank)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_with_reasons(local_error, execution_group, f"{axis}_publication")
    if assembly is None:
        raise RuntimeError("Owner-local shard publication returned no assembly.")
    return assembly


def prepare_owner_local_cell_shard(
    part_name: str,
    source_id: str,
    source_revision: str,
    coordinate_contract: Any,
    block_name: str,
    cell_kind: str,
    rows: OwnerLocalCellShardRows,
    execution_group: ExecutionGroup,
    /,
    *,
    axis_name: str = "owner_local_cell_shard",
) -> Any:
    """Publish one rank's owned simplices plus their exact face-neighbor halo.

    Each rank supplies only its owned rows. Face neighbors are resolved through
    hash-sharded facet records and their rows are requested from their owners;
    vertex owners are elected as the minimum incident-cell owner. No rank
    gathers the global mesh, and the returned rank-local ``MeshAssembly``
    carries a non-serial ``OwnerLocalCellGeometry`` with a bound owner
    directory, coordinate map, and accepted part authority.
    """
    import jax

    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    members = execution_group.spec.process_indices
    if not execution_group.is_member or jax.process_index() not in members:
        raise ValueError("Owner-local shards require a member of the execution group.")
    rank = members.index(jax.process_index())
    parts = len(members)
    axis = str(axis_name).strip()
    if not axis:
        raise ValueError("axis_name must be non-empty.")
    declaration = {
        "part_name": part_name,
        "source_id": source_id,
        "source_revision": source_revision,
        "coordinate_contract": getattr(coordinate_contract, "spatial_id", None),
        "block_name": block_name,
        "cell_kind": cell_kind,
    }
    local_error = None
    try:
        owned_rows = _admit_owned_simplex_rows(
            part_name,
            source_id,
            source_revision,
            coordinate_contract,
            block_name,
            cell_kind,
            rows,
        )
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(local_error, execution_group, f"{axis}_input", "shard input")
    differing = _owner_group_differing_declarations(
        declaration, execution_group, f"{axis}_declaration"
    )
    if differing:
        raise ValueError(
            "Owner-local shard declarations differ across owners: " + ", ".join(differing)
        )
    point_by_id = {
        int(identifier): owned_rows.vertex_points[row]
        for row, identifier in enumerate(owned_rows.vertex_ids)
    }
    neighbors = _resolve_shard_facet_neighbors(
        owned_rows, rank, parts, execution_group, axis
    )
    cell_vertex_by_id, cell_owner_by_id = _exchange_simplex_shard_halo(
        owned_rows, neighbors, point_by_id, rank, parts, execution_group, axis
    )
    resident = _compact_simplex_shard_residency(
        owned_rows,
        cell_vertex_by_id,
        cell_owner_by_id,
        point_by_id,
        rank,
        execution_group,
        axis,
    )
    authority = _bind_simplex_shard_authority(
        part_name,
        source_id,
        source_revision,
        coordinate_contract,
        block_name,
        cell_kind,
        owned_rows,
        resident,
        rank,
        execution_group,
        axis,
    )
    return _publish_simplex_shard(
        part_name,
        source_id,
        source_revision,
        coordinate_contract,
        block_name,
        cell_kind,
        owned_rows,
        resident,
        authority,
        cell_vertex_by_id,
        neighbors,
        rank,
        execution_group,
        axis,
    )
