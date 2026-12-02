#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Hash-sharded owner directories, witnesses, and restart repacking."""

from __future__ import annotations

import operator
from collections.abc import Sequence
from typing import Any, final, TYPE_CHECKING

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._execution_runtime import ExecutionGroup
from ..._fingerprint import canonical_array_hex_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...typing import checked
from ._collective_transport import (
    _owner_directory_bucket,
    _owner_exchange_message_banks,
    _owner_group_allgather,
    _owner_group_fail_if_any,
)


if TYPE_CHECKING:
    from ...lifecycle import (
        Composition,
        CompositionEntry,
        CompositionRebindReceipt,
    )


def _owner_group_minimum_owner_ranks(
    query_ids: ArrayLike,
    owner_candidates: ArrayLike,
    local_rank: int,
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> np.ndarray:
    """Elect the minimum incident-cell owner through hash-sharded ID records."""
    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    if isinstance(local_rank, (bool, np.bool_)) or not isinstance(
        local_rank, (int, np.integer)
    ):
        raise TypeError("local_rank must be an integer group slot.")
    rank = int(local_rank)
    parts = len(execution_group.spec.process_indices)
    query = np.asarray(query_ids)
    candidates = np.asarray(owner_candidates)
    local_error = None
    if (
        not isinstance(axis_name, str)
        or not axis_name.strip()
        or not 0 <= rank < parts
        or query.ndim != 1
        or query.dtype.kind not in "iu"
        or np.any(query < 0)
        or (
            query.dtype.kind == "u"
            and query.size
            and int(np.max(query)) > np.iinfo(np.int64).max
        )
        or np.unique(query).size != query.size
        or candidates.ndim != 2
        or candidates.shape[1] != 2
        or candidates.dtype.kind not in "iu"
        or np.any(candidates < 0)
        or (
            candidates.dtype.kind == "u"
            and candidates.size
            and int(np.max(candidates)) > np.iinfo(np.int64).max
        )
        or np.any(candidates[:, 1] >= parts)
    ):
        local_error = "Periodic owner-rank election inputs are malformed."
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        axis_name,
        "periodic owner-rank election input",
    )
    query = query.astype(np.int64, copy=False)
    candidates = candidates.astype(np.int64, copy=False)
    buckets = _owner_directory_bucket(candidates[:, 0], parts)
    local_candidates = candidates[buckets == rank]
    outgoing = tuple(
        candidates[(buckets == destination) & (destination != rank)].astype(
            np.int64, copy=False
        )
        if destination != rank
        else np.zeros((0, 2), dtype=np.int64)
        for destination in range(parts)
    )
    incoming = _owner_exchange_message_banks(
        outgoing, rank, execution_group, f"{axis_name}_candidates"
    )
    owner_by_id: dict[int, int] = {}
    local_error = None
    try:
        candidate_banks = (
            local_candidates,
            *(np.asarray(bank, dtype=np.int64) for bank in incoming.values()),
        )
        for bank in candidate_banks:
            if bank.ndim != 2 or bank.shape[1] != 2:
                raise ValueError(
                    "Periodic owner candidate bank has a malformed row layout."
                )
            for identifier_value, owner_value in bank.tolist():
                identifier, owner = int(identifier_value), int(owner_value)
                if identifier < 0 or not 0 <= owner < parts:
                    raise ValueError(
                        "Periodic owner candidate bank contains invalid labels."
                    )
                owner_by_id[identifier] = min(owner_by_id.get(identifier, owner), owner)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_reduce",
        "periodic owner-rank reduction",
    )
    shard_ids = np.asarray(sorted(owner_by_id), dtype=np.int64)
    shard_owners = np.asarray(
        [owner_by_id[int(identifier)] for identifier in shard_ids],
        dtype=np.int32,
    )
    return _owner_directory_lookup(
        query,
        shard_ids,
        shard_owners,
        rank,
        parts,
        execution_group,
        f"{axis_name}_lookup",
        "periodic vertex owner",
    )


def _sharded_owner_directory_id(
    directory_kind: str,
    source_manifest_id: str,
    group_id: str,
    part_count: int,
    shard_records: tuple[tuple[int, str, int, str], ...],
    /,
) -> str:
    if len(shard_records) != part_count or part_count <= 0:
        raise ValueError("Owner directory evidence must contain one record per rank.")
    if any(
        len(record) != 4
        or record[0] < 0
        or record[2] < 0
        or len(bytes.fromhex(record[1])) != 32
        or len(bytes.fromhex(record[3])) != 32
        for record in shard_records
    ) or sum(record[0] for record in shard_records) != sum(
        record[2] for record in shard_records
    ):
        raise ValueError("Owner directory shard evidence is malformed.")
    return canonical_fingerprint(
        {
            "kind": "sharded-owner-directory",
            "directory_kind": directory_kind,
            "source_manifest": source_manifest_id,
            "group": group_id,
            "part_count": part_count,
            "entity_count": sum(record[0] for record in shard_records),
            "owner_count": sum(record[2] for record in shard_records),
            "shards": [list(record) for record in shard_records],
        }
    )


def _build_sharded_owner_directory(
    local_owned_ids: ArrayLike,
    rank: int,
    part_count: int,
    execution_group: Any,
    axis_name: str,
    source_manifest_id: str,
    directory_kind: str,
    /,
    *,
    owner_evidence: tuple[str | None, str | None] | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    str,
    int,
    tuple[tuple[int, str, int, str], ...],
]:
    """Route owned IDs to stable hash shards; retain only this rank's bucket."""
    ids_raw = np.asarray(local_owned_ids)
    local_error = None
    try:
        if (
            ids_raw.ndim != 1
            or ids_raw.dtype.kind not in "iu"
            or np.any(ids_raw < 0)
            or (
                ids_raw.dtype.kind == "u"
                and ids_raw.size
                and int(np.max(ids_raw)) > np.iinfo(np.int64).max
            )
            or np.unique(ids_raw).size != ids_raw.size
            or not 0 <= rank < part_count
            or not source_manifest_id
            or not directory_kind
        ):
            raise ValueError(
                "Owned owner-directory IDs or source identity are malformed."
            )
    except Exception as error:
        local_error = str(error)
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "owner-directory input"
    )
    ids = ids_raw.astype(np.int64, copy=False)
    buckets = _owner_directory_bucket(ids, part_count)
    outgoing = []
    for destination in range(part_count):
        selected = (buckets == destination) & (destination != rank)
        values = np.empty((int(np.count_nonzero(selected)), 2), dtype=np.int64)
        values[:, 0] = ids[selected]
        values[:, 1] = rank
        outgoing.append(values)
    incoming = _owner_exchange_message_banks(
        tuple(outgoing), rank, execution_group, axis_name
    )
    local_bucket = buckets == rank
    shard_ids = [ids[local_bucket]]
    shard_owners = [np.full((int(np.count_nonzero(local_bucket)),), rank, dtype=np.int32)]
    local_error = None
    for sender, rows in incoming.items():
        if rows.ndim != 2 or rows.shape[1] != 2 or np.any(rows[:, 1] != sender):
            local_error = "Owner directory message has a mismatched sender rank."
            continue
        shard_ids.append(np.asarray(rows[:, 0], dtype=np.int64))
        shard_owners.append(np.asarray(rows[:, 1], dtype=np.int32))
    ids_shard = np.concatenate(shard_ids)
    owners_shard = np.concatenate(shard_owners)
    order = np.argsort(ids_shard, kind="stable")
    ids_shard, owners_shard = ids_shard[order], owners_shard[order]
    if np.unique(ids_shard).size != ids_shard.size:
        local_error = "The sharded owner directory contains a duplicate owned ID."
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "owner-directory duplicate"
    )
    if owner_evidence is not None and (
        len(owner_evidence) != 2
        or any(
            value is not None and (not isinstance(value, str) or not value.strip())
            for value in owner_evidence
        )
    ):
        local_error = "Owner directory local evidence identities are malformed."
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, "owner-directory evidence"
    )
    shard_digest = canonical_fingerprint(
        {
            "kind": directory_kind,
            "source_manifest": source_manifest_id,
            "rank": rank,
            "ids": ids_shard,
            "owners": owners_shard,
        }
    )
    owner_ids = np.sort(ids, kind="stable")
    owner_digest = canonical_fingerprint(
        {
            "kind": f"{directory_kind}-owner-bank",
            "source_manifest": source_manifest_id,
            "rank": rank,
            "ids": owner_ids,
            "owners": np.full((owner_ids.size,), rank, dtype=np.int32),
            "owner_evidence": owner_evidence,
        }
    )
    digest_bytes = np.frombuffer(bytes.fromhex(shard_digest), dtype=np.uint8)
    owner_digest_bytes = np.frombuffer(bytes.fromhex(owner_digest), dtype=np.uint8)
    local_record = np.concatenate(
        (
            np.asarray([ids_shard.size], dtype=np.int64).view(np.uint8),
            digest_bytes,
            np.asarray([owner_ids.size], dtype=np.int64).view(np.uint8),
            owner_digest_bytes,
        )
    )
    records = _owner_group_allgather(local_record, execution_group, axis_name)
    shard_counts = (
        np.asarray(records[:, :8], dtype=np.uint8).copy().view(np.int64).reshape(-1)
    )
    shard_digests = tuple(
        np.asarray(record[8:40], dtype=np.uint8).tobytes().hex() for record in records
    )
    owner_counts = (
        np.asarray(records[:, 40:48], dtype=np.uint8).copy().view(np.int64).reshape(-1)
    )
    owner_digests = tuple(
        np.asarray(record[48:80], dtype=np.uint8).tobytes().hex() for record in records
    )
    shard_records = tuple(
        (
            int(shard_counts[index]),
            shard_digests[index],
            int(owner_counts[index]),
            owner_digests[index],
        )
        for index in range(part_count)
    )
    directory_id = _sharded_owner_directory_id(
        directory_kind,
        source_manifest_id,
        execution_group.spec.group_id,
        part_count,
        shard_records,
    )
    return (
        ids_shard,
        owners_shard,
        directory_id,
        int(np.sum(shard_counts)),
        shard_records,
    )


def _owner_directory_lookup(
    query_ids: ArrayLike,
    shard_ids: np.ndarray,
    shard_owner_ranks: np.ndarray,
    local_rank: int,
    part_count: int,
    execution_group: Any,
    axis_name: str,
    directory_kind: str,
    /,
    *,
    expected_owner_ranks: ArrayLike | None = None,
) -> np.ndarray:
    """Lookup stable IDs through their hash-owner shards without an all-gather."""
    identifiers = np.asarray(query_ids)
    expected_owners = None
    local_error = None
    try:
        if (
            identifiers.ndim != 1
            or identifiers.dtype.kind not in "iu"
            or np.any(identifiers < 0)
            or (
                identifiers.dtype.kind == "u"
                and identifiers.size
                and int(np.max(identifiers)) > np.iinfo(np.int64).max
            )
            or not 0 <= local_rank < part_count
            or not directory_kind
        ):
            raise ValueError("Owner directory lookup IDs are malformed.")
        if expected_owner_ranks is not None:
            raw_expected_owners = np.asarray(expected_owner_ranks)
            if (
                raw_expected_owners.shape != identifiers.shape
                or raw_expected_owners.dtype.kind not in "iu"
                or np.any(raw_expected_owners < 0)
                or np.any(raw_expected_owners >= part_count)
            ):
                raise ValueError(
                    "Owner directory expected owner ranks do not match its local query bank."
                )
            expected_owners = raw_expected_owners.astype(np.int32, copy=False)
    except Exception as error:
        local_error = str(error)
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, f"{directory_kind} lookup input"
    )
    ids = identifiers.astype(np.int64, copy=False)
    buckets = _owner_directory_bucket(ids, part_count)
    outgoing_queries = []
    local_indices = np.flatnonzero(buckets == local_rank)
    local_owners = np.full((ids.size,), -1, dtype=np.int32)
    local_found = np.zeros((ids.size,), dtype=np.bool_)

    def locate(values: np.ndarray, /) -> tuple[np.ndarray, np.ndarray]:
        positions = np.searchsorted(shard_ids, values)
        found = (positions < shard_ids.size) & (
            shard_ids[np.minimum(positions, max(shard_ids.size - 1, 0))] == values
            if shard_ids.size
            else False
        )
        owners = np.full(values.shape, -1, dtype=np.int32)
        if shard_ids.size:
            owners[found] = shard_owner_ranks[positions[found]]
        return owners, np.asarray(found, dtype=np.bool_)

    if local_indices.size:
        owners, found = locate(ids[local_indices])
        local_owners[local_indices] = owners
        local_found[local_indices] = found
    for destination in range(part_count):
        selected = np.flatnonzero((buckets == destination) & (destination != local_rank))
        bank = np.empty((selected.size, 2), dtype=np.int64)
        bank[:, 0] = selected
        bank[:, 1] = ids[selected]
        outgoing_queries.append(bank)
    incoming_queries = _owner_exchange_message_banks(
        tuple(outgoing_queries), local_rank, execution_group, axis_name
    )
    outgoing_replies = [np.zeros((0, 3), dtype=np.int64) for _ in range(part_count)]
    for requester, bank in incoming_queries.items():
        owners, found = locate(np.asarray(bank[:, 1], dtype=np.int64))
        reply = np.empty((bank.shape[0], 3), dtype=np.int64)
        reply[:, 0] = np.asarray(bank[:, 0], dtype=np.int64)
        reply[:, 1] = owners
        reply[:, 2] = found.astype(np.int64)
        outgoing_replies[requester] = reply
    incoming_replies = _owner_exchange_message_banks(
        tuple(outgoing_replies), local_rank, execution_group, axis_name
    )
    received = local_found.copy()
    reply_errors: list[str] = []
    for owner, bank in incoming_replies.items():
        response = np.asarray(bank, dtype=np.int64)
        if response.ndim != 2 or response.shape[1] != 3:
            reply_errors.append(
                f"{directory_kind} lookup from owner {owner} has malformed reply rows."
            )
            continue
        rows = response[:, 0]
        in_range = (rows >= 0) & (rows < ids.size)
        if np.any(~in_range):
            reply_errors.append(
                f"{directory_kind} lookup from owner {owner} returned out-of-range rows."
            )
        valid_positions = np.flatnonzero(in_range)
        if not valid_positions.size:
            continue
        valid_rows = rows[valid_positions]
        unique_rows, row_counts = np.unique(valid_rows, return_counts=True)
        repeated_rows = np.isin(valid_rows, unique_rows[row_counts > 1])
        previously_received = received[valid_rows]
        duplicate_rows = repeated_rows | previously_received
        if np.any(duplicate_rows):
            reply_errors.append(
                f"{directory_kind} lookup from owner {owner} returned duplicate rows."
            )
        statuses = response[valid_positions, 2]
        owners = response[valid_positions, 1]
        valid_status = (statuses == 0) | (statuses == 1)
        valid_owner = ((statuses == 0) & (owners == -1)) | (
            (statuses == 1) & (owners >= 0) & (owners < part_count)
        )
        if np.any(~valid_status) or np.any(~valid_owner):
            reply_errors.append(
                f"{directory_kind} lookup from owner {owner} returned invalid status/owner rows."
            )
        accepted = ~duplicate_rows & valid_status & valid_owner
        found = accepted & (statuses == 1)
        local_owners[valid_rows[found]] = owners[found].astype(np.int32, copy=False)
        received[valid_rows[found]] = True
    missing_rows = np.flatnonzero(~received)
    if expected_owners is None:
        missing_ids: object = tuple(int(ids[row]) for row in missing_rows)
    else:
        missing_ids = tuple(
            (int(ids[row]), int(expected_owners[row])) for row in missing_rows
        )
    local_error_parts = reply_errors
    if missing_rows.size:
        missing_label = "IDs" if expected_owners is None else "(ID, declared owner) rows"
        local_error_parts.append(
            f"{directory_kind} lookup left missing {missing_label} {missing_ids!r} "
            f"on rank {local_rank}."
        )
    local_error = "; ".join(local_error_parts) if local_error_parts else None
    _owner_group_fail_if_any(
        local_error, execution_group, axis_name, f"{directory_kind} lookup result"
    )
    return local_owners


def _owner_directory_authority_id(
    directory_id: str, source_authority_id: str | None, /
) -> str:
    return canonical_fingerprint(
        {
            "kind": "sharded-owner-directory-authority",
            "directory": directory_id,
            "source_authority": source_authority_id,
        }
    )


def _require_directory_shard_rebinding(
    previous: ShardedOwnerDirectoryWitness,
    execution_group: ExecutionGroup,
    rank_: int,
    parts: int,
    manifest: str,
    entry_id: str,
    axis: str,
    /,
    *,
    source_map_id_value: str | None,
    source_context_id_value: str | None,
    authority_id_value: str | None,
    source_point_ids: ArrayLike,
    source_owner_ranks: ArrayLike,
    source_owned: ArrayLike,
    cell_ids: ArrayLike,
    cell_owner_ranks: ArrayLike,
    vertex_ids: ArrayLike,
    vertex_owner_ranks: ArrayLike,
) -> str:
    """Revalidate the exact local reuse operands and agree on the new authority ID."""
    local_error = None
    if type(previous) is not ShardedOwnerDirectoryWitness:
        local_error = "Authority rebinding requires a canonical owner witness."
    elif (
        previous.group_id != execution_group.spec.group_id
        or previous.rank != rank_
        or previous.part_count != parts
        or previous.source_manifest_id != manifest
        or previous.directory_entry_id != entry_id
        or previous.local_source_map_id != source_map_id_value
        or previous.local_source_context_id != source_context_id_value
        or (
            previous.source_authority_id is not None
            and previous.source_authority_id != authority_id_value
        )
    ):
        local_error = (
            "Authority rebinding changed the accepted group, shard, or source binding."
        )
    if local_error is None:
        try:
            previous._require_stored()
        except Exception as error:
            local_error = str(error)
    if local_error is None and (
        not np.array_equal(
            np.asarray(source_point_ids, dtype=np.int64),
            np.asarray(previous.local_source_point_ids, dtype=np.int64),
        )
        or not np.array_equal(
            np.asarray(source_owner_ranks, dtype=np.int32),
            np.asarray(previous.local_source_owner_ranks, dtype=np.int32),
        )
        or not np.array_equal(
            np.asarray(source_owned, dtype=np.bool_),
            np.asarray(previous.local_source_owned, dtype=np.bool_),
        )
        or not np.array_equal(
            np.asarray(cell_ids, dtype=np.int64),
            np.asarray(previous.local_cell_ids, dtype=np.int64),
        )
        or not np.array_equal(
            np.asarray(cell_owner_ranks, dtype=np.int32),
            np.asarray(previous.local_cell_owner_ranks, dtype=np.int32),
        )
        or not np.array_equal(
            np.asarray(vertex_ids, dtype=np.int64),
            np.asarray(previous.local_vertex_ids, dtype=np.int64),
        )
        or not np.array_equal(
            np.asarray(vertex_owner_ranks, dtype=np.int32),
            np.asarray(previous.local_vertex_owner_ranks, dtype=np.int32),
        )
    ):
        local_error = "Authority rebinding changed an accepted owner-local shard."
    _owner_group_fail_if_any(
        local_error, execution_group, axis, "owner-directory shard reuse"
    )
    authority_id = _owner_directory_authority_id(
        previous.directory_id, authority_id_value
    )
    authority_records = _owner_group_allgather(
        np.frombuffer(bytes.fromhex(authority_id), dtype=np.uint8),
        execution_group,
        axis,
    )
    local_error = (
        None
        if all(
            np.asarray(record, dtype=np.uint8).tobytes().hex() == authority_id
            for record in authority_records
        )
        else "Owner-directory ranks supplied different source authorities."
    )
    _owner_group_fail_if_any(
        local_error, execution_group, axis, "owner-directory authority identity"
    )
    return authority_id


def _admit_owner_directory_banks(
    source_point_ids: ArrayLike,
    source_owner_ranks: ArrayLike,
    source_owned: ArrayLike,
    cell_ids: ArrayLike,
    cell_owner_ranks: ArrayLike,
    vertex_ids: ArrayLike,
    vertex_owner_ranks: ArrayLike,
    rank_: int,
    parts: int,
    execution_group: ExecutionGroup,
    axis: str,
    /,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Admit source point, cell and vertex ID/owner rows on every rank."""
    local_error = None

    def normalize_bank(
        name: str, identifiers: ArrayLike, owners: ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        raw_ids = np.asarray(identifiers)
        raw_owners = np.asarray(owners)
        if (
            raw_ids.ndim != 1
            or raw_ids.dtype.kind not in "iu"
            or raw_owners.shape != raw_ids.shape
            or raw_owners.dtype.kind not in "iu"
            or np.any(raw_ids < 0)
            or (
                raw_ids.dtype.kind == "u"
                and raw_ids.size
                and int(np.max(raw_ids)) > np.iinfo(np.int64).max
            )
            or np.any(raw_owners < 0)
            or np.any(raw_owners >= parts)
            or np.unique(raw_ids).size != raw_ids.size
        ):
            raise ValueError(f"{name} IDs/owners are malformed or duplicated.")
        return (
            raw_ids.astype(np.int64, copy=False),
            raw_owners.astype(np.int32, copy=False),
        )

    try:
        source_ids, source_owners = normalize_bank(
            "Source point", source_point_ids, source_owner_ranks
        )
        source_owned = np.asarray(source_owned)
        if (
            source_owned.shape != source_ids.shape
            or source_owned.dtype != np.bool_
            or not np.array_equal(source_owned, source_owners == rank_)
        ):
            raise ValueError("Source point ownership flags disagree with rank.")
        cells, cell_owners = normalize_bank("Cell", cell_ids, cell_owner_ranks)
        vertices, vertex_owners = normalize_bank("Vertex", vertex_ids, vertex_owner_ranks)
    except Exception as error:
        local_error = str(error)
        source_ids = np.zeros((0,), dtype=np.int64)
        source_owners = np.zeros((0,), dtype=np.int32)
        source_owned = np.zeros((0,), dtype=np.bool_)
        cells = np.zeros((0,), dtype=np.int64)
        cell_owners = np.zeros((0,), dtype=np.int32)
        vertices = np.zeros((0,), dtype=np.int64)
        vertex_owners = np.zeros((0,), dtype=np.int32)
    _owner_group_fail_if_any(
        local_error, execution_group, axis, "owner directory local input"
    )
    if local_error is not None:
        raise ValueError(local_error)
    return (
        source_ids,
        source_owners,
        source_owned,
        cells,
        cell_owners,
        vertices,
        vertex_owners,
    )


_OwnerDirectoryShard = tuple[
    np.ndarray, np.ndarray, str, int, tuple[tuple[int, str, int, str], ...]
]


def _build_verified_owner_shards(
    source_ids: np.ndarray,
    source_owners: np.ndarray,
    source_owned: np.ndarray,
    cells: np.ndarray,
    cell_owners: np.ndarray,
    vertices: np.ndarray,
    vertex_owners: np.ndarray,
    rank_: int,
    parts: int,
    execution_group: ExecutionGroup,
    axis: str,
    manifest: str,
    entry_id: str,
    source_map_id_value: str | None,
    source_context_id_value: str | None,
    /,
) -> tuple[_OwnerDirectoryShard, _OwnerDirectoryShard, _OwnerDirectoryShard]:
    """Build each namespace shard and prove that resident IDs resolve to their owners."""
    manifest_record = np.frombuffer(
        bytes.fromhex(
            canonical_fingerprint(
                {
                    "source_manifest": manifest,
                    "directory_entry": entry_id,
                    "group": execution_group.spec.group_id,
                    "parts": parts,
                }
            )
        ),
        dtype=np.uint8,
    )
    manifest_records = _owner_group_allgather(manifest_record, execution_group, axis)
    if np.any(manifest_records != manifest_records[0]):
        raise ValueError("Owner ranks supplied different source/directory identities.")

    source_shard = _build_sharded_owner_directory(
        source_ids[source_owned],
        rank_,
        parts,
        execution_group,
        axis,
        manifest,
        "source-points",
        owner_evidence=(source_map_id_value, source_context_id_value),
    )
    cell_shard = _build_sharded_owner_directory(
        cells[cell_owners == rank_],
        rank_,
        parts,
        execution_group,
        axis,
        manifest,
        "mesh-cells",
    )
    vertex_shard = _build_sharded_owner_directory(
        vertices[vertex_owners == rank_],
        rank_,
        parts,
        execution_group,
        axis,
        manifest,
        "mesh-vertices",
    )
    for kind, local_ids, local_owners, directory_ids, directory_owners in (
        (
            "source-points",
            source_ids,
            source_owners,
            source_shard[0],
            source_shard[1],
        ),
        (
            "mesh-cells",
            cells,
            cell_owners,
            cell_shard[0],
            cell_shard[1],
        ),
        (
            "mesh-vertices",
            vertices,
            vertex_owners,
            vertex_shard[0],
            vertex_shard[1],
        ),
    ):
        resolved = _owner_directory_lookup(
            local_ids,
            directory_ids,
            directory_owners,
            rank_,
            parts,
            execution_group,
            axis,
            kind,
            expected_owner_ranks=(local_owners if kind == "mesh-vertices" else None),
        )
        local_error = (
            None
            if np.array_equal(resolved, local_owners)
            else f"{kind} owner ranks disagree with the sharded directory."
        )
        _owner_group_fail_if_any(
            local_error, execution_group, axis, f"{kind} owner lookup"
        )
    return source_shard, cell_shard, vertex_shard


@final
class ShardedOwnerDirectoryWitness(StrictModule, NonTrainableState):
    """Hash-sharded owner directories for one accepted local mesh result.

    Each rank stores only its local input/halo IDs and the hash buckets assigned
    to it. Global directory identity is a digest of the per-rank bucket digests;
    no rank retains a complete global cell/source/vertex owner table.
    """

    source_manifest_id: str = eqx.field(static=True)
    directory_entry_id: str = eqx.field(static=True)
    source_authority_id: str | None = eqx.field(static=True)
    local_source_map_id: str | None = eqx.field(static=True)
    local_source_context_id: str | None = eqx.field(static=True)
    group_id: str = eqx.field(static=True)
    rank: int = eqx.field(static=True)
    part_count: int = eqx.field(static=True)
    source_directory_ids: Array
    source_directory_owner_ranks: Array
    cell_directory_ids: Array
    cell_directory_owner_ranks: Array
    vertex_directory_ids: Array
    vertex_directory_owner_ranks: Array
    local_source_point_ids: Array
    local_source_owner_ranks: Array
    local_source_owned: Array
    local_cell_ids: Array
    local_cell_owner_ranks: Array
    local_vertex_ids: Array
    local_vertex_owner_ranks: Array
    source_shard_records: tuple[tuple[int, str, int, str], ...] = eqx.field(static=True)
    cell_shard_records: tuple[tuple[int, str, int, str], ...] = eqx.field(static=True)
    vertex_shard_records: tuple[tuple[int, str, int, str], ...] = eqx.field(static=True)
    source_directory_id: str = eqx.field(static=True)
    cell_directory_id: str = eqx.field(static=True)
    vertex_directory_id: str = eqx.field(static=True)
    directory_id: str = eqx.field(static=True)
    authority_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        execution_group: ExecutionGroup,
        rank: int,
        source_manifest_id: str,
        directory_entry_id: str,
        source_point_ids: ArrayLike,
        source_owner_ranks: ArrayLike,
        source_owned: ArrayLike,
        cell_ids: ArrayLike,
        cell_owner_ranks: ArrayLike,
        vertex_ids: ArrayLike,
        vertex_owner_ranks: ArrayLike,
        /,
        *,
        source_authority_id: str | None = None,
        source_map_id: str | None = None,
        source_context_id: str | None = None,
        axis_name: str = "mesh_owner_directory",
        _validated_shards: ShardedOwnerDirectoryWitness | None = None,
    ) -> None:
        import jax

        members = execution_group.spec.process_indices
        devices = execution_group.devices
        if (
            len(devices) != len(members)
            or tuple(device.process_index for device in devices) != members
            or not execution_group.is_member
        ):
            raise ValueError(
                "Owner directories require one registered group device per process."
            )
        if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)):
            raise TypeError("rank must be an integer excluding bool.")
        rank_ = int(rank)
        parts = len(members)
        if (
            not 0 <= rank_ < parts
            or members[rank_] != jax.process_index()
            or not isinstance(source_manifest_id, str)
            or not source_manifest_id.strip()
            or not isinstance(directory_entry_id, str)
            or not directory_entry_id.strip()
            or not isinstance(axis_name, str)
            or not axis_name.strip()
            or source_authority_id is not None
            and (
                not isinstance(source_authority_id, str)
                or not source_authority_id.strip()
            )
            or source_map_id is not None
            and (not isinstance(source_map_id, str) or not source_map_id.strip())
            or source_context_id is not None
            and (not isinstance(source_context_id, str) or not source_context_id.strip())
        ):
            raise ValueError("Owner directory group or source identity is invalid.")
        manifest = source_manifest_id.strip()
        entry_id = directory_entry_id.strip()
        authority_id_value = (
            None if source_authority_id is None else source_authority_id.strip()
        )
        source_map_id_value = None if source_map_id is None else source_map_id.strip()
        source_context_id_value = (
            None if source_context_id is None else source_context_id.strip()
        )
        axis = axis_name.strip()
        if _validated_shards is not None:
            previous = _validated_shards
            authority_id = _require_directory_shard_rebinding(
                previous,
                execution_group,
                rank_,
                parts,
                manifest,
                entry_id,
                axis,
                source_map_id_value=source_map_id_value,
                source_context_id_value=source_context_id_value,
                authority_id_value=authority_id_value,
                source_point_ids=source_point_ids,
                source_owner_ranks=source_owner_ranks,
                source_owned=source_owned,
                cell_ids=cell_ids,
                cell_owner_ranks=cell_owner_ranks,
                vertex_ids=vertex_ids,
                vertex_owner_ranks=vertex_owner_ranks,
            )
            self.source_manifest_id = previous.source_manifest_id
            self.directory_entry_id = previous.directory_entry_id
            self.source_authority_id = authority_id_value
            self.local_source_map_id = previous.local_source_map_id
            self.local_source_context_id = previous.local_source_context_id
            self.group_id = previous.group_id
            self.rank = previous.rank
            self.part_count = previous.part_count
            self.source_directory_ids = previous.source_directory_ids
            self.source_directory_owner_ranks = previous.source_directory_owner_ranks
            self.cell_directory_ids = previous.cell_directory_ids
            self.cell_directory_owner_ranks = previous.cell_directory_owner_ranks
            self.vertex_directory_ids = previous.vertex_directory_ids
            self.vertex_directory_owner_ranks = previous.vertex_directory_owner_ranks
            self.local_source_point_ids = previous.local_source_point_ids
            self.local_source_owner_ranks = previous.local_source_owner_ranks
            self.local_source_owned = previous.local_source_owned
            self.local_cell_ids = previous.local_cell_ids
            self.local_cell_owner_ranks = previous.local_cell_owner_ranks
            self.local_vertex_ids = previous.local_vertex_ids
            self.local_vertex_owner_ranks = previous.local_vertex_owner_ranks
            self.source_shard_records = previous.source_shard_records
            self.cell_shard_records = previous.cell_shard_records
            self.vertex_shard_records = previous.vertex_shard_records
            self.source_directory_id = previous.source_directory_id
            self.cell_directory_id = previous.cell_directory_id
            self.vertex_directory_id = previous.vertex_directory_id
            self.directory_id = previous.directory_id
            self.authority_id = authority_id
            return
        (
            source_ids,
            source_owners,
            source_owned,
            cells,
            cell_owners,
            vertices,
            vertex_owners,
        ) = _admit_owner_directory_banks(
            source_point_ids,
            source_owner_ranks,
            source_owned,
            cell_ids,
            cell_owner_ranks,
            vertex_ids,
            vertex_owner_ranks,
            rank_,
            parts,
            execution_group,
            axis,
        )
        source_shard, cell_shard, vertex_shard = _build_verified_owner_shards(
            source_ids,
            source_owners,
            source_owned,
            cells,
            cell_owners,
            vertices,
            vertex_owners,
            rank_,
            parts,
            execution_group,
            axis,
            manifest,
            entry_id,
            source_map_id_value,
            source_context_id_value,
        )
        (
            source_directory_ids,
            source_directory_owners,
            source_directory_id,
            _,
            source_shard_records,
        ) = source_shard
        (
            cell_directory_ids,
            cell_directory_owners,
            cell_directory_id,
            _,
            cell_shard_records,
        ) = cell_shard
        (
            vertex_directory_ids,
            vertex_directory_owners,
            vertex_directory_id,
            _,
            vertex_shard_records,
        ) = vertex_shard

        directory_id = canonical_fingerprint(
            {
                "kind": "sharded-mesh-owner-directory",
                "source_manifest": manifest,
                "group": execution_group.spec.group_id,
                "part_count": parts,
                "source": source_directory_id,
                "cells": cell_directory_id,
                "vertices": vertex_directory_id,
            }
        )
        authority_id = _owner_directory_authority_id(directory_id, authority_id_value)
        self.source_manifest_id = manifest
        self.directory_entry_id = entry_id
        self.source_authority_id = authority_id_value
        self.local_source_map_id = source_map_id_value
        self.local_source_context_id = source_context_id_value
        self.group_id = execution_group.spec.group_id
        self.rank = rank_
        self.part_count = parts
        self.source_directory_ids = jnp.asarray(source_directory_ids, dtype=jnp.int64)
        self.source_directory_owner_ranks = jnp.asarray(
            source_directory_owners, dtype=jnp.int32
        )
        self.cell_directory_ids = jnp.asarray(cell_directory_ids, dtype=jnp.int64)
        self.cell_directory_owner_ranks = jnp.asarray(
            cell_directory_owners, dtype=jnp.int32
        )
        self.vertex_directory_ids = jnp.asarray(vertex_directory_ids, dtype=jnp.int64)
        self.vertex_directory_owner_ranks = jnp.asarray(
            vertex_directory_owners, dtype=jnp.int32
        )
        self.local_source_point_ids = jnp.asarray(source_ids, dtype=jnp.int64)
        self.local_source_owner_ranks = jnp.asarray(source_owners, dtype=jnp.int32)
        self.local_source_owned = jnp.asarray(source_owned, dtype=jnp.bool_)
        self.local_cell_ids = jnp.asarray(cells, dtype=jnp.int64)
        self.local_cell_owner_ranks = jnp.asarray(cell_owners, dtype=jnp.int32)
        self.local_vertex_ids = jnp.asarray(vertices, dtype=jnp.int64)
        self.local_vertex_owner_ranks = jnp.asarray(vertex_owners, dtype=jnp.int32)
        self.source_directory_id = source_directory_id
        self.cell_directory_id = cell_directory_id
        self.vertex_directory_id = vertex_directory_id
        self.source_shard_records = source_shard_records
        self.cell_shard_records = cell_shard_records
        self.vertex_shard_records = vertex_shard_records
        self.directory_id = directory_id
        self.authority_id = authority_id

    @classmethod
    def from_stored_fields(
        cls,
        value: ShardedOwnerDirectoryWitness,
        execution_group: ExecutionGroup,
        /,
        *,
        axis_name: str = "mesh_owner_directory",
    ) -> ShardedOwnerDirectoryWitness:
        import jax

        if not isinstance(execution_group, ExecutionGroup):
            raise TypeError("execution_group must be the current ExecutionGroup.")
        if not isinstance(axis_name, str) or not axis_name.strip():
            raise ValueError("axis_name must be a non-empty string.")
        members = execution_group.spec.process_indices
        devices = execution_group.devices
        local_error = None
        if not isinstance(value, cls):
            local_error = "Stored owner-directory value has the wrong type."
        else:
            try:
                value._require_stored()
            except Exception as error:
                local_error = str(error)
            if local_error is None and (
                len(devices) != len(members)
                or tuple(device.process_index for device in devices) != members
                or not execution_group.is_member
                or value.part_count != len(members)
                or value.group_id != execution_group.spec.group_id
                or value.rank < 0
                or value.rank >= len(members)
                or members[value.rank] != jax.process_index()
            ):
                local_error = (
                    "Stored owner-directory shard does not match the current group rank."
                )
        _owner_group_fail_if_any(
            local_error, execution_group, axis_name, "stored owner-directory input"
        )
        if not isinstance(value, cls):
            raise TypeError("Stored owner-directory value has the wrong type.")

        rank = value.rank
        parts = value.part_count
        directory_specs = (
            (
                "source-points",
                np.asarray(value.local_source_point_ids, dtype=np.int64)[
                    np.asarray(value.local_source_owned, dtype=np.bool_)
                ],
                value.local_source_point_ids,
                value.local_source_owner_ranks,
                value.source_directory_ids,
                value.source_directory_owner_ranks,
                value.source_directory_id,
                value.source_shard_records,
                (value.local_source_map_id, value.local_source_context_id),
            ),
            (
                "mesh-cells",
                np.asarray(value.local_cell_ids, dtype=np.int64)[
                    np.asarray(value.local_cell_owner_ranks, dtype=np.int32) == rank
                ],
                value.local_cell_ids,
                value.local_cell_owner_ranks,
                value.cell_directory_ids,
                value.cell_directory_owner_ranks,
                value.cell_directory_id,
                value.cell_shard_records,
                None,
            ),
            (
                "mesh-vertices",
                np.asarray(value.local_vertex_ids, dtype=np.int64)[
                    np.asarray(value.local_vertex_owner_ranks, dtype=np.int32) == rank
                ],
                value.local_vertex_ids,
                value.local_vertex_owner_ranks,
                value.vertex_directory_ids,
                value.vertex_directory_owner_ranks,
                value.vertex_directory_id,
                value.vertex_shard_records,
                None,
            ),
        )
        for (
            kind,
            local_owned_ids,
            local_ids,
            local_owners,
            stored_shard_ids,
            stored_shard_owners,
            stored_directory_id,
            stored_shard_records,
            owner_evidence,
        ) in directory_specs:
            rebuilt = _build_sharded_owner_directory(
                local_owned_ids,
                rank,
                parts,
                execution_group,
                axis_name,
                value.source_manifest_id,
                kind,
                owner_evidence=owner_evidence,
            )
            rebuilt_ids, rebuilt_owners, rebuilt_id, rebuilt_count, rebuilt_records = (
                rebuilt
            )
            local_error = None
            if (
                not np.array_equal(
                    rebuilt_ids, np.asarray(stored_shard_ids, dtype=np.int64)
                )
                or not np.array_equal(
                    rebuilt_owners, np.asarray(stored_shard_owners, dtype=np.int32)
                )
                or rebuilt_id != stored_directory_id
                or rebuilt_count != sum(record[0] for record in stored_shard_records)
                or rebuilt_records != stored_shard_records
            ):
                local_error = (
                    f"Restored {kind} owner shards differ from collective evidence."
                )
            _owner_group_fail_if_any(
                local_error,
                execution_group,
                axis_name,
                f"restored {kind} directory",
            )
            resolved_owners = _owner_directory_lookup(
                local_ids,
                rebuilt_ids,
                rebuilt_owners,
                rank,
                parts,
                execution_group,
                axis_name,
                kind,
                expected_owner_ranks=(local_owners if kind == "mesh-vertices" else None),
            )
            local_error = (
                None
                if np.array_equal(
                    resolved_owners, np.asarray(local_owners, dtype=np.int32)
                )
                else f"Restored {kind} owner ranks differ from the collective directory."
            )
            _owner_group_fail_if_any(
                local_error,
                execution_group,
                axis_name,
                f"restored {kind} owner lookup",
            )
        return value

    def require_collective_current(
        self,
        execution_group: Any,
        /,
        *,
        axis_name: str = "mesh_owner_directory",
    ) -> None:
        """Rebuild and compare all owner shards against the live collective bank."""
        self.from_stored_fields(self, execution_group, axis_name=axis_name)

    def _require_stored(self, /) -> None:
        if (
            not self.source_manifest_id
            or not self.directory_entry_id
            or not self.group_id
            or self.part_count <= 0
            or not 0 <= self.rank < self.part_count
            or self.source_authority_id is not None
            and (
                not isinstance(self.source_authority_id, str)
                or not self.source_authority_id
            )
            or self.local_source_map_id is not None
            and (
                not isinstance(self.local_source_map_id, str)
                or not self.local_source_map_id
            )
            or self.local_source_context_id is not None
            and (
                not isinstance(self.local_source_context_id, str)
                or not self.local_source_context_id
            )
        ):
            raise ValueError("Stored sharded owner-directory identity is malformed.")

        directory_specs = (
            (
                "source-points",
                self.source_directory_ids,
                self.source_directory_owner_ranks,
                self.source_directory_id,
                self.source_shard_records,
                self.local_source_point_ids,
                self.local_source_owner_ranks,
                self.local_source_owned,
                (self.local_source_map_id, self.local_source_context_id),
            ),
            (
                "mesh-cells",
                self.cell_directory_ids,
                self.cell_directory_owner_ranks,
                self.cell_directory_id,
                self.cell_shard_records,
                self.local_cell_ids,
                self.local_cell_owner_ranks,
                None,
                None,
            ),
            (
                "mesh-vertices",
                self.vertex_directory_ids,
                self.vertex_directory_owner_ranks,
                self.vertex_directory_id,
                self.vertex_shard_records,
                self.local_vertex_ids,
                self.local_vertex_owner_ranks,
                None,
                None,
            ),
        )
        for (
            kind,
            shard_ids_value,
            shard_owners_value,
            stored_directory_id,
            shard_records,
            local_ids_value,
            local_owners_value,
            local_owned_value,
            owner_evidence,
        ) in directory_specs:
            shard_ids = np.asarray(shard_ids_value)
            shard_owners = np.asarray(shard_owners_value)
            local_ids = np.asarray(local_ids_value)
            local_owners = np.asarray(local_owners_value)
            if (
                len(shard_records) != self.part_count
                or shard_ids.ndim != 1
                or shard_ids.dtype.kind not in "iu"
                or shard_owners.shape != shard_ids.shape
                or local_ids.ndim != 1
                or local_ids.dtype.kind not in "iu"
                or local_owners.shape != local_ids.shape
                or np.any(shard_ids < 0)
                or np.any(local_ids < 0)
                or np.any(shard_owners < 0)
                or np.any(shard_owners >= self.part_count)
                or np.any(local_owners < 0)
                or np.any(local_owners >= self.part_count)
                or np.unique(shard_ids).size != shard_ids.size
                or np.unique(local_ids).size != local_ids.size
                or np.any(shard_ids[1:] <= shard_ids[:-1])
                or np.any(
                    _owner_directory_bucket(shard_ids, self.part_count) != self.rank
                )
            ):
                raise ValueError("Stored sharded owner-directory arrays are malformed.")
            if local_owned_value is None:
                local_owned = local_owners == self.rank
            else:
                local_owned = np.asarray(local_owned_value)
                if (
                    local_owned.shape != local_ids.shape
                    or local_owned.dtype.kind != "b"
                    or np.any(local_owned != (local_owners == self.rank))
                ):
                    raise ValueError("Stored source ownership mask is inconsistent.")
            record = shard_records[self.rank]
            if len(record) != 4:
                raise ValueError("Stored owner-directory shard record is malformed.")
            bucket_count, bucket_digest, owner_count, owner_digest = record
            actual_bucket_digest = canonical_fingerprint(
                {
                    "kind": kind,
                    "source_manifest": self.source_manifest_id,
                    "rank": self.rank,
                    "ids": shard_ids,
                    "owners": shard_owners,
                }
            )
            owned_ids = np.sort(local_ids[local_owned], kind="stable")
            actual_owner_digest = canonical_fingerprint(
                {
                    "kind": f"{kind}-owner-bank",
                    "source_manifest": self.source_manifest_id,
                    "rank": self.rank,
                    "ids": owned_ids,
                    "owners": np.full((owned_ids.size,), self.rank, dtype=np.int32),
                    "owner_evidence": owner_evidence,
                }
            )
            if (
                bucket_count != shard_ids.size
                or bucket_digest != actual_bucket_digest
                or owner_count != owned_ids.size
                or owner_digest != actual_owner_digest
                or _sharded_owner_directory_id(
                    kind,
                    self.source_manifest_id,
                    self.group_id,
                    self.part_count,
                    shard_records,
                )
                != stored_directory_id
            ):
                raise ValueError("Stored sharded owner-directory evidence is stale.")

        expected_directory_id = canonical_fingerprint(
            {
                "kind": "sharded-mesh-owner-directory",
                "source_manifest": self.source_manifest_id,
                "group": self.group_id,
                "part_count": self.part_count,
                "source": self.source_directory_id,
                "cells": self.cell_directory_id,
                "vertices": self.vertex_directory_id,
            }
        )
        expected_authority_id = canonical_fingerprint(
            {
                "kind": "sharded-owner-directory-authority",
                "directory": expected_directory_id,
                "source_authority": self.source_authority_id,
            }
        )
        if (
            self.directory_id != expected_directory_id
            or self.authority_id != expected_authority_id
        ):
            raise ValueError("Stored sharded owner-directory identity is stale.")

    def bind_source_authority(
        self,
        source_authority_id: str,
        execution_group: ExecutionGroup,
        /,
        *,
        axis_name: str = "owner_directory_authority_binding",
    ) -> ShardedOwnerDirectoryWitness:
        identifier = str(source_authority_id).strip()
        return ShardedOwnerDirectoryWitness(
            execution_group,
            self.rank,
            self.source_manifest_id,
            self.directory_entry_id,
            self.local_source_point_ids,
            self.local_source_owner_ranks,
            self.local_source_owned,
            self.local_cell_ids,
            self.local_cell_owner_ranks,
            self.local_vertex_ids,
            self.local_vertex_owner_ranks,
            source_authority_id=identifier,
            source_map_id=self.local_source_map_id,
            source_context_id=self.local_source_context_id,
            axis_name=axis_name,
            _validated_shards=self,
        )

    def composition_entry(self, /) -> CompositionEntry:
        from ...lifecycle import CompositionEntry

        return CompositionEntry(
            self,
            entry_id=self.directory_entry_id,
            role="topology",
            owner_id="phydrax.meshing.distribution",
            structure_id=self.directory_id,
            revision_id=self.directory_id,
            semantics_id=self.source_manifest_id,
        )

    def _local_owner_ranks(
        self, identifiers: ArrayLike, directory_kind: str, /
    ) -> np.ndarray:
        match directory_kind:
            case "source-points":
                bank_ids, bank_owners = (
                    np.asarray(self.local_source_point_ids, dtype=np.int64),
                    np.asarray(self.local_source_owner_ranks, dtype=np.int32),
                )
            case "mesh-cells":
                bank_ids, bank_owners = (
                    np.asarray(self.local_cell_ids, dtype=np.int64),
                    np.asarray(self.local_cell_owner_ranks, dtype=np.int32),
                )
            case "mesh-vertices":
                bank_ids, bank_owners = (
                    np.asarray(self.local_vertex_ids, dtype=np.int64),
                    np.asarray(self.local_vertex_owner_ranks, dtype=np.int32),
                )
            case _:
                raise ValueError("Unknown local owner directory kind.")
        values = np.asarray(identifiers)
        if values.ndim != 1 or values.dtype.kind not in "iu" or np.any(values < 0):
            raise ValueError("Owner directory lookup IDs must be a nonnegative vector.")
        lookup = {
            int(identifier): int(owner)
            for identifier, owner in zip(bank_ids, bank_owners, strict=True)
        }
        try:
            return np.asarray(
                [lookup[int(identifier)] for identifier in values],
                dtype=np.int32,
            )
        except KeyError as error:
            raise ValueError(
                "Owner lookup ID is outside this rank's local source/mesh shard."
            ) from error

    def owner_ranks_for_ids(
        self, identifiers: ArrayLike, /, *, directory_kind: str = "source-points"
    ) -> np.ndarray:
        """Resolve IDs already present in this rank's validated local shard."""
        return self._local_owner_ranks(identifiers, directory_kind)

    def require_local_sources(
        self,
        source_authority_id: str,
        rank: int,
        point_ids: ArrayLike,
        owner_ranks: ArrayLike,
        owned: ArrayLike,
        /,
        *,
        point_windings: ArrayLike | None = None,
    ) -> None:
        identifiers = np.asarray(point_ids)
        owners = np.asarray(owner_ranks)
        owned_mask = np.asarray(owned)
        rank_ = operator.index(rank)
        if (
            self.source_authority_id is None
            or source_authority_id != self.source_authority_id
            or rank_ != self.rank
            or identifiers.ndim != 1
            or identifiers.dtype.kind not in "iu"
            or owners.shape != identifiers.shape
            or owners.dtype.kind not in "iu"
            or owned_mask.shape != identifiers.shape
            or owned_mask.dtype != np.bool_
            or not np.array_equal(owned_mask, owners == rank_)
        ):
            raise ValueError(
                "Local source rows do not match their accepted authority/rank."
            )
        expected_owners = self._local_owner_ranks(identifiers, "source-points")
        if not np.array_equal(expected_owners, owners):
            raise ValueError(
                "Local source rows disagree with the sharded owner directory."
            )
        if point_windings is None:
            if not np.array_equal(
                identifiers, np.asarray(self.local_source_point_ids, dtype=np.int64)
            ) or not np.array_equal(
                owners, np.asarray(self.local_source_owner_ranks, dtype=np.int32)
            ):
                raise ValueError("Local source bank differs from its prepared shard.")
            return
        windings = np.asarray(point_windings)
        if (
            windings.ndim != 2
            or windings.shape[0] != identifiers.size
            or windings.dtype.kind not in "iu"
            or len(
                {
                    (
                        int(identifier),
                        *(int(value) for value in winding),
                    )
                    for identifier, winding in zip(identifiers, windings, strict=True)
                }
            )
            != identifiers.size
        ):
            raise ValueError("Periodic source image rows need unique ID/winding keys.")

    def require_local_view(
        self,
        part_authority: CompositionEntry,
        accepted_composition: Composition,
        acceptance_receipt: CompositionRebindReceipt | None,
        part_id: str,
        source_mesh_id: str,
        source_topology_id: str,
        source_geometry_id: str,
        source_map_id: str | None,
        rank: int,
        cell_ids: ArrayLike,
        cell_owner_ranks: ArrayLike,
        owned: ArrayLike,
        vertex_ids: ArrayLike,
        vertex_owner_ranks: ArrayLike,
    ) -> None:
        from ...lifecycle import Composition, CompositionEntry, CompositionRebindReceipt

        rank_ = operator.index(rank)
        if (
            not isinstance(part_authority, CompositionEntry)
            or not isinstance(accepted_composition, Composition)
            or rank_ != self.rank
            or self.source_authority_id is None
            or part_authority.record_id != self.source_authority_id
            or accepted_composition.entry(part_authority.entry_id).record_id
            != part_authority.record_id
            or part_authority.revision_id != part_id
            or part_authority.structure_id != source_topology_id
            or part_authority.semantics_id != source_geometry_id
            or source_map_id != self.local_source_map_id
        ):
            raise ValueError(
                "Owner-local view does not match its accepted part authority."
            )
        if acceptance_receipt is not None:
            if not isinstance(acceptance_receipt, CompositionRebindReceipt) or (
                not acceptance_receipt.published
                or not acceptance_receipt.boundary_accepted
                or acceptance_receipt.composition.composition_id
                != accepted_composition.composition_id
            ):
                raise ValueError(
                    "Owner-local view is not at an accepted composition boundary."
                )
        directory_entry = accepted_composition.entry(self.directory_entry_id)
        if (
            not isinstance(directory_entry.value, ShardedOwnerDirectoryWitness)
            or directory_entry.value.directory_id != self.directory_id
            or directory_entry.structure_id != self.directory_id
            or directory_entry.value.authority_id != self.authority_id
            or not any(
                dependency.entry_id == self.directory_entry_id
                and dependency.facet == "structure"
                and dependency.bound_id == self.directory_id
                for dependency in part_authority.dependencies
            )
        ):
            raise ValueError(
                "Accepted part authority does not bind this owner directory."
            )
        if not any(
            dependency.facet == "structure"
            and accepted_composition.entry(dependency.entry_id).structure_id
            == source_mesh_id
            for dependency in part_authority.dependencies
        ):
            raise ValueError("Accepted part authority does not bind the source artifact.")
        cells = np.asarray(cell_ids, dtype=np.int64)
        cell_owners = np.asarray(cell_owner_ranks, dtype=np.int32)
        owned_mask = np.asarray(owned, dtype=np.bool_)
        vertices = np.asarray(vertex_ids, dtype=np.int64)
        vertex_owners = np.asarray(vertex_owner_ranks, dtype=np.int32)
        if (
            cells.ndim != 1
            or cell_owners.shape != cells.shape
            or owned_mask.shape != cells.shape
            or not np.array_equal(owned_mask, cell_owners == rank_)
            or not np.array_equal(cells, np.asarray(self.local_cell_ids))
            or not np.array_equal(cell_owners, np.asarray(self.local_cell_owner_ranks))
            or vertices.ndim != 1
            or vertex_owners.shape != vertices.shape
            or not np.array_equal(vertices, np.asarray(self.local_vertex_ids))
            or not np.array_equal(
                vertex_owners, np.asarray(self.local_vertex_owner_ranks)
            )
        ):
            raise ValueError(
                "Local cell/vertex ownership differs from the sharded directory."
            )


@final
class ShardedOwnerDirectoryData(StrictModule, NonTrainableState):
    """Scientific hash-sharded owner banks, without a lifecycle binding."""

    source_manifest_id: str = eqx.field(static=True)
    group_id: str = eqx.field(static=True)
    rank: int = eqx.field(static=True)
    part_count: int = eqx.field(static=True)
    source_directory_ids: Array
    source_directory_owner_ranks: Array
    cell_directory_ids: Array
    cell_directory_owner_ranks: Array
    vertex_directory_ids: Array
    vertex_directory_owner_ranks: Array
    source_shard_records: tuple[tuple[int, str, int, str], ...] = eqx.field(static=True)
    cell_shard_records: tuple[tuple[int, str, int, str], ...] = eqx.field(static=True)
    vertex_shard_records: tuple[tuple[int, str, int, str], ...] = eqx.field(static=True)
    source_directory_id: str = eqx.field(static=True)
    cell_directory_id: str = eqx.field(static=True)
    vertex_directory_id: str = eqx.field(static=True)

    def __init__(
        self,
        source_manifest_id: str,
        group_id: str,
        rank: int,
        part_count: int,
        source_directory_ids: ArrayLike,
        source_directory_owner_ranks: ArrayLike,
        cell_directory_ids: ArrayLike,
        cell_directory_owner_ranks: ArrayLike,
        vertex_directory_ids: ArrayLike,
        vertex_directory_owner_ranks: ArrayLike,
        source_shard_records: tuple[tuple[int, str, int, str], ...],
        cell_shard_records: tuple[tuple[int, str, int, str], ...],
        vertex_shard_records: tuple[tuple[int, str, int, str], ...],
        source_directory_id: str,
        cell_directory_id: str,
        vertex_directory_id: str,
        /,
    ) -> None:
        if (
            not isinstance(source_manifest_id, str)
            or not source_manifest_id
            or not isinstance(group_id, str)
            or not group_id
            or isinstance(rank, (bool, np.bool_))
            or not isinstance(rank, (int, np.integer))
            or isinstance(part_count, (bool, np.bool_))
            or not isinstance(part_count, (int, np.integer))
            or int(part_count) <= 0
            or not 0 <= int(rank) < int(part_count)
        ):
            raise ValueError(
                "Owner-directory data has invalid source/group/rank identity."
            )
        self.source_manifest_id = source_manifest_id
        self.group_id = group_id
        self.rank = int(rank)
        self.part_count = int(part_count)
        self.source_directory_ids = jnp.asarray(source_directory_ids, dtype=jnp.int64)
        self.source_directory_owner_ranks = jnp.asarray(
            source_directory_owner_ranks, dtype=jnp.int32
        )
        self.cell_directory_ids = jnp.asarray(cell_directory_ids, dtype=jnp.int64)
        self.cell_directory_owner_ranks = jnp.asarray(
            cell_directory_owner_ranks, dtype=jnp.int32
        )
        self.vertex_directory_ids = jnp.asarray(vertex_directory_ids, dtype=jnp.int64)
        self.vertex_directory_owner_ranks = jnp.asarray(
            vertex_directory_owner_ranks, dtype=jnp.int32
        )
        self.source_shard_records = tuple(source_shard_records)
        self.cell_shard_records = tuple(cell_shard_records)
        self.vertex_shard_records = tuple(vertex_shard_records)
        self.source_directory_id = source_directory_id
        self.cell_directory_id = cell_directory_id
        self.vertex_directory_id = vertex_directory_id
        self._require_stored()

    @classmethod
    def from_witness(
        cls, witness: ShardedOwnerDirectoryWitness, /
    ) -> ShardedOwnerDirectoryData:
        """Copy only scientific owner banks from a boundary witness."""
        if not isinstance(witness, ShardedOwnerDirectoryWitness):
            raise TypeError("witness must be ShardedOwnerDirectoryWitness.")
        witness._require_stored()
        return cls(
            witness.source_manifest_id,
            witness.group_id,
            witness.rank,
            witness.part_count,
            witness.source_directory_ids,
            witness.source_directory_owner_ranks,
            witness.cell_directory_ids,
            witness.cell_directory_owner_ranks,
            witness.vertex_directory_ids,
            witness.vertex_directory_owner_ranks,
            witness.source_shard_records,
            witness.cell_shard_records,
            witness.vertex_shard_records,
            witness.source_directory_id,
            witness.cell_directory_id,
            witness.vertex_directory_id,
        )

    def _validate_local_row_shapes(
        self,
        rank: int,
        distribution_id: str,
        source_map_id: str | None,
        source_context_id: str | None,
        source_point_ids: ArrayLike,
        source_owner_ranks: ArrayLike,
        source_owned: ArrayLike,
        cell_ids: ArrayLike,
        cell_owner_ranks: ArrayLike,
        owned: ArrayLike,
        vertex_ids: ArrayLike,
        vertex_owner_ranks: ArrayLike,
        /,
    ) -> None:
        if isinstance(rank, (bool, np.bool_)):
            raise TypeError("rank must be an integer excluding bool.")
        rank_ = operator.index(rank)
        expected_directory_id = canonical_fingerprint(
            {
                "kind": "sharded-mesh-owner-directory",
                "source_manifest": self.source_manifest_id,
                "group": self.group_id,
                "part_count": self.part_count,
                "source": self.source_directory_id,
                "cells": self.cell_directory_id,
                "vertices": self.vertex_directory_id,
            }
        )
        if rank_ != self.rank or distribution_id != expected_directory_id:
            raise ValueError("Local owner rows do not bind this directory identity.")
        source_ids = np.asarray(source_point_ids)
        source_owners = np.asarray(source_owner_ranks)
        source_mask = np.asarray(source_owned)
        cells = np.asarray(cell_ids)
        cell_owners = np.asarray(cell_owner_ranks)
        owned_mask = np.asarray(owned)
        vertices = np.asarray(vertex_ids)
        vertex_owners = np.asarray(vertex_owner_ranks)
        if (
            source_ids.ndim != 1
            or source_ids.dtype.kind not in "iu"
            or source_owners.shape != source_ids.shape
            or source_owners.dtype.kind not in "iu"
            or source_mask.shape != source_ids.shape
            or source_mask.dtype != np.bool_
            or not np.array_equal(source_mask, source_owners == rank_)
            or cells.ndim != 1
            or cells.dtype.kind not in "iu"
            or cell_owners.shape != cells.shape
            or cell_owners.dtype.kind not in "iu"
            or owned_mask.shape != cells.shape
            or owned_mask.dtype != np.bool_
            or not np.array_equal(owned_mask, cell_owners == rank_)
            or vertices.ndim != 1
            or vertices.dtype.kind not in "iu"
            or vertex_owners.shape != vertices.shape
            or vertex_owners.dtype.kind not in "iu"
            or source_map_id is not None
            and (not isinstance(source_map_id, str) or not source_map_id)
            or source_context_id is not None
            and (not isinstance(source_context_id, str) or not source_context_id)
        ):
            raise ValueError(
                "Local owner-directory rows or source-map identity are malformed."
            )

    def require_collective_current(
        self,
        execution_group: ExecutionGroup,
        rank: int,
        source_point_ids: ArrayLike,
        source_owner_ranks: ArrayLike,
        source_owned: ArrayLike,
        cell_ids: ArrayLike,
        cell_owner_ranks: ArrayLike,
        owned: ArrayLike,
        vertex_ids: ArrayLike,
        vertex_owner_ranks: ArrayLike,
        /,
        *,
        distribution_id: str,
        source_map_id: str | None,
        source_context_id: str | None,
        axis_name: str = "mesh_owner_directory",
    ) -> None:
        """Rebuild current owner shards without retaining their lifecycle issuer."""
        import jax

        if not isinstance(execution_group, ExecutionGroup):
            raise TypeError("execution_group must be the current ExecutionGroup.")
        if not isinstance(axis_name, str) or not axis_name.strip():
            raise ValueError("axis_name must be a non-empty string.")
        local_error = None
        try:
            self._require_stored()
            self._validate_local_row_shapes(
                rank,
                distribution_id,
                source_map_id,
                source_context_id,
                source_point_ids,
                source_owner_ranks,
                source_owned,
                cell_ids,
                cell_owner_ranks,
                owned,
                vertex_ids,
                vertex_owner_ranks,
            )
            members = execution_group.spec.process_indices
            devices = execution_group.devices
            if (
                len(devices) != len(members)
                or tuple(device.process_index for device in devices) != members
                or not execution_group.is_member
                or len(members) != self.part_count
                or execution_group.spec.group_id != self.group_id
                or self.rank != operator.index(rank)
                or self.rank < 0
                or members[self.rank] != jax.process_index()
            ):
                raise ValueError(
                    "Stored owner-directory data differs from the current group."
                )
        except Exception as error:
            local_error = str(error)
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            axis_name,
            "stored owner-directory data",
        )
        source_ids = np.asarray(source_point_ids, dtype=np.int64)
        source_owners = np.asarray(source_owner_ranks, dtype=np.int32)
        source_mask = np.asarray(source_owned, dtype=np.bool_)
        cells = np.asarray(cell_ids, dtype=np.int64)
        cell_owners = np.asarray(cell_owner_ranks, dtype=np.int32)
        owned_mask = np.asarray(owned, dtype=np.bool_)
        vertices = np.asarray(vertex_ids, dtype=np.int64)
        vertex_owners = np.asarray(vertex_owner_ranks, dtype=np.int32)
        directory_specs = (
            (
                "source-points",
                source_ids[source_mask],
                source_ids,
                source_owners,
                self.source_directory_ids,
                self.source_directory_owner_ranks,
                self.source_directory_id,
                self.source_shard_records,
                (source_map_id, source_context_id),
            ),
            (
                "mesh-cells",
                cells[owned_mask],
                cells,
                cell_owners,
                self.cell_directory_ids,
                self.cell_directory_owner_ranks,
                self.cell_directory_id,
                self.cell_shard_records,
                None,
            ),
            (
                "mesh-vertices",
                vertices[vertex_owners == self.rank],
                vertices,
                vertex_owners,
                self.vertex_directory_ids,
                self.vertex_directory_owner_ranks,
                self.vertex_directory_id,
                self.vertex_shard_records,
                None,
            ),
        )
        for (
            kind,
            local_owned_ids,
            local_ids,
            local_owners,
            stored_ids,
            stored_owners,
            stored_directory_id,
            stored_records,
            owner_evidence,
        ) in directory_specs:
            (
                rebuilt_ids,
                rebuilt_owners,
                rebuilt_directory_id,
                rebuilt_count,
                rebuilt_records,
            ) = _build_sharded_owner_directory(
                local_owned_ids,
                self.rank,
                self.part_count,
                execution_group,
                axis_name,
                self.source_manifest_id,
                kind,
                owner_evidence=owner_evidence,
            )
            local_error = None
            differences = [
                name
                for name, differs in (
                    (
                        "shard ids",
                        not np.array_equal(
                            rebuilt_ids, np.asarray(stored_ids, dtype=np.int64)
                        ),
                    ),
                    (
                        "shard owners",
                        not np.array_equal(
                            rebuilt_owners, np.asarray(stored_owners, dtype=np.int32)
                        ),
                    ),
                    ("directory id", rebuilt_directory_id != stored_directory_id),
                    (
                        "count",
                        rebuilt_count != sum(record[0] for record in stored_records),
                    ),
                    ("shard records", rebuilt_records != stored_records),
                )
                if differs
            ]
            if differences:
                local_error = (
                    f"Restored {kind} owner shards differ from collective evidence "
                    f"at {axis_name} "
                    f"({', '.join(differences)}; {np.asarray(local_owned_ids).size} "
                    f"local owned rows, {rebuilt_count} rebuilt vs "
                    f"{sum(record[0] for record in stored_records)} stored)."
                )
            _owner_group_fail_if_any(
                local_error,
                execution_group,
                axis_name,
                f"restored {kind} directory",
            )
            resolved_owners = _owner_directory_lookup(
                local_ids,
                rebuilt_ids,
                rebuilt_owners,
                self.rank,
                self.part_count,
                execution_group,
                axis_name,
                kind,
                expected_owner_ranks=(local_owners if kind == "mesh-vertices" else None),
            )
            local_error = (
                None
                if np.array_equal(
                    resolved_owners, np.asarray(local_owners, dtype=np.int32)
                )
                else f"Restored {kind} owner ranks differ from the collective directory."
            )
            _owner_group_fail_if_any(
                local_error,
                execution_group,
                axis_name,
                f"restored {kind} owner lookup",
            )

    def _require_stored(self, /) -> None:
        if (
            not self.source_manifest_id
            or not self.group_id
            or self.part_count <= 0
            or not 0 <= self.rank < self.part_count
        ):
            raise ValueError("Stored owner-directory data identity is malformed.")
        for (
            kind,
            ids_value,
            owners_value,
            directory_id,
            records,
        ) in (
            (
                "source-points",
                self.source_directory_ids,
                self.source_directory_owner_ranks,
                self.source_directory_id,
                self.source_shard_records,
            ),
            (
                "mesh-cells",
                self.cell_directory_ids,
                self.cell_directory_owner_ranks,
                self.cell_directory_id,
                self.cell_shard_records,
            ),
            (
                "mesh-vertices",
                self.vertex_directory_ids,
                self.vertex_directory_owner_ranks,
                self.vertex_directory_id,
                self.vertex_shard_records,
            ),
        ):
            ids = np.asarray(ids_value)
            owners = np.asarray(owners_value)
            if (
                ids.ndim != 1
                or ids.dtype.kind not in "iu"
                or owners.shape != ids.shape
                or owners.dtype.kind not in "iu"
                or np.any(ids < 0)
                or np.any(owners < 0)
                or np.any(owners >= self.part_count)
                or np.unique(ids).size != ids.size
                or np.any(ids[1:] <= ids[:-1])
                or np.any(_owner_directory_bucket(ids, self.part_count) != self.rank)
                or len(records) != self.part_count
                or any(
                    len(record) != 4
                    or record[0] < 0
                    or not isinstance(record[1], str)
                    or not record[1]
                    or record[2] < 0
                    or not isinstance(record[3], str)
                    or not record[3]
                    for record in records
                )
                or records[self.rank][0] != ids.size
                or records[self.rank][1]
                != canonical_fingerprint(
                    {
                        "kind": kind,
                        "source_manifest": self.source_manifest_id,
                        "rank": self.rank,
                        "ids": ids,
                        "owners": owners,
                    }
                )
                or _sharded_owner_directory_id(
                    kind,
                    self.source_manifest_id,
                    self.group_id,
                    self.part_count,
                    records,
                )
                != directory_id
            ):
                raise ValueError("Stored owner-directory shard data is malformed.")
        if (
            not self.source_directory_id
            or not self.cell_directory_id
            or not self.vertex_directory_id
        ):
            raise ValueError("Stored owner-directory component identity is malformed.")


def _stored_owner_directory_banks(
    stored_shards: Sequence[ShardedOwnerDirectoryData],
    execution_group: ExecutionGroup,
    axis_name: str,
    /,
) -> tuple[str, int, tuple[np.ndarray, ...]]:
    local_error = None
    expected_ids: tuple[np.ndarray, ...] = ()
    source_manifest_id = ""
    old_part_count = 0
    try:
        shards = tuple(stored_shards)
        if not shards or any(
            not isinstance(shard, ShardedOwnerDirectoryData) for shard in shards
        ):
            raise TypeError(
                "stored_shards must contain ShardedOwnerDirectoryData records."
            )
        first = shards[0]
        source_manifest_id = first.source_manifest_id
        old_group_id = first.group_id
        old_part_count = first.part_count
        if (
            len(shards) != old_part_count
            or not source_manifest_id
            or not old_group_id
            or len({shard.rank for shard in shards}) != old_part_count
            or tuple(sorted(shard.rank for shard in shards))
            != tuple(range(old_part_count))
            or any(
                shard.source_manifest_id != source_manifest_id
                or shard.group_id != old_group_id
                or shard.part_count != old_part_count
                or shard.source_directory_id != first.source_directory_id
                or shard.cell_directory_id != first.cell_directory_id
                or shard.vertex_directory_id != first.vertex_directory_id
                or shard.source_shard_records != first.source_shard_records
                or shard.cell_shard_records != first.cell_shard_records
                or shard.vertex_shard_records != first.vertex_shard_records
                for shard in shards
            )
        ):
            raise ValueError(
                "Saved owner-directory shards do not form one complete placement."
            )
        for shard in shards:
            shard._require_stored()
        component_ids = (
            tuple(
                np.asarray(shard.source_directory_ids, dtype=np.int64) for shard in shards
            ),
            tuple(
                np.asarray(shard.cell_directory_ids, dtype=np.int64) for shard in shards
            ),
            tuple(
                np.asarray(shard.vertex_directory_ids, dtype=np.int64) for shard in shards
            ),
        )
        component_owners = (
            tuple(
                np.asarray(shard.source_directory_owner_ranks, dtype=np.int32)
                for shard in shards
            ),
            tuple(
                np.asarray(shard.cell_directory_owner_ranks, dtype=np.int32)
                for shard in shards
            ),
            tuple(
                np.asarray(shard.vertex_directory_owner_ranks, dtype=np.int32)
                for shard in shards
            ),
        )
        global_ids: list[np.ndarray] = []
        for name, ids_by_rank, owners_by_rank in zip(
            ("source", "cells", "vertices"),
            component_ids,
            component_owners,
            strict=True,
        ):
            ids = np.concatenate(ids_by_rank)
            owners = np.concatenate(owners_by_rank)
            if (
                ids.ndim != 1
                or owners.shape != ids.shape
                or np.any(ids < 0)
                or np.any(owners < 0)
                or np.any(owners >= old_part_count)
                or np.unique(ids).size != ids.size
            ):
                raise ValueError(
                    f"Saved {name} owner-directory bank is incomplete or duplicated."
                )
            global_ids.append(np.sort(ids, kind="stable"))
        expected_ids = tuple(global_ids)
    except Exception as error:
        local_error = f"{type(error).__name__}: {error}"
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_stored",
        "stored owner-directory repack input",
    )
    payload = canonical_fingerprint(
        {
            "source_manifest": source_manifest_id,
            "saved_part_count": old_part_count,
            "components": tuple(
                canonical_array_hex_fingerprint(values) for values in expected_ids
            ),
        }
    )
    gathered = _owner_group_allgather(
        np.frombuffer(bytes.fromhex(payload), dtype=np.uint8),
        execution_group,
        f"{axis_name}_stored_identity",
    )
    identities = tuple(
        np.asarray(row, dtype=np.uint8).tobytes().hex() for row in gathered
    )
    local_error = (
        None
        if len(set(identities)) == 1
        else "Saved owner shards differ across restore processes."
    )
    _owner_group_fail_if_any(
        local_error,
        execution_group,
        f"{axis_name}_stored_identity",
        "stored owner-directory agreement",
    )
    return source_manifest_id, old_part_count, expected_ids


def repack_sharded_owner_directory(
    stored_shards: Sequence[ShardedOwnerDirectoryData],
    execution_group: ExecutionGroup,
    local_source_point_ids: ArrayLike,
    local_source_owner_ranks: ArrayLike,
    local_source_owned: ArrayLike,
    local_cell_ids: ArrayLike,
    local_cell_owner_ranks: ArrayLike,
    local_vertex_ids: ArrayLike,
    local_vertex_owner_ranks: ArrayLike,
    /,
    *,
    directory_entry_id: str,
    source_map_id: str | None = None,
    source_context_id: str | None = None,
    axis_name: str = "restart_owner_directory_repack",
) -> ShardedOwnerDirectoryWitness:
    """Rehash complete archived directory banks for the current group placement.

    The full set of old shard artifacts is an explicit input. A single saved
    shard or its digest is insufficient to restore a different owner count.
    Current local ownership rows determine the new directory owner map.
    """
    import jax

    if not isinstance(execution_group, ExecutionGroup):
        raise TypeError("execution_group must be ExecutionGroup.")
    if not isinstance(axis_name, str) or not axis_name.strip():
        raise ValueError("axis_name must be a non-empty string.")
    if not isinstance(directory_entry_id, str) or not directory_entry_id.strip():
        raise ValueError("directory_entry_id must be a non-empty string.")
    axis = axis_name.strip()
    members = execution_group.spec.process_indices
    try:
        rank = members.index(jax.process_index())
    except ValueError as error:
        raise ValueError("The process is outside the restart owner group.") from error
    part_count = len(members)
    source_manifest_id, _, expected_ids = _stored_owner_directory_banks(
        stored_shards, execution_group, axis
    )
    witness = ShardedOwnerDirectoryWitness(
        execution_group,
        rank,
        source_manifest_id,
        directory_entry_id,
        local_source_point_ids,
        local_source_owner_ranks,
        local_source_owned,
        local_cell_ids,
        local_cell_owner_ranks,
        local_vertex_ids,
        local_vertex_owner_ranks,
        source_map_id=source_map_id,
        source_context_id=source_context_id,
        axis_name=f"{axis}_rebuild",
    )
    component_specs = (
        (
            "source-points",
            expected_ids[0],
            np.asarray(witness.source_directory_ids, dtype=np.int64),
            np.asarray(witness.source_directory_owner_ranks, dtype=np.int32),
            witness.source_shard_records,
        ),
        (
            "mesh-cells",
            expected_ids[1],
            np.asarray(witness.cell_directory_ids, dtype=np.int64),
            np.asarray(witness.cell_directory_owner_ranks, dtype=np.int32),
            witness.cell_shard_records,
        ),
        (
            "mesh-vertices",
            expected_ids[2],
            np.asarray(witness.vertex_directory_ids, dtype=np.int64),
            np.asarray(witness.vertex_directory_owner_ranks, dtype=np.int32),
            witness.vertex_shard_records,
        ),
    )
    for kind, old_ids, shard_ids, shard_owners, shard_records in component_specs:
        owner_count = sum(record[2] for record in shard_records)
        local_error = (
            None
            if owner_count == old_ids.size
            else f"Repacked {kind} owner directory changed its stable-ID count."
        )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis}_{kind}_count",
            "restart owner directory count",
        )
        queries = old_ids[rank::part_count]
        resolved = _owner_directory_lookup(
            queries,
            shard_ids,
            shard_owners,
            rank,
            part_count,
            execution_group,
            f"{axis}_{kind}_coverage",
            kind,
        )
        local_error = (
            None
            if np.all(resolved >= 0)
            else f"Repacked {kind} owner directory omits a saved stable ID."
        )
        _owner_group_fail_if_any(
            local_error,
            execution_group,
            f"{axis}_{kind}_coverage",
            "restart owner directory coverage",
        )
    witness._require_stored()
    return witness
