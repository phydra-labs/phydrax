#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, BinaryIO, get_args, Literal, Protocol, TypeAlias

import numpy as np

from .._array_archive import (
    _prepare_arrays,
    _PreparedArrays,
    _read_array_archive,
    _write_prepared_array_archive,
    array_collection_digest,
    array_payload_byte_count,
    array_payload_digest,
    ArrayArchiveCorruptionError,
    ArrayArchiveLimits,
    DEFAULT_ARRAY_ARCHIVE_LIMITS,
    read_array_archive,
    write_array_archive,
)
from .._execution_plan import ExecutionPlan
from .._fingerprint import canonical_fingerprint, canonical_json
from .._host_io import open_regular_file
from .._identity import ArtifactBindingIdentity, NumericRevision
from .._publication import publish_file
from ..diagnostics import Diagnostic, DiagnosticError
from ..logging import emit
from ._chunk_repository import (
    ArtifactManifest,
    ArtifactRepository,
    RepositoryConflictError,
)
from ._migration import CompatibilityRegistry, MigrationReport
from ._models import (
    AnalysisPlan,
    CheckpointManifest,
    CheckpointShard,
    ModelManifest,
    ResultManifest,
    ResultRevision,
    RevisionLineage,
    RunRecord,
)


LifecycleRecord: TypeAlias = (
    RevisionLineage
    | CheckpointManifest
    | AnalysisPlan
    | ExecutionPlan
    | RunRecord
    | ModelManifest
    | ResultManifest
    | ResultRevision
)


@dataclass(frozen=True, slots=True)
class CanonicalLogicalArrays:
    """Canonical logical arrays whose payloads can be chunked independently."""

    manifest: bytes
    payloads: Mapping[str, bytes]
    collection_id: str


@dataclass(frozen=True, slots=True)
class ConfigurationLineageArtifact:
    """One explicitly migrated configuration and its immutable repository commit."""

    report: MigrationReport
    manifest: ArtifactManifest


@dataclass(frozen=True, slots=True)
class LifecycleArchive:
    """Validated lifecycle record and immutable named payload arrays."""

    path: Path
    manifest: LifecycleRecord
    arrays: Mapping[str, np.ndarray]
    archive_id: str


@dataclass(frozen=True, slots=True)
class SampledField:
    """One selected named payload and its physical unit."""

    name: str
    payload_name: str
    unit: str | None
    values: np.ndarray


@dataclass(frozen=True, slots=True)
class LifecycleQuery:
    """Validated metadata and selected payloads for generic sampled export."""

    archive: LifecycleArchive
    fields: tuple[SampledField, ...]


SupportBundleDisclosure: TypeAlias = Literal[
    "arrays", "payloads", "paths", "identifiers", "free-text", "secrets"
]


@dataclass(frozen=True, slots=True)
class SupportBundleAuthorization:
    """Auditable data-owner authorization for a full-fidelity support payload."""

    authorization_id: str
    data_owner_id: str
    source_archive_id: str
    authorized_at: int
    disclosures: frozenset[SupportBundleDisclosure]

    def __post_init__(self) -> None:
        identifiers = (
            self.authorization_id,
            self.data_owner_id,
            self.source_archive_id,
        )
        if any(
            not isinstance(value, str)
            or not value
            or value != value.strip()
            or any(ord(character) < 32 for character in value)
            for value in identifiers
        ):
            raise ValueError(
                "Support authorization identifiers must be non-empty stripped text."
            )
        if (
            isinstance(self.authorized_at, bool)
            or not isinstance(self.authorized_at, int)
            or self.authorized_at < 0
        ):
            raise ValueError("Support authorization time must be a non-negative integer.")
        disclosures = frozenset(self.disclosures)
        if disclosures != frozenset(get_args(SupportBundleDisclosure)):
            raise ValueError(
                "Full-archive support authorization must explicitly grant every sensitive disclosure category."
            )
        object.__setattr__(self, "disclosures", disclosures)


class SampledExporter(Protocol):
    """Extension point for provider-neutral sampled result export."""

    def __call__(self, query: LifecycleQuery, destination: Path, /) -> Path: ...


_EXPORTERS: dict[str, SampledExporter] = {}


def payload_digest(value: Any, /) -> str:
    """Return the canonical checksum expected by lifecycle payload records."""
    return array_payload_digest(value)


def payload_byte_count(value: Any, /) -> int:
    """Return the canonical serialized byte count for one payload array."""
    return array_payload_byte_count(value)


def collection_digest(values: Mapping[str, Any], /) -> str:
    """Return one content identity for a named payload collection."""
    return array_collection_digest(values)


def _reject_nonfinite_json(value: str, /) -> None:
    raise ValueError(f"Non-finite JSON value {value!r} is not permitted.")


def encode_logical_arrays(
    values: Mapping[str, Any],
    /,
    *,
    logical_prefix: str = "array",
) -> CanonicalLogicalArrays:
    """Encode named native arrays as deterministic, independently chunkable bytes."""

    if not isinstance(values, Mapping) or not values:
        raise TypeError("Logical arrays must be a non-empty mapping.")
    prefix = str(logical_prefix)
    if (
        not prefix
        or len(prefix) > 240
        or not prefix[0].isalnum()
        or any(not (character.isalnum() or character in "._:-") for character in prefix)
    ):
        raise ValueError("logical_prefix must be a path-safe repository identifier.")
    normalized_values = {str(name): value for name, value in values.items()}
    normalized_names = tuple(sorted(normalized_values))
    if len(normalized_values) != len(values) or any(
        not name for name in normalized_names
    ):
        raise ValueError("Logical array names must be unique and non-empty.")
    records: list[dict[str, object]] = []
    payloads: dict[str, bytes] = {}
    for index, name in enumerate(normalized_names):
        value = np.asarray(normalized_values[name])
        if value.dtype.hasobject or value.dtype.fields is not None:
            raise TypeError("Logical arrays must have native, non-object dtypes.")
        dtype = value.dtype
        if dtype.itemsize > 1 and dtype.byteorder != "|":
            dtype = dtype.newbyteorder("<")
        canonical = np.asarray(value, dtype=dtype)
        if not canonical.flags.c_contiguous:
            canonical = np.ascontiguousarray(canonical)
        payload = canonical.tobytes(order="C")
        logical_name = f"{prefix}-{index:06d}"
        records.append(
            {
                "name": name,
                "logical_name": logical_name,
                "dtype": dtype.str,
                "shape": list(canonical.shape),
                "byte_count": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
        payloads[logical_name] = payload
    content = {"kind": "canonical-logical-arrays", "arrays": records}
    collection_id = canonical_fingerprint(content)
    manifest = canonical_json({**content, "collection_id": collection_id}).encode("utf-8")
    return CanonicalLogicalArrays(
        manifest,
        MappingProxyType(payloads),
        collection_id,
    )


def decode_logical_arrays(
    manifest: bytes | bytearray | memoryview,
    payloads: Mapping[str, bytes | bytearray | memoryview],
    /,
) -> Mapping[str, np.ndarray]:
    """Decode and content-verify canonical logical arrays without execution caches."""

    try:
        record = json.loads(
            bytes(manifest).decode("utf-8"),
            parse_constant=_reject_nonfinite_json,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Logical-array manifest is not canonical JSON.") from error
    if (
        not isinstance(record, Mapping)
        or set(record) != {"kind", "arrays", "collection_id"}
        or record["kind"] != "canonical-logical-arrays"
        or not isinstance(record["arrays"], list)
        or not record["arrays"]
    ):
        raise ValueError("Logical-array manifest schema is invalid.")
    content = {"kind": record["kind"], "arrays": record["arrays"]}
    if record["collection_id"] != canonical_fingerprint(content):
        raise ValueError("Logical-array manifest content address is invalid.")
    expected_logical_names: set[str] = set()
    arrays: dict[str, np.ndarray] = {}
    for item in record["arrays"]:
        if not isinstance(item, Mapping) or set(item) != {
            "name",
            "logical_name",
            "dtype",
            "shape",
            "byte_count",
            "sha256",
        }:
            raise ValueError("Logical-array record schema is invalid.")
        name = item["name"]
        logical_name = item["logical_name"]
        shape = item["shape"]
        byte_count = item["byte_count"]
        digest = item["sha256"]
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(logical_name, str)
            or not logical_name
            or not isinstance(shape, list)
            or any(type(dimension) is not int or dimension < 0 for dimension in shape)
            or type(byte_count) is not int
            or byte_count < 0
            or not isinstance(digest, str)
            or len(digest) != 64
        ):
            raise ValueError("Logical-array record values are invalid.")
        if name in arrays or logical_name in expected_logical_names:
            raise ValueError("Logical-array names must be unique.")
        try:
            dtype = np.dtype(item["dtype"])
        except (TypeError, ValueError) as error:
            raise ValueError("Logical-array dtype is invalid.") from error
        if dtype.hasobject or dtype.fields is not None:
            raise TypeError("Logical arrays must have native, non-object dtypes.")
        if logical_name not in payloads:
            raise ValueError("Logical-array payload collection is incomplete.")
        payload = bytes(payloads[logical_name])
        if (
            len(payload) != byte_count
            or hashlib.sha256(payload).hexdigest() != digest
            or math.prod(shape) * dtype.itemsize != byte_count
        ):
            raise ValueError("Logical-array payload checksum or byte count failed.")
        value = np.frombuffer(payload, dtype=dtype).reshape(tuple(shape)).copy()
        value.setflags(write=False)
        arrays[name] = value
        expected_logical_names.add(logical_name)
    if set(payloads) != expected_logical_names:
        raise ValueError("Logical-array payload collection contains unknown members.")
    return MappingProxyType(arrays)


def migrate_configuration(
    repository: ArtifactRepository,
    registry: CompatibilityRegistry,
    record: Mapping[str, object],
    /,
    *,
    source_format_id: str,
    writer_id: str,
    lineage: Sequence[str] = (),
    allow_lossy: bool = False,
) -> ConfigurationLineageArtifact:
    """Migrate and commit a new immutable configuration-lineage artifact."""

    if not isinstance(registry, CompatibilityRegistry):
        raise TypeError("registry must be CompatibilityRegistry.")
    report = registry.resolve(
        record,
        source_format_id=source_format_id,
        lineage=lineage,
        allow_lossy=allow_lossy,
    )
    payload = canonical_json(
        {
            "kind": "configuration-lineage-artifact",
            "report": report.to_record(),
        }
    ).encode("utf-8")
    maximum = int(repository.maximum_chunk_bytes)
    if maximum <= 0:
        raise ValueError("Repository maximum_chunk_bytes must be positive.")
    try:
        transaction = repository.begin(
            report.output_digest,
            writer_id,
            attempt_id=report.report_id,
        )
        chunks = tuple(
            repository.write_chunk(
                transaction,
                "configuration",
                index,
                offset,
                payload[offset : offset + maximum],
            )
            for index, offset in enumerate(range(0, len(payload), maximum))
        )
        committed = repository.commit(
            transaction,
            chunks,
            metadata={
                "kind": "configuration-lineage",
                "format_id": report.output_format_id,
                "parent_artifact_id": report.input_digest,
                "report_id": report.report_id,
            },
        )
    except RepositoryConflictError:
        committed = repository.get_manifest(report.output_digest)
    metadata = dict(committed.metadata)
    if (
        committed.artifact_id != report.output_digest
        or metadata.get("kind") != "configuration-lineage"
        or metadata.get("format_id") != report.output_format_id
        or metadata.get("parent_artifact_id") != report.input_digest
        or metadata.get("report_id") != report.report_id
    ):
        raise ValueError("Repository contains a conflicting configuration artifact.")
    if any(chunk.logical_name != "configuration" for chunk in committed.chunks):
        raise ValueError("Configuration artifact contains an unknown logical payload.")
    stored_payload = b"".join(
        repository.read_chunk(
            committed,
            chunk,
            maximum_plaintext_bytes=maximum,
        )
        for chunk in sorted(committed.chunks, key=lambda value: value.index)
    )
    try:
        stored = json.loads(
            stored_payload.decode("utf-8"),
            parse_constant=_reject_nonfinite_json,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("Configuration lineage payload is not valid JSON.") from error
    if (
        not isinstance(stored, Mapping)
        or set(stored) != {"kind", "report"}
        or stored["kind"] != "configuration-lineage-artifact"
        or not isinstance(stored["report"], Mapping)
        or MigrationReport.from_record(stored["report"]).report_id != report.report_id
    ):
        raise ValueError("Repository configuration lineage payload is inconsistent.")
    return ConfigurationLineageArtifact(report, committed)


def rollback_configuration(
    registry: CompatibilityRegistry,
    artifact: ConfigurationLineageArtifact | MigrationReport,
    /,
) -> dict[str, object]:
    """Select the immutable parent configuration; never reverse-transform a child."""

    if not isinstance(registry, CompatibilityRegistry):
        raise TypeError("registry must be CompatibilityRegistry.")
    report = (
        artifact.report
        if isinstance(artifact, ConfigurationLineageArtifact)
        else artifact
    )
    return registry.rollback(report)


def create(
    path: str | Path,
    /,
    *,
    manifest: LifecycleRecord,
    arrays: Mapping[str, Any],
    parent: LifecycleArchive | None = None,
    limits: ArrayArchiveLimits = DEFAULT_ARRAY_ARCHIVE_LIMITS,
) -> LifecycleArchive:
    """Atomically create and reopen one checksum-bound lifecycle archive."""

    if not isinstance(
        manifest,
        (
            RevisionLineage,
            CheckpointManifest,
            AnalysisPlan,
            ExecutionPlan,
            RunRecord,
            ModelManifest,
            ResultManifest,
            ResultRevision,
        ),
    ):
        raise TypeError("manifest must be a lifecycle record.")
    arrays_ = {str(name): np.asarray(value) for name, value in arrays.items()}
    if any(not name for name in arrays_):
        raise ValueError("Lifecycle payload names must be non-empty.")
    prepared = _prepare_arrays(arrays_, limits)
    _validate_payloads(manifest, arrays_, prepared=prepared)
    _validate_parent_archive(manifest, parent)
    record = _encode_record(manifest)
    record_digest = canonical_fingerprint(record)
    archive_id = canonical_fingerprint(
        {
            "kind": "lifecycle-archive",
            "record_digest": record_digest,
            "payload_digest": prepared.collection_digest,
        }
    )
    _write_prepared_array_archive(
        path,
        manifest={
            "kind": "lifecycle-archive",
            "record": record,
            "record_digest": record_digest,
            "archive_id": archive_id,
        },
        arrays=arrays_,
        limits=limits,
        prepared=prepared,
    )
    archive = open(path, allow_incomplete=True, limits=limits, parent=parent)
    emit(
        "INFO",
        "lifecycle.archive.created",
        "Lifecycle archive created",
        archive_id=archive.archive_id,
        array_bytes=prepared.byte_count,
        array_count=len(arrays_),
        record_kind=record["kind"],
    )
    return archive


def open(
    path: str | Path,
    /,
    *,
    parent: LifecycleArchive | None = None,
    allow_incomplete: bool = False,
    limits: ArrayArchiveLimits | None = DEFAULT_ARRAY_ARCHIVE_LIMITS,
) -> LifecycleArchive:
    """Open a canonical archive, validating every identity and payload checksum."""

    source = Path(path)
    container, arrays = read_array_archive(source, limits=limits)
    if container.get("kind") != "lifecycle-archive":
        raise ArrayArchiveCorruptionError("Archive is not a lifecycle archive.")
    record = container.get("record")
    if not isinstance(record, Mapping):
        raise ArrayArchiveCorruptionError("Lifecycle record is missing.")
    record_digest = canonical_fingerprint(record)
    if container.get("record_digest") != record_digest:
        raise ArrayArchiveCorruptionError("Lifecycle record checksum failed.")
    manifest = _decode_verified_record(record, arrays)
    _validate_parent_archive(manifest, parent)
    archive_id = canonical_fingerprint(
        {
            "kind": "lifecycle-archive",
            "record_digest": record_digest,
            "payload_digest": array_collection_digest(arrays),
        }
    )
    if container.get("archive_id") != archive_id:
        raise ArrayArchiveCorruptionError("Lifecycle archive identity mismatch.")
    if (
        isinstance(manifest, CheckpointManifest)
        and not manifest.complete
        and not allow_incomplete
    ):
        raise DiagnosticError(
            (
                Diagnostic(
                    "LIFECYCLE_CHECKPOINT_INCOMPLETE",
                    "error",
                    "open",
                    "Checkpoint manifest is not complete.",
                    entity_ids=(manifest.checkpoint_id,),
                    remediation="Resume shard creation or open the last complete checkpoint.",
                ),
            )
        )
    immutable = MappingProxyType(dict(arrays))
    archive = LifecycleArchive(source, manifest, immutable, archive_id)
    emit(
        "DEBUG",
        "lifecycle.archive.opened",
        "Lifecycle archive opened",
        archive_id=archive_id,
        array_count=len(immutable),
        record_kind=record["kind"],
    )
    return archive


def list_fields(
    source: str | Path | LifecycleArchive,
    /,
    *,
    parent: LifecycleArchive | None = None,
) -> tuple[str, ...]:
    """List stable result-field names or generic named payloads."""

    archive = _as_archive(source, parent=parent)
    manifest = _result_manifest(archive.manifest)
    if manifest is not None:
        return tuple(record[0] for record in manifest.fields)
    return tuple(sorted(archive.arrays))


def query(
    source: str | Path | LifecycleArchive,
    /,
    *,
    fields: Sequence[str] = (),
    parent: LifecycleArchive | None = None,
) -> LifecycleQuery:
    """Select metadata-bound sampled fields without provider-specific logic."""

    archive = _as_archive(source, parent=parent)
    requested = tuple(str(name).strip() for name in fields)
    if any(not name for name in requested) or len(set(requested)) != len(requested):
        raise ValueError("Queried field names must be non-empty and unique.")
    result = _result_manifest(archive.manifest)
    sampled: list[SampledField] = []
    if result is not None:
        available = {record[0]: record for record in result.fields}
        selected = tuple(available) if not requested else requested
        missing = tuple(name for name in selected if name not in available)
        if missing:
            raise KeyError(f"Unknown lifecycle result fields: {', '.join(missing)}")
        for name in selected:
            _, payload_name, unit = available[name]
            sampled.append(
                SampledField(name, payload_name, unit, archive.arrays[payload_name])
            )
    else:
        selected = tuple(sorted(archive.arrays)) if not requested else requested
        missing = tuple(name for name in selected if name not in archive.arrays)
        if missing:
            raise KeyError(f"Unknown lifecycle payloads: {', '.join(missing)}")
        sampled.extend(
            SampledField(name, name, None, archive.arrays[name]) for name in selected
        )
    return LifecycleQuery(archive, tuple(sampled))


def register_exporter(
    format: str,
    exporter: SampledExporter,
    /,
    *,
    replace: bool = False,
) -> None:
    """Register one explicit sampled-data exporter extension."""

    key = str(format).strip().lower()
    if not key or not callable(exporter):
        raise ValueError("Exporter format and callable must be valid.")
    if key in _EXPORTERS and not replace:
        raise ValueError(f"Exporter {key!r} is already registered.")
    _EXPORTERS[key] = exporter


def export(
    source: str | Path | LifecycleArchive,
    destination: str | Path,
    /,
    *,
    format: str,
    fields: Sequence[str] = (),
    parent: LifecycleArchive | None = None,
) -> Path:
    """Export selected sampled payloads through a registered generic exporter."""

    key = str(format).strip().lower()
    if key not in _EXPORTERS:
        raise ValueError(f"No sampled exporter is registered for {key!r}.")
    query_ = query(source, fields=fields, parent=parent)
    destination_ = _EXPORTERS[key](query_, Path(destination))
    emit(
        "INFO",
        "lifecycle.archive.exported",
        "Lifecycle archive exported",
        archive_id=query_.archive.archive_id,
        field_count=len(query_.fields),
        format=key,
    )
    return destination_


_SUPPORT_RECORD_KINDS = frozenset(
    {
        "analysis-plan",
        "checkpoint-manifest",
        "execution-plan",
        "model-manifest",
        "result-manifest",
        "result-revision",
        "revision-lineage",
        "run-record",
    }
)
_SUPPORT_TELEMETRY_ALLOWLIST: Mapping[str, Any] = MappingProxyType(
    {
        "record": MappingProxyType({"kind": str, "complete": bool}),
        "archive": MappingProxyType({"array_count": int, "array_bytes": int}),
    }
)


def _allowlisted_support_mapping(
    source: Mapping[str, Any],
    schema: Mapping[str, Any],
    /,
) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, rule in schema.items():
        if key not in source:
            continue
        value = source[key]
        if isinstance(rule, Mapping):
            if not isinstance(value, Mapping):
                raise TypeError(f"Support telemetry field {key!r} must be a mapping.")
            sanitized[key] = _allowlisted_support_mapping(value, rule)
        elif type(value) is not rule:
            raise TypeError(
                f"Support telemetry field {key!r} has an invalid scalar type."
            )
        else:
            sanitized[key] = value
    return sanitized


def _sanitized_support_telemetry(archive: LifecycleArchive, /) -> dict[str, Any]:
    record = _encode_record(archive.manifest)
    telemetry = _allowlisted_support_mapping(
        {
            "record": record,
            "archive": {
                "array_count": len(archive.arrays),
                "array_bytes": sum(value.nbytes for value in archive.arrays.values()),
            },
        },
        _SUPPORT_TELEMETRY_ALLOWLIST,
    )
    record_kind = telemetry["record"]["kind"]
    if record_kind not in _SUPPORT_RECORD_KINDS:
        raise TypeError("Lifecycle record kind is not admitted to support telemetry.")
    return telemetry


def support_bundle(
    source: str | Path | LifecycleArchive,
    destination: str | Path,
    /,
    *,
    authorization: SupportBundleAuthorization | None = None,
    parent: LifecycleArchive | None = None,
    archive_limits: ArrayArchiveLimits | None = DEFAULT_ARRAY_ARCHIVE_LIMITS,
) -> Path:
    """Create a sanitized support bundle, or an explicitly authorized full copy.

    The default bundle contains only recursively allowlisted numeric/enum
    telemetry. A full source archive can only be included with explicit,
    auditable authorization from its data owner.
    """
    if authorization is not None and not isinstance(
        authorization, SupportBundleAuthorization
    ):
        raise TypeError("authorization must be SupportBundleAuthorization or None.")
    archive = _as_archive(source, limits=archive_limits, parent=parent)
    telemetry = _sanitized_support_telemetry(archive)
    if authorization is None:
        output = write_array_archive(
            destination,
            manifest={
                "kind": "lifecycle-support-bundle",
                "disclosure": "sanitized",
                "telemetry": telemetry,
                "audit": {"data_owner_authorized": False},
            },
            arrays={},
        )
        emit(
            "INFO",
            "lifecycle.support_bundle.created",
            "Lifecycle support bundle created",
            archive_id=archive.archive_id,
            disclosure="sanitized",
        )
        return output
    if authorization.source_archive_id != archive.archive_id:
        raise ValueError("Support authorization is not bound to the source archive.")

    record = _encode_record(archive.manifest)
    authorization_record = {
        "authorization_id": authorization.authorization_id,
        "data_owner_id": authorization.data_owner_id,
        "source_archive_id": authorization.source_archive_id,
        "authorized_at": authorization.authorized_at,
        "disclosures": sorted(authorization.disclosures),
    }
    authorization_record["authorization_fingerprint"] = canonical_fingerprint(
        authorization_record
    )
    with _verified_archive_snapshot(archive, limits=archive_limits) as (snapshot, digest):
        payload = np.memmap(snapshot, dtype=np.uint8, mode="r")
        try:
            output = write_array_archive(
                destination,
                manifest={
                    "kind": "lifecycle-support-bundle",
                    "disclosure": "data-owner-authorized",
                    "telemetry": telemetry,
                    "audit": {
                        "data_owner_authorized": True,
                        **authorization_record,
                    },
                    "source": {
                        "archive_id": archive.archive_id,
                        "record_kind": record["kind"],
                        "record_id": _record_id(archive.manifest),
                        "diagnostic_ids": list(_diagnostic_ids(archive.manifest)),
                        "archive_sha256": digest,
                    },
                },
                arrays={"archive": payload},
            )
        finally:
            del payload
    emit(
        "INFO",
        "lifecycle.support_bundle.created",
        "Lifecycle support bundle created",
        archive_id=archive.archive_id,
        disclosure="data_owner_authorized",
    )
    return output


def _export_npz(query_: LifecycleQuery, destination: Path, /) -> Path:
    arrays = {field.name: np.asarray(field.values) for field in query_.fields}
    metadata = {
        "archive_id": query_.archive.archive_id,
        "fields": [
            {
                "name": field.name,
                "payload_name": field.payload_name,
                "unit": field.unit,
            }
            for field in query_.fields
        ],
    }

    def writer(stream: BinaryIO) -> None:
        np.savez(
            stream,
            allow_pickle=True,
            metadata=np.asarray(json.dumps(metadata, sort_keys=True)),
            **arrays,
        )

    publish_file(
        destination,
        writer,
        maximum_bytes=16 * 1024 * 1024 * 1024,
        mode="atomic_replace",
    )
    return destination


def _as_archive(
    source: str | Path | LifecycleArchive,
    /,
    *,
    limits: ArrayArchiveLimits | None = DEFAULT_ARRAY_ARCHIVE_LIMITS,
    parent: LifecycleArchive | None = None,
) -> LifecycleArchive:
    if isinstance(source, LifecycleArchive):
        _validate_parent_archive(source.manifest, parent)
        return source
    return open(source, limits=limits, parent=parent)


def _result_manifest(record: LifecycleRecord, /) -> ResultManifest | None:
    if isinstance(record, ResultManifest):
        return record
    if isinstance(record, ResultRevision):
        return record.manifest
    return None


def _validate_payloads(
    manifest: LifecycleRecord,
    arrays: Mapping[str, Any],
    /,
    *,
    prepared: _PreparedArrays | None = None,
) -> None:
    expected: tuple[tuple[str, str, int | None], ...]
    if isinstance(manifest, CheckpointManifest):
        expected = tuple(
            (shard.shard_id, shard.payload_digest, shard.byte_count)
            for shard in manifest.shards
        )
    elif isinstance(manifest, ModelManifest):
        expected = tuple((name, digest, None) for name, digest in manifest.payloads)
    elif isinstance(manifest, ResultManifest):
        expected = tuple((name, digest, None) for name, digest in manifest.payloads)
    elif isinstance(manifest, ResultRevision):
        expected = tuple(
            (name, digest, None) for name, digest in manifest.manifest.payloads
        )
    elif isinstance(manifest, RevisionLineage):
        if _lineage_revision(manifest.semantic_id, arrays).revision_id != (
            manifest.revision_id
        ):
            raise ValueError(
                "Revision lineage payloads do not realize its canonical numeric revision."
            )
        return
    else:
        if arrays:
            raise ValueError("This lifecycle record does not own array payloads.")
        return
    names = {name for name, _, _ in expected}
    if names != set(arrays):
        raise ValueError("Lifecycle payload inventory does not match its manifest.")
    evidence = _prepare_arrays(arrays) if prepared is None else prepared
    for name, digest, byte_count in expected:
        value = evidence.entries[name]
        if value.digest != digest:
            raise ValueError(f"Lifecycle payload {name!r} checksum mismatch.")
        if byte_count is not None and value.byte_count != byte_count:
            raise ValueError(f"Lifecycle payload {name!r} byte count mismatch.")


def _validate_parent_archive(
    manifest: LifecycleRecord,
    parent: LifecycleArchive | None,
    /,
) -> None:
    if parent is not None and not isinstance(parent, LifecycleArchive):
        raise TypeError("parent must be a LifecycleArchive or None.")
    if isinstance(manifest, RevisionLineage):
        has_parent = manifest.parent_lineage_id is not None
        if has_parent != (parent is not None):
            raise ValueError("Revision lineage parent archive is required exactly once.")
        if parent is not None and (
            not isinstance(parent.manifest, RevisionLineage)
            or manifest.parent_lineage_id != parent.manifest.lineage_id
            or manifest.parent_revision_id != parent.manifest.revision_id
        ):
            raise ValueError("Revision lineage parent archive identity is invalid.")
        return
    if isinstance(manifest, CheckpointManifest):
        has_parent = manifest.parent_checkpoint_id is not None
        if has_parent != (parent is not None):
            raise ValueError("Checkpoint parent archive is required exactly once.")
        if parent is not None and (
            not isinstance(parent.manifest, CheckpointManifest)
            or not parent.manifest.complete
            or manifest.parent_checkpoint_id != parent.manifest.checkpoint_id
            or manifest.parent_manifest_id != parent.manifest.manifest_id
            or manifest.analysis_plan_id != parent.manifest.analysis_plan_id
            or manifest.numeric_revision_id != parent.manifest.numeric_revision_id
            or manifest.execution_plan_id != parent.manifest.execution_plan_id
        ):
            raise ValueError("Checkpoint parent archive identity is invalid.")
        return
    if isinstance(manifest, ResultRevision):
        has_parent = manifest.parent_result_id is not None
        if has_parent != (parent is not None):
            raise ValueError("Result revision parent archive is required exactly once.")
        parent_revision = (
            None
            if parent is None
            else parent.manifest
            if isinstance(parent.manifest, ResultRevision)
            else None
        )
        if parent is not None and (
            parent_revision is None
            or manifest.parent_result_id != parent_revision.manifest.result_id
            or manifest.parent_revision_id != parent_revision.revision_id
            or manifest.manifest.run_id != parent_revision.manifest.run_id
        ):
            raise ValueError("Result revision parent archive identity is invalid.")
        return
    if parent is not None:
        raise ValueError("This lifecycle record cannot declare a parent archive.")


@contextmanager
def _verified_archive_snapshot(
    archive: LifecycleArchive,
    /,
    *,
    limits: ArrayArchiveLimits | None,
) -> Generator[tuple[Path, str], None, None]:
    """Hold a bounded disk snapshot through validation and bundle publication."""
    admitted_limits = DEFAULT_ARRAY_ARCHIVE_LIMITS if limits is None else limits
    with tempfile.TemporaryDirectory(prefix="phydrax-lifecycle-snapshot-") as directory:
        snapshot = Path(directory) / "archive.zip"
        digest = hashlib.sha256()
        observed = 0
        try:
            with open_regular_file(archive.path) as source, snapshot.open("xb") as target:
                before = os.fstat(source.fileno())
                if before.st_size > admitted_limits.max_container_bytes:
                    raise ArrayArchiveCorruptionError(
                        "Lifecycle archive exceeds the container byte limit."
                    )
                while chunk := source.read(1_048_576):
                    observed += len(chunk)
                    if observed > admitted_limits.max_container_bytes:
                        raise ArrayArchiveCorruptionError(
                            "Lifecycle archive exceeds the container byte limit."
                        )
                    digest.update(chunk)
                    target.write(chunk)
                after = os.fstat(source.fileno())
        except ValueError as error:
            raise ArrayArchiveCorruptionError(
                "Lifecycle archive source must remain a regular file."
            ) from error
        before_identity = (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        after_identity = (
            after.st_dev,
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        )
        if before_identity != after_identity or observed != before.st_size:
            raise ArrayArchiveCorruptionError(
                "Lifecycle archive changed while its support snapshot was read."
            )
        container, arrays = _read_array_archive(
            snapshot, limits=admitted_limits, map_arrays=True
        )
        record = container.get("record")
        if container.get("kind") != "lifecycle-archive" or not isinstance(
            record, Mapping
        ):
            raise ArrayArchiveCorruptionError(
                "Support source is not a lifecycle archive."
            )
        record_digest = canonical_fingerprint(record)
        _decode_verified_record(record, arrays)
        snapshot_id = canonical_fingerprint(
            {
                "kind": "lifecycle-archive",
                "record_digest": record_digest,
                "payload_digest": array_collection_digest(arrays),
            }
        )
        if (
            container.get("record_digest") != record_digest
            or container.get("archive_id") != snapshot_id
            or snapshot_id != archive.archive_id
        ):
            raise ArrayArchiveCorruptionError(
                "Lifecycle archive changed after support-bundle admission."
            )
        del arrays
        yield snapshot, digest.hexdigest()


def _lineage_revision(semantic_id: str, arrays: Mapping[str, Any], /) -> NumericRevision:
    """Recompute the canonical numeric revision realized by lineage payloads."""
    if not arrays:
        raise ValueError("Revision lineage archives require materialized payloads.")
    return NumericRevision(semantic_id, dict(arrays))


def _encode_record(record: LifecycleRecord, /) -> dict[str, Any]:
    if isinstance(record, RevisionLineage):
        return {
            "kind": "revision-lineage",
            "semantic_id": record.semantic_id,
            "revision_id": record.revision_id,
            "label": record.label,
            "parent_revision_id": record.parent_revision_id,
            "parent_lineage_id": record.parent_lineage_id,
            "metadata": [list(item) for item in record.metadata],
            "lineage_id": record.lineage_id,
        }
    if isinstance(record, CheckpointManifest):
        return {
            "kind": "checkpoint-manifest",
            "checkpoint_id": record.checkpoint_id,
            "analysis_plan_id": record.analysis_plan_id,
            "numeric_revision_id": record.numeric_revision_id,
            "execution_plan_id": record.execution_plan_id,
            "shards": [
                {
                    "shard_id": shard.shard_id,
                    "payload_digest": shard.payload_digest,
                    "byte_count": shard.byte_count,
                    "layout_ids": list(shard.layout_ids),
                    "metadata": [list(item) for item in shard.metadata],
                    "shard_fingerprint": shard.shard_fingerprint,
                }
                for shard in record.shards
            ],
            "complete": record.complete,
            "parent_manifest_id": record.parent_manifest_id,
            "parent_checkpoint_id": record.parent_checkpoint_id,
            "diagnostic_ids": list(record.diagnostic_ids),
            "manifest_id": record.manifest_id,
        }
    if isinstance(record, AnalysisPlan):
        return {
            "kind": "analysis-plan",
            "analysis_plan_id": record.analysis_plan_id,
            "provider_plan_id": record.provider_plan_id,
            "discretization_key": record.discretization_key,
            "field_layout_ids": list(record.field_layout_ids),
            "material_plan_id": record.material_plan_id,
            "constraint_ids": list(record.constraint_ids),
            "capability_ids": list(record.capability_ids),
            "model_manifest_id": record.model_manifest_id,
            "plan_fingerprint": record.plan_fingerprint,
        }
    if isinstance(record, ExecutionPlan):
        return record.to_payload()
    if isinstance(record, RunRecord):
        return {
            "kind": "run-record",
            "run_id": record.run_id,
            "analysis_plan_id": record.analysis_plan_id,
            "numeric_revision_id": record.numeric_revision_id,
            "execution_plan_id": record.execution_plan_id,
            "status": record.status,
            "result_ids": list(record.result_ids),
            "diagnostic_ids": list(record.diagnostic_ids),
            "checkpoint_id": record.checkpoint_id,
            "record_id": record.record_id,
        }
    if isinstance(record, ModelManifest):
        return {
            "kind": "model-manifest",
            "model_id": record.model_id,
            "analysis_plan_id": record.analysis_plan_id,
            "numeric_revision_id": record.numeric_revision_id,
            "payloads": [list(item) for item in record.payloads],
            "unit_contract_id": record.unit_contract_id,
            "association_ids": list(record.association_ids),
            **({} if record.binding is None else {"binding": record.binding.to_record()}),
            "manifest_id": record.manifest_id,
        }
    if isinstance(record, ResultManifest):
        return _encode_result_manifest(record)
    if isinstance(record, ResultRevision):
        return {
            "kind": "result-revision",
            "manifest": _encode_result_manifest(record.manifest),
            "parent_result_id": record.parent_result_id,
            "parent_revision_id": record.parent_revision_id,
            "revision_id": record.revision_id,
        }
    raise TypeError("Unknown lifecycle record.")


def _encode_result_manifest(record: ResultManifest, /) -> dict[str, Any]:
    return {
        "kind": "result-manifest",
        "result_id": record.result_id,
        "run_id": record.run_id,
        "fields": [list(item) for item in record.fields],
        "payloads": [list(item) for item in record.payloads],
        "evidence_ids": list(record.evidence_ids),
        "diagnostic_ids": list(record.diagnostic_ids),
        **(
            {"sampled_semantics": [list(item) for item in record.sampled_semantics]}
            if record.sampled_semantics
            else {}
        ),
        "manifest_id": record.manifest_id,
    }


def _decode_verified_record(
    record: Mapping[str, Any], arrays: Mapping[str, Any], /
) -> LifecycleRecord:
    """Decode one record and verify its payloads, hashing lineage content once."""
    if record.get("kind") != "revision-lineage":
        manifest = _decode_record(record)
        _validate_payloads(manifest, arrays)
        return manifest
    value = RevisionLineage(
        _lineage_revision(record["semantic_id"], arrays),
        label=record["label"],
        parent_revision_id=record["parent_revision_id"],
        parent_lineage_id=record["parent_lineage_id"],
        metadata=record["metadata"],
    )
    _identity(record, "revision_id", value.revision_id)
    _identity(record, "lineage_id", value.lineage_id)
    return value


def _decode_record(record: Mapping[str, Any], /) -> LifecycleRecord:
    kind = record.get("kind")
    if kind == "checkpoint-manifest":
        shards = tuple(_decode_shard(item) for item in record["shards"])
        value = CheckpointManifest(
            record["checkpoint_id"],
            record["analysis_plan_id"],
            record["numeric_revision_id"],
            record["execution_plan_id"],
            shards,
            complete=record["complete"],
            parent_manifest_id=record["parent_manifest_id"],
            parent_checkpoint_id=record["parent_checkpoint_id"],
            diagnostic_ids=record["diagnostic_ids"],
        )
        _identity(record, "manifest_id", value.manifest_id)
        return value
    if kind == "analysis-plan":
        value = AnalysisPlan(
            record["analysis_plan_id"],
            record["provider_plan_id"],
            record["discretization_key"],
            record["field_layout_ids"],
            material_plan_id=record["material_plan_id"],
            constraint_ids=record["constraint_ids"],
            capability_ids=record["capability_ids"],
            model_manifest_id=record["model_manifest_id"],
        )
        _identity(record, "plan_fingerprint", value.plan_fingerprint)
        return value
    if kind == "execution-plan":
        value = ExecutionPlan.from_payload(record)
        _identity(record, "plan_fingerprint", value.plan_fingerprint)
        return value
    if kind == "run-record":
        value = RunRecord(
            record["run_id"],
            record["analysis_plan_id"],
            record["numeric_revision_id"],
            record["execution_plan_id"],
            record["status"],
            result_ids=record["result_ids"],
            diagnostic_ids=record["diagnostic_ids"],
            checkpoint_id=record["checkpoint_id"],
        )
        _identity(record, "record_id", value.record_id)
        return value
    if kind == "model-manifest":
        value = ModelManifest(
            record["model_id"],
            record["analysis_plan_id"],
            record["numeric_revision_id"],
            record["payloads"],
            unit_contract_id=record["unit_contract_id"],
            association_ids=record["association_ids"],
            binding=(
                ArtifactBindingIdentity.from_record(record["binding"])
                if "binding" in record
                else None
            ),
        )
        _identity(record, "manifest_id", value.manifest_id)
        return value
    if kind == "result-manifest":
        return _decode_result_manifest(record)
    if kind == "result-revision":
        nested = record["manifest"]
        if not isinstance(nested, Mapping):
            raise ArrayArchiveCorruptionError("Result revision manifest is invalid.")
        value = ResultRevision(
            _decode_result_manifest(nested),
            record["parent_result_id"],
            parent_revision_id=record["parent_revision_id"],
        )
        _identity(record, "revision_id", value.revision_id)
        return value
    raise ArrayArchiveCorruptionError("Unknown lifecycle record kind.")


def _decode_shard(record: Mapping[str, Any], /) -> CheckpointShard:
    value = CheckpointShard(
        record["shard_id"],
        record["payload_digest"],
        record["byte_count"],
        record["layout_ids"],
        metadata=record.get("metadata", ()),
    )
    _identity(record, "shard_fingerprint", value.shard_fingerprint)
    return value


def _decode_result_manifest(record: Mapping[str, Any], /) -> ResultManifest:
    if record.get("kind") != "result-manifest":
        raise ArrayArchiveCorruptionError("Result manifest record is invalid.")
    value = ResultManifest(
        record["result_id"],
        record["run_id"],
        record["fields"],
        record["payloads"],
        evidence_ids=record["evidence_ids"],
        diagnostic_ids=record["diagnostic_ids"],
        sampled_semantics=record.get("sampled_semantics", ()),
    )
    _identity(record, "manifest_id", value.manifest_id)
    return value


def _identity(record: Mapping[str, Any], name: str, expected: str, /) -> None:
    if record.get(name) != expected:
        raise ArrayArchiveCorruptionError(f"Lifecycle {name} mismatch.")


def _record_id(record: LifecycleRecord, /) -> str:
    if isinstance(record, RevisionLineage):
        return record.lineage_id
    if isinstance(record, CheckpointManifest):
        return record.manifest_id
    if isinstance(record, (AnalysisPlan, ExecutionPlan)):
        return record.plan_fingerprint
    if isinstance(record, RunRecord):
        return record.record_id
    if isinstance(record, (ModelManifest, ResultManifest)):
        return record.manifest_id
    return record.revision_id


def _diagnostic_ids(record: LifecycleRecord, /) -> tuple[str, ...]:
    if isinstance(record, CheckpointManifest):
        return record.diagnostic_ids
    if isinstance(record, RunRecord):
        return record.diagnostic_ids
    if isinstance(record, ResultManifest):
        return record.diagnostic_ids
    if isinstance(record, ResultRevision):
        return record.manifest.diagnostic_ids
    return ()


register_exporter("npz", _export_npz)


__all__ = [
    "CanonicalLogicalArrays",
    "ConfigurationLineageArtifact",
    "LifecycleArchive",
    "LifecycleQuery",
    "LifecycleRecord",
    "SupportBundleAuthorization",
    "SupportBundleDisclosure",
    "SampledExporter",
    "SampledField",
    "collection_digest",
    "create",
    "decode_logical_arrays",
    "encode_logical_arrays",
    "export",
    "list_fields",
    "migrate_configuration",
    "open",
    "payload_byte_count",
    "payload_digest",
    "query",
    "register_exporter",
    "rollback_configuration",
    "support_bundle",
]
