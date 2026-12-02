#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import hashlib
import json
import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

from phydrax.lifecycle import _repository
from phydrax.lifecycle._chunk_repository import (
    ArtifactManifest,
    ChunkRecord,
    RepositoryConflictError,
    RepositoryCorruptionError,
    RepositoryTransaction,
    RetentionPolicy,
    UnsupportedRepositoryProfileError,
)
from phydrax.lifecycle._repository import (
    ArtifactGuardRecoveryAuthorization,
    FailureInjector,
    HPCFilesystemProfile,
    InMemoryConditionalObjectClient,
    ObjectNotFoundError,
    ObjectPreconditionError,
    ObjectStoreProfile,
    POSIXArtifactRepository,
    POSIXRepositoryPolicy,
    S3ArtifactRepository,
)
from phydrax.lifecycle._restart_topology import (
    admit_topology_restart,
    CanonicalRestartChunk,
    DestinationShard,
    DirectRestorePlan,
    execute_direct_restore,
    prepare_direct_restore,
    RestartChunkMapping,
    TopologyRestartPolicy,
    TopologyRestartRelation,
)
from phydrax.qualification._registry import SupportTuple


class SimulatedCrash(RuntimeError):
    pass


def _posix_policy(
    provider_id: str = "posix.qualified",
    /,
    *,
    maximum_chunk_bytes: int = 1024,
) -> POSIXRepositoryPolicy:
    profile = HPCFilesystemProfile(
        provider_id,
        "local-posix",
        atomic_rename_same_filesystem=True,
        file_fsync=True,
        directory_fsync=True,
        advisory_locking=True,
        attempt_private_staging=True,
    )
    return POSIXRepositoryPolicy(
        profile,
        maximum_chunk_bytes=maximum_chunk_bytes,
        maximum_metadata_bytes=64 * 1024,
    )


@pytest.mark.skipif(os.name == "posix", reason="Non-POSIX backend admission")
def test_posix_repository_refuses_before_creating_windows_state(tmp_path: Path) -> None:
    destination = tmp_path / "unsupported-posix-repository"
    with pytest.raises(OSError, match="requires a POSIX filesystem backend"):
        POSIXArtifactRepository(destination, _posix_policy())
    assert not destination.exists()


def _object_profile(
    provider_id: str = "s3.qualified",
    /,
) -> ObjectStoreProfile:
    return ObjectStoreProfile(
        provider_id,
        conditional_create=True,
        conditional_replace=True,
        strongly_consistent_reads=True,
        strongly_consistent_listing=True,
        multipart_free_objects=True,
        maximum_object_bytes=64 * 1024,
    )


def _stage(
    repository: POSIXArtifactRepository | S3ArtifactRepository,
    artifact: str,
    attempt: str,
    payload: bytes,
    /,
    *,
    started_at: int,
) -> tuple[RepositoryTransaction, ChunkRecord]:
    transaction = repository.begin(
        artifact,
        "writer-a",
        attempt_id=attempt,
        started_at=started_at,
    )
    chunk = repository.write_chunk(
        transaction,
        "state",
        0,
        0,
        payload,
        encoding="zlib",
    )
    return transaction, chunk


type _ReopenRepository = Callable[
    [FailureInjector | None], POSIXArtifactRepository | S3ArtifactRepository
]


def _interrupt_at(crash_point: str, /) -> FailureInjector:
    def fail(point: str) -> None:
        if point == crash_point:
            raise SimulatedCrash(point)

    return fail


@pytest.fixture(
    params=(
        pytest.param(
            "posix",
            marks=pytest.mark.skipif(os.name != "posix", reason="Requires POSIX"),
        ),
        "s3",
    )
)
def reopen_repository(
    request: pytest.FixtureRequest, tmp_path: Path
) -> _ReopenRepository:
    if request.param == "posix":
        root = tmp_path / "repository"
        policy = _posix_policy()

        def open_posix(failure: FailureInjector | None) -> POSIXArtifactRepository:
            return POSIXArtifactRepository(root, policy, failure_injector=failure)

        return open_posix

    client = InMemoryConditionalObjectClient(maximum_object_bytes=64 * 1024)
    profile = _object_profile()

    def open_s3(failure: FailureInjector | None) -> S3ArtifactRepository:
        return S3ArtifactRepository(
            client,
            profile,
            "qualification/repository",
            maximum_chunk_bytes=1024,
            failure_injector=failure,
        )

    return open_s3


@pytest.mark.parametrize(
    ("crash_point", "staged", "visible"),
    (
        ("before_manifest", False, False),
        ("after_manifest", True, False),
        ("before_commit_marker", True, False),
        ("after_commit_marker", True, False),
        ("before_pointer", True, False),
        ("after_pointer", True, True),
    ),
)
def test_commit_crash_boundaries_are_recoverable_and_atomic(
    reopen_repository: _ReopenRepository,
    monkeypatch: pytest.MonkeyPatch,
    crash_point: str,
    staged: bool,
    visible: bool,
) -> None:
    clock = 20
    monkeypatch.setattr(_repository, "_now", lambda: clock)
    repository = reopen_repository(_interrupt_at(crash_point))
    transaction, chunk = _stage(
        repository,
        "checkpoint-a",
        f"attempt-{crash_point}",
        b"restart-state",
        started_at=10,
    )
    expected = ArtifactManifest(
        transaction.provider_id,
        transaction.artifact_id,
        transaction.transaction_id,
        transaction.base_manifest_id,
        (chunk,),
        committed_at=clock,
    )

    with pytest.raises(SimulatedCrash, match=crash_point):
        repository.commit(transaction, (chunk,))

    clock = 200
    reopened = reopen_repository(None)
    if visible:
        with pytest.raises(RepositoryConflictError, match="already committed"):
            reopened.commit(transaction, (chunk,))
    else:
        with pytest.raises(ObjectNotFoundError):
            reopened.get_manifest(transaction.artifact_id)
        replayed = reopened.commit(transaction, (chunk,))
        assert replayed.committed_at == (expected.committed_at if staged else clock)
        if staged:
            assert replayed.manifest_id == expected.manifest_id

    manifest = reopened.get_manifest(transaction.artifact_id)
    if staged:
        assert manifest.manifest_id == expected.manifest_id
    assert reopened.read_chunk(manifest, chunk) == b"restart-state"


@pytest.mark.parametrize("change", ("chunks", "metadata", "committed_at"))
def test_commit_replay_refuses_changed_arguments(
    reopen_repository: _ReopenRepository,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    clock = 20
    monkeypatch.setattr(_repository, "_now", lambda: clock)
    repository = reopen_repository(_interrupt_at("after_manifest"))
    transaction, chunk = _stage(
        repository, "checkpoint-a", "attempt-original", b"original", started_at=10
    )
    metadata = {"purpose": "checkpoint"}
    with pytest.raises(SimulatedCrash, match="after_manifest"):
        repository.commit(transaction, (chunk,), metadata=metadata)

    clock = 200
    reopened = reopen_repository(None)
    proposed_chunk = (
        reopened.write_chunk(transaction, "other", 0, 0, b"different")
        if change == "chunks"
        else chunk
    )
    with pytest.raises(RepositoryConflictError, match="Staged manifest conflicts"):
        reopened.commit(
            transaction,
            (proposed_chunk,),
            metadata={} if change == "metadata" else metadata,
            committed_at=clock if change == "committed_at" else None,
        )
    with pytest.raises(ObjectNotFoundError):
        reopened.get_manifest(transaction.artifact_id)

    replayed = reopened.commit(transaction, (chunk,), metadata=metadata, committed_at=20)
    assert replayed.committed_at == 20
    assert dict(replayed.metadata) == metadata
    assert reopened.read_chunk(replayed, chunk) == b"original"


@pytest.mark.parametrize(
    ("corruption", "error"),
    (
        pytest.param("timestamp", "Staged manifest is invalid", id="timestamp-identity"),
        pytest.param("extra-field", "not canonical", id="noncanonical-manifest"),
        pytest.param("marker", "marker and manifest disagree", id="corrupt-marker"),
        pytest.param("missing", "marker has no manifest", id="missing-manifest"),
    ),
)
def test_commit_replay_refuses_corrupt_staging(
    reopen_repository: _ReopenRepository,
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
    error: str,
) -> None:
    def damage(payload: bytes, /) -> bytes:
        if corruption == "marker":
            return b"{}\n"
        record = json.loads(payload)
        if corruption == "timestamp":
            record["committed_at"] = 21
        else:
            record["extra"] = "noncanonical"
        return (json.dumps(record, separators=(",", ":"), sort_keys=True) + "\n").encode()

    monkeypatch.setattr(_repository, "_now", lambda: 20)
    repository = reopen_repository(_interrupt_at("after_commit_marker"))
    transaction, chunk = _stage(
        repository, "checkpoint-a", "attempt-corrupt", b"original", started_at=10
    )
    with pytest.raises(SimulatedCrash, match="after_commit_marker"):
        repository.commit(transaction, (chunk,))

    filename = "COMMIT" if corruption == "marker" else "manifest.json"
    relative = f"roots/{transaction.attempt_id}/{filename}"
    if isinstance(repository, POSIXArtifactRepository):
        path = repository.root / relative
        if corruption == "missing":
            path.unlink()
        else:
            path.write_bytes(damage(path.read_bytes()))
    else:
        key = f"{repository.namespace}/{relative}"
        value = repository.client.read_object(
            key, maximum_bytes=repository.maximum_metadata_bytes
        )
        if corruption == "missing":
            repository.client.delete_object(key, expected_etag=value.metadata.etag)
        else:
            repository.client.replace_object(key, damage(value.data), value.metadata.etag)

    reopened = reopen_repository(None)
    with pytest.raises(RepositoryCorruptionError, match=error):
        reopened.commit(transaction, (chunk,))
    with pytest.raises(ObjectNotFoundError):
        reopened.get_manifest(transaction.artifact_id)


def test_commit_replay_refuses_stale_pointer(
    reopen_repository: _ReopenRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = 20
    monkeypatch.setattr(_repository, "_now", lambda: clock)
    reopened = reopen_repository(None)
    base, base_chunk = _stage(
        reopened, "checkpoint-a", "attempt-base", b"base", started_at=5
    )
    base_manifest = reopened.commit(base, (base_chunk,), committed_at=10)
    repository = reopen_repository(_interrupt_at("after_commit_marker"))
    stale, stale_chunk = _stage(
        repository, "checkpoint-a", "attempt-stale", b"stale", started_at=11
    )
    with pytest.raises(SimulatedCrash, match="after_commit_marker"):
        repository.commit(stale, (stale_chunk,))
    assert (
        reopened.get_manifest(stale.artifact_id).manifest_id == base_manifest.manifest_id
    )

    clock = 200
    winner, winner_chunk = _stage(
        reopened, "checkpoint-a", "attempt-winner", b"winner", started_at=21
    )
    winning_manifest = reopened.commit(winner, (winner_chunk,))
    with pytest.raises(RepositoryConflictError, match="pointer changed"):
        reopened.commit(stale, (stale_chunk,))
    assert (
        reopened.get_manifest(winner.artifact_id).manifest_id
        == winning_manifest.manifest_id
    )
    assert reopened.read_chunk(winning_manifest, winner_chunk) == b"winner"


@pytest.mark.parametrize("reopen_repository", ("s3",), indirect=True)
def test_s3_commit_staging_is_fenced_against_competing_commits(
    reopen_repository: _ReopenRepository,
) -> None:
    def compete_during_staging(point: str) -> None:
        if point == "after_manifest":
            with pytest.raises(
                RepositoryConflictError, match="metadata is being modified"
            ):
                reopened.commit(competitor, (competitor_chunk,), committed_at=21)
            with pytest.raises(ObjectNotFoundError):
                reopened.get_manifest(competitor.artifact_id)

    reopened = reopen_repository(None)
    repository = reopen_repository(compete_during_staging)
    winner, winner_chunk = _stage(
        repository, "checkpoint-a", "attempt-winner", b"winner", started_at=10
    )
    competitor, competitor_chunk = _stage(
        reopened, "checkpoint-a", "attempt-competitor", b"competitor", started_at=11
    )

    published = repository.commit(winner, (winner_chunk,), committed_at=20)
    assert reopened.get_manifest(winner.artifact_id).manifest_id == published.manifest_id
    with pytest.raises(ObjectPreconditionError, match="pointer changed"):
        reopened.commit(competitor, (competitor_chunk,), committed_at=21)


def test_posix_reader_detects_chunk_and_commit_marker_corruption(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repository"
    repository = POSIXArtifactRepository(root, _posix_policy())
    transaction, chunk = _stage(
        repository,
        "checkpoint-a",
        "attempt-a",
        b"correct-state",
        started_at=10,
    )
    manifest = repository.commit(transaction, (chunk,), committed_at=20)
    (root / chunk.object_key).write_bytes(b"corrupt")

    with pytest.raises(RepositoryCorruptionError, match="size mismatch"):
        repository.read_chunk(manifest, chunk)

    marker = root / "roots" / transaction.attempt_id / "COMMIT"
    marker.write_bytes(b"{}\n")
    with pytest.raises(RepositoryCorruptionError, match="marker"):
        repository.get_manifest("checkpoint-a")


def test_duplicate_chunk_and_stale_writer_conflicts_are_fail_closed(
    tmp_path: Path,
) -> None:
    repository = POSIXArtifactRepository(tmp_path / "repository", _posix_policy())
    first, first_chunk = _stage(
        repository,
        "checkpoint-a",
        "attempt-first",
        b"first",
        started_at=10,
    )
    stale, stale_chunk = _stage(
        repository,
        "checkpoint-a",
        "attempt-stale",
        b"stale",
        started_at=11,
    )
    with pytest.raises(RepositoryConflictError, match="already exists"):
        repository.write_chunk(first, "state", 0, 0, b"duplicate")
    repository.commit(first, (first_chunk,), committed_at=20)

    with pytest.raises(RepositoryConflictError, match="pointer changed"):
        repository.commit(stale, (stale_chunk,), committed_at=21)


def test_s3_contracts() -> None:
    client = InMemoryConditionalObjectClient(maximum_object_bytes=64 * 1024)
    created = client.create_object("qualification/value", b"one")
    with pytest.raises(ObjectPreconditionError, match="already exists"):
        client.create_object("qualification/value", b"duplicate")
    replaced = client.replace_object("qualification/value", b"two", created.etag)
    with pytest.raises(ObjectPreconditionError, match="conditional replace"):
        client.replace_object("qualification/value", b"three", created.etag)
    assert (
        client.read_object("qualification/value", maximum_bytes=3).metadata.etag
        == replaced.etag
    )

    repository = S3ArtifactRepository(
        client,
        _object_profile(),
        "qualification/repository",
        maximum_chunk_bytes=1024,
    )
    first, first_chunk = _stage(
        repository,
        "checkpoint-a",
        "attempt-first",
        b"first",
        started_at=10,
    )
    stale, stale_chunk = _stage(
        repository,
        "checkpoint-a",
        "attempt-stale",
        b"stale",
        started_at=11,
    )
    repository.commit(first, (first_chunk,), committed_at=20)
    with pytest.raises(ObjectPreconditionError):
        repository.commit(stale, (stale_chunk,), committed_at=21)
    client = InMemoryConditionalObjectClient(maximum_object_bytes=64 * 1024)
    repository = S3ArtifactRepository(
        client,
        _object_profile(),
        "qualification/guarded-repository",
        maximum_chunk_bytes=1024,
    )
    transaction, chunk = _stage(
        repository,
        "checkpoint-guarded",
        "attempt-guarded",
        b"guarded-state",
        started_at=5,
    )
    repository.commit(transaction, (chunk,), committed_at=10)
    repository.set_retention(
        "checkpoint-guarded",
        RetentionPolicy(
            keep_latest_commits=0,
            minimum_age_seconds=0,
            abandoned_attempt_grace_seconds=0,
        ),
    )
    repository.tombstone(
        "checkpoint-guarded",
        "eligible",
        created_at=20,
        eligible_at=20,
    )

    repository._acquire_artifact_guard("checkpoint-guarded")
    with pytest.raises(RepositoryConflictError, match="metadata is being modified"):
        repository.collect_garbage(now=30)
    assert (
        repository.read_bytes("checkpoint-guarded", "state", maximum_bytes=32)
        == b"guarded-state"
    )
    metadata = repository.artifact_guard_metadata("checkpoint-guarded")
    with pytest.raises(ValueError, match="worker-fencing evidence"):
        ArtifactGuardRecoveryAuthorization(
            repository.provider_id,
            "checkpoint-guarded",
            metadata.etag,
            "operator",
            "fence-evidence",
            30,
            worker_fenced=False,
        )
    wrong = ArtifactGuardRecoveryAuthorization(
        repository.provider_id,
        "checkpoint-guarded",
        metadata.etag + "-stale",
        "operator",
        "fence-evidence",
        30,
        worker_fenced=True,
    )
    with pytest.raises(RepositoryConflictError, match="changed after external fencing"):
        repository.recover_artifact_guard(wrong)
    authorization = ArtifactGuardRecoveryAuthorization(
        repository.provider_id,
        "checkpoint-guarded",
        metadata.etag,
        "operator",
        "fence-evidence",
        30,
        worker_fenced=True,
    )
    assert (
        ArtifactGuardRecoveryAuthorization.from_record(
            authorization.to_record()
        ).authorization_id
        == authorization.authorization_id
    )
    repository.recover_artifact_guard(authorization)

    lease = repository.acquire_lease(
        "checkpoint-guarded",
        "reader",
        lease_id="lease-guarded",
        issued_at=20,
        expires_at=40,
    )
    assert repository.collect_garbage(now=30).removed_attempt_ids == ()
    repository.release_lease(lease)
    report = repository.collect_garbage(now=31)
    assert report.removed_artifact_ids == ("checkpoint-guarded",)
    assert report.removed_attempt_ids == ("attempt-guarded",)
    client = InMemoryConditionalObjectClient(maximum_object_bytes=64 * 1024)
    repository = S3ArtifactRepository(
        client,
        _object_profile(),
        "qualification/repository",
        maximum_chunk_bytes=1024,
    )
    transaction, chunk = _stage(
        repository,
        "checkpoint-a",
        "attempt-a",
        b"bounded-state",
        started_at=10,
    )
    manifest = repository.commit(transaction, (chunk,), committed_at=20)
    value = client.read_object(chunk.object_key, maximum_bytes=1024)
    client.replace_object(chunk.object_key, b"bad", value.metadata.etag)

    with pytest.raises(RepositoryCorruptionError, match="size mismatch"):
        repository.read_chunk(manifest, chunk, maximum_plaintext_bytes=32)
    assert client.read_requests
    assert all(
        maximum > 0 and maximum <= 64 * 1024 for _, maximum in client.read_requests
    )
    with pytest.raises(RepositoryCorruptionError, match="plaintext bound"):
        repository.read_chunk(manifest, chunk, maximum_plaintext_bytes=4)


def test_provider_mismatch_and_unsupported_profiles_fail_closed(
    tmp_path: Path,
) -> None:
    bad_profile = HPCFilesystemProfile(
        "posix.unsupported",
        "unknown-parallel-fs",
        atomic_rename_same_filesystem=True,
        file_fsync=True,
        directory_fsync=False,
        advisory_locking=False,
        attempt_private_staging=True,
    )
    with pytest.raises(UnsupportedRepositoryProfileError, match="directory fsync"):
        POSIXRepositoryPolicy(bad_profile)

    first = POSIXArtifactRepository(tmp_path / "one", _posix_policy("posix.one"))
    second = POSIXArtifactRepository(tmp_path / "two", _posix_policy("posix.two"))
    transaction, chunk = _stage(
        first,
        "checkpoint-a",
        "attempt-a",
        b"state",
        started_at=10,
    )
    manifest = first.commit(transaction, (chunk,), committed_at=20)
    with pytest.raises(RepositoryConflictError, match="provider"):
        second.read_chunk(manifest, chunk)

    bad_object_profile = ObjectStoreProfile(
        "s3.unsupported",
        conditional_create=True,
        conditional_replace=False,
        strongly_consistent_reads=True,
        strongly_consistent_listing=True,
        multipart_free_objects=True,
        maximum_object_bytes=1024,
    )
    with pytest.raises(UnsupportedRepositoryProfileError, match="conditional replace"):
        S3ArtifactRepository(
            InMemoryConditionalObjectClient(maximum_object_bytes=1024),
            bad_object_profile,
            "bad/repository",
        )


def test_retention_removes_only_unreachable_history(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repository"
    repository = POSIXArtifactRepository(root, _posix_policy())
    first, first_chunk = _stage(
        repository,
        "checkpoint-a",
        "attempt-first",
        b"first",
        started_at=5,
    )
    repository.commit(first, (first_chunk,), committed_at=10)
    second, second_chunk = _stage(
        repository,
        "checkpoint-a",
        "attempt-second",
        b"second",
        started_at=15,
    )
    repository.commit(second, (second_chunk,), committed_at=20)
    repository.set_retention(
        "checkpoint-a",
        RetentionPolicy(
            keep_latest_commits=1,
            minimum_age_seconds=5,
            abandoned_attempt_grace_seconds=0,
        ),
    )

    report = repository.collect_garbage(now=30)

    assert report.removed_attempt_ids == ("attempt-first",)
    assert not (root / "roots" / "attempt-first").exists()
    assert (root / "roots" / "attempt-second").exists()
    assert repository.read_bytes("checkpoint-a", "state", maximum_bytes=16) == b"second"


def test_active_lease_and_legal_hold_pin_tombstoned_artifact(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repository"
    repository = POSIXArtifactRepository(root, _posix_policy())
    transaction, chunk = _stage(
        repository,
        "checkpoint-a",
        "attempt-a",
        b"state",
        started_at=5,
    )
    repository.commit(transaction, (chunk,), committed_at=10)
    repository.set_retention(
        "checkpoint-a",
        RetentionPolicy(
            keep_latest_commits=0,
            minimum_age_seconds=0,
            abandoned_attempt_grace_seconds=0,
        ),
    )
    lease = repository.acquire_lease(
        "checkpoint-a",
        "reader-a",
        lease_id="lease-a",
        issued_at=20,
        expires_at=40,
    )
    hold = repository.place_legal_hold(
        "checkpoint-a",
        "compliance",
        hold_id="hold-a",
        placed_at=20,
    )
    repository.tombstone(
        "checkpoint-a",
        "expired campaign",
        created_at=20,
        eligible_at=20,
    )

    assert repository.collect_garbage(now=30).removed_attempt_ids == ()
    expired = repository.collect_garbage(now=50)
    assert expired.expired_lease_ids == (lease.lease_id,)
    assert expired.removed_attempt_ids == ()
    repository.release_legal_hold(hold)
    collected = repository.collect_garbage(now=51)

    assert collected.removed_artifact_ids == ("checkpoint-a",)
    assert collected.removed_attempt_ids == ("attempt-a",)
    with pytest.raises(ObjectNotFoundError):
        repository.get_manifest("checkpoint-a")


def test_posix_concurrent_constructors_admit_same_missing_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repository"
    barrier = Barrier(5)
    mkdir = Path.mkdir

    def concurrent_mkdir(
        path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        if path == root and not parents:
            barrier.wait(timeout=10)
        mkdir(path, mode=mode, parents=parents, exist_ok=exist_ok)

    def open_repository(_: int) -> POSIXArtifactRepository:
        return POSIXArtifactRepository(root, _posix_policy())

    with monkeypatch.context() as guard:
        guard.setattr(Path, "mkdir", concurrent_mkdir)
        with ThreadPoolExecutor(max_workers=5) as executor:
            repositories = tuple(executor.map(open_repository, range(5)))
    transaction, chunk = _stage(
        repositories[0], "checkpoint", "concurrent-open", b"shared-state", started_at=1
    )
    manifest = repositories[0].commit(transaction, (chunk,), committed_at=2)
    for repository in repositories:
        assert repository.get_manifest("checkpoint").manifest_id == manifest.manifest_id
        assert (
            repository.read_bytes("checkpoint", "state", maximum_bytes=64)
            == b"shared-state"
        )


@pytest.mark.parametrize("replacement", ["file", "symlink"])
def test_posix_constructor_refuses_non_directory_created_during_root_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    root = tmp_path / "repository"
    outside = tmp_path / "outside"
    outside.mkdir()
    mkdir = Path.mkdir

    def racing_mkdir(
        path: Path, mode: int = 0o777, parents: bool = False, exist_ok: bool = False
    ) -> None:
        if path == root:
            if replacement == "file":
                path.write_bytes(b"not-a-directory")
            else:
                path.symlink_to(outside, target_is_directory=True)
        mkdir(path, mode=mode, parents=parents, exist_ok=exist_ok)

    with monkeypatch.context() as guard:
        guard.setattr(Path, "mkdir", racing_mkdir)
        if replacement == "file":
            with pytest.raises(FileExistsError):
                POSIXArtifactRepository(root, _posix_policy())
        else:
            with pytest.raises(ValueError, match="real directories"):
                POSIXArtifactRepository(root, _posix_policy())
    assert tuple(outside.iterdir()) == ()


def test_posix_repository_rejects_symlinked_ancestors_and_replaced_layout(
    tmp_path: Path,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    linked_parent = tmp_path / "linked-parent"
    linked_parent.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="real directories"):
        POSIXArtifactRepository(linked_parent / "repository", _posix_policy())

    root = tmp_path / "repository"
    repository = POSIXArtifactRepository(root, _posix_policy())
    (root / "locks" / "repository.lock").unlink()
    (root / "locks").rmdir()
    (root / "locks").symlink_to(outside, target_is_directory=True)
    with pytest.raises(RepositoryCorruptionError, match="layout"):
        repository.begin("checkpoint", "writer", started_at=1)

    second_root = tmp_path / "repository-replaced"
    second = POSIXArtifactRepository(second_root, _posix_policy("posix.replaced"))
    transaction, chunk = _stage(
        second,
        "checkpoint-a",
        "attempt-a",
        b"state",
        started_at=1,
    )
    second.commit(transaction, (chunk,), committed_at=2)
    (second_root / "artifacts").rename(second_root / "artifacts-original")
    (second_root / "artifacts").mkdir()
    with pytest.raises(RepositoryCorruptionError, match="layout"):
        second.get_manifest("checkpoint-a")


def _support(topology: str) -> SupportTuple:
    return SupportTuple(
        "artifact.restart",
        {
            "topology": topology,
            "precision": "float64",
            "layout": "canonical-bytes",
        },
    )


def test_same_and_topology_change_restart_admission_is_exact() -> None:
    source = _support("two-shards")
    target = _support("four-shards")
    same = TopologyRestartRelation(source, source, "bitwise")
    changed = TopologyRestartRelation(
        source,
        target,
        "tolerance",
        absolute_tolerance=1.0e-12,
        relative_tolerance=1.0e-10,
    )
    strict = TopologyRestartPolicy(allow_topology_change=False)
    qualified = TopologyRestartPolicy(
        allow_topology_change=True,
        allow_tolerance_restart=True,
        maximum_absolute_tolerance=1.0e-12,
        maximum_relative_tolerance=1.0e-10,
    )
    unsupported = TopologyRestartRelation(
        source,
        target,
        "unsupported",
        reason="layout conversion has no qualification evidence",
    )

    assert admit_topology_restart(same, strict).admitted
    assert not admit_topology_restart(changed, strict).admitted
    assert admit_topology_restart(changed, qualified).admitted
    assert not admit_topology_restart(unsupported, qualified).admitted


def test_restore_plan_rejects_chunk_holes_and_mapping_overlaps() -> None:
    support = _support("canonical")
    relation = TopologyRestartRelation(support, support, "bitwise")
    policy = TopologyRestartPolicy(allow_topology_change=False)
    admission = admit_topology_restart(relation, policy)
    first = CanonicalRestartChunk("state", 0, 4, hashlib.sha256(b"abcd").hexdigest())
    hole = CanonicalRestartChunk("state", 5, 3, hashlib.sha256(b"fgh").hexdigest())
    destination = DestinationShard("destination", "state", 0, 8)
    with pytest.raises(ValueError, match="hole"):
        prepare_direct_restore(
            relation,
            policy,
            (first, hole),
            (destination,),
        )

    second = CanonicalRestartChunk("state", 4, 4, hashlib.sha256(b"efgh").hexdigest())
    overlapping = (
        RestartChunkMapping(first.chunk_id, 0, "destination", 0, 4),
        RestartChunkMapping(second.chunk_id, 0, "destination", 3, 4),
    )
    with pytest.raises(ValueError, match="canonical payload coordinates|overlap"):
        DirectRestorePlan(
            relation,
            admission,
            (first, second),
            (destination,),
            overlapping,
        )


def test_direct_restore_repartitions_without_execution_cache_or_global_gather() -> None:
    support = _support("canonical")
    relation = TopologyRestartRelation(support, support, "bitwise")
    policy = TopologyRestartPolicy(allow_topology_change=False)
    source_payloads = (b"abcd", b"efgh")
    sources = (
        CanonicalRestartChunk(
            "state",
            0,
            4,
            hashlib.sha256(source_payloads[0]).hexdigest(),
        ),
        CanonicalRestartChunk(
            "state",
            4,
            4,
            hashlib.sha256(source_payloads[1]).hexdigest(),
        ),
        CanonicalRestartChunk(
            "compiled-cache",
            0,
            3,
            hashlib.sha256(b"jit").hexdigest(),
            payload_class="execution-cache",
        ),
    )
    destinations = (
        DestinationShard("destination-0", "state", 0, 3),
        DestinationShard("destination-1", "state", 3, 5),
    )
    plan = prepare_direct_restore(relation, policy, sources, destinations)
    source_data = {
        plan.source_chunks[0].chunk_id: source_payloads[0],
        plan.source_chunks[1].chunk_id: source_payloads[1],
    }
    output = {item.shard_id: bytearray(item.byte_count) for item in destinations}
    requested: list[int] = []

    def read_range(chunk: Any, offset: int, count: int) -> bytes:
        requested.append(count)
        return source_data[chunk.chunk_id][offset : offset + count]

    def write_range(shard: Any, offset: int, payload: bytes) -> None:
        output[shard.shard_id][offset : offset + len(payload)] = payload

    report = execute_direct_restore(plan, read_range, write_range)

    assert plan.excludes_execution_cache
    assert all(item.payload_class == "restart-state" for item in plan.source_chunks)
    assert bytes(output["destination-0"]) == b"abc"
    assert bytes(output["destination-1"]) == b"defgh"
    assert report.transferred_bytes == 8
    assert max(requested) <= 4
