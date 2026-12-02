#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import hashlib
import json
import math
import os
import secrets
import stat
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax.typing import PyTree

from .._array_archive import (
    DEFAULT_ARRAY_ARCHIVE_LIMITS,
    pack_array_tree,
    unpack_array_tree,
)
from .._execution_resources import ResourceRequest
from .._execution_sampling import PhaseMemoryEvidence, PhaseMemorySampler
from .._fingerprint import canonical_fingerprint, canonical_json
from .._host_io import (
    descriptor_relative_path,
    link_at,
    list_directory,
    open_directory_descriptor,
    open_file_at,
    require_owned_directory,
    stat_at,
    sync_directory,
    unlink_at,
)
from .._iteration import (
    bind_iteration_scope,
    IterationCapabilities,
    IterationCoordinates,
    IterationPhase,
    IterationPlan,
    IterationRecord,
    IterationScope,
    IterationSession,
    IterationSessionState,
)
from .._publication import publish_bytes
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._tree_math import tree_where
from .._validation import canonical_identifier
from ..lifecycle._archive import decode_logical_arrays, encode_logical_arrays
from ..lifecycle._chunk_repository import (
    ArtifactManifest,
    ArtifactRepository,
    CheckpointResourcePolicy,
    ChunkRecord,
    RepositoryConflictError,
    RepositoryCorruptionError,
    RepositoryTransaction,
)
from ..lifecycle._migration import MigrationReport
from ..lifecycle._repository import ObjectNotFoundError
from ..lifecycle._resolved_run import ResolvedRunSpec
from ..logging import emit
from ..typing import checked, parse
from ._fixed_step import (
    _canonical_structured_state,
    _state_dtype,
    AbstractFixedStepMethod,
    FixedStepEvidenceRetention,
    inactive_fixed_step_retry,
    RetriedFixedStepResult,
    retry_fixed_step,
    RobustRetryPolicy,
)
from ._runtime_lifecycle import (
    _unpack_state_tree,
    AcceptedStepTriggerGraph,
    AcceptedStepTriggerGraphState,
    ByteBoundedAsyncPublisher,
    ExactTimeSchedule,
    read_runtime_checkpoint,
    restore_runtime_checkpoint_arrays,
    RuntimeCheckpointEncodingPlan,
    RuntimeCheckpointEnvelope,
    RuntimeIdentityInventory,
    RuntimeMigrationReceipt,
    RuntimeRestartRelation,
    StreamingMomentPlan,
    StreamingMomentState,
    verify_runtime_checkpoint_envelope,
    write_runtime_checkpoint,
)
from ._step_control import AbstractStepSizeController


RunStatus = Literal["ready", "running", "completed", "failed", "canceled"]
ProductionTriggerAction: TypeAlias = Literal["checkpoint", "publish", "stop"]


def _finite_array_tree(state: Any, /) -> Array:
    leaves = jax.tree.leaves(state)
    if not leaves:
        raise ValueError("Production state must contain array leaves.")
    return jnp.all(jnp.stack(tuple(jnp.all(jnp.isfinite(leaf)) for leaf in leaves)))


def _canonical_auxiliary_tree(tree: Any, role: str, /) -> Any:
    leaves, treedef = jax.tree.flatten(tree)
    if any(not eqx.is_array(leaf) for leaf in leaves):
        raise TypeError(f"Production {role} must be an array-only PyTree.")
    return jax.tree.unflatten(treedef, tuple(jnp.asarray(leaf) for leaf in leaves))


_JSON_FILE_LIMIT = 65_536


def _entry_exists(directory_descriptor: int, name: str, /) -> bool:
    try:
        stat_at(directory_descriptor, name)
    except FileNotFoundError:
        return False
    return True


def _read_regular_file_at(
    directory_descriptor: int, name: str, maximum_bytes: int, /
) -> bytes:
    descriptor = open_file_at(directory_descriptor, name)
    try:
        information = os.fstat(descriptor)
        if not stat.S_ISREG(information.st_mode):
            raise ValueError("Checkpoint metadata must be a regular file.")
        if information.st_size > maximum_bytes:
            raise ValueError("Checkpoint metadata exceeds its byte limit.")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            payload = stream.read(maximum_bytes + 1)
        if len(payload) > maximum_bytes:
            raise ValueError("Checkpoint metadata exceeds its byte limit.")
        return payload
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def _regular_file_identity_at(
    directory_descriptor: int,
    name: str,
    maximum_bytes: int,
    /,
) -> tuple[int, str]:
    descriptor = open_file_at(directory_descriptor, name)
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise ValueError("Checkpoint payload must be a regular file.")
        if before.st_size <= 0 or before.st_size > maximum_bytes:
            raise ValueError("Checkpoint payload size is outside its durable bound.")
        digest = hashlib.sha256()
        size = 0
        while chunk := os.read(descriptor, min(1_048_576, maximum_bytes - size + 1)):
            size += len(chunk)
            if size > maximum_bytes:
                raise ValueError("Checkpoint payload exceeds its durable byte bound.")
            digest.update(chunk)
        after = os.fstat(descriptor)
        if (
            size != before.st_size
            or size != after.st_size
            or before.st_dev != after.st_dev
            or before.st_ino != after.st_ino
        ):
            raise ValueError("Checkpoint payload changed during integrity verification.")
        return size, digest.hexdigest()
    finally:
        os.close(descriptor)


def _read_json_at(
    directory_descriptor: int, name: str, maximum_bytes: int, /
) -> Mapping[str, Any]:
    payload = _read_regular_file_at(directory_descriptor, name, maximum_bytes)
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("Checkpoint metadata is not valid JSON.") from error
    if not isinstance(value, Mapping):
        raise ValueError("Checkpoint metadata must be a JSON object.")
    return value


def _write_json_atomic_at(
    directory_descriptor: int,
    name: str,
    payload: Mapping[str, Any],
    /,
) -> None:
    encoded = (json.dumps(payload, allow_nan=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    if len(encoded) > _JSON_FILE_LIMIT:
        raise ValueError("Checkpoint metadata exceeds its byte limit.")
    publish_bytes(
        descriptor_relative_path(directory_descriptor, name),
        encoded,
        maximum_bytes=_JSON_FILE_LIMIT,
        mode="atomic_replace",
    )


def _validate_json_nesting(payload: str, maximum: int, /) -> None:
    depth = 0
    in_string = False
    escaped = False
    for character in payload:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
        elif character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > maximum:
                raise ValueError("Repository JSON exceeds its nesting limit.")
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise ValueError("Repository JSON nesting is invalid.")


class ProductionCaseManifest(StrictModule, NonTrainableState):
    """Case identity every checkpoint of a production run binds.

    With an ``inventory`` the method, precision, topology and geometry
    identities are the inventory's own, and a restore whose inventory differs
    in any role is refused with the stale roles before a value is used.
    """

    inventory: RuntimeIdentityInventory | None
    problem_id: str = eqx.field(static=True)
    method_id: str = eqx.field(static=True)
    precision_id: str = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)
    geometry_layout_id: str = eqx.field(static=True)
    backend: str = eqx.field(static=True)
    dtype: str = eqx.field(static=True)
    manifest_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        /,
        *,
        problem_id: str,
        method_id: str,
        precision_id: str,
        topology_id: str,
        geometry_layout_id: str,
        dtype: str,
        inventory: RuntimeIdentityInventory | None = None,
    ) -> None:
        values = tuple(
            str(value)
            for value in (
                problem_id,
                method_id,
                precision_id,
                topology_id,
                geometry_layout_id,
                dtype,
            )
        )
        if any(not value for value in values):
            raise ValueError("Production case manifest identities are required.")
        if inventory is not None and (
            inventory.identity("method") != values[1]
            or inventory.identity("precision") != values[2]
            or inventory.topology_id != values[3]
            or inventory.geometry_layout_id != values[4]
        ):
            raise ValueError(
                "Production case identities do not match their identity inventory."
            )
        backend = jax.default_backend()
        (
            self.problem_id,
            self.method_id,
            self.precision_id,
            self.topology_id,
            self.geometry_layout_id,
            self.dtype,
        ) = values
        self.inventory = inventory
        self.backend = backend
        identity = {
            "kind": "production-case-manifest",
            "problem": self.problem_id,
            "method": self.method_id,
            "precision": self.precision_id,
            "topology": self.topology_id,
            "geometry_layout": self.geometry_layout_id,
            "backend": backend,
            "dtype": self.dtype,
        }
        if inventory is not None:
            identity["inventory"] = inventory.inventory_id
        self.manifest_id = canonical_fingerprint(identity)

    @classmethod
    @checked
    def from_inventory(
        cls,
        inventory: RuntimeIdentityInventory,
        /,
        *,
        problem_id: str,
        dtype: str,
    ) -> ProductionCaseManifest:
        """Case manifest whose compatibility identities are the inventory's."""
        method = inventory.identity("method")
        precision = inventory.identity("precision")
        if method is None or precision is None:
            raise ValueError("Runtime inventories always bind method and precision.")
        return cls(
            problem_id=problem_id,
            method_id=method,
            precision_id=precision,
            topology_id=inventory.topology_id,
            geometry_layout_id=inventory.geometry_layout_id,
            dtype=dtype,
            inventory=inventory,
        )


class CheckpointGenerationPolicy(StrictModule, NonTrainableState):
    retention: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(self, retention: int = 3, /) -> None:
        retention_ = int(retention)
        if retention_ <= 0:
            raise ValueError("Checkpoint retention must be positive.")
        self.retention = retention_
        self.policy_id = canonical_fingerprint(
            {"kind": "checkpoint-generation-policy", "retention": retention_}
        )


@dataclass(frozen=True, slots=True)
class CheckpointCommitReceipt:
    """Content-bound evidence issued only after a durable checkpoint publication."""

    store_id: str
    checkpoint_id: str
    content_digest: str
    runtime_id: str
    generation: int
    accepted_step: int
    commit_id: str
    commit_locator: str
    durable_size_bytes: int
    durable_sha256: str
    receipt_id: str = field(init=False)

    def __post_init__(self) -> None:
        digests = (
            self.store_id,
            self.checkpoint_id,
            self.content_digest,
            self.runtime_id,
            self.commit_id,
            self.durable_sha256,
        )
        if any(
            type(value) is not str
            or len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
            for value in digests
        ):
            raise ValueError("Checkpoint receipt content identities are invalid.")
        if (
            type(self.generation) is not int
            or self.generation < 0
            or type(self.accepted_step) is not int
            or self.accepted_step < 0
        ):
            raise ValueError("Checkpoint receipt generation or accepted step is invalid.")
        if type(self.durable_size_bytes) is not int or self.durable_size_bytes <= 0:
            raise ValueError("Checkpoint receipt durable byte size is invalid.")
        if (
            type(self.commit_locator) is not str
            or not self.commit_locator
            or self.commit_locator != self.commit_locator.strip()
        ):
            raise ValueError("Checkpoint receipt commit locator is invalid.")
        object.__setattr__(
            self,
            "receipt_id",
            canonical_fingerprint(
                {
                    "kind": "checkpoint-commit-receipt",
                    "store": self.store_id,
                    "checkpoint": self.checkpoint_id,
                    "content": self.content_digest,
                    "runtime": self.runtime_id,
                    "generation": self.generation,
                    "accepted_step": self.accepted_step,
                    "commit": self.commit_id,
                    "locator": self.commit_locator,
                    "durable_size_bytes": self.durable_size_bytes,
                    "durable_sha256": self.durable_sha256,
                }
            ),
        )


_MIGRATION_RECORD_KEYS = frozenset(
    {
        "kind",
        "source",
        "target",
        "transport_id",
        "receipt_id",
        "source_checkpoint_id",
        "accepted_step",
        "state",
    }
)


@dataclass(frozen=True, slots=True)
class CheckpointMigrationRecord:
    """One committed migration in a repository checkpoint's restart lineage.

    The record is written atomically with the ``restart-lineage`` snapshot of
    the restore that crossed ``receipt`` and is carried by every later
    snapshot of the artifact. ``source_checkpoint_id`` and ``accepted_step``
    name the transported checkpoint; ``source_state(template)`` restores that
    checkpoint's accepted state (for a support epoch, the held anchor the
    successor was rebased at) into the source owners' exact template.
    """

    receipt: RuntimeMigrationReceipt
    source_checkpoint_id: str
    accepted_step: int
    state_specification: Mapping[str, Any]
    state_arrays: Mapping[str, np.ndarray]
    encoding_plan: RuntimeCheckpointEncodingPlan

    def source_state(self, template: Any, /) -> Any:
        """The transported checkpoint's accepted state in ``template``'s layout."""
        return _unpack_state_tree(
            self.state_specification, self.state_arrays, template, self.encoding_plan
        )

    def to_record(self, /) -> dict[str, Any]:
        receipt = self.receipt
        return {
            "kind": receipt.kind,
            "source": receipt.source.record(),
            "target": receipt.target.record(),
            "transport_id": receipt.transport_id,
            "receipt_id": receipt.receipt_id,
            "source_checkpoint_id": self.source_checkpoint_id,
            "accepted_step": self.accepted_step,
            "state": dict(self.state_specification),
        }

    @classmethod
    def from_record(
        cls,
        record: Any,
        arrays: Mapping[str, np.ndarray],
        encoding_plan: RuntimeCheckpointEncodingPlan,
        /,
    ) -> CheckpointMigrationRecord:
        """Rebuild one archived lineage record, refusing an unbound receipt."""
        if not isinstance(record, Mapping) or set(record) != _MIGRATION_RECORD_KEYS:
            raise ValueError("Repository checkpoint migration record is invalid.")
        specification = record["state"]
        names = (
            specification.get("arrays") if isinstance(specification, Mapping) else None
        )
        accepted_step = record["accepted_step"]
        if (
            not isinstance(names, list)
            or any(not isinstance(name, str) or name not in arrays for name in names)
            or type(accepted_step) is not int
            or accepted_step < 0
            or not isinstance(record["source_checkpoint_id"], str)
            or not isinstance(record["transport_id"], str)
        ):
            raise ValueError("Repository checkpoint migration record is invalid.")
        receipt = RuntimeMigrationReceipt(
            record["kind"],
            RuntimeIdentityInventory.from_record(record["source"]),
            RuntimeIdentityInventory.from_record(record["target"]),
            transport_id=record["transport_id"],
        )
        if receipt.receipt_id != record["receipt_id"]:
            raise ValueError("Repository migration record does not bind its receipt.")
        return cls(
            receipt,
            record["source_checkpoint_id"],
            accepted_step,
            dict(specification),
            {name: arrays[name] for name in names},
            encoding_plan,
        )


class DurableCheckpointStore:
    """Descriptor-confined, crash-consistent checkpoint generations.

    The shared host-I/O owner enforces current ownership (POSIX permissions or
    Windows owner/DACL), no-follow admission, and durable namespace updates.
    Unsupported or failed filesystem synchronization never issues a receipt.
    This store is distinct from the explicitly POSIX artifact-repository backend.
    Immutable archive names are published by exclusive hard link and staged-name
    removal before directory synchronization and commit-pointer publication;
    filesystem-specific exclusive rename flags are not required.
    """

    _POINTER_KEYS = frozenset(
        {
            "generation",
            "accepted_step",
            "checkpoint",
            "checkpoint_id",
            "content_digest",
            "manifest_id",
            "runtime_id",
            "encoding_id",
            "store_id",
            "archive_size_bytes",
            "archive_sha256",
            "commit_id",
            "inventory",
        }
    )

    def __init__(
        self,
        root: str | Path,
        manifest: ProductionCaseManifest,
        policy: CheckpointGenerationPolicy,
        /,
        *,
        encoding_plan: RuntimeCheckpointEncodingPlan | None = None,
    ) -> None:
        self._root_descriptor = -1
        if not isinstance(manifest, ProductionCaseManifest) or not isinstance(
            policy, CheckpointGenerationPolicy
        ):
            raise TypeError("Checkpoint store requires manifest and policy.")
        encoding = (
            RuntimeCheckpointEncodingPlan() if encoding_plan is None else encoding_plan
        )
        if not isinstance(encoding, RuntimeCheckpointEncodingPlan):
            raise TypeError(
                "encoding_plan must be RuntimeCheckpointEncodingPlan or None."
            )
        self.root = Path(root)
        root_descriptor = open_directory_descriptor(self.root, create=True)
        try:
            require_owned_directory(root_descriptor)
        except BaseException:
            os.close(root_descriptor)
            raise
        self._root_descriptor = root_descriptor
        self.manifest = manifest
        self.policy = policy
        self.encoding_plan = encoding
        self.store_id = canonical_fingerprint(
            {
                "kind": "durable-checkpoint-store",
                "manifest": manifest.manifest_id,
                "policy": policy.policy_id,
                "encoding": encoding.encoding_id,
            }
        )

    def close(self) -> None:
        descriptor = self._root_descriptor
        if descriptor >= 0:
            self._root_descriptor = -1
            os.close(descriptor)

    def __del__(self) -> None:
        self.close()

    @staticmethod
    def _generation_name(generation: int) -> str:
        return f"generation-{generation:08d}.phx"

    def _read_pointer(self) -> dict[str, Any]:
        if not _entry_exists(self._root_descriptor, "committed.json"):
            raise FileNotFoundError("No committed checkpoint generation exists.")
        payload = dict(
            _read_json_at(self._root_descriptor, "committed.json", _JSON_FILE_LIMIT)
        )
        if set(payload) != self._POINTER_KEYS:
            raise ValueError("Committed checkpoint pointer schema is corrupt.")
        generation = payload["generation"]
        accepted_step = payload["accepted_step"]
        if (
            type(generation) is not int
            or generation < 0
            or type(accepted_step) is not int
            or accepted_step < 0
        ):
            raise ValueError(
                "Committed checkpoint generation or accepted step is corrupt."
            )
        if payload["checkpoint"] != self._generation_name(generation):
            raise ValueError("Committed checkpoint pointer path is stale or unsafe.")
        identities = (
            "checkpoint_id",
            "content_digest",
            "manifest_id",
            "runtime_id",
            "encoding_id",
            "store_id",
            "archive_sha256",
            "commit_id",
        )
        if any(
            type(payload[name]) is not str
            or len(payload[name]) != 64
            or any(character not in "0123456789abcdef" for character in payload[name])
            for name in identities
        ):
            raise ValueError("Committed checkpoint pointer identity is corrupt.")
        if (
            type(payload["archive_size_bytes"]) is not int
            or payload["archive_size_bytes"] <= 0
            or payload["archive_size_bytes"]
            > DEFAULT_ARRAY_ARCHIVE_LIMITS.max_container_bytes
        ):
            raise ValueError("Committed checkpoint archive size is corrupt.")
        if payload["inventory"] is not None and not isinstance(
            payload["inventory"], Mapping
        ):
            raise ValueError("Committed checkpoint inventory is corrupt.")
        commit_id = payload.pop("commit_id")
        expected_commit_id = canonical_fingerprint(
            {"kind": "durable-checkpoint-commit", **payload}
        )
        payload["commit_id"] = commit_id
        if commit_id != expected_commit_id:
            raise ValueError("Committed checkpoint pointer identity is corrupt.")
        return payload

    def _receipt(self, pointer: Mapping[str, Any], /) -> CheckpointCommitReceipt:
        return CheckpointCommitReceipt(
            self.store_id,
            pointer["checkpoint_id"],
            pointer["content_digest"],
            pointer["runtime_id"],
            pointer["generation"],
            pointer["accepted_step"],
            pointer["commit_id"],
            pointer["checkpoint"],
            pointer["archive_size_bytes"],
            pointer["archive_sha256"],
        )

    @checked
    def verify_commit(
        self, receipt: CheckpointCommitReceipt, /
    ) -> CheckpointCommitReceipt:
        """Verify a receipt against the currently published durable pointer."""

        pointer = self._read_pointer()
        expected = self._receipt(pointer)
        if receipt != expected:
            raise ValueError("Checkpoint receipt does not match durable store state.")
        archive_size, archive_sha256 = _regular_file_identity_at(
            self._root_descriptor,
            pointer["checkpoint"],
            DEFAULT_ARRAY_ARCHIVE_LIMITS.max_container_bytes,
        )
        if (
            archive_size != receipt.durable_size_bytes
            or archive_sha256 != receipt.durable_sha256
        ):
            raise ValueError("Durable checkpoint archive integrity changed.")
        return expected

    @checked
    def receipt_for(
        self, envelope: RuntimeCheckpointEnvelope, /
    ) -> CheckpointCommitReceipt:
        receipt = self.verify_commit(self._receipt(self._read_pointer()))
        if (
            receipt.checkpoint_id != envelope.checkpoint_id
            or receipt.content_digest != envelope.content_digest
            or receipt.runtime_id != envelope.runtime_id
            or receipt.accepted_step != int(np.asarray(envelope.step_index))
        ):
            raise ValueError("Durable checkpoint does not match the runtime envelope.")
        return receipt

    @checked
    def generation_for_commit(self, envelope: RuntimeCheckpointEnvelope, /) -> int:
        """Select the store sequence without conflating it with accepted steps."""

        if not _entry_exists(self._root_descriptor, "committed.json"):
            return 0
        current = self.verify_commit(self._receipt(self._read_pointer()))
        if (
            current.checkpoint_id == envelope.checkpoint_id
            and current.content_digest == envelope.content_digest
            and current.runtime_id == envelope.runtime_id
            and current.accepted_step == int(np.asarray(envelope.step_index))
        ):
            return current.generation
        return current.generation + 1

    def commit(
        self,
        generation: int,
        envelope: RuntimeCheckpointEnvelope,
        /,
    ) -> CheckpointCommitReceipt:
        if isinstance(generation, bool):
            raise TypeError("Checkpoint generation must be an integer.")
        generation_ = int(generation)
        if generation_ < 0 or not isinstance(envelope, RuntimeCheckpointEnvelope):
            raise ValueError("Checkpoint generation or envelope is invalid.")
        verify_runtime_checkpoint_envelope(envelope)
        if (
            envelope.mesh_id != self.manifest.topology_id
            or envelope.method_id != self.manifest.method_id
            or envelope.precision_id != self.manifest.precision_id
            or envelope.topology_epoch_id != self.manifest.geometry_layout_id
            or envelope.encoding_plan.encoding_id != self.encoding_plan.encoding_id
            or (None if envelope.inventory is None else envelope.inventory.inventory_id)
            != (
                None
                if self.manifest.inventory is None
                else self.manifest.inventory.inventory_id
            )
        ):
            raise ValueError("Checkpoint envelope does not belong to this store.")
        if _entry_exists(self._root_descriptor, "committed.json"):
            current = self._read_pointer()
            if generation_ == current["generation"] and (
                envelope.checkpoint_id == current["checkpoint_id"]
                and envelope.content_digest == current["content_digest"]
                and envelope.runtime_id == current["runtime_id"]
            ):
                return self.verify_commit(self._receipt(current))
            if generation_ <= current["generation"]:
                raise ValueError("Checkpoint generations must increase monotonically.")
        target_name = self._generation_name(generation_)
        if _entry_exists(self._root_descriptor, target_name):
            raise FileExistsError(
                "Checkpoint generation already exists and is immutable."
            )
        temporary_name = f".{target_name}.{secrets.token_hex(16)}.archive"
        try:
            write_runtime_checkpoint(
                descriptor_relative_path(self._root_descriptor, temporary_name),
                envelope,
            )
            archive_size, archive_sha256 = _regular_file_identity_at(
                self._root_descriptor,
                temporary_name,
                DEFAULT_ARRAY_ARCHIVE_LIMITS.max_container_bytes,
            )
            link_at(self._root_descriptor, temporary_name, target_name)
            unlink_at(self._root_descriptor, temporary_name)
            sync_directory(self._root_descriptor)
        finally:
            try:
                unlink_at(self._root_descriptor, temporary_name)
            except FileNotFoundError:
                pass
        pointer = {
            "generation": generation_,
            "accepted_step": int(np.asarray(envelope.step_index)),
            "checkpoint": target_name,
            "checkpoint_id": envelope.checkpoint_id,
            "content_digest": envelope.content_digest,
            "manifest_id": self.manifest.manifest_id,
            "runtime_id": envelope.runtime_id,
            "encoding_id": self.encoding_plan.encoding_id,
            "store_id": self.store_id,
            "archive_size_bytes": archive_size,
            "archive_sha256": archive_sha256,
            "inventory": None
            if envelope.inventory is None
            else envelope.inventory.record(),
        }
        pointer["commit_id"] = canonical_fingerprint(
            {"kind": "durable-checkpoint-commit", **pointer}
        )
        _write_json_atomic_at(self._root_descriptor, "committed.json", pointer)
        generations = sorted(
            name
            for name in list_directory(self._root_descriptor)
            if len(name) == len("generation-00000000.phx")
            and name.startswith("generation-")
            and name.endswith(".phx")
            and name[11:19].isdigit()
        )
        for obsolete in generations[: -self.policy.retention]:
            unlink_at(self._root_descriptor, obsolete)
        if len(generations) > self.policy.retention:
            sync_directory(self._root_descriptor)
        return self.verify_commit(self._receipt(pointer))

    def latest(
        self,
        state_template: Any,
        /,
        *,
        controller_template: Any = (),
        observer_templates: Sequence[Any] = (),
        rng_template: Any = (),
        runtime_id: str | None = None,
    ) -> RuntimeCheckpointEnvelope:
        pointer = self._read_pointer()
        # A stale or foreign inventory names its changed roles before anything
        # else of the checkpoint is read or used.
        RuntimeRestartRelation.identity(self.manifest.topology_id).admit_inventory(
            None
            if pointer["inventory"] is None
            else RuntimeIdentityInventory.from_record(pointer["inventory"]),
            self.manifest.inventory,
        )
        if (
            pointer["store_id"] != self.store_id
            or pointer["manifest_id"] != self.manifest.manifest_id
        ):
            raise ValueError("Committed checkpoint belongs to another store.")
        if pointer["encoding_id"] != self.encoding_plan.encoding_id:
            raise ValueError("Committed checkpoint encoding identity changed.")
        if runtime_id is not None and pointer["runtime_id"] != str(runtime_id):
            raise ValueError("Committed checkpoint belongs to another prepared runtime.")
        envelope = read_runtime_checkpoint(
            descriptor_relative_path(self._root_descriptor, pointer["checkpoint"]),
            state_template=state_template,
            mesh_id=self.manifest.topology_id,
            method_id=self.manifest.method_id,
            precision_id=self.manifest.precision_id,
            topology_epoch_id=self.manifest.geometry_layout_id,
            controller_template=controller_template,
            observer_templates=observer_templates,
            rng_template=rng_template,
            runtime_id=pointer["runtime_id"],
            encoding_plan=self.encoding_plan,
            inventory=self.manifest.inventory,
        )
        if (
            envelope.checkpoint_id != pointer["checkpoint_id"]
            or envelope.content_digest != pointer["content_digest"]
            or int(np.asarray(envelope.step_index)) != pointer["accepted_step"]
        ):
            raise ValueError("Committed checkpoint pointer checksum is stale.")
        self.verify_commit(self._receipt(pointer))
        return envelope

    def commit_terminal(self, payload: Mapping[str, Any], /) -> None:
        _write_json_atomic_at(self._root_descriptor, "terminal.json", payload)


@dataclass(frozen=True, slots=True)
class _RepositoryOutboxEvent:
    event_id: str
    cursor: int
    state: Any
    delivered: bool


@dataclass(frozen=True, slots=True)
class _CheckpointSidecars:
    """Outbox, terminal and lineage published by one repository pointer."""

    events: tuple[_RepositoryOutboxEvent, ...] = ()
    terminal: Mapping[str, Any] | None = None
    lineage: tuple[CheckpointMigrationRecord, ...] = ()


class ArtifactCheckpointStore:
    """Repository-backed logical checkpoints with a transactional output outbox."""

    transactional_outbox = True

    @checked
    def __init__(
        self,
        repository: ArtifactRepository,
        manifest: ProductionCaseManifest,
        policy: CheckpointGenerationPolicy,
        resolved_run_spec: ResolvedRunSpec,
        /,
        *,
        writer_id: str,
        resource_request: ResourceRequest,
        artifact_id: str | None = None,
        encoding_plan: RuntimeCheckpointEncodingPlan | None = None,
    ) -> None:
        if not isinstance(manifest, ProductionCaseManifest) or not isinstance(
            policy, CheckpointGenerationPolicy
        ):
            raise TypeError("Artifact checkpoint store requires manifest and policy.")
        if resource_request.resource_id != resolved_run_spec.resource_policy_id:
            raise ValueError(
                "Resolved resource policy does not match the checkpoint request."
            )
        required_methods = (
            "begin",
            "write_chunk",
            "commit",
            "get_manifest",
            "read_chunk",
        )
        if any(
            not callable(getattr(repository, name, None)) for name in required_methods
        ):
            raise TypeError("repository does not implement ArtifactRepository.")
        if not hasattr(repository, "support_tuple"):
            raise TypeError("repository does not expose its exact support tuple.")
        provider_id = str(getattr(repository, "provider_id", ""))
        if provider_id != resolved_run_spec.repository_id:
            raise ValueError("Resolved repository identity does not match the provider.")
        support_tuple_id = str(getattr(repository.support_tuple, "support_tuple_id", ""))
        deployment_tuple_ids = tuple(
            sorted(
                dependency.support_tuple_id
                for dependency in resolved_run_spec.deployment_dependencies
            )
        )
        if not support_tuple_id or support_tuple_id not in deployment_tuple_ids:
            raise ValueError(
                "Repository support tuple was not admitted by deployment dependencies."
            )
        if resolved_run_spec.checkpoint_policy_id != policy.policy_id:
            raise ValueError(
                "Resolved checkpoint policy does not match the store policy."
            )
        maximum = int(getattr(repository, "maximum_chunk_bytes", 0))
        maximum_manifest = int(getattr(repository, "maximum_metadata_bytes", 0))
        if maximum <= 0 or maximum_manifest <= 0:
            raise ValueError(
                "Repository chunk and metadata byte limits must be positive."
            )
        checkpoint_resources = CheckpointResourcePolicy.from_resource_request(
            resource_request,
            maximum_manifest_bytes=maximum_manifest,
            maximum_chunk_bytes=maximum,
        )
        encoding = (
            RuntimeCheckpointEncodingPlan() if encoding_plan is None else encoding_plan
        )
        if not isinstance(encoding, RuntimeCheckpointEncodingPlan):
            raise TypeError(
                "encoding_plan must be RuntimeCheckpointEncodingPlan or None."
            )
        writer = str(writer_id)
        if not writer:
            raise ValueError("Repository checkpoint writer_id must be nonempty.")
        artifact = (
            canonical_fingerprint(
                {
                    "kind": "production-checkpoint-artifact",
                    "case": manifest.manifest_id,
                    "resolved_run": resolved_run_spec.spec_id,
                }
            )
            if artifact_id is None
            else str(artifact_id)
        )
        if not artifact:
            raise ValueError("Repository checkpoint artifact_id must be nonempty.")
        self.repository = repository
        self.manifest = manifest
        self.policy = policy
        self.resolved_run_spec = resolved_run_spec
        self.writer_id = writer
        self.artifact_id = artifact
        self.encoding_plan = encoding
        self.resource_request = resource_request
        self.checkpoint_resources = checkpoint_resources
        self.repository_support_tuple_id = support_tuple_id
        self.deployment_support_tuple_ids = deployment_tuple_ids
        self.store_id = canonical_fingerprint(
            {
                "kind": "artifact-checkpoint-store",
                "artifact": artifact,
                "provider": provider_id,
                "repository_support_tuple": support_tuple_id,
                "deployment_support_tuples": deployment_tuple_ids,
                "resolved_run": resolved_run_spec.spec_id,
                "policy": policy.policy_id,
                "encoding": encoding.encoding_id,
                "checkpoint_resources": checkpoint_resources.policy_id,
            }
        )
        self._maximum_manifest_bytes = maximum_manifest
        self._maximum_chunk_bytes = maximum
        self._runtime_id: str | None = None
        self._restart_relation: RuntimeRestartRelation | None = None
        self._migration_report: MigrationReport | None = None
        self._events: tuple[_RepositoryOutboxEvent, ...] = ()
        self._last_envelope: RuntimeCheckpointEnvelope | None = None
        self._committed = _CheckpointSidecars()
        self._unconfirmed_delivery: (
            tuple[ByteBoundedAsyncPublisher, str, tuple[_RepositoryOutboxEvent, ...]]
            | None
        ) = None
        self._last_receipt: CheckpointCommitReceipt | None = None
        self.last_replay_classification: str | None = None

    def bind_runtime(
        self,
        runtime_id: str,
        relation: RuntimeRestartRelation,
        /,
        *,
        migration_report: MigrationReport | None = None,
    ) -> None:
        """Bind the one prepared runtime and its explicit restart admission."""

        runtime = str(runtime_id)
        if not runtime or not isinstance(relation, RuntimeRestartRelation):
            raise TypeError("Repository runtime binding is invalid.")
        if relation.target_topology_id != self.manifest.topology_id:
            raise ValueError(
                "Restart relation target does not match the prepared topology."
            )
        admitted = set(self.deployment_support_tuple_ids)
        if any(value not in admitted for value in relation.support_tuple_ids):
            raise ValueError("Restart relation cites an unadmitted support tuple.")
        if migration_report is not None:
            if not isinstance(migration_report, MigrationReport):
                raise TypeError("migration_report must be MigrationReport or None.")
            if (
                migration_report.output_digest
                != self.resolved_run_spec.prepared_configuration_id
            ):
                raise ValueError(
                    "Configuration migration output does not match the resolved run."
                )
        bound_relation = self._restart_relation
        if self._runtime_id is not None and (
            self._runtime_id != runtime
            or bound_relation is None
            or bound_relation.relation_id != relation.relation_id
        ):
            raise ValueError(
                "Artifact checkpoint store is already bound to another runtime."
            )
        self._runtime_id = runtime
        self._restart_relation = relation
        self._migration_report = migration_report

    @staticmethod
    def _checkpoint_manifest(envelope: RuntimeCheckpointEnvelope, /) -> dict[str, Any]:
        return {
            "kind": "runtime-checkpoint",
            "checkpoint_id": envelope.checkpoint_id,
            "runtime_id": envelope.runtime_id,
            "content_digest": envelope.content_digest,
            "encoding_id": envelope.encoding_plan.encoding_id,
            "mesh_id": envelope.mesh_id,
            "method_id": envelope.method_id,
            "precision_id": envelope.precision_id,
            "topology_epoch_id": envelope.topology_epoch_id,
            "partition_id": envelope.partition_id,
            "inventory": None
            if envelope.inventory is None
            else envelope.inventory.record(),
            **envelope.tree_specs_record(),
        }

    def _write_payload(
        self,
        transaction: RepositoryTransaction,
        logical_name: str,
        payload: bytes,
        /,
    ) -> tuple[ChunkRecord, ...]:
        offsets = tuple(range(0, len(payload), self._maximum_chunk_bytes))
        if not offsets:
            offsets = (0,)
        return tuple(
            self.repository.write_chunk(
                transaction,
                logical_name,
                index,
                offset,
                payload[offset : offset + self._maximum_chunk_bytes],
            )
            for index, offset in enumerate(offsets)
        )

    def _validate_payloads(self, payloads: Mapping[str, bytes], /) -> None:
        resources = self.checkpoint_resources
        if len(payloads) > resources.maximum_logical_payloads:
            raise ValueError(
                "Checkpoint exceeds the logical-payload count resource limit."
            )
        total = 0
        chunk_count = 0
        outbox_bytes = 0
        for logical_name, payload in payloads.items():
            size = len(payload)
            if size > resources.maximum_logical_payload_bytes:
                raise ValueError(
                    "Checkpoint logical payload exceeds its resource byte limit."
                )
            if (
                logical_name == "runtime" or logical_name.endswith("-manifest")
            ) and size > resources.maximum_manifest_bytes:
                raise ValueError(
                    "Checkpoint logical manifest exceeds its resource byte limit."
                )
            if total > resources.maximum_total_plaintext_bytes - size:
                raise ValueError(
                    "Checkpoint exceeds the aggregate plaintext resource limit."
                )
            total += size
            chunk_count += max(
                1, (size + self._maximum_chunk_bytes - 1) // self._maximum_chunk_bytes
            )
            if logical_name.startswith("outbox-"):
                outbox_bytes += size
        if chunk_count > resources.maximum_chunks:
            raise ValueError("Checkpoint exceeds the aggregate chunk-count limit.")
        if outbox_bytes > resources.maximum_outbox_bytes:
            raise ValueError("Checkpoint outbox exceeds its resource byte limit.")

    def _snapshot_payloads(
        self,
        envelope: RuntimeCheckpointEnvelope,
        generation: int,
        view: _CheckpointSidecars,
        /,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        state_plaintext = sum(
            value.size * np.dtype(value.dtype).itemsize
            for value in envelope.archive_arrays.values()
        )
        outbox_plaintext = sum(
            leaf.size * np.dtype(leaf.dtype).itemsize
            for event in view.events
            for leaf in jax.tree.leaves(event.state)
        )
        lineage_arrays = {
            name: value
            for record in view.lineage
            for name, value in record.state_arrays.items()
        }
        lineage_plaintext = sum(
            value.size * np.dtype(value.dtype).itemsize
            for value in lineage_arrays.values()
        )
        if (
            state_plaintext > self.checkpoint_resources.maximum_total_plaintext_bytes
            or outbox_plaintext > self.checkpoint_resources.maximum_outbox_bytes
            or state_plaintext + outbox_plaintext + lineage_plaintext
            > self.checkpoint_resources.maximum_total_plaintext_bytes
        ):
            raise ValueError("Checkpoint array payloads exceed staging resources.")
        state_collection = encode_logical_arrays(
            envelope.archive_arrays, logical_prefix="state"
        )
        payloads = {
            "state-manifest": state_collection.manifest,
            **dict(state_collection.payloads),
        }
        outbox_arrays: dict[str, Any] = {}
        outbox_records = []
        for event in view.events:
            specification = pack_array_tree(
                f"outbox/{event.cursor:016d}",
                event.state,
                outbox_arrays,
            )
            outbox_records.append(
                {
                    "event_id": event.event_id,
                    "cursor": event.cursor,
                    "delivered": event.delivered,
                    "state": specification,
                }
            )
        outbox_collection_id = None
        if outbox_arrays:
            outbox_collection = encode_logical_arrays(
                outbox_arrays, logical_prefix="outbox"
            )
            payloads["outbox-manifest"] = outbox_collection.manifest
            payloads.update(outbox_collection.payloads)
            outbox_collection_id = outbox_collection.collection_id
        lineage_collection_id = None
        if lineage_arrays:
            lineage_collection = encode_logical_arrays(
                lineage_arrays, logical_prefix="lineage"
            )
            payloads["lineage-manifest"] = lineage_collection.manifest
            payloads.update(lineage_collection.payloads)
            lineage_collection_id = lineage_collection.collection_id
        relation = self._restart_relation
        if self._runtime_id is None or relation is None:
            raise RuntimeError("Artifact checkpoint store is not bound to a runtime.")
        runtime_record = {
            **self._checkpoint_manifest(envelope),
            "generation": generation,
            "accepted_step": int(np.asarray(envelope.step_index)),
            "state_collection_id": state_collection.collection_id,
            "outbox_collection_id": outbox_collection_id,
            "outbox": outbox_records,
            "lineage_collection_id": lineage_collection_id,
            "lineage": [record.to_record() for record in view.lineage],
            "terminal": view.terminal,
            "resolved_run_spec": self.resolved_run_spec.to_record(),
            "repository_support_tuple_id": self.repository_support_tuple_id,
            "deployment_support_tuple_ids": list(self.deployment_support_tuple_ids),
            "restart_relation": {
                "source_topology_id": relation.source_topology_id,
                "target_topology_id": relation.target_topology_id,
                "classification": relation.classification,
                "tolerance": relation.tolerance,
                "support_tuple_ids": list(relation.support_tuple_ids),
                "relation_id": relation.relation_id,
                "migrated_roles": []
                if relation.migration is None
                else list(relation.migration.migrated_roles),
            },
            "migration_report": None
            if self._migration_report is None
            else self._migration_report.to_record(),
            "resource_policy_id": self.resolved_run_spec.resource_policy_id,
            "checkpoint_resource_policy_id": self.checkpoint_resources.policy_id,
        }
        payloads["runtime"] = canonical_json(runtime_record).encode("utf-8")
        self._validate_payloads(payloads)
        return payloads, runtime_record

    def _current_manifest(self) -> ArtifactManifest | None:
        try:
            return self.repository.get_manifest(self.artifact_id)
        except ObjectNotFoundError:
            return None

    def _matches_snapshot(
        self,
        manifest: ArtifactManifest,
        base_id: str | None,
        metadata: Mapping[str, str],
        payloads: Mapping[str, bytes],
        /,
    ) -> bool:
        if (
            base_id not in (manifest.base_manifest_id, manifest.manifest_id)
            or dict(manifest.metadata) != metadata
        ):
            return False
        self.checkpoint_resources.validate_manifest(manifest)
        sizes: dict[str, int] = {}
        for chunk in manifest.chunks:
            name = chunk.logical_name
            payload = payloads.get(name)
            end = chunk.offset + chunk.plaintext_size
            if (
                payload is None
                or sizes.get(name, 0) != chunk.offset
                or end > len(payload)
                or hashlib.sha256(memoryview(payload)[chunk.offset : end]).hexdigest()
                != chunk.plaintext_sha256
            ):
                return False
            sizes[name] = end
        return len(sizes) == len(payloads) and all(
            size == len(payloads[name]) for name, size in sizes.items()
        )

    def _publish_snapshot(
        self,
        attempt_id: str,
        base_id: str | None,
        metadata: Mapping[str, str],
        payloads: Mapping[str, bytes],
        /,
    ) -> ArtifactManifest:
        try:
            transaction = self.repository.begin(
                self.artifact_id, self.writer_id, attempt_id=attempt_id
            )
        except RepositoryConflictError:
            current = self._current_manifest()
            if current is not None and self._matches_snapshot(
                current, base_id, metadata, payloads
            ):
                return current
            if (None if current is None else current.manifest_id) != base_id:
                raise
            # An unpublished attempt can own the deterministic name indefinitely.
            # Retry in a new private root, never rebasing onto a competing commit.
            transaction = self.repository.begin(self.artifact_id, self.writer_id)
        if transaction.base_manifest_id != base_id:
            raise RepositoryConflictError("Checkpoint parent changed before staging.")
        chunks = tuple(
            chunk
            for name, payload in sorted(payloads.items())
            for chunk in self._write_payload(transaction, name, payload)
        )
        try:
            return self.repository.commit(transaction, chunks, metadata=metadata)
        except Exception:
            # A provider can fail after replacing the pointer. Only the exact
            # visible child resolves that ambiguity; otherwise retain the failure.
            current = self._current_manifest()
            if current is not None and self._matches_snapshot(
                current, base_id, metadata, payloads
            ):
                return current
            raise

    def _write_snapshot(
        self,
        envelope: RuntimeCheckpointEnvelope,
        view: _CheckpointSidecars,
        /,
        *,
        phase: str,
        generation: int,
        parent: CheckpointCommitReceipt | None,
    ) -> tuple[ArtifactManifest, CheckpointCommitReceipt]:
        payloads, runtime_record = self._snapshot_payloads(envelope, generation, view)
        attempt_id = canonical_fingerprint(
            {
                "kind": "production-repository-attempt",
                "checkpoint": envelope.checkpoint_id,
                "generation": generation,
                "phase": phase,
                "outbox": tuple(
                    (event.event_id, event.cursor, event.delivered)
                    for event in view.events
                ),
                "terminal": None
                if view.terminal is None
                else view.terminal.get("terminal_id"),
            }
        )
        relation = self._restart_relation
        if relation is None:
            raise RuntimeError("Artifact checkpoint store is not bound to a runtime.")
        metadata = {
            "kind": "production-checkpoint",
            "phase": phase,
            "checkpoint_id": envelope.checkpoint_id,
            "content_digest": envelope.content_digest,
            "generation": str(generation),
            "accepted_step": str(int(np.asarray(envelope.step_index))),
            "runtime_id": envelope.runtime_id,
            "resolved_run_spec_id": self.resolved_run_spec.spec_id,
            "resource_policy_id": self.resolved_run_spec.resource_policy_id,
            "checkpoint_resource_policy_id": self.checkpoint_resources.policy_id,
            "relation_id": relation.relation_id,
            "state_collection_id": runtime_record["state_collection_id"],
        }
        committed = self._publish_snapshot(
            attempt_id, None if parent is None else parent.commit_id, metadata, payloads
        )
        receipt = self.verify_commit(self._receipt_from_manifest(committed))
        self._last_envelope = envelope
        self._last_receipt = receipt
        self._committed = view
        return committed, receipt

    def _read_payloads(self, manifest: ArtifactManifest, /) -> dict[str, bytes]:
        self.checkpoint_resources.validate_manifest(manifest)
        grouped: dict[str, list[ChunkRecord]] = {}
        for chunk in manifest.chunks:
            grouped.setdefault(chunk.logical_name, []).append(chunk)
        payloads: dict[str, bytes] = {}
        for logical_name, chunks in grouped.items():
            ordered = tuple(sorted(chunks, key=lambda value: value.index))
            payload = b"".join(
                self.repository.read_chunk(
                    manifest,
                    chunk,
                    maximum_plaintext_bytes=min(
                        self._maximum_chunk_bytes,
                        self.checkpoint_resources.maximum_logical_payload_bytes,
                    ),
                )
                for chunk in ordered
            )
            expected_size = sum(chunk.plaintext_size for chunk in ordered)
            if len(payload) != expected_size:
                raise RepositoryCorruptionError(
                    "Repository logical payload size differs from its manifest."
                )
            payloads[logical_name] = payload
        return payloads

    def _json_object(self, payload: bytes, role: str, /) -> Mapping[str, Any]:
        try:
            text = payload.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(f"Repository {role} is not valid JSON.") from error
        _validate_json_nesting(text, self.checkpoint_resources.maximum_json_nesting)
        try:
            value = json.loads(text)
        except (json.JSONDecodeError, RecursionError) as error:
            raise ValueError(f"Repository {role} is not valid JSON.") from error
        if not isinstance(value, Mapping):
            raise ValueError(f"Repository {role} must be a JSON object.")
        return value

    def _configuration_compatible(
        self,
        source: ResolvedRunSpec,
        /,
    ) -> None:
        target = self.resolved_run_spec
        if source.spec_id == target.spec_id:
            return
        source_record = source.to_record()
        target_record = target.to_record()
        for record in (source_record, target_record):
            record.pop("spec_id")
            record.pop("prepared_configuration_id")
        if source_record != target_record:
            raise ValueError(
                "Resolved run changed outside an explicit configuration migration."
            )
        report = self._migration_report
        if report is None or (
            report.input_digest != source.prepared_configuration_id
            or report.output_digest != target.prepared_configuration_id
        ):
            raise ValueError(
                "Configuration changed without an explicit migration lineage."
            )

    def _receipt_from_manifest(
        self, manifest: ArtifactManifest, /
    ) -> CheckpointCommitReceipt:
        self.checkpoint_resources.validate_manifest(manifest)
        metadata = dict(manifest.metadata)
        required = (
            "checkpoint_id",
            "content_digest",
            "generation",
            "accepted_step",
            "runtime_id",
        )
        if any(type(metadata.get(name)) is not str for name in required):
            raise RepositoryCorruptionError(
                "Repository checkpoint commit receipt metadata is invalid."
            )
        generation_text = metadata["generation"]
        accepted_step_text = metadata["accepted_step"]
        if (
            not generation_text.isdigit()
            or not accepted_step_text.isdigit()
            or str(int(generation_text)) != generation_text
            or str(int(accepted_step_text)) != accepted_step_text
        ):
            raise RepositoryCorruptionError(
                "Repository checkpoint generation or accepted step is invalid."
            )
        if (
            metadata.get("resource_policy_id")
            != self.resolved_run_spec.resource_policy_id
            or metadata.get("checkpoint_resource_policy_id")
            != self.checkpoint_resources.policy_id
        ):
            raise RepositoryCorruptionError(
                "Repository checkpoint resource policy identity changed."
            )
        durable_payload = canonical_json(manifest.to_record()).encode("utf-8")
        if len(durable_payload) > self.checkpoint_resources.maximum_manifest_bytes:
            raise RepositoryCorruptionError(
                "Repository checkpoint manifest exceeds its durable byte bound."
            )
        return CheckpointCommitReceipt(
            self.store_id,
            metadata["checkpoint_id"],
            metadata["content_digest"],
            metadata["runtime_id"],
            int(generation_text),
            int(accepted_step_text),
            manifest.manifest_id,
            manifest.artifact_id,
            len(durable_payload),
            hashlib.sha256(durable_payload).hexdigest(),
        )

    @checked
    def verify_commit(
        self, receipt: CheckpointCommitReceipt, /
    ) -> CheckpointCommitReceipt:
        """Verify a receipt against the repository's readable commit target."""

        committed = self.repository.get_manifest(self.artifact_id)
        self.checkpoint_resources.validate_manifest(committed)
        expected = self._receipt_from_manifest(committed)
        if receipt != expected:
            raise ValueError("Checkpoint receipt does not match repository state.")
        return expected

    @checked
    def receipt_for(
        self, envelope: RuntimeCheckpointEnvelope, /
    ) -> CheckpointCommitReceipt:
        receipt = self.verify_commit(
            self._receipt_from_manifest(self.repository.get_manifest(self.artifact_id))
        )
        if (
            receipt.checkpoint_id != envelope.checkpoint_id
            or receipt.content_digest != envelope.content_digest
            or receipt.runtime_id != envelope.runtime_id
            or receipt.accepted_step != int(np.asarray(envelope.step_index))
        ):
            raise ValueError("Repository commit does not match the runtime envelope.")
        return receipt

    @checked
    def generation_for_commit(self, envelope: RuntimeCheckpointEnvelope, /) -> int:
        """Select the repository sequence without conflating accepted steps."""

        current = self._last_receipt
        if current is None:
            try:
                manifest = self.repository.get_manifest(self.artifact_id)
            except ObjectNotFoundError:
                return 0
            current = self._receipt_from_manifest(manifest)
            self._last_receipt = current
        if (
            current.checkpoint_id == envelope.checkpoint_id
            and current.content_digest == envelope.content_digest
            and current.runtime_id == envelope.runtime_id
            and current.accepted_step == int(np.asarray(envelope.step_index))
        ):
            return current.generation
        return current.generation + 1

    def commit(
        self,
        generation: int,
        envelope: RuntimeCheckpointEnvelope,
        /,
    ) -> CheckpointCommitReceipt:
        if isinstance(generation, bool):
            raise TypeError("Checkpoint generation must be an integer.")
        generation_ = int(generation)
        if generation_ < 0 or not isinstance(envelope, RuntimeCheckpointEnvelope):
            raise ValueError("Checkpoint generation or envelope is invalid.")
        verify_runtime_checkpoint_envelope(envelope)
        if (
            envelope.mesh_id != self.manifest.topology_id
            or envelope.method_id != self.manifest.method_id
            or envelope.precision_id != self.manifest.precision_id
            or envelope.topology_epoch_id != self.manifest.geometry_layout_id
            or envelope.encoding_plan.encoding_id != self.encoding_plan.encoding_id
            or envelope.runtime_id != self._runtime_id
            or (None if envelope.inventory is None else envelope.inventory.inventory_id)
            != (
                None
                if self.manifest.inventory is None
                else self.manifest.inventory.inventory_id
            )
        ):
            raise ValueError("Checkpoint envelope does not belong to this store.")
        if self._last_receipt is None:
            self.generation_for_commit(envelope)
        current = self._last_receipt
        if current is not None:
            if (
                envelope.checkpoint_id == current.checkpoint_id
                and envelope.content_digest == current.content_digest
                and envelope.runtime_id == current.runtime_id
                and int(np.asarray(envelope.step_index)) == current.accepted_step
                and generation_ == current.generation
            ):
                return self.verify_commit(current)
            if generation_ <= current.generation:
                raise ValueError("Checkpoint generations must increase monotonically.")
        _, receipt = self._write_snapshot(
            envelope,
            replace(self._committed, events=self._events),
            phase="checkpoint",
            generation=generation_,
            parent=current,
        )
        return receipt

    def stage_output(
        self,
        event_id: str,
        cursor: int,
        state: Any,
        /,
    ) -> None:
        """Stage one immutable ordered output; duplicate event IDs are idempotent."""

        identifier = str(event_id)
        cursor_ = int(cursor)
        if not identifier or cursor_ < 0:
            raise ValueError("Repository output event identity or cursor is invalid.")
        for event in self._events:
            if event.event_id == identifier:
                if event.cursor != cursor_:
                    raise ValueError("Duplicate output event changed its cursor.")
                return
            if event.cursor == cursor_:
                raise ValueError("Output cursor is already bound to another event.")
        expected_cursor = len(self._events)
        if cursor_ != expected_cursor:
            raise ValueError("Repository output cursors must be contiguous and ordered.")
        if len(self._events) >= self.checkpoint_resources.maximum_outbox_records:
            raise ValueError("Repository checkpoint outbox record limit exceeded.")
        canonical = _canonical_structured_state(state)
        candidate_bytes = sum(
            leaf.size * np.dtype(leaf.dtype).itemsize
            for event in self._events
            for leaf in jax.tree.leaves(event.state)
        ) + sum(
            leaf.size * np.dtype(leaf.dtype).itemsize
            for leaf in jax.tree.leaves(canonical)
        )
        if candidate_bytes > self.checkpoint_resources.maximum_outbox_bytes:
            raise ValueError("Repository checkpoint outbox byte limit exceeded.")
        snapshot = jax.tree.map(
            lambda leaf: np.asarray(jax.device_get(leaf)).copy(),
            canonical,
        )
        self._events = self._events + (
            _RepositoryOutboxEvent(identifier, cursor_, snapshot, False),
        )

    @property
    def outbox_cursor(self) -> int:
        """Ordered output events staged in the bound checkpoint transaction.

        The controller layout belongs to the runtime that wrote the checkpoint;
        that runtime verifies its own output cursor against this count.
        """
        return len(self._events)

    @property
    def terminal_record(self) -> Mapping[str, Any] | None:
        """Terminal record committed with the store's current checkpoint.

        After ``latest`` this is the terminal the restored checkpoint was
        committed with (``None`` while the run had not ended, and after a
        restore through a non-identity relation, which starts a new lineage).
        """
        payload = self._committed.terminal
        return None if payload is None else MappingProxyType(deepcopy(dict(payload)))

    def migration_lineage(self) -> tuple[CheckpointMigrationRecord, ...]:
        """Committed migrations the artifact's latest checkpoint crossed, oldest first.

        Read from the committed repository artifact without a runtime binding,
        so a restarting process can re-derive its destination owners (for
        example the current support epoch) before it prepares them. Each record
        was committed atomically with the restore that crossed it.
        """
        manifest = self.repository.get_manifest(self.artifact_id)
        self._receipt_from_manifest(manifest)
        if dict(manifest.metadata).get("kind") != "production-checkpoint":
            raise ValueError("Repository artifact is not a production checkpoint.")
        payloads = self._read_payloads(manifest)
        if "runtime" not in payloads:
            raise ValueError("Repository checkpoint is missing required logical chunks.")
        return self._decode_lineage(
            self._json_object(payloads["runtime"], "runtime manifest"), payloads
        )

    def _decode_lineage(
        self, runtime_record: Mapping[str, Any], payloads: Mapping[str, bytes], /
    ) -> tuple[CheckpointMigrationRecord, ...]:
        records = runtime_record.get("lineage")
        if not isinstance(records, list):
            raise ValueError("Repository checkpoint migration lineage is invalid.")
        if not records:
            if runtime_record.get("lineage_collection_id") is not None or any(
                name.startswith("lineage-") for name in payloads
            ):
                raise ValueError("Empty migration lineage has unexpected logical chunks.")
            return ()
        if "lineage-manifest" not in payloads:
            raise ValueError("Repository checkpoint lineage arrays are missing.")
        arrays = decode_logical_arrays(
            payloads["lineage-manifest"],
            {
                name: payload
                for name, payload in payloads.items()
                if name.startswith("lineage-") and name != "lineage-manifest"
            },
        )
        collection = self._json_object(
            payloads["lineage-manifest"], "lineage collection manifest"
        )
        if collection.get("collection_id") != runtime_record.get("lineage_collection_id"):
            raise ValueError("Runtime manifest does not bind its lineage chunks.")
        lineage = tuple(
            CheckpointMigrationRecord.from_record(record, arrays, self.encoding_plan)
            for record in records
        )
        names = [name for record in lineage for name in record.state_arrays]
        if len(names) != len(set(names)) or set(names) != set(arrays):
            raise ValueError("Migration lineage records do not bind their arrays.")
        return lineage

    def _lineage_record(
        self,
        receipt: RuntimeMigrationReceipt,
        source_checkpoint_id: str,
        accepted_step: int,
        specification: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray],
        slot: int,
        /,
    ) -> CheckpointMigrationRecord:
        """The transported source state, renamed into the next lineage slot."""
        names = {name: f"lineage/{slot:06d}/{name}" for name in specification["arrays"]}
        return CheckpointMigrationRecord(
            receipt,
            source_checkpoint_id,
            accepted_step,
            {**specification, "arrays": list(names.values())},
            {renamed: np.asarray(arrays[name]) for name, renamed in names.items()},
            self.encoding_plan,
        )

    def dispatch_outbox(
        self,
        publisher: ByteBoundedAsyncPublisher | None,
        /,
    ) -> CheckpointCommitReceipt | None:
        """Deliver committed outbox entries in cursor order and durably acknowledge.

        The acknowledgement recommits the last checkpoint with its delivered
        outbox; its verified commit receipt is returned (``None`` when nothing
        was pending and no commit was written).
        """

        events = self._committed.events
        pending = tuple(event for event in events if not event.delivered)
        if not pending:
            return None
        if publisher is None:
            raise ValueError("A publisher is required to dispatch repository outputs.")
        parent = self._last_receipt
        if self._last_envelope is None or parent is None:
            raise RuntimeError("Outbox entries cannot dispatch before checkpoint commit.")
        # A writer's global ID set is not proof that it wrote *this* outbox's
        # payload. Retain the drained prefix until its acknowledgment is durable.
        drained = self._unconfirmed_delivery
        for event in pending:
            if drained is not None and drained[0] is publisher:
                _, commit_id, prefix = drained
                if commit_id == parent.commit_id or (
                    event.cursor < len(prefix) and prefix[event.cursor] is event
                ):
                    continue
            publisher.publish(event.event_id, event.state)
        publisher.drain()
        self._unconfirmed_delivery = (publisher, parent.commit_id, events)
        delivered = tuple(
            event if event.delivered else replace(event, delivered=True)
            for event in events
        )
        _, receipt = self._write_snapshot(
            self._last_envelope,
            replace(self._committed, events=delivered),
            phase="outbox-ack",
            generation=parent.generation,
            parent=parent,
        )
        self._unconfirmed_delivery = None
        self._events = delivered + self._events[len(events) :]
        return receipt

    def _restore_outbox_state(
        self,
        specification: Mapping[str, Any],
        arrays: Mapping[str, Any],
        template: Any,
        /,
    ) -> Any:
        relation = self._restart_relation
        if relation is None:
            raise RuntimeError("Artifact checkpoint store is not bound to a runtime.")
        migration = relation.migration
        if migration is None or migration.kind != "ownership":
            return unpack_array_tree(specification, arrays, template)
        if not isinstance(specification, Mapping) or set(specification) != {
            "paths",
            "arrays",
            "num_leaves",
        }:
            raise ValueError("Archived PyTree specification must be canonical.")
        names = specification["arrays"]
        if (
            type(specification["num_leaves"]) is not int
            or not isinstance(names, list)
            or specification["num_leaves"] != len(names)
            or any(not isinstance(name, str) or not name for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError("Archived PyTree does not match the runtime template.")
        # Outbox arrays are plain, even when checkpoint state uses coordinates.
        # The admitted relation restores source owners before transport and binds
        # the transported values to the destination template.
        return relation.restore_state(
            arrays,
            {**specification, "encodings": [None] * len(names)},
            template,
            RuntimeCheckpointEncodingPlan(),
        )

    def _restore_outbox_events(
        self,
        runtime_record: Mapping[str, Any],
        payloads: Mapping[str, bytes],
        state_template: Any,
        /,
    ) -> tuple[_RepositoryOutboxEvent, ...]:
        outbox_records = runtime_record.get("outbox")
        if not isinstance(outbox_records, list):
            raise ValueError("Repository checkpoint outbox schema is invalid.")
        if len(outbox_records) > self.checkpoint_resources.maximum_outbox_records:
            raise ValueError("Repository checkpoint outbox record limit exceeded.")
        if outbox_records:
            if "outbox-manifest" not in payloads:
                raise ValueError("Repository checkpoint outbox arrays are missing.")
            outbox_payloads = {
                name: payload
                for name, payload in payloads.items()
                if name.startswith("outbox-") and name != "outbox-manifest"
            }
            outbox_arrays = decode_logical_arrays(
                payloads["outbox-manifest"], outbox_payloads
            )
            outbox_collection_record = self._json_object(
                payloads["outbox-manifest"], "outbox collection manifest"
            )
            if outbox_collection_record.get("collection_id") != runtime_record.get(
                "outbox_collection_id"
            ):
                raise ValueError("Runtime manifest does not bind its outbox chunks.")
        else:
            if (
                runtime_record.get("outbox_collection_id") is not None
                or "outbox-manifest" in payloads
                or any(name.startswith("outbox-") for name in payloads)
            ):
                raise ValueError("Empty checkpoint outbox has unexpected logical chunks.")
            outbox_arrays = {}
        events = []
        seen_ids = set()
        for expected_cursor, record in enumerate(outbox_records):
            if not isinstance(record, Mapping) or set(record) != {
                "event_id",
                "cursor",
                "delivered",
                "state",
            }:
                raise ValueError("Repository checkpoint outbox record is invalid.")
            event_id = record["event_id"]
            cursor = record["cursor"]
            delivered = record["delivered"]
            if (
                not isinstance(event_id, str)
                or not event_id
                or event_id in seen_ids
                or type(cursor) is not int
                or cursor != expected_cursor
                or type(delivered) is not bool
            ):
                raise ValueError("Repository output cursor ordering is invalid.")
            event_state = self._restore_outbox_state(
                record["state"], outbox_arrays, state_template
            )
            events.append(
                _RepositoryOutboxEvent(event_id, cursor, event_state, delivered)
            )
            seen_ids.add(event_id)
        return tuple(events)

    def latest(
        self,
        state_template: Any,
        /,
        *,
        controller_template: Any = (),
        observer_templates: Sequence[Any] = (),
        rng_template: Any = (),
        runtime_id: str | None = None,
    ) -> RuntimeCheckpointEnvelope:
        if self._runtime_id is None or self._restart_relation is None:
            raise RuntimeError("Artifact checkpoint store is not bound to a runtime.")
        if runtime_id is not None and str(runtime_id) != self._runtime_id:
            raise ValueError(
                "Requested runtime identity does not match the store binding."
            )
        repository_manifest = self.repository.get_manifest(self.artifact_id)
        metadata = dict(repository_manifest.metadata)
        committed_receipt = self._receipt_from_manifest(repository_manifest)
        if metadata.get("kind") != "production-checkpoint":
            raise ValueError("Repository artifact is not a production checkpoint.")
        payloads = self._read_payloads(repository_manifest)
        unknown_payloads = {
            name
            for name in payloads
            if name
            not in {"runtime", "state-manifest", "outbox-manifest", "lineage-manifest"}
            and not name.startswith(("state-", "outbox-", "lineage-"))
        }
        if unknown_payloads:
            raise ValueError("Repository checkpoint contains unknown logical chunks.")
        if "runtime" not in payloads or "state-manifest" not in payloads:
            raise ValueError("Repository checkpoint is missing required logical chunks.")
        runtime_record = self._json_object(payloads["runtime"], "runtime manifest")
        if self._restart_relation is None:
            raise RuntimeError("Artifact checkpoint store is not bound to a runtime.")
        # A stale or foreign inventory names its changed roles before any
        # archived configuration or array is decoded.
        archived_inventory = runtime_record.get("inventory")
        self._restart_relation.admit_inventory(
            None
            if archived_inventory is None
            else RuntimeIdentityInventory.from_record(archived_inventory),
            self.manifest.inventory,
        )
        source_spec_record = runtime_record.get("resolved_run_spec")
        if not isinstance(source_spec_record, Mapping):
            raise ValueError("Repository checkpoint has no resolved run specification.")
        source_spec = ResolvedRunSpec.from_record(source_spec_record)
        self._configuration_compatible(source_spec)
        if (
            runtime_record.get("repository_support_tuple_id")
            != self.repository_support_tuple_id
            or tuple(runtime_record.get("deployment_support_tuple_ids", ()))
            != self.deployment_support_tuple_ids
            or runtime_record.get("resource_policy_id")
            != self.resolved_run_spec.resource_policy_id
            or runtime_record.get("checkpoint_resource_policy_id")
            != self.checkpoint_resources.policy_id
        ):
            raise ValueError("Repository deployment or resource-policy identity changed.")
        runtime_generation = runtime_record.get("generation")
        runtime_accepted_step = runtime_record.get("accepted_step")
        if (
            type(runtime_generation) is not int
            or runtime_generation < 0
            or type(runtime_accepted_step) is not int
            or runtime_accepted_step < 0
            or committed_receipt.checkpoint_id != runtime_record.get("checkpoint_id")
            or committed_receipt.content_digest != runtime_record.get("content_digest")
            or committed_receipt.runtime_id != runtime_record.get("runtime_id")
            or committed_receipt.generation != runtime_generation
            or committed_receipt.accepted_step != runtime_accepted_step
        ):
            raise ValueError(
                "Repository commit receipt does not bind its runtime manifest."
            )
        state_payloads = {
            name: payload
            for name, payload in payloads.items()
            if name.startswith("state-") and name != "state-manifest"
        }
        state_arrays = decode_logical_arrays(payloads["state-manifest"], state_payloads)
        state_collection_record = self._json_object(
            payloads["state-manifest"], "state collection manifest"
        )
        if state_collection_record.get("collection_id") != runtime_record.get(
            "state_collection_id"
        ):
            raise ValueError("Runtime manifest does not bind its logical state chunks.")
        checkpoint_manifest = {
            name: value
            for name, value in runtime_record.items()
            if name
            in {
                "kind",
                "checkpoint_id",
                "runtime_id",
                "content_digest",
                "encoding_id",
                "mesh_id",
                "method_id",
                "precision_id",
                "topology_epoch_id",
                "partition_id",
                "inventory",
                "state",
                "controller",
                "rng",
                "observers",
            }
        }
        envelope, source_checkpoint_id = restore_runtime_checkpoint_arrays(
            checkpoint_manifest,
            state_arrays,
            state_template=state_template,
            controller_template=controller_template,
            observer_templates=observer_templates,
            rng_template=rng_template,
            target_mesh_id=self.manifest.topology_id,
            target_method_id=self.manifest.method_id,
            target_precision_id=self.manifest.precision_id,
            target_topology_epoch_id=self.manifest.geometry_layout_id,
            target_runtime_id=self._runtime_id,
            restart_relation=self._restart_relation,
            encoding_plan=self.encoding_plan,
            inventory=self.manifest.inventory,
        )
        if int(np.asarray(envelope.step_index)) != committed_receipt.accepted_step:
            raise ValueError(
                "Repository accepted step does not bind its checkpoint envelope."
            )
        events = self._restore_outbox_events(runtime_record, payloads, state_template)
        lineage = self._decode_lineage(runtime_record, payloads)
        terminal = runtime_record.get("terminal")
        if terminal is not None and not isinstance(terminal, Mapping):
            raise ValueError("Repository checkpoint terminal record is invalid.")
        view = _CheckpointSidecars(events, terminal, lineage)
        if envelope.checkpoint_id != source_checkpoint_id:
            migration = self._restart_relation.migration
            if migration is not None:
                # The receipt and the source state it transported commit
                # atomically with the first snapshot of the destination.
                lineage = lineage + (
                    self._lineage_record(
                        migration,
                        source_checkpoint_id,
                        committed_receipt.accepted_step,
                        checkpoint_manifest["state"],
                        state_arrays,
                        len(lineage),
                    ),
                )
            view = replace(view, lineage=lineage, terminal=None)
            self._write_snapshot(
                envelope,
                view,
                phase="restart-lineage",
                generation=committed_receipt.generation,
                parent=committed_receipt,
            )
        else:
            self._last_envelope = envelope
            self._last_receipt = committed_receipt
            self._committed = view
        self._events = view.events
        self.last_replay_classification = self._restart_relation.classification
        return envelope

    def commit_terminal(self, payload: Mapping[str, Any], /) -> ArtifactManifest:
        """Commit terminal metadata against the last complete logical checkpoint."""

        parent = self._last_receipt
        if self._last_envelope is None or parent is None:
            raise RuntimeError("Terminal metadata requires a committed checkpoint.")
        committed, _ = self._write_snapshot(
            self._last_envelope,
            replace(self._committed, terminal=deepcopy(dict(payload))),
            phase="terminal",
            generation=parent.generation,
            parent=parent,
        )
        return committed


_FAILURE_CODES = {
    "state-invalid": frozenset({"PRODUCTION_STATE_INVALID"}),
    "step-rejected": frozenset({"PRODUCTION_STEP_REJECTED"}),
    "output-failed": frozenset(
        {
            "PRODUCTION_OUTPUT_PUBLISHER_UNAVAILABLE",
            "PRODUCTION_OUTPUT_PUBLISH_FAILED",
            "PRODUCTION_OUTPUT_DRAIN_FAILED",
        }
    ),
    "step-capacity-exhausted": frozenset({"PRODUCTION_STEP_CAPACITY_EXHAUSTED"}),
}


class ProductionFailureRecord(StrictModule, NonTrainableState):
    step_index: Array
    time: Array
    category: str = eqx.field(static=True)
    error_code: str = eqx.field(static=True)
    last_checkpoint_id: str = eqx.field(static=True)
    failure_id: str = eqx.field(static=True)

    def __init__(
        self,
        step_index: ArrayLike,
        time: ArrayLike,
        category: str,
        error_code: str,
        last_checkpoint_id: str,
        /,
    ) -> None:
        category_ = str(category)
        code = str(error_code)
        if code not in _FAILURE_CODES.get(category_, ()):
            raise ValueError(
                "Production failure category and error_code are not recognized."
            )
        checkpoint = str(last_checkpoint_id)
        if checkpoint and (
            len(checkpoint) != 64
            or any(character not in "0123456789abcdef" for character in checkpoint)
        ):
            raise ValueError("Production failure checkpoint identity is invalid.")
        self.step_index = jnp.asarray(step_index)
        self.time = jnp.asarray(time)
        self.category = category_
        self.error_code = code
        self.last_checkpoint_id = checkpoint
        self.failure_id = canonical_fingerprint(
            {
                "kind": "production-failure-record",
                "step": int(np.asarray(self.step_index)),
                "time": float(np.asarray(self.time)),
                "category": self.category,
                "error_code": self.error_code,
                "last_checkpoint": self.last_checkpoint_id,
            }
        )


class ProductionTerminalManifest(StrictModule, NonTrainableState):
    status: RunStatus = eqx.field(static=True)
    case_manifest_id: str = eqx.field(static=True)
    run_id: str = eqx.field(static=True)
    last_checkpoint_id: str = eqx.field(static=True)
    failure_id: str | None = eqx.field(static=True)
    failure_category: str | None = eqx.field(static=True)
    failure_error_code: str | None = eqx.field(static=True)
    iteration_session_id: str | None = eqx.field(static=True)
    iteration_session_cursor: int = eqx.field(static=True)
    iteration_stop_requested: bool = eqx.field(static=True)
    terminal_id: str = eqx.field(static=True)

    def __init__(
        self,
        status: RunStatus,
        case_manifest_id: str,
        run_id: str,
        last_checkpoint_id: str,
        failure: ProductionFailureRecord | None,
        iteration_session_state: IterationSessionState | None = None,
        /,
    ) -> None:
        if status not in ("completed", "failed", "canceled"):
            raise ValueError("Terminal manifest status is not terminal.")
        if status == "failed":
            if not isinstance(failure, ProductionFailureRecord):
                raise ValueError("Failed terminal manifests require a failure record.")
        elif failure is not None:
            raise ValueError("Non-failed terminal manifests cannot carry failure.")
        self.status = status
        self.case_manifest_id = str(case_manifest_id)
        self.run_id = str(run_id)
        self.last_checkpoint_id = str(last_checkpoint_id)
        self.failure_id = None if failure is None else failure.failure_id
        self.failure_category = None if failure is None else failure.category
        self.failure_error_code = None if failure is None else failure.error_code
        self.iteration_session_id = (
            None
            if iteration_session_state is None
            else iteration_session_state.session_id
        )
        self.iteration_session_cursor = (
            0 if iteration_session_state is None else iteration_session_state.cursor
        )
        self.iteration_stop_requested = (
            False
            if iteration_session_state is None
            else iteration_session_state.stop_requested
        )
        self.terminal_id = canonical_fingerprint(
            {
                "kind": "production-terminal-manifest",
                "status": status,
                "case": self.case_manifest_id,
                "run": self.run_id,
                "last_checkpoint": self.last_checkpoint_id,
                "failure": self.failure_id,
                "failure_category": self.failure_category,
                "failure_error_code": self.failure_error_code,
                "iteration_session": self.iteration_session_id,
                "iteration_cursor": self.iteration_session_cursor,
                "iteration_stop_requested": self.iteration_stop_requested,
            }
        )

    def payload(self, /) -> dict[str, Any]:
        return {
            "status": self.status,
            "case_manifest_id": self.case_manifest_id,
            "run_id": self.run_id,
            "last_checkpoint_id": self.last_checkpoint_id,
            "failure_id": self.failure_id,
            "failure_category": self.failure_category,
            "failure_error_code": self.failure_error_code,
            "iteration_session_id": self.iteration_session_id,
            "iteration_session_cursor": self.iteration_session_cursor,
            "iteration_stop_requested": self.iteration_stop_requested,
            "terminal_id": self.terminal_id,
        }


class ProductionTriggerBinding(StrictModule, NonTrainableState):
    name: str = eqx.field(static=True)
    graph: AcceptedStepTriggerGraph
    moment_indices: tuple[int, ...] = eqx.field(static=True)
    moment_components: tuple[int, ...] = eqx.field(static=True)
    action: ProductionTriggerAction = eqx.field(static=True)
    action_id: str = eqx.field(static=True)
    binding_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        graph: AcceptedStepTriggerGraph,
        moment_indices: Sequence[int],
        action: ProductionTriggerAction,
        action_id: str,
        /,
        *,
        moment_components: Sequence[int] = (),
    ) -> None:
        name_ = str(name)
        indices = tuple(moment_indices)
        components = tuple(moment_components)
        action_id_ = str(action_id)
        if (
            not name_
            or not isinstance(graph, AcceptedStepTriggerGraph)
            or len(indices) != len(graph.triggers)
            or any(value < 0 for value in indices)
            or (components and len(components) != len(indices))
            or any(value < 0 for value in components)
            or not action_id_
        ):
            raise ValueError("Production trigger binding is invalid.")
        action = parse(action, ProductionTriggerAction, "action")
        self.name = name_
        self.graph = graph
        self.moment_indices = indices
        self.moment_components = components
        self.action = action
        self.action_id = action_id_
        self.binding_id = canonical_fingerprint(
            {
                "kind": "production-trigger-binding",
                "name": name_,
                "graph": graph.graph_id,
                "moment_indices": indices,
                "moment_components": components,
                "action": action,
                "action_id": action_id_,
            }
        )


class ProductionIterationMetrics(StrictModule):
    """Typed evidence emitted at one production host transaction boundary."""

    time: Array
    accepted_step_size: Array
    retry_count: Array
    method_successful: Array
    accepted: Array
    output_due: Array
    checkpoint_due: Array

    def __init__(
        self,
        time: ArrayLike,
        accepted_step_size: ArrayLike,
        retry_count: ArrayLike,
        method_successful: ArrayLike,
        accepted: ArrayLike,
        output_due: ArrayLike,
        checkpoint_due: ArrayLike,
        /,
    ) -> None:
        self.time = jnp.asarray(time)
        self.accepted_step_size = jnp.asarray(accepted_step_size)
        self.retry_count = jnp.asarray(retry_count, dtype=jnp.int32)
        self.method_successful = jnp.asarray(method_successful, dtype=jnp.bool_)
        self.accepted = jnp.asarray(accepted, dtype=jnp.bool_)
        self.output_due = jnp.asarray(output_due, dtype=jnp.bool_)
        self.checkpoint_due = jnp.asarray(checkpoint_due, dtype=jnp.bool_)


def _production_iteration_record(
    phase: IterationPhase | ArrayLike,
    step_index: ArrayLike,
    metrics: ProductionIterationMetrics,
    /,
    *,
    active: ArrayLike = True,
    committed: ArrayLike = False,
    terminal: ArrayLike = False,
    status: ArrayLike = 0,
) -> IterationRecord:
    return IterationRecord(
        IterationCoordinates(
            phase,
            step_index,
            attempt=step_index,
            accepted=step_index,
            active=active,
            committed=committed,
            terminal=terminal,
        ),
        status,
        metrics,
    )


class ProductionEvidenceState(StrictModule):
    """Bounded accepted and refused native method evidence of a production run.

    ``accepted`` is the method evidence of the last accepted step and
    ``accepted_step`` its zero-based step index (-1 before any). ``refused`` is
    the evidence of the most recent refused attempt, whether a retry refusal
    inside a later accepted step or the refusal that stopped the run;
    ``refused_step`` is the index of the step it attempted and
    ``refused_attempt`` its retry ordinal (-1 before any). ``refused_attempts``
    counts every refused attempt of the run. Accepted and refused evidence are
    never merged, and storage is independent of the run length.
    """

    accepted: PyTree[Array]
    accepted_step: Array
    refused: PyTree[Array]
    refused_step: Array
    refused_attempt: Array
    refused_attempts: Array


def _record_production_evidence(
    record: ProductionEvidenceState | None,
    step_index: Array,
    active: Array,
    accepted: Array,
    result: RetriedFixedStepResult,
    /,
) -> ProductionEvidenceState | None:
    if record is None:
        return None
    ordinal = jnp.arange(result.attempt_successful.shape[0], dtype=jnp.int32)
    # Attempts after the selected one ran but were not selected; they are
    # neither refusals nor part of the accepted trajectory.
    refused = (
        active
        & result.attempt_executed
        & ~result.attempt_successful
        & (ordinal <= result.retry_count)
    )
    any_refused = jnp.any(refused)
    last = jnp.max(jnp.where(refused, ordinal, -1))
    refused_evidence = jax.tree.map(
        lambda leaf: leaf[jnp.maximum(last, 0)], result.attempt_evidence
    )
    index = step_index.astype(record.accepted_step.dtype)
    return ProductionEvidenceState(
        tree_where(accepted, result.evidence, record.accepted),
        jnp.where(accepted, index, record.accepted_step),
        tree_where(any_refused, refused_evidence, record.refused),
        jnp.where(any_refused, index, record.refused_step),
        jnp.where(any_refused, last, record.refused_attempt),
        record.refused_attempts + jnp.sum(refused, dtype=record.refused_attempts.dtype),
    )


class ProductionArchivePolicy(StrictModule, NonTrainableState):
    """Participant-owned rolling live history acknowledged at checkpoints.

    The participant retains at most ``window`` accepted steps of live history
    before it refuses a step (its declared history capacity).
    ``acknowledge(state)`` is a pure array transform returning the accepted
    state after the participant records that every lifetime through it is
    archived. The runtime applies it to the accepted state of every scheduled
    checkpoint step inside the compiled segment; that exact state is the one
    the host commits after its outputs are durable, so restarts resume the same
    archive cursor. Admission requires ``checkpoint_interval <= window``: the
    declared capacity, not a sampled peak, is the hard ceiling.
    """

    acknowledge: Callable[[PyTree[Array]], PyTree[Array]] = eqx.field(static=True)
    window: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        acknowledge: Callable[[PyTree[Array]], PyTree[Array]],
        /,
        *,
        window: int,
        policy_id: str,
    ) -> None:
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            raise ValueError("Archive window must be a positive accepted-step count.")
        self.acknowledge = acknowledge
        self.window = window
        self.policy_id = canonical_identifier(policy_id, "policy_id")


class ProductionRunState(StrictModule):
    step_index: Array
    time: Array
    accepted_state: PyTree[Array]
    controller_state: Any
    rng_state: Any
    schedule_cursor: Array
    moment_states: tuple[StreamingMomentState, ...]
    trigger_states: tuple[AcceptedStepTriggerGraphState, ...]
    output_cursor: Array
    evidence: ProductionEvidenceState | None
    status: RunStatus = eqx.field(static=True)
    last_checkpoint_id: str = eqx.field(static=True)


def _replace_run_metadata(
    state: ProductionRunState,
    /,
    *,
    status: RunStatus | None = None,
    last_checkpoint_id: str | None = None,
) -> ProductionRunState:
    return ProductionRunState(
        state.step_index,
        state.time,
        state.accepted_state,
        state.controller_state,
        state.rng_state,
        state.schedule_cursor,
        state.moment_states,
        state.trigger_states,
        state.output_cursor,
        state.evidence,
        state.status if status is None else status,
        state.last_checkpoint_id if last_checkpoint_id is None else last_checkpoint_id,
    )


def _replace_output_cursor(
    state: ProductionRunState, cursor: int, /
) -> ProductionRunState:
    return ProductionRunState(
        state.step_index,
        state.time,
        state.accepted_state,
        state.controller_state,
        state.rng_state,
        state.schedule_cursor,
        state.moment_states,
        state.trigger_states,
        jnp.asarray(cursor, dtype=state.output_cursor.dtype),
        state.evidence,
        state.status,
        state.last_checkpoint_id,
    )


class ProductionRunResult(StrictModule):
    """Terminal production state with its failure and sampled resource evidence.

    ``memory`` is the sampled phase memory of the run when sampling was
    requested: a measurement, never a resource ceiling.
    """

    state: ProductionRunState
    successful: Array
    failure: ProductionFailureRecord | None
    run_id: str = eqx.field(static=True)
    iteration_session_state: IterationSessionState | None = eqx.field(static=True)
    memory: PhaseMemoryEvidence | None = eqx.field(static=True, default=None)


class ProductionRunPlan(StrictModule):
    """Bounded compiled production run of one fixed-step temporal participant.

    ``evidence_retention`` bounds the native method evidence the run state
    keeps: ``"terminal"`` keeps the last accepted and last refused attempt
    with their cursors, ``"none"`` keeps nothing. An open-ended run never
    stacks per-step evidence; per-step history belongs to published outputs.
    ``archive`` binds a participant's rolling live history to scheduled
    checkpoints.
    """

    method: AbstractFixedStepMethod
    retry_policy: RobustRetryPolicy
    output_schedule: ExactTimeSchedule | None
    moments: tuple[StreamingMomentPlan, ...]
    trigger_bindings: tuple[ProductionTriggerBinding, ...]
    archive: ProductionArchivePolicy | None
    step_controller: AbstractStepSizeController | None
    validator: Callable = eqx.field(static=True)
    step_size: float = eqx.field(static=True)
    end_time: float = eqx.field(static=True)
    maximum_steps: int = eqx.field(static=True)
    checkpoint_interval: int = eqx.field(static=True)
    segment_steps: int = eqx.field(static=True)
    device_resident: bool = eqx.field(static=True)
    evidence_retention: FixedStepEvidenceRetention = eqx.field(static=True)
    validator_id: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @staticmethod
    def _validate_trigger_bindings(
        moments_: tuple[StreamingMomentPlan, ...],
        bindings: tuple[ProductionTriggerBinding, ...],
        /,
    ) -> None:
        if any(
            index >= len(moments_)
            for binding in bindings
            for index in binding.moment_indices
        ):
            raise ValueError(
                "Trigger bindings reference an unavailable streaming moment."
            )
        for binding in bindings:
            if binding.moment_components:
                for index, component in zip(
                    binding.moment_indices,
                    binding.moment_components,
                    strict=True,
                ):
                    value_size = int(np.prod(moments_[index].value_shape, dtype=np.int64))
                    if component >= max(value_size, 1):
                        raise ValueError(
                            "Trigger component is outside its streaming moment."
                        )
            elif any(moments_[index].value_shape for index in binding.moment_indices):
                raise ValueError(
                    "Vector streaming moments require explicit trigger components."
                )

    def __init__(
        self,
        method: AbstractFixedStepMethod,
        retry_policy: RobustRetryPolicy,
        /,
        *,
        step_size: float,
        end_time: float,
        maximum_steps: int,
        checkpoint_interval: int,
        segment_steps: int = 32,
        output_schedule: ExactTimeSchedule | None = None,
        moments: Sequence[StreamingMomentPlan] = (),
        trigger_bindings: Sequence[ProductionTriggerBinding] = (),
        validator: Callable | None = None,
        validator_id: str | None = None,
        device_resident: bool = False,
        evidence_retention: FixedStepEvidenceRetention = "terminal",
        archive: ProductionArchivePolicy | None = None,
        step_controller: AbstractStepSizeController | None = None,
    ) -> None:
        step = float(step_size)
        end = float(end_time)
        steps = int(maximum_steps)
        interval = int(checkpoint_interval)
        segment = int(segment_steps)
        moments_ = tuple(moments)
        bindings = tuple(trigger_bindings)
        if not isinstance(device_resident, bool):
            raise TypeError("device_resident must be Boolean.")
        if validator is None:
            if validator_id is not None:
                raise ValueError("validator_id requires a supplied validator.")
            validator_ = _finite_array_tree
            validator_identifier = "production-validator:finite-array-tree"
        else:
            validator_ = validator
            validator_identifier = "" if validator_id is None else str(validator_id)
            if not callable(validator_) or not validator_identifier:
                raise ValueError("A supplied validator requires a stable validator_id.")
        if (
            not isinstance(method, AbstractFixedStepMethod)
            or not isinstance(retry_policy, RobustRetryPolicy)
            or not math.isfinite(step)
            or step <= 0.0
            or not math.isfinite(end)
            or steps <= 0
            or interval <= 0
            or segment <= 0
            or (
                output_schedule is not None
                and not isinstance(output_schedule, ExactTimeSchedule)
            )
            or any(not isinstance(value, StreamingMomentPlan) for value in moments_)
            or any(not isinstance(value, ProductionTriggerBinding) for value in bindings)
        ):
            raise ValueError("Production run plan is invalid.")
        self._validate_trigger_bindings(moments_, bindings)
        if (
            output_schedule is not None
            and float(np.asarray(output_schedule.targets[-1]))
            > end + output_schedule.tolerance
        ):
            raise ValueError("Production output targets cannot exceed end_time.")
        required = method.required_step_size
        if required is not None and (
            not math.isfinite(float(required))
            or not np.isclose(step, float(required), rtol=0.0, atol=0.0)
        ):
            raise ValueError("Production step_size is incompatible with the method.")
        if retry_policy.maximum_retries and not method.allows_step_reduction:
            raise ValueError("Production retry policy requires forbidden step reduction.")
        retention = parse(
            evidence_retention, FixedStepEvidenceRetention, "evidence_retention"
        )
        if retention == "steps":
            raise ValueError(
                "Production runs are open-ended; retain terminal evidence and "
                "publish per-step evidence as outputs."
            )
        if archive is not None:
            if not isinstance(archive, ProductionArchivePolicy):
                raise TypeError("archive must be a ProductionArchivePolicy or None.")
            if interval > archive.window:
                raise ValueError(
                    "Checkpoint interval exceeds the participant's declared live-"
                    "history window; acknowledged history would be refused."
                )
        if step_controller is not None:
            if not isinstance(step_controller, AbstractStepSizeController):
                raise TypeError(
                    "step_controller must be AbstractStepSizeController or None."
                )
            if required is not None or not method.allows_step_reduction:
                raise ValueError(
                    "Adaptive step control requires a method without an exact step."
                )
            if not (step_controller.minimum_step <= step <= step_controller.maximum_step):
                raise ValueError(
                    "Production step_size must lie within the step-controller bounds."
                )
        self.method = method
        self.retry_policy = retry_policy
        self.output_schedule = output_schedule
        self.moments = moments_
        self.trigger_bindings = bindings
        self.archive = archive
        self.step_controller = step_controller
        self.validator = validator_
        self.step_size = step
        self.end_time = end
        self.maximum_steps = steps
        self.checkpoint_interval = interval
        self.segment_steps = segment
        self.device_resident = device_resident
        self.evidence_retention = retention
        self.validator_id = validator_identifier
        identity = {
            "kind": "production-run-plan",
            "method": method.method_id,
            "retry": retry_policy.policy_id,
            "step_size": step,
            "end_time": end,
            "maximum_steps": steps,
            "checkpoint_interval": interval,
            "segment_steps": segment,
            "output_schedule": None
            if output_schedule is None
            else output_schedule.schedule_id,
            "moments": tuple(value.plan_id for value in moments_),
            "trigger_bindings": tuple(value.binding_id for value in bindings),
            "validator": validator_identifier,
            "evidence_retention": retention,
            "archive": None if archive is None else [archive.policy_id, archive.window],
        }
        if device_resident:
            identity["device_resident"] = True
        if step_controller is not None:
            identity["step_controller"] = step_controller.controller_id
        self.plan_id = canonical_fingerprint(identity)


def _controller_proposal(
    controller: AbstractStepSizeController,
    controller_state: PyTree[Array],
    time: Array,
    /,
) -> Array:
    proposal = jnp.asarray(controller.propose(controller_state, time))
    if proposal.shape != () or not jnp.issubdtype(proposal.dtype, jnp.floating):
        raise TypeError("Step controllers must propose a real scalar step.")
    return proposal.astype(time.dtype)


def _controller_update(
    controller: AbstractStepSizeController,
    controller_state: PyTree[Array],
    previous_state: PyTree[Array],
    result: RetriedFixedStepResult,
    args: Any,
    /,
) -> PyTree[Array]:
    # Evaluated for every attempted or inactive scan slot; the caller commits it
    # only for accepted steps, so the carried state never observes a rejection.
    updated = controller.update(
        controller_state,
        previous_state,
        result.accepted_state,
        result.accepted_step_size,
        result.retry_count,
        args,
    )
    current_leaves, current_structure = jax.tree.flatten(controller_state)
    updated_leaves, updated_structure = jax.tree.flatten(updated)
    if updated_structure != current_structure or any(
        not eqx.is_array(new)
        or jnp.shape(new) != jnp.shape(old)
        or jnp.result_type(new) != jnp.result_type(old)
        for new, old in zip(updated_leaves, current_leaves, strict=True)
    ):
        raise TypeError(
            "Step-controller update must preserve the controller state structure, "
            "shapes, and dtypes."
        )
    return updated


class _SegmentState(StrictModule):
    step_index: Array
    time: Array
    accepted_state: PyTree[Array]
    controller_state: PyTree[Array]
    schedule_cursor: Array
    moment_states: tuple[StreamingMomentState, ...]
    trigger_states: tuple[AcceptedStepTriggerGraphState, ...]
    output_cursor: Array
    evidence: ProductionEvidenceState | None
    running: Array
    stop_requested: Array


class _SegmentRecord(StrictModule):
    state: _SegmentState
    result: RetriedFixedStepResult
    attempted: Array
    accepted: Array
    method_successful: Array
    schedule_cursor_before: Array
    output_due: Array
    checkpoint_due: Array
    trigger_fires: tuple[Array, ...]


@eqx.filter_jit
def _execute_compiled_segment(
    scan_step: Callable[[_SegmentState, None], tuple[_SegmentState, _SegmentRecord]],
    initial: _SegmentState,
    length: int,
    /,
) -> tuple[_SegmentState, _SegmentRecord]:
    def advance(
        carry: _SegmentState,
        unused: None,
    ) -> tuple[_SegmentState, _SegmentRecord]:
        return scan_step(carry, unused)

    return jax.lax.scan(advance, initial, xs=None, length=length)


class PreparedProductionRun:
    """Bound production runtime with bounded compiled scan segments."""

    def __init__(
        self,
        manifest: ProductionCaseManifest,
        plan: ProductionRunPlan,
        checkpoint_store: DurableCheckpointStore | ArtifactCheckpointStore,
        /,
        *,
        args: Any = None,
        args_id: str | None = None,
        publisher: ByteBoundedAsyncPublisher | None = None,
        session: IterationSession | None = None,
        resolved_run_spec: ResolvedRunSpec | None = None,
        restart_relation: RuntimeRestartRelation | None = None,
        migration_report: MigrationReport | None = None,
        attempt_observer: Callable[
            [RetriedFixedStepResult, PyTree[Array], Array, Array], None
        ]
        | None = None,
        attempt_observer_id: str | None = None,
    ) -> None:
        if (
            not isinstance(manifest, ProductionCaseManifest)
            or not isinstance(plan, ProductionRunPlan)
            or not isinstance(
                checkpoint_store, (DurableCheckpointStore, ArtifactCheckpointStore)
            )
            or checkpoint_store.manifest.manifest_id != manifest.manifest_id
        ):
            raise TypeError("Prepared production run inputs are incompatible.")
        if manifest.method_id != plan.method.method_id:
            raise ValueError(
                "Production manifest method identity does not match the plan."
            )
        if (
            manifest.inventory is not None
            and manifest.inventory.identity("program") != plan.plan_id
        ):
            raise ValueError(
                "Production manifest program identity does not match the plan."
            )
        if publisher is not None and not isinstance(publisher, ByteBoundedAsyncPublisher):
            raise TypeError("publisher must be ByteBoundedAsyncPublisher or None.")
        if session is not None and not isinstance(session, IterationSession):
            raise TypeError("session must be IterationSession or None.")
        if attempt_observer is None:
            if attempt_observer_id is not None:
                raise ValueError("attempt_observer_id requires an observer.")
        elif not callable(attempt_observer) or not attempt_observer_id:
            raise ValueError("An attempt observer requires a stable observer ID.")
        if publisher is None and (
            plan.output_schedule is not None
            or any(value.action == "publish" for value in plan.trigger_bindings)
        ):
            raise ValueError("Scheduled or triggered publication requires a publisher.")
        if args_id is None:
            if args is not None:
                raise ValueError("Bound production args require a stable args_id.")
            args_identifier = "production-args:none"
        else:
            args_identifier = str(args_id)
            if not args_identifier:
                raise ValueError("args_id must be nonempty when supplied.")
        if isinstance(checkpoint_store, ArtifactCheckpointStore):
            resolved = checkpoint_store.resolved_run_spec
            if resolved_run_spec is not None and (
                not isinstance(resolved_run_spec, ResolvedRunSpec)
                or resolved_run_spec.spec_id != resolved.spec_id
            ):
                raise ValueError(
                    "Prepared resolved run does not match the repository store binding."
                )
            relation = (
                RuntimeRestartRelation.identity(manifest.topology_id)
                if restart_relation is None
                else restart_relation
            )
            if not isinstance(relation, RuntimeRestartRelation):
                raise TypeError(
                    "restart_relation must be RuntimeRestartRelation or None."
                )
            persistence_identity = {
                "kind": "artifact",
                "store": checkpoint_store.store_id,
                "resolved_run": resolved.spec_id,
                "repository_support_tuple": (
                    checkpoint_store.repository_support_tuple_id
                ),
                "deployment_support_tuples": (
                    checkpoint_store.deployment_support_tuple_ids
                ),
                "restart_relation": relation.relation_id,
                "replay_classification": relation.classification,
                "migration_report": None
                if migration_report is None
                else migration_report.report_id,
            }
        else:
            if resolved_run_spec is not None and not isinstance(
                resolved_run_spec, ResolvedRunSpec
            ):
                raise TypeError("resolved_run_spec must be ResolvedRunSpec or None.")
            if restart_relation is not None or migration_report is not None:
                raise ValueError(
                    "Topology and configuration migration require an artifact repository."
                )
            resolved = resolved_run_spec
            relation = RuntimeRestartRelation.identity(manifest.topology_id)
            persistence_identity = None
        self.manifest = manifest
        self.plan = plan
        self.checkpoint_store = checkpoint_store
        self.args = args
        self.args_id = args_identifier
        self.publisher = publisher
        self.iteration_session = session
        if session is None:
            self.iteration_scope = None
        else:
            iteration_plan = IterationPlan(granularity="step")
            iteration_capabilities = IterationCapabilities(
                ("terminal", "segment", "step"),
                host_stop=True,
                host_streaming=True,
                checkpointable=True,
            )
            self.iteration_scope = bind_iteration_scope(
                iteration_plan,
                iteration_capabilities,
                f"production:{plan.method.method_id}",
            )
        self.resolved_run_spec = resolved
        self.restart_relation = relation
        self.migration_report = migration_report
        self._terminal_iteration_emitted = False
        self.attempt_observer = attempt_observer
        self.attempt_observer_id = attempt_observer_id
        identity = {
            "kind": "prepared-production-run",
            "manifest": manifest.manifest_id,
            "plan": plan.plan_id,
            "checkpoint_policy": checkpoint_store.policy.policy_id,
            "checkpoint_encoding": checkpoint_store.encoding_plan.encoding_id,
            "args": args_identifier,
            "iteration_session": None if session is None else session.session_id,
            "iteration_control": None if session is None else session.control_id,
        }
        if attempt_observer is not None:
            identity["attempt_observer"] = attempt_observer_id
        if persistence_identity is not None:
            identity["persistence"] = persistence_identity
        elif resolved is not None:
            identity["resolved_run"] = resolved.spec_id
        self.run_id = canonical_fingerprint(identity)
        if isinstance(checkpoint_store, ArtifactCheckpointStore):
            checkpoint_store.bind_runtime(
                self.run_id,
                relation,
                migration_report=migration_report,
            )
        self.last_replay_classification: str | None = None
        self._last_checkpoint_receipt: CheckpointCommitReceipt | None = None
        self._compiled_segment = self._compile_segment(plan.segment_steps)
        self._compiled_one_step = (
            self._compiled_segment
            if plan.segment_steps == 1
            else self._compile_segment(1)
        )

    def _compile_segment(
        self, length: int, /
    ) -> Callable[[_SegmentState], tuple[_SegmentState, _SegmentRecord]]:
        plan = self.plan
        args = self.args

        def scan_step(
            carry: _SegmentState, unused: None
        ) -> tuple[_SegmentState, _SegmentRecord]:
            del unused
            tolerance = jnp.asarray(
                32.0 * jnp.finfo(carry.time.dtype).eps, dtype=carry.time.dtype
            )
            active = (
                carry.running
                & ~carry.stop_requested
                & (carry.step_index < plan.maximum_steps)
                & (carry.time < plan.end_time - tolerance)
            )
            if plan.step_controller is None:
                nominal_step = jnp.asarray(plan.step_size, dtype=carry.time.dtype)
            else:
                nominal_step = _controller_proposal(
                    plan.step_controller, carry.controller_state, carry.time
                )
            proposed_step = jnp.minimum(
                nominal_step,
                jnp.asarray(plan.end_time, dtype=carry.time.dtype) - carry.time,
            )
            if plan.output_schedule is not None:
                proposed_step = plan.output_schedule.clamp_step(
                    carry.time, proposed_step, carry.schedule_cursor
                )

            def advance(_: None) -> RetriedFixedStepResult:
                return retry_fixed_step(
                    plan.method,
                    plan.retry_policy,
                    carry.step_index,
                    carry.time,
                    carry.accepted_state,
                    proposed_step,
                    args,
                )

            def inactive(_: None) -> RetriedFixedStepResult:
                return inactive_fixed_step_retry(
                    plan.method,
                    plan.retry_policy,
                    carry.step_index,
                    carry.time,
                    carry.accepted_state,
                    proposed_step,
                    args,
                )

            result = jax.lax.cond(active, advance, inactive, operand=None)
            valid = jnp.asarray(plan.validator(result.accepted_state))
            if valid.shape != () or valid.dtype != jnp.dtype(jnp.bool_):
                raise TypeError(
                    "Production validators must return a scalar Boolean array."
                )
            accepted = active & result.successful & valid
            next_time = carry.time + jnp.where(accepted, result.accepted_step_size, 0.0)
            next_step = carry.step_index + accepted.astype(carry.step_index.dtype)
            next_state = tree_where(accepted, result.accepted_state, carry.accepted_state)
            checkpoint_due = accepted & (next_step % plan.checkpoint_interval == 0)
            if plan.archive is not None:
                # The scheduled checkpoint commits exactly this acknowledged state.
                next_state = tree_where(
                    checkpoint_due, plan.archive.acknowledge(next_state), next_state
                )
            if plan.step_controller is None:
                controller_state = carry.controller_state
            else:
                controller_state = tree_where(
                    accepted,
                    _controller_update(
                        plan.step_controller,
                        carry.controller_state,
                        carry.accepted_state,
                        result,
                        args,
                    ),
                    carry.controller_state,
                )
            proposed_moments = tuple(
                moment.update(
                    next_time,
                    next_state,
                    moment_state,
                    previous_time=carry.time,
                    args=args,
                )
                for moment, moment_state in zip(
                    plan.moments, carry.moment_states, strict=True
                )
            )
            moment_states = tuple(
                tree_where(accepted, proposed, current)
                for proposed, current in zip(
                    proposed_moments, carry.moment_states, strict=True
                )
            )
            trigger_states = []
            trigger_fires = []
            for binding, trigger_state in zip(
                plan.trigger_bindings, carry.trigger_states, strict=True
            ):
                if binding.moment_components:
                    values = tuple(
                        moment_states[index].mean.reshape((-1,))[component]
                        for index, component in zip(
                            binding.moment_indices,
                            binding.moment_components,
                            strict=True,
                        )
                    )
                else:
                    values = tuple(
                        moment_states[index].mean.reshape(())
                        for index in binding.moment_indices
                    )
                fire, proposed_trigger = binding.graph.evaluate(
                    values, trigger_state, accepted=accepted
                )
                trigger_fires.append(fire)
                trigger_states.append(
                    tree_where(accepted, proposed_trigger, trigger_state)
                )
            if plan.output_schedule is None:
                schedule_cursor = carry.schedule_cursor
                output_due = jnp.asarray(False)
            else:
                proposed_cursor = plan.output_schedule.advance_cursor(
                    next_time, carry.schedule_cursor
                )
                schedule_cursor = jnp.where(
                    accepted, proposed_cursor, carry.schedule_cursor
                )
                output_due = accepted & (schedule_cursor > carry.schedule_cursor)
            stop_fire = jnp.asarray(False)
            publish_count = jnp.asarray(0, dtype=carry.output_cursor.dtype)
            for binding, fire in zip(plan.trigger_bindings, trigger_fires, strict=True):
                if binding.action == "stop":
                    stop_fire = stop_fire | fire
                elif binding.action == "publish":
                    publish_count = publish_count + fire.astype(publish_count.dtype)
            output_increment = (schedule_cursor - carry.schedule_cursor).astype(
                carry.output_cursor.dtype
            ) + publish_count
            running = carry.running & ~(active & ~accepted)
            next_carry = _SegmentState(
                next_step,
                next_time,
                next_state,
                controller_state,
                schedule_cursor,
                moment_states,
                tuple(trigger_states),
                carry.output_cursor + output_increment,
                _record_production_evidence(
                    carry.evidence, carry.step_index, active, accepted, result
                ),
                running,
                carry.stop_requested | stop_fire,
            )
            record = _SegmentRecord(
                next_carry,
                result,
                active,
                accepted,
                result.successful,
                carry.schedule_cursor,
                output_due,
                checkpoint_due,
                tuple(trigger_fires),
            )
            return next_carry, record

        converted_step: (
            Callable[[_SegmentState, None], tuple[_SegmentState, _SegmentRecord]] | None
        ) = None

        def execute(initial: _SegmentState) -> tuple[_SegmentState, _SegmentRecord]:
            nonlocal converted_step
            if converted_step is None:
                # The first real state supplies shape/role metadata, not a
                # numerical evaluation. Hoist method/configuration arrays so
                # they remain dynamic operands rather than folded constants.
                converted_step = eqx.filter_closure_convert(scan_step, initial, None)
            return _execute_compiled_segment(converted_step, initial, length)

        return execute

    def _preflight_horizon(self, time: ArrayLike, step_index: ArrayLike, /) -> None:
        start = float(np.asarray(time))
        step = int(np.asarray(step_index))
        tolerance = 32.0 * np.finfo(np.asarray(time).dtype).eps
        if not math.isfinite(start) or start > self.plan.end_time + tolerance:
            raise ValueError("Production start time exceeds the absolute end_time.")
        if step < 0 or step > self.plan.maximum_steps:
            raise ValueError("Production step index exceeds absolute step capacity.")
        remaining = max(self.plan.end_time - start, 0.0)
        # An adaptive controller never proposes more than maximum_step, so the
        # nominal count is a lower bound on the accepted steps still required.
        step_bound = (
            self.plan.step_size
            if self.plan.step_controller is None
            else self.plan.step_controller.maximum_step
        )
        nominal_steps = int(math.ceil(max(remaining - tolerance, 0.0) / step_bound))
        if step + nominal_steps > self.plan.maximum_steps:
            raise ValueError(
                "Absolute step capacity cannot reach end_time from this state."
            )
        if not self.plan.method.allows_step_reduction:
            points = [self.plan.end_time]
            if self.plan.output_schedule is not None:
                points.extend(
                    float(value)
                    for value in np.asarray(self.plan.output_schedule.targets)
                    if float(value) > start + self.plan.output_schedule.tolerance
                )
            method_tolerance = self.plan.method.schedule_alignment_tolerance
            if method_tolerance is not None and (
                not math.isfinite(float(method_tolerance))
                or float(method_tolerance) < 0.0
            ):
                raise ValueError("Method schedule alignment tolerance is invalid.")
            for point in points:
                raw = (point - start) / self.plan.step_size
                rounded = round(raw)
                aligned = (
                    np.isclose(raw, rounded, rtol=1.0e-12, atol=1.0e-12)
                    if method_tolerance is None
                    else abs(point - (start + rounded * self.plan.step_size))
                    <= float(method_tolerance)
                )
                if raw < -tolerance or not aligned:
                    raise ValueError(
                        "Method step-reduction constraints are incompatible with the runtime horizon."
                    )

    def initial_state(
        self,
        state: Any,
        /,
        *,
        time: ArrayLike = 0.0,
        controller_state: Any = (),
        rng_state: Any = (),
    ) -> ProductionRunState:
        if self.iteration_session is not None and (
            self.iteration_session.cursor != 0 or self.iteration_session.stop_requested
        ):
            raise ValueError("A new production state requires a fresh iteration session.")
        value = _canonical_structured_state(state)
        dtype = _state_dtype(value)
        if str(jnp.dtype(dtype)) != self.manifest.dtype:
            raise ValueError("Initial state precision does not match the case manifest.")
        time_dtype = jnp.asarray(0, dtype=dtype).real.dtype
        time_ = jnp.asarray(time, dtype=time_dtype)
        if time_.shape != ():
            raise ValueError("Production start time must be scalar.")
        self._preflight_horizon(time_, jnp.asarray(0, dtype=jnp.int64))
        schedule_cursor = (
            jnp.asarray(0, dtype=jnp.int64)
            if self.plan.output_schedule is None
            else self.plan.output_schedule.initial_cursor(time_).astype(jnp.int64)
        )
        controller = self.plan.step_controller
        if controller is None:
            controller_state_ = controller_state
        elif jax.tree.leaves(controller_state):
            raise ValueError(
                "A plan step controller owns the production controller state."
            )
        else:
            controller_state_ = controller.initial_state(
                jnp.asarray(self.plan.step_size, dtype=time_dtype)
            )
        return ProductionRunState(
            jnp.asarray(0, dtype=jnp.int64),
            time_,
            value,
            _canonical_auxiliary_tree(controller_state_, "controller state"),
            _canonical_auxiliary_tree(rng_state, "RNG state"),
            schedule_cursor,
            tuple(moment.initial_state(time_dtype) for moment in self.plan.moments),
            tuple(
                binding.graph.initial_state(time_dtype)
                for binding in self.plan.trigger_bindings
            ),
            jnp.asarray(0, dtype=jnp.int64),
            self._initial_evidence(value, time_),
            "ready",
            "",
        )

    def _initial_evidence(
        self, state: PyTree[Array], time: Array, /
    ) -> ProductionEvidenceState | None:
        """Empty bounded record shaped by the evidence the retried method publishes.

        A method publishing no evidence still retains the accepted/refused
        cursors; its evidence trees are then empty.
        """
        if self.plan.evidence_retention == "none":
            return None
        structure = eqx.filter_eval_shape(
            retry_fixed_step,
            self.plan.method,
            self.plan.retry_policy,
            jnp.asarray(0, dtype=jnp.int64),
            time,
            state,
            jnp.asarray(self.plan.step_size, dtype=time.dtype),
            self.args,
        )
        empty = jax.tree.map(
            lambda leaf: jnp.zeros(leaf.shape, leaf.dtype), structure.evidence
        )
        unset = jnp.asarray(-1, dtype=jnp.int64)
        return ProductionEvidenceState(
            empty,
            unset,
            empty,
            unset,
            jnp.asarray(-1, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int64),
        )

    def _iteration_session_checkpoint(self, /) -> tuple[()] | tuple[Array, Array]:
        if self.iteration_session is None:
            return ()
        state = self.iteration_session.snapshot()
        return (
            jnp.asarray(state.cursor, dtype=jnp.int64),
            jnp.asarray(state.stop_requested, dtype=jnp.bool_),
        )

    def _envelope(self, state: ProductionRunState, /) -> RuntimeCheckpointEnvelope:
        return RuntimeCheckpointEnvelope(
            state.accepted_state,
            time=state.time,
            step_index=state.step_index,
            schedule_cursor=state.schedule_cursor,
            mesh_id=self.manifest.topology_id,
            method_id=self.manifest.method_id,
            precision_id=self.manifest.precision_id,
            topology_epoch_id=self.manifest.geometry_layout_id,
            controller_state=(
                state.controller_state,
                state.trigger_states,
                state.output_cursor,
                self._iteration_session_checkpoint(),
                state.evidence,
            ),
            observer_states=state.moment_states,
            rng_state=state.rng_state,
            runtime_id=self.run_id,
            encoding_plan=self.checkpoint_store.encoding_plan,
            inventory=self.manifest.inventory,
        )

    def commit_checkpoint(
        self, state: ProductionRunState, /
    ) -> tuple[ProductionRunState, CheckpointCommitReceipt]:
        """Durably commit state and return store-verified commit evidence."""

        envelope = self._envelope(state)
        generation = self.checkpoint_store.generation_for_commit(envelope)
        receipt = self.checkpoint_store.commit(generation, envelope)
        verified = self.checkpoint_store.verify_commit(receipt)
        if (
            verified.checkpoint_id != envelope.checkpoint_id
            or verified.content_digest != envelope.content_digest
            or verified.runtime_id != self.run_id
            or verified.accepted_step != int(np.asarray(state.step_index))
        ):
            raise ValueError("Checkpoint commit receipt does not bind runtime state.")
        self._last_checkpoint_receipt = verified
        return (
            _replace_run_metadata(state, last_checkpoint_id=verified.checkpoint_id),
            verified,
        )

    def checkpoint(self, state: ProductionRunState, /) -> ProductionRunState:
        checkpointed, _receipt = self.commit_checkpoint(state)
        return checkpointed

    def resume(self, template: ProductionRunState, /) -> ProductionRunState:
        envelope = self.checkpoint_store.latest(
            template.accepted_state,
            controller_template=(
                template.controller_state,
                template.trigger_states,
                template.output_cursor,
                self._iteration_session_checkpoint(),
                template.evidence,
            ),
            observer_templates=template.moment_states,
            rng_template=template.rng_state,
            runtime_id=self.run_id,
        )
        if isinstance(self.checkpoint_store, ArtifactCheckpointStore):
            self.last_replay_classification = (
                self.checkpoint_store.last_replay_classification
            )
            self.checkpoint_store.dispatch_outbox(self.publisher)
        self._last_checkpoint_receipt = self.checkpoint_store.receipt_for(envelope)
        controller, triggers, output_cursor, iteration_session_state, evidence = (
            envelope.controller_state
        )
        if isinstance(self.checkpoint_store, ArtifactCheckpointStore) and int(
            np.asarray(output_cursor)
        ) != (self.checkpoint_store.outbox_cursor):
            raise ValueError("Checkpoint output cursor does not match its outbox.")
        if self.iteration_session is not None:
            cursor, stop_requested = iteration_session_state
            self.iteration_session.restore(
                IterationSessionState(
                    self.iteration_session.session_id,
                    int(np.asarray(cursor)),
                    bool(np.asarray(stop_requested)),
                )
            )
        self._preflight_horizon(envelope.time, envelope.step_index)
        expected_cursor = (
            0
            if self.plan.output_schedule is None
            else int(np.asarray(self.plan.output_schedule.initial_cursor(envelope.time)))
        )
        if int(np.asarray(envelope.schedule_cursor)) != expected_cursor:
            raise ValueError("Checkpoint output schedule cursor is stale.")
        return ProductionRunState(
            envelope.step_index,
            envelope.time,
            envelope.state,
            controller,
            envelope.rng_state,
            envelope.schedule_cursor,
            envelope.observer_states,
            triggers,
            output_cursor,
            evidence,
            "ready",
            envelope.checkpoint_id,
        )

    def _commit_terminal(
        self,
        state: ProductionRunState,
        failure: ProductionFailureRecord | None,
        memory: PhaseMemoryEvidence | None,
        /,
    ) -> ProductionTerminalManifest:
        checkpoint_id = ""
        if state.last_checkpoint_id:
            receipt = self._last_checkpoint_receipt
            if receipt is None or receipt.checkpoint_id != state.last_checkpoint_id:
                raise ValueError(
                    "Terminal state checkpoint has no store-issued commit receipt."
                )
            checkpoint_id = self.checkpoint_store.verify_commit(receipt).checkpoint_id
        terminal = ProductionTerminalManifest(
            state.status,
            self.manifest.manifest_id,
            self.run_id,
            checkpoint_id,
            failure,
            (
                None
                if self.iteration_session is None
                else self.iteration_session.snapshot()
            ),
        )
        payload = terminal.payload()
        if memory is not None:
            # Sampled measurements are evidence, never part of the terminal identity.
            payload["resource_evidence"] = memory.to_payload()
        self.checkpoint_store.commit_terminal(payload)
        return terminal

    def _index_tree(self, tree: Any, index: int, /) -> Any:
        if self.plan.device_resident:
            return jax.tree.map(lambda leaf: leaf[index], tree)
        return jax.tree.map(lambda leaf: np.asarray(leaf)[index], tree)

    @staticmethod
    def _place_tree_like(value: Any, reference: Any, /) -> Any:
        if jax.tree.structure(value) != jax.tree.structure(reference):
            raise ValueError("Device-resident state changed its PyTree structure.")
        return jax.tree.map(
            lambda leaf, template: (
                jax.device_put(leaf, template.sharding)
                if isinstance(template, jax.Array)
                else leaf
            ),
            value,
            reference,
        )

    @classmethod
    def _place_production_state_like(
        cls,
        state: ProductionRunState,
        reference: ProductionRunState,
        /,
    ) -> ProductionRunState:
        return ProductionRunState(
            state.step_index,
            state.time,
            cls._place_tree_like(state.accepted_state, reference.accepted_state),
            state.controller_state,
            state.rng_state,
            state.schedule_cursor,
            state.moment_states,
            state.trigger_states,
            state.output_cursor,
            state.evidence,
            state.status,
            state.last_checkpoint_id,
        )

    def _segment_initial(self, state: ProductionRunState, /) -> _SegmentState:
        return _SegmentState(
            state.step_index,
            state.time,
            state.accepted_state,
            # Without a plan controller the auxiliary controller state is host-owned
            # and never enters the compiled carry.
            () if self.plan.step_controller is None else state.controller_state,
            state.schedule_cursor,
            state.moment_states,
            state.trigger_states,
            state.output_cursor,
            state.evidence,
            jnp.asarray(True),
            jnp.asarray(
                False
                if self.iteration_session is None
                else self.iteration_session.stop_requested
            ),
        )

    def _production_state(
        self,
        segment: _SegmentState,
        source: ProductionRunState,
        status: RunStatus,
        last_checkpoint_id: str,
        /,
    ) -> ProductionRunState:
        return ProductionRunState(
            segment.step_index,
            segment.time,
            segment.accepted_state,
            (
                source.controller_state
                if self.plan.step_controller is None
                else segment.controller_state
            ),
            source.rng_state,
            segment.schedule_cursor,
            segment.moment_states,
            segment.trigger_states,
            segment.output_cursor,
            segment.evidence,
            status,
            last_checkpoint_id,
        )

    def _publish(
        self,
        event_id: str,
        cursor: int,
        state: PyTree[Array],
        /,
    ) -> str | None:
        if self.publisher is None:
            return "PRODUCTION_OUTPUT_PUBLISHER_UNAVAILABLE"
        try:
            if isinstance(self.checkpoint_store, ArtifactCheckpointStore):
                self.checkpoint_store.stage_output(event_id, cursor, state)
            else:
                self.publisher.publish(event_id, state)
        except Exception as error:
            emit(
                "ERROR",
                "solver.production.output_publish_failed",
                "Production output publication failed",
                diagnostic=str(error),
                error_type=type(error).__name__,
            )
            return "PRODUCTION_OUTPUT_PUBLISH_FAILED"
        return None

    def _drain_outputs(self, /) -> str | None:
        if self.publisher is None:
            return None
        try:
            if isinstance(self.checkpoint_store, ArtifactCheckpointStore):
                acknowledged = self.checkpoint_store.dispatch_outbox(self.publisher)
                # Terminal records bind the newest commit of the checkpoint.
                if acknowledged is not None:
                    self._last_checkpoint_receipt = acknowledged
            else:
                self.publisher.drain()
        except Exception as error:
            emit(
                "ERROR",
                "solver.production.output_drain_failed",
                "Production output drain failed",
                diagnostic=str(error),
                error_type=type(error).__name__,
            )
            return "PRODUCTION_OUTPUT_DRAIN_FAILED"
        return None

    def _bound_iteration_scope(self, /) -> IterationScope:
        scope = self.iteration_scope
        if scope is None:
            raise RuntimeError("Production iteration session has no bound scope.")
        return scope

    def _emit_iteration_start(self, state: ProductionRunState, /) -> None:
        if self.iteration_session is None or self.iteration_session.cursor != 0:
            return
        scope = self._bound_iteration_scope()
        zero = jnp.zeros((), dtype=state.time.dtype)
        self.iteration_session.emit(
            scope,
            _production_iteration_record(
                IterationPhase.START,
                state.step_index,
                ProductionIterationMetrics(
                    state.time,
                    zero,
                    0,
                    True,
                    True,
                    False,
                    False,
                ),
            ),
        )

    def _emit_iteration_terminal(
        self,
        state: ProductionRunState,
        failure: ProductionFailureRecord | None,
        /,
    ) -> None:
        if self._terminal_iteration_emitted:
            return
        if self.iteration_session is None:
            return
        scope = self._bound_iteration_scope()
        zero = jnp.zeros((), dtype=state.time.dtype)
        status = 0 if state.status == "completed" and failure is None else 1
        self.iteration_session.emit(
            scope,
            _production_iteration_record(
                IterationPhase.TERMINAL,
                state.step_index,
                ProductionIterationMetrics(
                    state.time,
                    zero,
                    0,
                    failure is None,
                    state.status == "completed",
                    False,
                    False,
                ),
                committed=state.status == "completed",
                terminal=True,
                status=status,
            ),
        )
        self._terminal_iteration_emitted = True

    def _observe_attempt(
        self,
        transition: RetriedFixedStepResult,
        previous_state: PyTree[Array],
        previous_step: Array,
        previous_time: Array,
        snapshot: ProductionRunState,
        checkpoint_id: str,
        /,
    ) -> ProductionFailureRecord | None:
        if self.attempt_observer is None:
            return None
        try:
            self.attempt_observer(
                transition, previous_state, previous_step, previous_time
            )
        except Exception as error:
            # External host observers must fail visibly, never drop evidence
            # while reporting a successful production run.
            return ProductionFailureRecord(
                snapshot.step_index,
                snapshot.time,
                "attempt-observer-failed",
                f"PRODUCTION_ATTEMPT_OBSERVER_FAILED:{type(error).__name__}:{error}",
                checkpoint_id,
            )
        return None

    def _rejected_attempt_failure(
        self,
        snapshot: ProductionRunState,
        transition: RetriedFixedStepResult,
        method_successful: bool,
        checkpoint_id: str,
        /,
    ) -> ProductionFailureRecord:
        terminal = bool(np.asarray(transition.terminal_failure))
        if terminal:
            category = "terminal-method-failure"
            error_code = "PRODUCTION_TERMINAL_METHOD_FAILURE"
        elif method_successful:
            category = "state-invalid"
            error_code = "PRODUCTION_STATE_INVALID"
        else:
            category = "step-rejected"
            error_code = "PRODUCTION_STEP_REJECTED"
        return ProductionFailureRecord(
            snapshot.step_index, snapshot.time, category, error_code, checkpoint_id
        )

    def _process_segment(
        self,
        source: ProductionRunState,
        final_segment: _SegmentState,
        records: _SegmentRecord,
        /,
    ) -> tuple[ProductionRunState, ProductionFailureRecord | None]:
        attempted = np.asarray(records.attempted, dtype=np.bool_)
        accepted = np.asarray(records.accepted, dtype=np.bool_)
        method_successful = np.asarray(records.method_successful, dtype=np.bool_)
        output_due = np.asarray(records.output_due, dtype=np.bool_)
        checkpoint_due = np.asarray(records.checkpoint_due, dtype=np.bool_)
        trigger_fires = tuple(
            np.asarray(value, dtype=np.bool_) for value in records.trigger_fires
        )
        last_checkpoint = source.last_checkpoint_id
        event_cursor = int(np.asarray(source.output_cursor))
        previous_state = source.accepted_state
        previous_time = source.time
        previous_step = source.step_index
        for index in np.flatnonzero(attempted):
            snapshot_segment = self._index_tree(records.state, int(index))
            snapshot = self._production_state(
                snapshot_segment, source, "running", last_checkpoint
            )
            if self.plan.device_resident:
                snapshot = self._place_production_state_like(snapshot, source)
            transition = self._index_tree(records.result, int(index))
            observer_failure = self._observe_attempt(
                transition,
                previous_state,
                previous_step,
                previous_time,
                snapshot,
                last_checkpoint,
            )
            if observer_failure is not None:
                return _replace_run_metadata(snapshot, status="failed"), observer_failure
            previous_state = snapshot.accepted_state
            previous_time = snapshot.time
            previous_step = snapshot.step_index
            host_stop = False
            if self.iteration_session is not None:
                host_stop = self.iteration_session.emit(
                    self._bound_iteration_scope(),
                    _production_iteration_record(
                        (
                            IterationPhase.COMMIT
                            if accepted[index]
                            else IterationPhase.ATTEMPT
                        ),
                        snapshot.step_index,
                        ProductionIterationMetrics(
                            snapshot.time,
                            transition.accepted_step_size,
                            transition.retry_count,
                            method_successful[index],
                            accepted[index],
                            output_due[index],
                            checkpoint_due[index],
                        ),
                        committed=accepted[index],
                        status=0 if accepted[index] else 1,
                    ),
                )
            if not accepted[index]:
                failed = _replace_run_metadata(snapshot, status="failed")
                return failed, self._rejected_attempt_failure(
                    failed, transition, bool(method_successful[index]), last_checkpoint
                )
            if output_due[index]:
                schedule = self.plan.output_schedule
                if schedule is None:
                    raise RuntimeError(
                        "Output-due state has no bound production schedule."
                    )
                before = int(np.asarray(records.schedule_cursor_before)[index])
                after = int(np.asarray(snapshot.schedule_cursor))
                for cursor in range(before, after):
                    event_id = canonical_fingerprint(
                        {
                            "kind": "scheduled-production-output",
                            "run": self.run_id,
                            "schedule": schedule.schedule_id,
                            "cursor": cursor,
                        }
                    )
                    detail = self._publish(
                        event_id, event_cursor, snapshot.accepted_state
                    )
                    if detail is None:
                        event_cursor += 1
                    if detail is not None:
                        failed = _replace_run_metadata(snapshot, status="failed")
                        failed = _replace_output_cursor(failed, event_cursor)
                        return failed, ProductionFailureRecord(
                            failed.step_index,
                            failed.time,
                            "output-failed",
                            detail,
                            last_checkpoint,
                        )
            trigger_checkpoint = False
            for binding_index, binding in enumerate(self.plan.trigger_bindings):
                if not trigger_fires[binding_index][index]:
                    continue
                if binding.action == "checkpoint":
                    trigger_checkpoint = True
                elif binding.action == "publish":
                    fire_count = int(
                        np.asarray(snapshot.trigger_states[binding_index].fire_count)
                    )
                    event_id = canonical_fingerprint(
                        {
                            "kind": "triggered-production-output",
                            "run": self.run_id,
                            "binding": binding.binding_id,
                            "action": binding.action_id,
                            "fire_count": fire_count,
                        }
                    )
                    detail = self._publish(
                        event_id, event_cursor, snapshot.accepted_state
                    )
                    if detail is None:
                        event_cursor += 1
                    if detail is not None:
                        failed = _replace_run_metadata(snapshot, status="failed")
                        failed = _replace_output_cursor(failed, event_cursor)
                        return failed, ProductionFailureRecord(
                            failed.step_index,
                            failed.time,
                            "output-failed",
                            detail,
                            last_checkpoint,
                        )
            if event_cursor != int(np.asarray(snapshot.output_cursor)):
                raise RuntimeError(
                    "Production output cursor diverged from ordered output events."
                )
            tolerance = 32.0 * np.finfo(np.asarray(snapshot.time).dtype).eps
            terminal_status: RunStatus | None = None
            if host_stop or bool(np.asarray(snapshot_segment.stop_requested)):
                terminal_status = "canceled"
            elif float(np.asarray(snapshot.time)) >= self.plan.end_time - tolerance:
                terminal_status = "completed"
            elif int(np.asarray(snapshot.step_index)) >= self.plan.maximum_steps:
                terminal_status = "failed"
            if terminal_status is not None:
                snapshot = _replace_run_metadata(snapshot, status=terminal_status)
                self._emit_iteration_terminal(snapshot, None)
            if checkpoint_due[index] or trigger_checkpoint:
                if isinstance(self.checkpoint_store, ArtifactCheckpointStore):
                    snapshot = self.checkpoint(snapshot)
                    last_checkpoint = snapshot.last_checkpoint_id
                    detail = self._drain_outputs()
                else:
                    detail = self._drain_outputs()
                    if detail is None:
                        snapshot = self.checkpoint(snapshot)
                        last_checkpoint = snapshot.last_checkpoint_id
                if detail is not None:
                    failed = _replace_run_metadata(snapshot, status="failed")
                    return failed, ProductionFailureRecord(
                        failed.step_index,
                        failed.time,
                        "output-failed",
                        detail,
                        last_checkpoint,
                    )
            if host_stop:
                return _replace_run_metadata(snapshot, status="canceled"), None
        status: RunStatus
        tolerance = 32.0 * np.finfo(np.asarray(final_segment.time).dtype).eps
        if not bool(np.asarray(final_segment.running)):
            status = "failed"
        elif bool(np.asarray(final_segment.stop_requested)):
            status = "canceled"
        elif float(np.asarray(final_segment.time)) >= self.plan.end_time - tolerance:
            status = "completed"
        elif int(np.asarray(final_segment.step_index)) >= self.plan.maximum_steps:
            status = "failed"
        else:
            status = "running"
        current = self._production_state(final_segment, source, status, last_checkpoint)
        if status == "failed":
            return current, ProductionFailureRecord(
                current.step_index,
                current.time,
                "step-capacity-exhausted",
                "PRODUCTION_STEP_CAPACITY_EXHAUSTED",
                last_checkpoint,
            )
        return current, None

    def _execute(
        self, state: ProductionRunState, *, one_step: bool
    ) -> tuple[ProductionRunState, ProductionFailureRecord | None, _SegmentRecord]:
        if state.status not in ("ready", "running"):
            raise ValueError("Only ready or running production state can advance.")
        self._emit_iteration_start(state)
        executor = self._compiled_one_step if one_step else self._compiled_segment
        final_segment, records = executor(self._segment_initial(state))
        if self.plan.device_resident:
            processed_segment, processed_records = final_segment, records
        else:
            processed_segment, processed_records = jax.device_get(
                (final_segment, records)
            )
        current, failure = self._process_segment(
            state, processed_segment, processed_records
        )
        if self.plan.device_resident:
            current = self._place_production_state_like(current, state)
        return current, failure, processed_records

    def step(
        self, state: ProductionRunState, /
    ) -> tuple[ProductionRunState, RetriedFixedStepResult]:
        current, _failure, records = self._execute(state, one_step=True)
        attempted = np.flatnonzero(np.asarray(records.attempted, dtype=np.bool_))
        if attempted.size != 1:
            raise ValueError("Production state has already reached its horizon.")
        transition = self._index_tree(records.result, int(attempted[0]))
        if self.plan.device_resident:
            transition = RetriedFixedStepResult(
                candidate_state=self._place_tree_like(
                    transition.candidate_state, state.accepted_state
                ),
                accepted_state=self._place_tree_like(
                    transition.accepted_state, state.accepted_state
                ),
                successful=transition.successful,
                accepted_step_size=transition.accepted_step_size,
                retry_count=transition.retry_count,
                attempted_step_sizes=transition.attempted_step_sizes,
                attempt_executed=transition.attempt_executed,
                attempt_successful=transition.attempt_successful,
                evidence=transition.evidence,
                attempt_evidence=transition.attempt_evidence,
                decision_id=transition.decision_id,
                terminal_failure=transition.terminal_failure,
            )
        return current, transition

    def run(
        self,
        state: ProductionRunState,
        /,
        *,
        memory_sampling_interval: float | None = None,
    ) -> ProductionRunResult:
        """Advance to a terminal status and commit its terminal manifest.

        With ``memory_sampling_interval`` host and addressable-device memory are
        sampled during the run; that phase evidence reaches the result and the
        terminal record. It is a measurement, never a resource ceiling: hard
        limits come from declared capacities admitted before execution.
        """
        if memory_sampling_interval is None:
            current, failure = self._advance_to_terminal(state)
            memory = None
        else:
            with PhaseMemorySampler(
                "production-run",
                interval_seconds=memory_sampling_interval,
                devices=tuple(jax.local_devices()),
            ) as sampler:
                current, failure = self._advance_to_terminal(state)
            memory = sampler.evidence
        self._commit_terminal(current, failure, memory)
        return ProductionRunResult(
            current,
            jnp.asarray(failure is None and current.status == "completed"),
            failure,
            self.run_id,
            (
                None
                if self.iteration_session is None
                else self.iteration_session.snapshot()
            ),
            memory,
        )

    def _advance_to_terminal(
        self, state: ProductionRunState, /
    ) -> tuple[ProductionRunState, ProductionFailureRecord | None]:
        initial_output_cursor = int(np.asarray(state.output_cursor))
        acknowledged_before = (
            0 if self.publisher is None else len(self.publisher.acknowledged_event_ids)
        )
        current = state
        failure = None
        while current.status in ("ready", "running"):
            current, failure, _records = self._execute(current, one_step=False)
            if failure is not None or current.status in (
                "completed",
                "failed",
                "canceled",
            ):
                break
        publication_failed = failure is not None and failure.category == "output-failed"
        if isinstance(self.checkpoint_store, ArtifactCheckpointStore):
            if not publication_failed:
                current = self.checkpoint(current)
                drain_detail = self._drain_outputs()
            else:
                drain_detail = None
        else:
            drain_detail = self._drain_outputs()
        if drain_detail is not None:
            current = _replace_run_metadata(current, status="failed")
            if not isinstance(self.checkpoint_store, ArtifactCheckpointStore):
                acknowledged = initial_output_cursor + (
                    0
                    if self.publisher is None
                    else len(self.publisher.acknowledged_event_ids) - acknowledged_before
                )
                current = _replace_output_cursor(current, acknowledged)
            failure = ProductionFailureRecord(
                current.step_index,
                current.time,
                "output-failed",
                drain_detail,
                current.last_checkpoint_id,
            )
            publication_failed = True
        if publication_failed and self._last_checkpoint_receipt is None:
            current = self.checkpoint(current)
            if failure is None:
                raise RuntimeError(
                    "Publication failure checkpoint has no failure record."
                )
            failure = ProductionFailureRecord(
                failure.step_index,
                failure.time,
                failure.category,
                failure.error_code,
                current.last_checkpoint_id,
            )
        self._emit_iteration_terminal(current, failure)
        if not publication_failed and not isinstance(
            self.checkpoint_store, ArtifactCheckpointStore
        ):
            current = self.checkpoint(current)
        return current, failure


__all__ = [
    "ArtifactCheckpointStore",
    "CheckpointCommitReceipt",
    "CheckpointGenerationPolicy",
    "CheckpointMigrationRecord",
    "ProductionArchivePolicy",
    "ProductionCaseManifest",
    "ProductionEvidenceState",
    "ProductionFailureRecord",
    "ProductionRunPlan",
    "ProductionRunResult",
    "ProductionIterationMetrics",
    "ProductionRunState",
    "ProductionTerminalManifest",
    "ProductionTriggerAction",
    "ProductionTriggerBinding",
    "DurableCheckpointStore",
    "PreparedProductionRun",
]
