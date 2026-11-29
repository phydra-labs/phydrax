#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any, assert_never, final, get_args, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from .._array_archive import (
    array_collection_digest,
    pack_array_tree,
    read_array_archive,
    unpack_array_tree,
    write_array_archive,
)
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._typing_plan import validate_tree
from .._validation import canonical_identifier
from ..discretization.spectral._coordinates import HermitianSpectralCoordinates
from ..lifecycle import CompositionRebindReceipt
from ..linalg._real_coordinates import RealCoordinateEvidence
from ..logging import emit
from ..typing import checked, parse


ReplayClassification: TypeAlias = Literal["bitwise", "tolerance", "unsupported"]


class UnsupportedReplayError(ValueError):
    """Raised when an explicitly bound restart relation forbids replay."""


RuntimeIdentityRole: TypeAlias = Literal[
    "source",
    "program",
    "method",
    "controller",
    "precision",
    "rng",
    "cloud",
    "geometry",
    "topology",
    "partition",
    "point-ids",
    "lineage",
    "measure",
    "support",
    "stencil",
    "metric",
    "hierarchy",
    "boundary",
    "interface",
    "query",
    "capacity",
]
"""Identity a restored runtime must match before any checkpoint value is used.

``source`` is the build/source identity, ``program`` the prepared runtime
program, then the temporal method, controller, precision and RNG addressing;
the discretization roles name the cloud, geometry, support topology, owner
partition, stable point IDs and lineage, measure realization,
support/stencil/metric/hierarchy revisions, boundary/interface/query sources
and the storage capacity bucket.
"""

RuntimeIdentityClass: TypeAlias = Literal["runtime", "topology", "geometry"]
RuntimeMigrationKind: TypeAlias = Literal["ownership", "epoch"]


def _identity_class(role: RuntimeIdentityRole, /) -> RuntimeIdentityClass:
    match role:
        case "source" | "program" | "method" | "controller" | "precision" | "rng":
            return "runtime"
        case (
            "cloud"
            | "topology"
            | "partition"
            | "point-ids"
            | "lineage"
            | "support"
            | "stencil"
            | "hierarchy"
            | "capacity"
        ):
            return "topology"
        case "geometry" | "measure" | "metric" | "boundary" | "interface" | "query":
            return "geometry"
        case unknown:
            assert_never(unknown)


def _migratable(kind: RuntimeMigrationKind, role: RuntimeIdentityRole, /) -> bool:
    match kind:
        case "ownership":
            # Owner transport moves rows between devices: values, stable IDs,
            # geometry and supports are unchanged; only placement and its
            # program/capacity bucket move.
            return role == "partition" or role == "program" or role == "capacity"
        case "epoch":
            # A support epoch rebuilds topology/geometry-bound artifacts on the
            # same owners; build, method, controller, precision and RNG stay.
            return role == "program" or (
                _identity_class(role) != "runtime" and role != "partition"
            )
        case unknown:
            assert_never(unknown)


class StaleRuntimeCheckpointError(ValueError):
    """A checkpoint's identity inventory differs from the restoring runtime."""

    def __init__(self, roles: Sequence[str], /) -> None:
        self.roles = tuple(roles)
        super().__init__(
            "Runtime checkpoint identities are stale or foreign: "
            + ", ".join(self.roles)
            + "."
        )


@final
class RuntimeIdentityInventory(StrictModule, NonTrainableState):
    """Canonical role-to-identity inventory of one restartable runtime.

    Roles absent from the inventory do not participate in that runtime; a
    restore whose roles or identities differ in any role is refused before a
    checkpoint value is used. ``topology_id`` and ``geometry_layout_id`` are
    the canonical digests of the topology- and geometry-class roles.
    """

    roles: tuple[RuntimeIdentityRole, ...] = eqx.field(static=True)
    identities: tuple[str, ...] = eqx.field(static=True)
    topology_id: str = eqx.field(static=True)
    geometry_layout_id: str = eqx.field(static=True)
    inventory_id: str = eqx.field(static=True)

    def __init__(self, identities: Mapping[str, str], /) -> None:
        if not isinstance(identities, Mapping):
            raise TypeError("Runtime identities must be a role mapping.")
        parsed: dict[RuntimeIdentityRole, str] = {}
        for role, identity in identities.items():
            parsed[parse(role, RuntimeIdentityRole, "role")] = canonical_identifier(
                identity, f"identity of role {role!r}"
            )
        missing = tuple(
            role
            for role in ("source", "program", "method", "precision")
            if role not in parsed
        )
        if missing:
            raise ValueError(f"Runtime identity inventory requires roles {missing}.")
        order = tuple(role for role in get_args(RuntimeIdentityRole) if role in parsed)
        self.roles = order
        self.identities = tuple(parsed[role] for role in order)
        self.topology_id = canonical_fingerprint(
            {
                "kind": "runtime-topology-identity",
                **{
                    role: parsed[role]
                    for role in order
                    if _identity_class(role) == "topology"
                },
            }
        )
        self.geometry_layout_id = canonical_fingerprint(
            {
                "kind": "runtime-geometry-identity",
                **{
                    role: parsed[role]
                    for role in order
                    if _identity_class(role) == "geometry"
                },
            }
        )
        self.inventory_id = canonical_fingerprint(
            {"kind": "runtime-identity-inventory", **self.record()}
        )

    def identity(self, role: RuntimeIdentityRole, /) -> str | None:
        selected = parse(role, RuntimeIdentityRole, "role")
        for name, value in zip(self.roles, self.identities, strict=True):
            if name == selected:
                return value
        return None

    def record(self, /) -> dict[str, str]:
        return dict(zip(self.roles, self.identities, strict=True))

    @classmethod
    def from_record(cls, record: Any, /) -> RuntimeIdentityInventory:
        """Rebuild an archived inventory, refusing a non-canonical record."""
        if not isinstance(record, Mapping) or any(
            not isinstance(value, str) for value in record.values()
        ):
            raise ValueError("Archived runtime identity inventory is malformed.")
        restored = cls(record)
        if restored.record() != dict(record):
            raise ValueError("Archived runtime identity inventory is not canonical.")
        return restored

    @checked
    def changed_roles(
        self, other: RuntimeIdentityInventory, /
    ) -> tuple[RuntimeIdentityRole, ...]:
        """Roles whose presence or identity differs, in canonical role order."""
        left, right = self.record(), other.record()
        return tuple(
            role
            for role in get_args(RuntimeIdentityRole)
            if left.get(role) != right.get(role)
        )


@final
class RuntimeMigrationReceipt(StrictModule, NonTrainableState):
    """Committed native owner transport between two runtime inventories.

    Built only after the owning substrate committed the transport
    (``transport_id`` names that native evidence: ownership packets of a
    distributed migration or the rebuild of a support epoch).
    ``migrated_roles`` are exactly the identities that differ; a migration
    kind admits only the roles its transport can change, so ownership never
    moves geometry and an epoch never moves ownership, build or precision.
    """

    source: RuntimeIdentityInventory
    target: RuntimeIdentityInventory
    kind: RuntimeMigrationKind = eqx.field(static=True)
    migrated_roles: tuple[RuntimeIdentityRole, ...] = eqx.field(static=True)
    transport_id: str = eqx.field(static=True)
    receipt_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        kind: RuntimeMigrationKind,
        source: RuntimeIdentityInventory,
        target: RuntimeIdentityInventory,
        /,
        *,
        transport_id: str,
    ) -> None:
        selected = parse(kind, RuntimeMigrationKind, "kind")
        transport = canonical_identifier(transport_id, "transport_id")
        changed = source.changed_roles(target)
        if not changed:
            raise ValueError(
                "The transport changed no runtime identity; restart through the "
                "identity relation."
            )
        refused = tuple(role for role in changed if not _migratable(selected, role))
        if refused:
            raise ValueError(f"An {selected} migration cannot change roles {refused}.")
        self.source = source
        self.target = target
        self.kind = selected
        self.migrated_roles = changed
        self.transport_id = transport
        self.receipt_id = canonical_fingerprint(
            {
                "kind": "runtime-migration-receipt",
                "migration": selected,
                "source": source.inventory_id,
                "target": target.inventory_id,
                "roles": changed,
                "transport": transport,
            }
        )


def _read_only_c_array(value: Any, role: str, /) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError(f"Runtime checkpoint {role} must be an array-only PyTree.")
    defensive = np.array(array, copy=True, order="C", subok=False)
    defensive.setflags(write=False)
    return defensive


def _host_array_tree(tree: Any, role: str, /) -> Any:
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    arrays = []
    for leaf in leaves:
        if isinstance(leaf, jax.Array) and not leaf.is_fully_addressable:
            raise ValueError(
                "Runtime checkpoint contains a non-addressable global array; use lifecycle.publish_process_checkpoint."
            )
        arrays.append(_read_only_c_array(leaf, role))
    return jax.tree_util.tree_unflatten(treedef, arrays)


def _tree_where(predicate: Array, proposed: Any, current: Any, /) -> Any:
    if jax.tree_util.tree_structure(proposed) != jax.tree_util.tree_structure(current):
        raise ValueError("Transactional runtime updates must preserve PyTree structure.")
    return jax.tree.map(
        lambda new, old: jnp.where(predicate, new, old), proposed, current
    )


class RuntimeCheckpointLeafBinding(StrictModule, NonTrainableState):
    """Hermitian coordinate encoding for one indexed state-tree leaf."""

    leaf_index: int = eqx.field(static=True)
    coordinates: HermitianSpectralCoordinates
    evidence: RealCoordinateEvidence
    binding_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        leaf_index: int,
        coordinates: HermitianSpectralCoordinates,
        evidence: RealCoordinateEvidence,
        /,
    ) -> None:
        index = int(leaf_index)
        if index < 0:
            raise ValueError("Checkpoint encoding leaf_index must be nonnegative.")
        if evidence.evidence_id != coordinates.evidence.evidence_id:
            raise ValueError(
                "Checkpoint coordinate evidence does not bind the coordinate map."
            )
        self.leaf_index = index
        self.coordinates = coordinates
        self.evidence = evidence
        self.binding_id = canonical_fingerprint(
            {
                "kind": "runtime-checkpoint-leaf-binding",
                "leaf_index": index,
                "coordinates": coordinates.coordinate_id,
                "evidence": evidence.evidence_id,
            }
        )


class RuntimeCheckpointEncodingPlan(StrictModule, NonTrainableState):
    """Fixed leafwise encoding for runtime checkpoints; unbound leaves stay native."""

    bindings: tuple[RuntimeCheckpointLeafBinding, ...]
    encoding_id: str = eqx.field(static=True)

    def __init__(self, bindings: Sequence[RuntimeCheckpointLeafBinding] = (), /) -> None:
        bindings_ = tuple(bindings)
        if any(
            not isinstance(value, RuntimeCheckpointLeafBinding) for value in bindings_
        ):
            raise TypeError("Every checkpoint encoding must be a leaf binding.")
        indices = tuple(value.leaf_index for value in bindings_)
        if len(set(indices)) != len(indices):
            raise ValueError("Checkpoint encoding leaf indices must be unique.")
        ordered = tuple(sorted(bindings_, key=lambda value: value.leaf_index))
        self.bindings = ordered
        self.encoding_id = canonical_fingerprint(
            {
                "kind": "runtime-checkpoint-encoding-plan",
                "bindings": tuple(value.binding_id for value in ordered),
            }
        )

    def binding_for(self, leaf_index: int, /) -> RuntimeCheckpointLeafBinding | None:
        for binding in self.bindings:
            if binding.leaf_index == leaf_index:
                return binding
        return None


@final
class _MigrationRestorer(StrictModule, NonTrainableState):
    """Source-layout reconstruction and replay with visible numerical leaves."""

    transport: Callable[[Any], Any]
    source_template: Any

    def __call__(
        self,
        arrays: Mapping[str, Any],
        specification: Mapping[str, Any],
        template: Any,
        encoding: RuntimeCheckpointEncodingPlan,
        /,
    ) -> Any:
        del template
        source = _unpack_state_tree(specification, arrays, self.source_template, encoding)
        validate_tree(source)
        return self.transport(source)


class RuntimeRestartRelation(StrictModule, NonTrainableState):
    """Explicit admitted source-to-destination topology restore relation.

    The identity relation restores a checkpoint only into the same identity
    inventory. A migration relation carries the committed
    ``RuntimeMigrationReceipt`` of its owner transport and restores only a
    checkpoint of the receipt's source inventory into its target inventory.
    """

    source_topology_id: str = eqx.field(static=True)
    target_topology_id: str = eqx.field(static=True)
    classification: ReplayClassification = eqx.field(static=True)
    tolerance: float | None = eqx.field(static=True)
    support_tuple_ids: tuple[str, ...] = eqx.field(static=True)
    migration: RuntimeMigrationReceipt | None
    restorer: (
        Callable[
            [Mapping[str, Any], Mapping[str, Any], Any, RuntimeCheckpointEncodingPlan],
            Any,
        ]
        | None
    ) = eqx.field(repr=False)
    relation_id: str = eqx.field(static=True)

    def __init__(
        self,
        source_topology_id: str,
        target_topology_id: str,
        /,
        *,
        classification: ReplayClassification,
        relation_id: str | None = None,
        tolerance: float | None = None,
        support_tuple_ids: Sequence[str] = (),
        restorer: Callable[
            [Mapping[str, Any], Mapping[str, Any], Any, RuntimeCheckpointEncodingPlan],
            Any,
        ]
        | None = None,
        migration: RuntimeMigrationReceipt | None = None,
    ) -> None:
        source = str(source_topology_id)
        target = str(target_topology_id)
        if not source or not target:
            raise ValueError("Restart relation topology identities must be nonempty.")
        classification = parse(classification, ReplayClassification, "classification")
        tolerance_ = None if tolerance is None else float(tolerance)
        if classification == "tolerance":
            if tolerance_ is None or not math.isfinite(tolerance_) or tolerance_ < 0.0:
                raise ValueError(
                    "Tolerance replay requires a finite nonnegative tolerance."
                )
        elif tolerance_ is not None:
            raise ValueError("Only tolerance replay can declare a replay tolerance.")
        supports = tuple(sorted(str(value) for value in support_tuple_ids))
        if any(not value for value in supports) or len(set(supports)) != len(supports):
            raise ValueError("Restart relation support-tuple IDs must be unique.")
        if source != target and classification != "unsupported" and restorer is None:
            raise ValueError("Topology-changing replay requires an explicit restorer.")
        if restorer is not None and not callable(restorer):
            raise TypeError("Restart relation restorer must be callable.")
        if relation_id is None:
            if source != target or restorer is not None:
                raise ValueError(
                    "Non-identity restart relations require a stable relation_id."
                )
            identifier = canonical_fingerprint(
                {
                    "kind": "identity-runtime-restart-relation",
                    "topology": source,
                    "classification": classification,
                }
            )
        else:
            identifier = str(relation_id)
            if not identifier:
                raise ValueError("Restart relation identity must be nonempty.")
        if migration is not None:
            if not isinstance(migration, RuntimeMigrationReceipt):
                raise TypeError("migration must be a RuntimeMigrationReceipt or None.")
            if (
                identifier != migration.receipt_id
                or source != migration.source.topology_id
                or target != migration.target.topology_id
            ):
                raise ValueError("Restart relation does not bind its migration receipt.")
        self.source_topology_id = source
        self.target_topology_id = target
        self.classification = classification
        self.tolerance = tolerance_
        self.support_tuple_ids = supports
        self.migration = migration
        self.restorer = restorer
        self.relation_id = identifier

    @classmethod
    @checked
    def from_migration(
        cls,
        receipt: RuntimeMigrationReceipt,
        transport: Callable[[Any], Any],
        /,
        *,
        source_template: Any,
        classification: ReplayClassification,
        tolerance: float | None = None,
        support_tuple_ids: Sequence[str] = (),
    ) -> RuntimeRestartRelation:
        """Restart relation across one committed ownership or epoch migration.

        Archived state arrays are first restored into ``source_template`` (the
        source owners' exact leaf structure, shapes and dtypes) and validated;
        ``transport`` then replays the receipt's native owner transport on that
        source state and returns the destination-structured state. The callable
        restorer keeps numerical transport/template leaves dynamic.
        """

        return cls(
            receipt.source.topology_id,
            receipt.target.topology_id,
            classification=classification,
            relation_id=receipt.receipt_id,
            tolerance=tolerance,
            support_tuple_ids=support_tuple_ids,
            restorer=_MigrationRestorer(transport, source_template),
            migration=receipt,
        )

    def admit_inventory(
        self,
        archived: RuntimeIdentityInventory | None,
        target: RuntimeIdentityInventory | None,
        /,
    ) -> None:
        """Refuse a stale or foreign checkpoint before any archived value is used."""
        if archived is None:
            if target is not None:
                raise StaleRuntimeCheckpointError(target.roles)
            return
        if target is None:
            raise StaleRuntimeCheckpointError(archived.roles)
        if self.migration is None:
            changed = archived.changed_roles(target)
        else:
            changed = tuple(
                dict.fromkeys(
                    archived.changed_roles(self.migration.source)
                    + target.changed_roles(self.migration.target)
                )
            )
        if changed:
            raise StaleRuntimeCheckpointError(changed)

    @classmethod
    def identity(cls, topology_id: str, /) -> RuntimeRestartRelation:
        """Construct the exact same-topology bitwise replay relation."""

        return cls(topology_id, topology_id, classification="bitwise")

    @classmethod
    @checked
    def from_composition_rebind(
        cls,
        receipt: CompositionRebindReceipt,
        restorer: Callable[
            [Mapping[str, Any], Mapping[str, Any], Any, RuntimeCheckpointEncodingPlan],
            Any,
        ],
        /,
        *,
        classification: ReplayClassification,
        tolerance: float | None = None,
    ) -> RuntimeRestartRelation:
        """Restart relation across one published composition rebind.

        A checkpoint of a composition binds its `structure_id` as the mesh identity.
        A checkpoint written before a rebind restores into the rebound composition
        only through this relation: its topology identities are the receipt's
        source and published structure IDs, its identity is the receipt, and
        `restorer` is the explicit replay of the rebind's owner transports on the
        archived arrays. A refused or structure-preserving rebind admits none.
        """

        if not receipt.published:
            raise ValueError("A refused composition rebind admits no restart relation.")
        if receipt.source_structure_id == receipt.composition.structure_id:
            raise ValueError(
                "The rebind preserved composition structure; restart through the "
                "identity relation."
            )
        return cls(
            receipt.source_structure_id,
            receipt.composition.structure_id,
            classification=classification,
            relation_id=receipt.receipt_id,
            tolerance=tolerance,
            restorer=restorer,
        )

    def restore_state(
        self,
        source_arrays: Mapping[str, Any],
        source_specification: Mapping[str, Any],
        destination_template: Any,
        encoding: RuntimeCheckpointEncodingPlan,
        /,
    ) -> Any:
        """Restore directly into the destination tree and its bound sharding."""

        if self.classification == "unsupported":
            raise UnsupportedReplayError(
                f"Restart relation {self.relation_id!r} classifies replay as unsupported."
            )
        if self.restorer is None:
            restored = _unpack_state_tree(
                source_specification,
                source_arrays,
                destination_template,
                encoding,
            )
        else:
            restored = self.restorer(
                MappingProxyType(dict(source_arrays)),
                dict(source_specification),
                destination_template,
                encoding,
            )
        restored_leaves, restored_tree = jax.tree_util.tree_flatten(restored)
        template_leaves, template_tree = jax.tree_util.tree_flatten(destination_template)
        if restored_tree != template_tree or len(restored_leaves) != len(template_leaves):
            raise ValueError(
                "Restart relation changed the destination state-tree structure."
            )
        destination_leaves = []
        for value, template in zip(restored_leaves, template_leaves, strict=True):
            source_value = jnp.asarray(value)
            expected = jnp.asarray(template)
            if (
                source_value.shape != expected.shape
                or source_value.dtype != expected.dtype
            ):
                raise ValueError(
                    "Restart relation output changed a destination leaf shape or dtype."
                )
            sharding = getattr(template, "sharding", None)
            destination_leaves.append(
                source_value
                if sharding is None
                else jax.device_put(source_value, sharding)
            )
        destination = jax.tree_util.tree_unflatten(template_tree, destination_leaves)
        validate_tree(destination)
        return destination


def _pack_state_tree(
    tree: Any,
    arrays: dict[str, object],
    encoding: RuntimeCheckpointEncodingPlan,
    /,
) -> dict[str, object]:
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    if encoding.bindings and encoding.bindings[-1].leaf_index >= len(path_leaves):
        raise ValueError("Checkpoint encoding selects a state leaf that does not exist.")
    paths: list[str] = []
    names: list[str] = []
    records: list[dict[str, Any] | None] = []
    for index, (path, leaf) in enumerate(path_leaves):
        path_string = jax.tree_util.keystr(path) or "<root>"
        name = f"state/{index:06d}"
        binding = encoding.binding_for(index)
        value = np.asarray(leaf)
        if binding is None:
            stored = value
            record = None
        else:
            if value.shape != binding.evidence.source_shape or value.dtype != np.dtype(
                binding.evidence.source_dtype
            ):
                raise ValueError(
                    "Hermitian checkpoint encoding does not match the selected leaf."
                )
            stored = np.asarray(
                binding.coordinates.to_real_coordinates(jnp.asarray(value))
            )
            record = {
                "binding_id": binding.binding_id,
                "coordinate_id": binding.coordinates.coordinate_id,
                "evidence_id": binding.evidence.evidence_id,
            }
        if stored.dtype.hasobject:
            raise TypeError("Runtime checkpoint state leaves must be native arrays.")
        paths.append(path_string)
        names.append(name)
        records.append(record)
        arrays[name] = stored
    return {
        "paths": paths,
        "arrays": names,
        "num_leaves": len(names),
        "encodings": records,
    }


def _unpack_state_tree(
    specification: Mapping[str, Any],
    arrays: Mapping[str, Any],
    template: Any,
    encoding: RuntimeCheckpointEncodingPlan,
    /,
) -> Any:
    if not isinstance(specification, Mapping):
        raise ValueError("Archived state-tree specification must be a mapping.")
    template_path_leaves, treedef = jax.tree_util.tree_flatten_with_path(template)
    expected_paths = [
        jax.tree_util.keystr(path) or "<root>" for path, _ in template_path_leaves
    ]
    names = specification.get("arrays")
    records = specification.get("encodings")
    if (
        specification.get("paths") != expected_paths
        or specification.get("num_leaves") != len(expected_paths)
        or not isinstance(names, list)
        or len(names) != len(expected_paths)
        or not isinstance(records, list)
        or len(records) != len(expected_paths)
    ):
        raise ValueError("Archived state does not match the exact runtime template.")
    if encoding.bindings and encoding.bindings[-1].leaf_index >= len(expected_paths):
        raise ValueError("Checkpoint encoding selects a state leaf that does not exist.")
    leaves = []
    for index, (name, record, (_, template_leaf)) in enumerate(
        zip(names, records, template_path_leaves, strict=True)
    ):
        if not isinstance(name, str) or name not in arrays:
            raise ValueError("Archived state array is missing.")
        binding = encoding.binding_for(index)
        if binding is None:
            if record is not None:
                raise ValueError("Archived state unexpectedly uses coordinate encoding.")
            value = jnp.asarray(arrays[name])
        else:
            expected_record = {
                "binding_id": binding.binding_id,
                "coordinate_id": binding.coordinates.coordinate_id,
                "evidence_id": binding.evidence.evidence_id,
            }
            if record != expected_record:
                raise ValueError("Archived coordinate encoding identity changed.")
            coordinates = jnp.asarray(arrays[name])
            if (
                coordinates.shape != binding.evidence.coordinate_shape
                or coordinates.dtype != jnp.dtype(binding.evidence.coordinate_dtype)
            ):
                raise ValueError("Archived Hermitian coordinates changed shape or dtype.")
            value = binding.coordinates.from_real_coordinates(coordinates)
        expected = jnp.asarray(template_leaf)
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError("Archived state leaf shape or dtype changed.")
        sharding = getattr(template_leaf, "sharding", None)
        leaves.append(value if sharding is None else jax.device_put(value, sharding))
    return jax.tree_util.tree_unflatten(treedef, leaves)


def _freeze_metadata(value: Any, /) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(name): _freeze_metadata(item) for name, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_metadata(item) for item in value)
    return value


def _thaw_metadata(value: Any, /) -> Any:
    if isinstance(value, Mapping):
        return {str(name): _thaw_metadata(item) for name, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_metadata(item) for item in value]
    return value


def _tree_archive_inventory(
    prefix: str,
    tree: Any,
    /,
) -> dict[str, tuple[tuple[int, ...], np.dtype[Any] | None]]:
    return {
        f"{prefix}/{index:06d}": (
            tuple(leaf.shape),
            np.dtype(leaf.dtype),
        )
        for index, leaf in enumerate(jax.tree.leaves(tree))
    }


def _runtime_archive_inventory(
    state_template: Any,
    controller_template: Any,
    observer_templates: Sequence[Any],
    rng_template: Any,
    encoding: RuntimeCheckpointEncodingPlan,
    /,
) -> dict[str, tuple[tuple[int, ...], np.dtype[Any] | None]]:
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(state_template)
    if encoding.bindings and encoding.bindings[-1].leaf_index >= len(path_leaves):
        raise ValueError("Checkpoint encoding selects a state leaf that does not exist.")
    inventory: dict[str, tuple[tuple[int, ...], np.dtype[Any] | None]] = {
        "runtime/time": ((), None),
        "runtime/step_index": ((), np.dtype(np.int64)),
        "runtime/schedule_cursor": ((), np.dtype(np.int64)),
    }
    for index, (_, leaf) in enumerate(path_leaves):
        binding = encoding.binding_for(index)
        if binding is None:
            shape = tuple(leaf.shape)
            dtype = np.dtype(leaf.dtype)
        else:
            if tuple(leaf.shape) != tuple(binding.evidence.source_shape) or np.dtype(
                leaf.dtype
            ) != np.dtype(binding.evidence.source_dtype):
                raise ValueError("Checkpoint encoding does not match the state template.")
            shape = tuple(binding.evidence.coordinate_shape)
            dtype = np.dtype(binding.evidence.coordinate_dtype)
        inventory[f"state/{index:06d}"] = (shape, dtype)
    inventory.update(_tree_archive_inventory("controller", controller_template))
    inventory.update(_tree_archive_inventory("rng", rng_template))
    for index, template in enumerate(observer_templates):
        inventory.update(_tree_archive_inventory(f"observer/{index:04d}", template))
    return inventory


def _default_runtime_id(
    mesh_id: str,
    method_id: str,
    precision_id: str,
    topology_epoch_id: str,
    partition_id: str | None,
    /,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "runtime-compatibility",
            "mesh": mesh_id,
            "method": method_id,
            "precision": precision_id,
            "topology_epoch": topology_epoch_id,
            "partition": partition_id,
        }
    )


def _checkpoint_identity(
    record: Mapping[str, Any],
    inventory: Mapping[str, str] | None,
    /,
) -> str:
    """Canonical checkpoint identity; an identity inventory binds when present."""
    identity = {"kind": "runtime-checkpoint-envelope", **record}
    if inventory is not None:
        identity["inventory"] = dict(inventory)
    return canonical_fingerprint(identity)


def _archived_inventory(
    manifest: Mapping[str, Any], /
) -> RuntimeIdentityInventory | None:
    record = manifest.get("inventory")
    return None if record is None else RuntimeIdentityInventory.from_record(record)


class RuntimeCheckpointEnvelope(StrictModule):
    state: Any
    controller_state: Any
    observer_states: tuple[Any, ...]
    rng_state: Any
    time: Array
    step_index: Array
    schedule_cursor: Array
    encoding_plan: RuntimeCheckpointEncodingPlan
    archive_arrays: Mapping[str, Any]
    inventory: RuntimeIdentityInventory | None
    archive_specs: Mapping[str, Any] = eqx.field(static=True)
    mesh_id: str = eqx.field(static=True)
    method_id: str = eqx.field(static=True)
    precision_id: str = eqx.field(static=True)
    topology_epoch_id: str = eqx.field(static=True)
    partition_id: str | None = eqx.field(static=True)
    runtime_id: str = eqx.field(static=True)
    content_digest: str = eqx.field(static=True)
    checkpoint_id: str = eqx.field(static=True)

    def __init__(
        self,
        state: Any,
        /,
        *,
        time: ArrayLike,
        step_index: ArrayLike,
        schedule_cursor: ArrayLike,
        mesh_id: str,
        method_id: str,
        precision_id: str,
        topology_epoch_id: str,
        controller_state: Any = (),
        observer_states: Sequence[Any] = (),
        rng_state: Any = (),
        partition_id: str | None = None,
        runtime_id: str | None = None,
        encoding_plan: RuntimeCheckpointEncodingPlan | None = None,
        inventory: RuntimeIdentityInventory | None = None,
    ) -> None:
        time_ = np.asarray(time)
        step = np.asarray(step_index)
        cursor = np.asarray(schedule_cursor)
        if (
            time_.shape != ()
            or not np.issubdtype(time_.dtype, np.inexact)
            or not np.isfinite(time_)
            or step.shape != ()
            or step.dtype.kind not in "iu"
            or int(step) < 0
            or cursor.shape != ()
            or cursor.dtype.kind not in "iu"
            or int(cursor) < 0
        ):
            raise ValueError("Checkpoint time, step, and schedule cursor are invalid.")
        identifiers = tuple(
            str(value) for value in (mesh_id, method_id, precision_id, topology_epoch_id)
        )
        if any(not value for value in identifiers):
            raise ValueError("Checkpoint compatibility identities must be nonempty.")
        partition = None if partition_id is None else str(partition_id)
        if partition == "":
            raise ValueError("partition_id must be nonempty when supplied.")
        encoding = (
            RuntimeCheckpointEncodingPlan() if encoding_plan is None else encoding_plan
        )
        if not isinstance(encoding, RuntimeCheckpointEncodingPlan):
            raise TypeError(
                "encoding_plan must be RuntimeCheckpointEncodingPlan or None."
            )
        if inventory is not None and not isinstance(inventory, RuntimeIdentityInventory):
            raise TypeError("inventory must be a RuntimeIdentityInventory or None.")
        state_ = _host_array_tree(state, "state")
        controller = _host_array_tree(controller_state, "controller state")
        observers = tuple(
            _host_array_tree(value, "observer state") for value in observer_states
        )
        rng = _host_array_tree(rng_state, "RNG state")
        arrays: dict[str, object] = {
            "runtime/time": _read_only_c_array(time_, "time"),
            "runtime/step_index": _read_only_c_array(step.astype(np.int64), "step index"),
            "runtime/schedule_cursor": _read_only_c_array(
                cursor.astype(np.int64), "schedule cursor"
            ),
        }
        state_spec = _pack_state_tree(state_, arrays, encoding)
        controller_spec = pack_array_tree("controller", controller, arrays)
        rng_spec = pack_array_tree("rng", rng, arrays)
        observer_specs = [
            pack_array_tree(f"observer/{index:04d}", value, arrays)
            for index, value in enumerate(observers)
        ]
        immutable_arrays = MappingProxyType(
            {
                name: _read_only_c_array(value, f"archive array {name!r}")
                for name, value in arrays.items()
            }
        )
        content_digest = array_collection_digest(immutable_arrays)
        runtime = (
            _default_runtime_id(
                identifiers[0],
                identifiers[1],
                identifiers[2],
                identifiers[3],
                partition,
            )
            if runtime_id is None
            else str(runtime_id)
        )
        if not runtime:
            raise ValueError("runtime_id must be nonempty when supplied.")
        specs = {
            "state": state_spec,
            "controller": controller_spec,
            "rng": rng_spec,
            "observers": observer_specs,
        }
        frozen_specs = _freeze_metadata(specs)
        self.state = state_
        self.controller_state = controller
        self.observer_states = observers
        self.rng_state = rng
        self.time = jnp.asarray(immutable_arrays["runtime/time"])
        self.step_index = jnp.asarray(immutable_arrays["runtime/step_index"])
        self.schedule_cursor = jnp.asarray(immutable_arrays["runtime/schedule_cursor"])
        self.encoding_plan = encoding
        self.archive_arrays = immutable_arrays
        self.inventory = inventory
        self.archive_specs = frozen_specs
        self.mesh_id, self.method_id, self.precision_id, self.topology_epoch_id = (
            identifiers
        )
        self.partition_id = partition
        self.runtime_id = runtime
        self.content_digest = content_digest
        self.checkpoint_id = _checkpoint_identity(
            {
                "runtime": runtime,
                "mesh": self.mesh_id,
                "method": self.method_id,
                "precision": self.precision_id,
                "topology_epoch": self.topology_epoch_id,
                "partition": partition,
                "encoding": encoding.encoding_id,
                "content": content_digest,
                "trees": specs,
            },
            None if inventory is None else inventory.record(),
        )

    def tree_specs_record(self, /) -> dict[str, Any]:
        return _thaw_metadata(self.archive_specs)


def verify_runtime_checkpoint_envelope(
    envelope: RuntimeCheckpointEnvelope,
    /,
) -> str:
    """Recompute content and checkpoint identities immediately before persistence."""

    if not isinstance(envelope, RuntimeCheckpointEnvelope):
        raise TypeError("envelope must be RuntimeCheckpointEnvelope.")
    digest = array_collection_digest(envelope.archive_arrays)
    expected_checkpoint = _checkpoint_identity(
        {
            "runtime": envelope.runtime_id,
            "mesh": envelope.mesh_id,
            "method": envelope.method_id,
            "precision": envelope.precision_id,
            "topology_epoch": envelope.topology_epoch_id,
            "partition": envelope.partition_id,
            "encoding": envelope.encoding_plan.encoding_id,
            "content": digest,
            "trees": envelope.tree_specs_record(),
        },
        None if envelope.inventory is None else envelope.inventory.record(),
    )
    if digest != envelope.content_digest or expected_checkpoint != envelope.checkpoint_id:
        raise ValueError("Runtime checkpoint envelope changed after construction.")
    return expected_checkpoint


def _runtime_checkpoint_manifest(
    envelope: RuntimeCheckpointEnvelope, /
) -> dict[str, object]:
    """Bind verified logical arrays to the canonical checkpoint record."""
    if not isinstance(envelope, RuntimeCheckpointEnvelope):
        raise TypeError("envelope must be RuntimeCheckpointEnvelope.")
    verify_runtime_checkpoint_envelope(envelope)
    manifest = {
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
        "inventory": None if envelope.inventory is None else envelope.inventory.record(),
        **envelope.tree_specs_record(),
    }
    return manifest


def write_runtime_checkpoint(
    path: str | os.PathLike[str], envelope: RuntimeCheckpointEnvelope, /
) -> Path:
    manifest = _runtime_checkpoint_manifest(envelope)
    return write_array_archive(path, manifest=manifest, arrays=envelope.archive_arrays)


def read_runtime_checkpoint(
    path: str | os.PathLike[str],
    /,
    *,
    state_template: Any,
    mesh_id: str,
    method_id: str,
    precision_id: str,
    topology_epoch_id: str,
    controller_template: Any = (),
    observer_templates: Sequence[Any] = (),
    rng_template: Any = (),
    partition_id: str | None = None,
    runtime_id: str | None = None,
    encoding_plan: RuntimeCheckpointEncodingPlan | None = None,
    inventory: RuntimeIdentityInventory | None = None,
) -> RuntimeCheckpointEnvelope:
    """Read one archive; a stale or foreign inventory refuses before unpacking."""
    partition = None if partition_id is None else str(partition_id)
    runtime = (
        _default_runtime_id(
            str(mesh_id),
            str(method_id),
            str(precision_id),
            str(topology_epoch_id),
            partition,
        )
        if runtime_id is None
        else str(runtime_id)
    )
    encoding = RuntimeCheckpointEncodingPlan() if encoding_plan is None else encoding_plan
    if not isinstance(encoding, RuntimeCheckpointEncodingPlan):
        raise TypeError("encoding_plan must be RuntimeCheckpointEncodingPlan or None.")
    templates = tuple(observer_templates)
    expected_inventory = _runtime_archive_inventory(
        state_template,
        controller_template,
        templates,
        rng_template,
        encoding,
    )
    manifest, arrays = read_array_archive(path, expected_inventory=expected_inventory)
    expected = {
        "kind": "runtime-checkpoint",
        "runtime_id": runtime,
        "encoding_id": encoding.encoding_id,
        "mesh_id": str(mesh_id),
        "method_id": str(method_id),
        "precision_id": str(precision_id),
        "topology_epoch_id": str(topology_epoch_id),
        "partition_id": partition,
    }
    RuntimeRestartRelation.identity(str(mesh_id)).admit_inventory(
        _archived_inventory(manifest), inventory
    )
    if any(manifest.get(name) != value for name, value in expected.items()):
        raise ValueError("Runtime checkpoint compatibility identities changed.")
    state_spec = manifest.get("state")
    controller_spec = manifest.get("controller")
    rng_spec = manifest.get("rng")
    if (
        not isinstance(state_spec, Mapping)
        or not isinstance(controller_spec, Mapping)
        or not isinstance(rng_spec, Mapping)
    ):
        raise ValueError("Runtime checkpoint tree specifications are invalid.")
    observer_specs = manifest.get("observers")
    if not isinstance(observer_specs, list) or len(observer_specs) != len(templates):
        raise ValueError("Runtime checkpoint observer state count changed.")
    state = _unpack_state_tree(state_spec, arrays, state_template, encoding)
    controller = unpack_array_tree(controller_spec, arrays, controller_template)
    rng = unpack_array_tree(rng_spec, arrays, rng_template)
    observers = tuple(
        unpack_array_tree(specification, arrays, template)
        for specification, template in zip(observer_specs, templates, strict=True)
    )
    validate_tree((state, controller, observers, rng))
    envelope = RuntimeCheckpointEnvelope(
        state,
        time=arrays["runtime/time"],
        step_index=arrays["runtime/step_index"],
        schedule_cursor=arrays["runtime/schedule_cursor"],
        mesh_id=mesh_id,
        method_id=method_id,
        precision_id=precision_id,
        topology_epoch_id=topology_epoch_id,
        controller_state=controller,
        observer_states=observers,
        rng_state=rng,
        partition_id=partition_id,
        runtime_id=runtime,
        encoding_plan=encoding,
        inventory=inventory,
    )
    if (
        manifest.get("content_digest") != envelope.content_digest
        or manifest.get("checkpoint_id") != envelope.checkpoint_id
    ):
        raise ValueError("Runtime checkpoint content identity is inconsistent.")
    return envelope


def restore_runtime_checkpoint_arrays(
    manifest: Mapping[str, Any],
    arrays: Mapping[str, Any],
    /,
    *,
    state_template: Any,
    controller_template: Any = (),
    observer_templates: Sequence[Any] = (),
    rng_template: Any = (),
    target_mesh_id: str,
    target_method_id: str,
    target_precision_id: str,
    target_topology_epoch_id: str,
    target_runtime_id: str,
    restart_relation: RuntimeRestartRelation,
    partition_id: str | None = None,
    encoding_plan: RuntimeCheckpointEncodingPlan | None = None,
    inventory: RuntimeIdentityInventory | None = None,
) -> tuple[RuntimeCheckpointEnvelope, str]:
    """Verify logical checkpoint arrays and restore into the destination binding.

    The archived identity inventory is admitted against ``inventory`` through
    ``restart_relation`` before any archived array is used.
    """

    if not isinstance(manifest, Mapping) or manifest.get("kind") != "runtime-checkpoint":
        raise ValueError("Runtime checkpoint manifest schema is invalid.")
    if not isinstance(restart_relation, RuntimeRestartRelation):
        raise TypeError("restart_relation must be RuntimeRestartRelation.")
    encoding = RuntimeCheckpointEncodingPlan() if encoding_plan is None else encoding_plan
    if not isinstance(encoding, RuntimeCheckpointEncodingPlan):
        raise TypeError("encoding_plan must be RuntimeCheckpointEncodingPlan or None.")
    archived_inventory = _archived_inventory(manifest)
    restart_relation.admit_inventory(archived_inventory, inventory)
    source_mesh = str(manifest.get("mesh_id", ""))
    if (
        source_mesh != restart_relation.source_topology_id
        or str(target_mesh_id) != restart_relation.target_topology_id
    ):
        raise ValueError("Restart relation does not bind the checkpoint topology change.")
    source_partition = manifest.get("partition_id")
    partition = None if partition_id is None else str(partition_id)
    if source_partition != partition:
        raise ValueError(
            "Checkpoint partition identity changed without an admitted relation."
        )
    if manifest.get("encoding_id") != encoding.encoding_id:
        raise ValueError("Runtime checkpoint encoding identity changed.")
    state_spec = manifest.get("state")
    controller_spec = manifest.get("controller")
    rng_spec = manifest.get("rng")
    observer_specs = manifest.get("observers")
    templates = tuple(observer_templates)
    if (
        not isinstance(state_spec, Mapping)
        or not isinstance(controller_spec, Mapping)
        or not isinstance(rng_spec, Mapping)
        or not isinstance(observer_specs, list)
        or len(observer_specs) != len(templates)
    ):
        raise ValueError("Runtime checkpoint tree specifications changed.")
    tree_specs = {
        "state": state_spec,
        "controller": controller_spec,
        "rng": rng_spec,
        "observers": observer_specs,
    }
    content_digest = manifest.get("content_digest")
    if not isinstance(content_digest, str) or len(content_digest) != 64:
        raise ValueError("Runtime checkpoint content digest is invalid.")
    if array_collection_digest(arrays) != content_digest:
        raise ValueError("Runtime checkpoint logical arrays changed content.")
    source_runtime = str(manifest.get("runtime_id", ""))
    source_checkpoint_id = str(manifest.get("checkpoint_id", ""))
    source_method = str(manifest.get("method_id", ""))
    source_precision = str(manifest.get("precision_id", ""))
    source_epoch = str(manifest.get("topology_epoch_id", ""))
    expected_checkpoint_id = _checkpoint_identity(
        {
            "runtime": source_runtime,
            "mesh": source_mesh,
            "method": source_method,
            "precision": source_precision,
            "topology_epoch": source_epoch,
            "partition": source_partition,
            "encoding": encoding.encoding_id,
            "content": content_digest,
            "trees": tree_specs,
        },
        None if archived_inventory is None else archived_inventory.record(),
    )
    if not source_runtime or source_checkpoint_id != expected_checkpoint_id:
        raise ValueError("Runtime checkpoint content identity is inconsistent.")
    if source_method != str(target_method_id) or source_precision != str(
        target_precision_id
    ):
        raise ValueError("Method or precision changed without an admitted migration.")
    if (
        source_epoch != str(target_topology_epoch_id)
        and restart_relation.source_topology_id == restart_relation.target_topology_id
    ):
        raise ValueError("Topology epoch changed without an admitted topology relation.")
    state = restart_relation.restore_state(
        arrays,
        state_spec,
        state_template,
        encoding,
    )
    controller = unpack_array_tree(controller_spec, arrays, controller_template)
    rng = unpack_array_tree(rng_spec, arrays, rng_template)
    observers = tuple(
        unpack_array_tree(specification, arrays, template)
        for specification, template in zip(observer_specs, templates, strict=True)
    )
    validate_tree((state, controller, observers, rng))
    envelope = RuntimeCheckpointEnvelope(
        state,
        time=arrays["runtime/time"],
        step_index=arrays["runtime/step_index"],
        schedule_cursor=arrays["runtime/schedule_cursor"],
        mesh_id=target_mesh_id,
        method_id=target_method_id,
        precision_id=target_precision_id,
        topology_epoch_id=target_topology_epoch_id,
        controller_state=controller,
        observer_states=observers,
        rng_state=rng,
        partition_id=partition,
        runtime_id=target_runtime_id,
        encoding_plan=encoding,
        inventory=inventory,
    )
    return envelope, source_checkpoint_id


class ExactTimeSchedule(StrictModule, NonTrainableState):
    targets: Array
    tolerance: float = eqx.field(static=True)
    schedule_id: str = eqx.field(static=True)

    def __init__(self, targets: ArrayLike, /, *, tolerance: float = 1.0e-12) -> None:
        values = np.asarray(targets)
        tolerance_ = float(tolerance)
        if (
            values.ndim != 1
            or values.size == 0
            or not np.issubdtype(values.dtype, np.inexact)
            or np.any(~np.isfinite(values))
            or np.any(np.diff(values) <= 0.0)
            or not math.isfinite(tolerance_)
            or tolerance_ < 0.0
        ):
            raise ValueError("Exact-time schedule targets or tolerance are invalid.")
        self.targets = jnp.asarray(values)
        self.tolerance = tolerance_
        self.schedule_id = canonical_fingerprint(
            {
                "kind": "exact-time-schedule",
                "targets": values.tolist(),
                "tolerance": tolerance_,
            }
        )

    def clamp_step(
        self, time: ArrayLike, step_size: ArrayLike, cursor: ArrayLike, /
    ) -> Array:
        time_ = jnp.asarray(time)
        step = jnp.asarray(step_size)
        cursor_ = jnp.asarray(cursor, dtype=jnp.int32)
        safe = jnp.minimum(cursor_, self.targets.shape[0] - 1)
        remaining = self.targets[safe] - time_
        active = cursor_ < self.targets.shape[0]
        return jnp.where(
            active & (remaining > self.tolerance), jnp.minimum(step, remaining), step
        )

    def advance_cursor(self, time: ArrayLike, cursor: ArrayLike, /) -> Array:
        time_ = jnp.asarray(time)
        cursor_ = jnp.asarray(cursor, dtype=jnp.int32)
        consumed = jnp.sum(self.targets <= time_ + self.tolerance).astype(jnp.int32)
        return jnp.maximum(cursor_, consumed)

    def initial_cursor(self, time: ArrayLike, /) -> Array:
        return self.advance_cursor(time, jnp.asarray(0, dtype=jnp.int32))


ObservableReduction: TypeAlias = Literal["sum", "mean", "maximum", "minimum", "last"]


class StreamingObservableState(StrictModule):
    count: Array
    total: Array
    maximum: Array
    minimum: Array
    last: Array
    last_time: Array


class StreamingObservablePlan(StrictModule, NonTrainableState):
    name: str = eqx.field(static=True)
    evaluator: Callable = eqx.field(static=True)
    reduction: ObservableReduction = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self, name: str, evaluator: Callable, reduction: ObservableReduction, /
    ) -> None:
        name_ = str(name)
        if not name_ or not callable(evaluator):
            raise ValueError("Streaming observable definition is invalid.")
        reduction_ = parse(reduction, ObservableReduction, "reduction")
        self.name = name_
        self.evaluator = evaluator
        self.reduction = reduction_
        self.plan_id = canonical_fingerprint(
            {"kind": "streaming-observable", "name": name_, "reduction": reduction_}
        )

    def initial_state(
        self, shape: tuple[int, ...], dtype: DTypeLike = jnp.float64, /
    ) -> StreamingObservableState:
        zeros = jnp.zeros(shape, dtype=dtype)
        return StreamingObservableState(
            jnp.asarray(0, dtype=jnp.int64),
            zeros,
            jnp.full(shape, -jnp.inf, dtype=dtype),
            jnp.full(shape, jnp.inf, dtype=dtype),
            zeros,
            jnp.asarray(-jnp.inf, dtype=dtype),
        )

    @checked
    def update(
        self,
        time: ArrayLike,
        state: StreamingObservableState,
        simulation_state: Any,
        args: Any = None,
        /,
    ) -> StreamingObservableState:
        value = jnp.asarray(self.evaluator(jnp.asarray(time), simulation_state, args))
        if value.shape != state.total.shape:
            raise ValueError("Observable evaluator changed its declared shape.")
        return StreamingObservableState(
            state.count + 1,
            state.total + value,
            jnp.maximum(state.maximum, value),
            jnp.minimum(state.minimum, value),
            value,
            jnp.asarray(time),
        )

    def value(self, state: StreamingObservableState, /) -> Array:
        if self.reduction == "sum":
            return state.total
        if self.reduction == "mean":
            return state.total / jnp.maximum(state.count, 1)
        if self.reduction == "maximum":
            return state.maximum
        if self.reduction == "minimum":
            return state.minimum
        return state.last

    def merge(
        self, left: StreamingObservableState, right: StreamingObservableState, /
    ) -> StreamingObservableState:
        choose_right = right.last_time >= left.last_time
        return StreamingObservableState(
            left.count + right.count,
            left.total + right.total,
            jnp.maximum(left.maximum, right.maximum),
            jnp.minimum(left.minimum, right.minimum),
            jnp.where(choose_right, right.last, left.last),
            jnp.maximum(left.last_time, right.last_time),
        )


class AcceptedStepTriggerState(StrictModule):
    latched: Array
    fire_count: Array
    last_value: Array


class AcceptedStepTrigger(StrictModule, NonTrainableState):
    threshold: float = eqx.field(static=True)
    direction: Literal["above", "below"] = eqx.field(static=True)
    hysteresis: float = eqx.field(static=True)
    trigger_id: str = eqx.field(static=True)

    def __init__(
        self,
        threshold: float,
        /,
        *,
        direction: Literal["above", "below"] = "above",
        hysteresis: float = 0.0,
    ) -> None:
        threshold_ = float(threshold)
        hysteresis_ = float(hysteresis)
        if (
            not math.isfinite(threshold_)
            or direction not in ("above", "below")
            or not math.isfinite(hysteresis_)
            or hysteresis_ < 0.0
        ):
            raise ValueError("Accepted-step trigger parameters are invalid.")
        self.threshold = threshold_
        self.direction = direction
        self.hysteresis = hysteresis_
        self.trigger_id = canonical_fingerprint(
            {
                "kind": "accepted-step-trigger",
                "threshold": threshold_,
                "direction": direction,
                "hysteresis": hysteresis_,
            }
        )

    def initial_state(
        self, dtype: DTypeLike = jnp.float64, /
    ) -> AcceptedStepTriggerState:
        return AcceptedStepTriggerState(
            jnp.asarray(False),
            jnp.asarray(0, dtype=jnp.int64),
            jnp.asarray(jnp.nan, dtype=dtype),
        )

    def evaluate(
        self,
        value: ArrayLike,
        state: AcceptedStepTriggerState,
        /,
        *,
        accepted: ArrayLike,
    ) -> tuple[Array, AcceptedStepTriggerState]:
        value_ = jnp.asarray(value).reshape(())
        accepted_ = jnp.asarray(accepted, dtype=jnp.bool_).reshape(())
        active = (
            value_ >= self.threshold
            if self.direction == "above"
            else value_ <= self.threshold
        )
        release = (
            value_ <= self.threshold - self.hysteresis
            if self.direction == "above"
            else value_ >= self.threshold + self.hysteresis
        )
        fire = accepted_ & active & ~state.latched
        # At coincident activation and release thresholds, activation wins.
        latched = jnp.where(accepted_, active | (state.latched & ~release), state.latched)
        return fire, AcceptedStepTriggerState(
            latched,
            state.fire_count + fire.astype(jnp.int64),
            jnp.where(accepted_, value_, state.last_value),
        )


def _immutable_host_snapshot_leaf(leaf: Any, /) -> np.ndarray:
    value = np.array(leaf, copy=True, order="C", subok=False)
    if value.dtype.hasobject:
        raise TypeError("Output snapshots must be array-only PyTrees.")
    value.setflags(write=False)
    return value


def _array_tree_byte_count(value: Any, maximum_bytes: int, /) -> int:
    total = 0
    for leaf in jax.tree.leaves(value):
        if not eqx.is_array(leaf):
            raise TypeError("Output snapshots must be array-only PyTrees.")
        dtype = np.dtype(leaf.dtype)
        if dtype.hasobject:
            raise TypeError("Output snapshots cannot contain object arrays.")
        elements = 1
        for extent in leaf.shape:
            elements *= int(extent)
        size = elements * dtype.itemsize
        if total > maximum_bytes - size:
            raise ValueError("One output snapshot exceeds the pending-byte budget.")
        total += size
    return total


class BoundedAsyncPublisher:
    """One-worker immutable snapshot publisher with bounded backpressure."""

    def __init__(
        self, writer: Callable[[Any], Any], /, *, maximum_pending: int = 2
    ) -> None:
        if not callable(writer) or int(maximum_pending) <= 0:
            raise ValueError("Async publisher requires a writer and positive capacity.")
        self._writer = writer
        self._maximum_pending = int(maximum_pending)
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="phydrax-output"
        )
        self._pending: deque[Future] = deque()
        self._closed = False

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @staticmethod
    def _snapshot(value: Any, /) -> Any:
        return jax.tree.map(_immutable_host_snapshot_leaf, value)

    def _complete_oldest(self) -> None:
        future = self._pending.popleft()
        try:
            future.result()
        except Exception as error:
            emit(
                "ERROR",
                "output.publication.failed",
                "Asynchronous output publication failed",
                failure_category=type(error).__name__,
            )
            raise
        emit(
            "DEBUG",
            "output.publication.completed",
            "Asynchronous output publication completed",
            pending_count=len(self._pending),
        )

    def publish(self, value: Any, /) -> Future:
        if self._closed:
            raise RuntimeError("Async publisher is closed.")
        while len(self._pending) >= self._maximum_pending:
            self._complete_oldest()
        snapshot = self._snapshot(value)
        inherited_context = copy_context()
        future = self._executor.submit(inherited_context.run, self._writer, snapshot)
        self._pending.append(future)
        emit(
            "DEBUG",
            "output.publication.submitted",
            "Asynchronous output publication submitted",
            pending_count=len(self._pending),
        )
        return future

    def drain(self) -> None:
        while self._pending:
            self._complete_oldest()

    def close(self) -> None:
        if not self._closed:
            self.drain()
            self._executor.shutdown(wait=True)
            self._closed = True

    def __enter__(self) -> BoundedAsyncPublisher:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, exception, traceback
        self.close()


class ByteBoundedAsyncPublisher:
    """Immutable process-exact publisher with bounded asynchronous backpressure."""

    def __init__(
        self,
        writer: Callable[[str, Any], Any],
        /,
        *,
        maximum_pending: int = 2,
        maximum_pending_bytes: int,
    ) -> None:
        if (
            not callable(writer)
            or int(maximum_pending) <= 0
            or int(maximum_pending_bytes) <= 0
        ):
            raise ValueError("Byte-bounded publisher capacity is invalid.")
        self._writer = writer
        self._maximum_pending = int(maximum_pending)
        self._maximum_pending_bytes = int(maximum_pending_bytes)
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="phydrax-output"
        )
        self._pending: deque[tuple[Future, int, str]] = deque()
        self._pending_bytes = 0
        self._submitted: set[str] = set()
        self._acknowledged: set[str] = set()
        self._failure: BaseException | None = None
        self._closed = False

    @staticmethod
    def _snapshot(value: Any, byte_count: int, /) -> tuple[Any, int]:
        snapshot = jax.tree.map(_immutable_host_snapshot_leaf, value)
        copied_bytes = sum(leaf.nbytes for leaf in jax.tree.leaves(snapshot))
        if copied_bytes != byte_count:
            raise ValueError("Output snapshot shape or dtype changed during host copy.")
        return snapshot, copied_bytes

    @property
    def pending_bytes(self) -> int:
        return self._pending_bytes

    @property
    def acknowledged_event_ids(self) -> frozenset[str]:
        return frozenset(self._acknowledged)

    def _complete_oldest(self) -> None:
        future, byte_count, event_id = self._pending[0]
        try:
            error = future.exception()
        except CancelledError as canceled:
            error = canceled
        self._pending.popleft()
        self._pending_bytes -= byte_count
        if error is not None:
            if self._failure is None:
                self._failure = error
            emit(
                "ERROR",
                "output.publication.failed",
                "Asynchronous output publication failed",
                event_id=event_id,
                failure_category=type(error).__name__,
            )
            return
        self._acknowledged.add(event_id)
        emit(
            "DEBUG",
            "output.publication.completed",
            "Asynchronous output publication completed",
            byte_count=byte_count,
            event_id=event_id,
            pending_count=len(self._pending),
        )

    def publish(self, event_id: str, value: Any, /) -> Future:
        if self._failure is not None:
            raise self._failure
        identifier = str(event_id)
        if self._closed:
            raise RuntimeError("Async publisher is closed.")
        if not identifier or identifier in self._submitted:
            raise ValueError("Async publication event IDs must be unique.")
        byte_count = _array_tree_byte_count(value, self._maximum_pending_bytes)
        while (
            len(self._pending) >= self._maximum_pending
            or self._pending_bytes + byte_count > self._maximum_pending_bytes
        ):
            self._complete_oldest()
            if self._failure is not None:
                raise self._failure
        snapshot, copied_bytes = self._snapshot(value, byte_count)
        if copied_bytes != byte_count:
            raise ValueError("Output snapshot byte preflight changed.")
        inherited_context = copy_context()
        future = self._executor.submit(
            inherited_context.run,
            self._writer,
            identifier,
            snapshot,
        )
        self._pending.append((future, byte_count, identifier))
        self._pending_bytes += byte_count
        self._submitted.add(identifier)
        emit(
            "DEBUG",
            "output.publication.submitted",
            "Asynchronous output publication submitted",
            byte_count=byte_count,
            event_id=identifier,
            pending_bytes=self._pending_bytes,
            pending_count=len(self._pending),
        )
        return future

    def drain(self) -> None:
        while self._pending:
            self._complete_oldest()
        if self._failure is not None:
            self._shutdown()
            raise self._failure

    def _shutdown(self) -> None:
        if not self._closed:
            self._executor.shutdown(wait=True)
            self._closed = True

    def close(self) -> None:
        if not self._closed:
            self.drain()
            self._shutdown()

    def __enter__(self) -> ByteBoundedAsyncPublisher:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exception_type, traceback
        try:
            self.close()
        except BaseException as cleanup_error:
            if exception is None:
                raise
            if cleanup_error is not exception:
                exception.add_note(
                    f"Async publication cleanup also failed: {cleanup_error!r}"
                )


MomentWeighting: TypeAlias = Literal["sample", "time"]


class StreamingMomentState(StrictModule):
    weight: Array
    mean: Array
    second_moment: Array
    minimum: Array
    maximum: Array
    histogram: Array
    batch_weights: Array
    batch_totals: Array
    last_time: Array


class StreamingMomentPlan(StrictModule, NonTrainableState):
    evaluator: Callable
    value_shape: tuple[int, ...] = eqx.field(static=True)
    histogram_edges: Array
    weighting: MomentWeighting = eqx.field(static=True)
    window_start: float | None = eqx.field(static=True)
    window_end: float | None = eqx.field(static=True)
    batch_duration: float | None = eqx.field(static=True)
    maximum_batches: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        evaluator: Callable,
        /,
        *,
        value_shape: tuple[int, ...] = (),
        histogram_edges: ArrayLike | Sequence[float] = (),
        weighting: MomentWeighting = "time",
        window_start: float | None = None,
        window_end: float | None = None,
        batch_duration: float | None = None,
        maximum_batches: int = 0,
        plan_id: str,
    ) -> None:
        edges = np.asarray(histogram_edges)
        shape = tuple(value_shape)
        start = None if window_start is None else float(window_start)
        end = None if window_end is None else float(window_end)
        duration = None if batch_duration is None else float(batch_duration)
        batches = int(maximum_batches)
        if (
            not callable(evaluator)
            or any(value <= 0 for value in shape)
            or edges.ndim != 1
            or (edges.size not in (0, 1) and np.any(np.diff(edges) <= 0.0))
            or (start is not None and not math.isfinite(start))
            or (end is not None and not math.isfinite(end))
            or (start is not None and end is not None and end <= start)
            or (duration is not None and (not math.isfinite(duration) or duration <= 0.0))
            or batches < 0
            or ((duration is None) != (batches == 0))
            or (duration is not None and start is None)
            or not str(plan_id)
        ):
            raise ValueError("Streaming moment plan is invalid.")
        weighting = parse(weighting, MomentWeighting, "weighting")
        self.evaluator = evaluator
        self.value_shape = shape
        self.histogram_edges = jnp.asarray(edges)
        self.weighting = weighting
        self.window_start = start
        self.window_end = end
        self.batch_duration = duration
        self.maximum_batches = batches
        self.plan_id = canonical_fingerprint(
            {
                "kind": "streaming-moment-plan",
                "name": str(plan_id),
                "value_shape": shape,
                "histogram_edges": edges.tolist(),
                "weighting": weighting,
                "window_start": start,
                "window_end": end,
                "batch_duration": duration,
                "maximum_batches": batches,
            }
        )

    def initial_state(self, dtype: DTypeLike = jnp.float64, /) -> StreamingMomentState:
        return StreamingMomentState(
            jnp.asarray(0.0, dtype=dtype),
            jnp.zeros(self.value_shape, dtype=dtype),
            jnp.zeros(self.value_shape, dtype=dtype),
            jnp.full(self.value_shape, jnp.inf, dtype=dtype),
            jnp.full(self.value_shape, -jnp.inf, dtype=dtype),
            jnp.zeros((max(self.histogram_edges.size - 1, 0),), dtype=jnp.int64),
            jnp.zeros((self.maximum_batches,), dtype=dtype),
            jnp.zeros((self.maximum_batches, *self.value_shape), dtype=dtype),
            jnp.asarray(-jnp.inf, dtype=dtype),
        )

    def _window_weight(
        self,
        previous_time: Array,
        time: Array,
        explicit_weight: ArrayLike | None,
        /,
    ) -> Array:
        if explicit_weight is not None:
            base = jnp.asarray(explicit_weight, dtype=time.dtype)
            if base.shape != ():
                raise ValueError("Streaming moment weight must be scalar.")
            included = jnp.asarray(True)
            if self.window_start is not None:
                included = included & (time >= self.window_start)
            if self.window_end is not None:
                included = included & (time <= self.window_end)
            return jnp.where(included, base, 0.0)
        if self.weighting == "sample":
            included = jnp.asarray(True)
            if self.window_start is not None:
                included = included & (time >= self.window_start)
            if self.window_end is not None:
                included = included & (time <= self.window_end)
            return included.astype(time.dtype)
        start = previous_time
        end = time
        if self.window_start is not None:
            start = jnp.maximum(start, self.window_start)
        if self.window_end is not None:
            end = jnp.minimum(end, self.window_end)
        return jnp.maximum(end - start, 0.0)

    def update(
        self,
        time: ArrayLike,
        simulation_state: Any,
        state: StreamingMomentState,
        /,
        *,
        previous_time: ArrayLike | None = None,
        weight: ArrayLike | None = None,
        args: Any = None,
    ) -> StreamingMomentState:
        time_ = jnp.asarray(time)
        previous = time_ if previous_time is None else jnp.asarray(previous_time)
        if self.weighting == "time" and previous_time is None and weight is None:
            raise ValueError("Time-weighted moments require previous_time or weight.")
        value = jnp.asarray(self.evaluator(time_, simulation_state, args))
        if value.shape != self.value_shape or jnp.issubdtype(
            value.dtype, jnp.complexfloating
        ):
            raise ValueError("Streaming moment evaluator changed shape or real dtype.")
        weight_ = self._window_weight(previous, time_, weight).astype(value.dtype)
        total_weight = state.weight + weight_
        active = weight_ > 0.0
        delta = value - state.mean
        mean = state.mean + jnp.where(active, weight_ / total_weight, 0.0) * delta
        second = state.second_moment + weight_ * delta * (value - mean)
        histogram = state.histogram
        if self.histogram_edges.size > 1:
            if value.shape != ():
                raise ValueError("Histograms require scalar streaming moments.")
            index = jnp.clip(
                jnp.searchsorted(self.histogram_edges, value, side="right") - 1,
                0,
                histogram.size - 1,
            )
            histogram = histogram.at[index].add(active.astype(jnp.int64))
        batch_weights = state.batch_weights
        batch_totals = state.batch_totals
        duration = self.batch_duration
        if duration is not None:
            start = self.window_start
            if start is None:
                raise RuntimeError("Batched moments require a configured window start.")
            starts = start + duration * jnp.arange(
                self.maximum_batches, dtype=time_.dtype
            )
            ends = starts + duration
            if self.weighting == "time" and weight is None:
                overlaps = jnp.maximum(
                    jnp.minimum(time_, ends) - jnp.maximum(previous, starts), 0.0
                )
            else:
                overlaps = ((time_ >= starts) & (time_ < ends)).astype(time_.dtype)
                overlaps = overlaps * jnp.where(active, weight_, 0.0)
            batch_weights = batch_weights + overlaps
            reshape = (self.maximum_batches,) + (1,) * len(self.value_shape)
            batch_totals = batch_totals + overlaps.reshape(reshape) * value
        return StreamingMomentState(
            total_weight,
            mean,
            second,
            jnp.where(active, jnp.minimum(state.minimum, value), state.minimum),
            jnp.where(active, jnp.maximum(state.maximum, value), state.maximum),
            histogram,
            batch_weights,
            batch_totals,
            jnp.maximum(state.last_time, time_),
        )

    def merge(
        self, left: StreamingMomentState, right: StreamingMomentState, /
    ) -> StreamingMomentState:
        total = left.weight + right.weight
        delta = right.mean - left.mean
        mean = left.mean + jnp.where(total > 0.0, right.weight / total, 0.0) * delta
        second = (
            left.second_moment
            + right.second_moment
            + jnp.where(total > 0.0, left.weight * right.weight / total, 0.0) * delta**2
        )
        return StreamingMomentState(
            total,
            mean,
            second,
            jnp.minimum(left.minimum, right.minimum),
            jnp.maximum(left.maximum, right.maximum),
            left.histogram + right.histogram,
            left.batch_weights + right.batch_weights,
            left.batch_totals + right.batch_totals,
            jnp.maximum(left.last_time, right.last_time),
        )

    def variance(self, state: StreamingMomentState, /) -> Array:
        return jnp.where(
            state.weight > 0.0,
            state.second_moment / state.weight,
            jnp.zeros_like(state.second_moment),
        )

    def batch_mean_standard_error(self, state: StreamingMomentState, /) -> Array:
        duration = self.batch_duration
        start = self.window_start
        if duration is None or start is None:
            raise ValueError("Batch-mean uncertainty was not configured.")
        ends = start + duration * (
            jnp.arange(self.maximum_batches, dtype=state.last_time.dtype) + 1
        )
        completed = (ends <= state.last_time) & (state.batch_weights > 0.0)
        reshape = (self.maximum_batches,) + (1,) * len(self.value_shape)
        mask = completed.reshape(reshape)
        means = jnp.where(
            mask,
            state.batch_totals / state.batch_weights.reshape(reshape),
            0.0,
        )
        count = jnp.sum(completed)
        aggregate = jnp.sum(jnp.where(mask, means, 0.0), axis=0) / jnp.maximum(count, 1)
        squared = jnp.sum(jnp.where(mask, (means - aggregate) ** 2, 0.0), axis=0)
        sample_variance = squared / jnp.maximum(count - 1, 1)
        return jnp.where(count > 1, jnp.sqrt(sample_variance / count), jnp.nan)


class AcceptedStepTriggerGraphState(StrictModule):
    trigger_states: tuple[AcceptedStepTriggerState, ...]
    debounce_counter: Array
    fire_count: Array


class AcceptedStepTriggerGraph(StrictModule, NonTrainableState):
    triggers: tuple[AcceptedStepTrigger, ...]
    operation: Literal["all", "any"] = eqx.field(static=True)
    debounce_steps: int = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)

    def __init__(
        self,
        triggers: tuple[AcceptedStepTrigger, ...],
        /,
        *,
        operation: Literal["all", "any"] = "all",
        debounce_steps: int = 0,
    ) -> None:
        if (
            not triggers
            or any(not isinstance(value, AcceptedStepTrigger) for value in triggers)
            or operation not in ("all", "any")
            or int(debounce_steps) < 0
        ):
            raise ValueError("Accepted-step trigger graph is invalid.")
        self.triggers = tuple(triggers)
        self.operation = operation
        self.debounce_steps = int(debounce_steps)
        self.graph_id = canonical_fingerprint(
            {
                "kind": "accepted-step-trigger-graph",
                "triggers": tuple(value.trigger_id for value in triggers),
                "operation": operation,
                "debounce_steps": int(debounce_steps),
            }
        )

    def initial_state(
        self, dtype: DTypeLike = jnp.float64, /
    ) -> AcceptedStepTriggerGraphState:
        return AcceptedStepTriggerGraphState(
            tuple(value.initial_state(dtype) for value in self.triggers),
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(0, dtype=jnp.int64),
        )

    def evaluate(
        self,
        values: tuple[ArrayLike, ...],
        state: AcceptedStepTriggerGraphState,
        /,
        *,
        accepted: ArrayLike,
    ) -> tuple[Array, AcceptedStepTriggerGraphState]:
        if len(values) != len(self.triggers):
            raise ValueError("Trigger graph value count changed.")
        activities = []
        states = []
        for trigger, value, trigger_state in zip(
            self.triggers, values, state.trigger_states, strict=True
        ):
            _, updated = trigger.evaluate(value, trigger_state, accepted=accepted)
            activities.append(updated.latched)
            states.append(updated)
        active = (
            jnp.all(jnp.stack(tuple(activities)))
            if self.operation == "all"
            else jnp.any(jnp.stack(tuple(activities)))
        )
        counter = jnp.where(
            active,
            state.debounce_counter + 1,
            jnp.asarray(0, dtype=jnp.int32),
        )
        fire = (
            jnp.asarray(accepted, dtype=jnp.bool_)
            & active
            & (counter == self.debounce_steps + 1)
        )
        proposed = AcceptedStepTriggerGraphState(
            tuple(states),
            counter,
            state.fire_count + fire.astype(jnp.int64),
        )
        return fire, _tree_where(jnp.asarray(accepted, dtype=jnp.bool_), proposed, state)


__all__ = [
    "AcceptedStepTrigger",
    "AcceptedStepTriggerState",
    "AcceptedStepTriggerGraph",
    "AcceptedStepTriggerGraphState",
    "BoundedAsyncPublisher",
    "ByteBoundedAsyncPublisher",
    "ExactTimeSchedule",
    "MomentWeighting",
    "ReplayClassification",
    "RuntimeCheckpointEncodingPlan",
    "RuntimeCheckpointEnvelope",
    "RuntimeCheckpointLeafBinding",
    "RuntimeIdentityClass",
    "RuntimeIdentityInventory",
    "RuntimeIdentityRole",
    "RuntimeMigrationKind",
    "RuntimeMigrationReceipt",
    "RuntimeRestartRelation",
    "StaleRuntimeCheckpointError",
    "StreamingMomentPlan",
    "StreamingMomentState",
    "StreamingObservablePlan",
    "StreamingObservableState",
    "UnsupportedReplayError",
    "read_runtime_checkpoint",
    "restore_runtime_checkpoint_arrays",
    "write_runtime_checkpoint",
]
