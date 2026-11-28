#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Identity of declared source entities, independent of numerical storage rows."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from typing import Protocol, runtime_checkable

import numpy as np

from .._fingerprint import canonical_fingerprint, canonical_json, plain_json_fingerprint
from .._validation import canonical_identifier, nonnegative_integer


@runtime_checkable
class _SourceEntityScopes(Protocol):
    """An authoritative geometry source's prepared entity-ID projection."""

    @property
    def source_id(self) -> str: ...

    @property
    def source_revision(self) -> str: ...

    def scope_entity_ids(self, dimension: int, /) -> np.ndarray: ...

    def scope_entity_set_id(self, dimension: int, /) -> str: ...

    def source_entity_key_for_scope(
        self, dimension: int, entity_id: int, /
    ) -> tuple[str, tuple[str, ...]]: ...


def _numeric_entity_ids(
    kind: str,
    values: tuple[str, ...],
    occurrence_paths: tuple[tuple[str, ...], ...],
    /,
) -> tuple[int, ...]:
    identifiers = tuple(
        int(
            canonical_fingerprint({"kind": kind, "value": (value, path)})[:16],
            16,
        )
        & ((1 << 63) - 1)
        for value, path in zip(values, occurrence_paths, strict=True)
    )
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(
            f"Authored {kind} identity/occurrence pairs collide in the int64 scope projection."
        )
    return identifiers


def _plc_scope_set_id(
    source_id: str,
    source_revision: str,
    dimension: int,
    bank: tuple[tuple[str, tuple[str, ...], int], ...],
    /,
) -> str:
    return canonical_fingerprint(
        {
            "kind": "plc-meshing-entity-set",
            "source_id": source_id,
            "source_revision": source_revision,
            "dimension": dimension,
            "entities": tuple((name, path) for name, path, _ in bank),
        }
    )


def _prepare_source_scope_bank(
    source_id: str,
    source_revision: str,
    dimension: int,
    records: tuple[tuple[str, str | int, tuple[str, ...], int], ...],
    /,
) -> tuple[np.ndarray, tuple[tuple[str, tuple[str, ...]], ...], str]:
    bank = tuple(
        (
            source_entity_id(
                source_id,
                source_revision,
                kind,
                entity_id,
                occurrence_path=path,
            ),
            path,
            int(scope_id),
        )
        for kind, entity_id, path, scope_id in records
    )
    if (
        len({scope_id for _, _, scope_id in bank}) != len(bank)
        or len({(name, path) for name, path, _ in bank}) != len(bank)
        or any(
            scope_id < 0 or scope_id > np.iinfo(np.int64).max for _, _, scope_id in bank
        )
    ):
        raise ValueError(
            "Source scope IDs must bijectively identify declared entity keys."
        )
    ordered = tuple(sorted(bank, key=lambda row: row[2]))
    identifiers = np.asarray([scope_id for _, _, scope_id in ordered], dtype=np.int64)
    identifiers.setflags(write=False)
    keys = tuple((name, path) for name, path, _ in ordered)
    return (
        identifiers,
        keys,
        _plc_scope_set_id(source_id, source_revision, dimension, ordered),
    )


def source_entity_id(
    source_id: str,
    source_revision: str,
    kind: str,
    entity_id: str | int,
    /,
    *,
    occurrence_path: tuple[str, ...] = (),
) -> str:
    """Bind an authored identifier to its source, role, and exact occurrence.

    Strings and integer identifiers remain distinct. Structured encoding avoids
    delimiter ambiguity; geometry values and execution row positions are never
    used to infer identity. Source owners resolve this key through their actual
    entity tables rather than attempting to parse an index from the digest.
    """
    source = canonical_identifier(source_id, "source_id")
    revision = canonical_identifier(source_revision, "source_revision")
    role = canonical_identifier(kind, "kind")
    identifier = (
        canonical_identifier(entity_id, "entity_id")
        if isinstance(entity_id, str)
        else nonnegative_integer(entity_id, "entity_id")
    )
    if isinstance(occurrence_path, (str, bytes)):
        raise TypeError("occurrence_path must contain occurrence identifiers.")
    path = tuple(
        canonical_identifier(value, "occurrence_id") for value in occurrence_path
    )
    return plain_json_fingerprint(
        {
            "kind": "geometry-source-entity",
            "source": source,
            "revision": revision,
            "entity_kind": role,
            "entity": identifier,
            "occurrence": path,
        }
    )


def source_entity_ids(
    source_id: str,
    source_revision: str,
    kind: str,
    entity_ids: Iterable[str | int],
    /,
) -> tuple[str, ...]:
    """``source_entity_id`` of many entities of one source and kind, in order.

    Without occurrence paths the canonical text of each key differs only in
    its entity, so the shared text is validated and encoded once.
    """
    source = canonical_identifier(source_id, "source_id")
    revision = canonical_identifier(source_revision, "source_revision")
    role = canonical_identifier(kind, "kind")
    # Sorted keys: entity, entity_kind, kind, occurrence, revision, source.
    suffix = canonical_json(
        {
            "entity_kind": role,
            "kind": "geometry-source-entity",
            "occurrence": (),
            "revision": revision,
            "source": source,
        }
    )[1:]
    keys = []
    for entity_id in entity_ids:
        # A plain nonnegative int's JSON text is its decimal repr.
        if type(entity_id) is int and entity_id >= 0:
            text = str(entity_id)
        elif isinstance(entity_id, str):
            text = canonical_json(canonical_identifier(entity_id, "entity_id"))
        else:
            text = str(nonnegative_integer(entity_id, "entity_id"))
        keys.append(
            hashlib.sha256(
                ('{"entity":' + text + "," + suffix).encode("ascii")
            ).hexdigest()
        )
    return tuple(keys)
