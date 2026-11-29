#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Core archive I/O, canonical comparison, and column validation for model codecs."""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .._array_archive import (
    _read_array_archive,
    array_collection_digest,
    array_payload_digest,
    ArrayArchiveCorruptionError,
    ArrayArchiveLimits,
    read_array_archive,
    write_array_archive,
)
from .._fingerprint import canonical_fingerprint
from .._strict import Strict
from .._typing_plan import validate_tree
from ._artifacts import artifact_value, artifact_value_id
from ._structure import (
    _canonical_recipe_payload,
    _expand_shared_immutable_model_archive_recipe,
    _model_from_shared_immutable_array_recipe,
    _pack_owned_model_array_tree,
    _pack_projected_model_array_tree,
    _recipe_array_nodes,
    _require_model_array_content,
    _row_record_recipe_types,
    _same_array_bytes,
    AdaptiveImplicitBoundarySourceArchiveRecipe,
    expand_shared_model_archive_recipe,
    model_archive_projection,
    model_archive_root_projection,
    model_from_array_recipe,
    model_structure_matches_recipe,
    model_structure_recipe,
    NativeImplicitBoundaryQueryArchiveRecipe,
    pack_model_array_tree,
    restore_row_record_recipes,
    share_model_archive_recipe,
)


_MODEL_KIND = "phydrax-native-model-artifact"
_MODEL_ARRAYS = "model/leaves"

# Admission limits for untrusted model-recipe archives. Every recipe node costs at
# most two manifest JSON levels (the node object and its ``fields``/``items``
# container), so this admits 31 nested native objects. The deepest exact CAD chain
# in the schema (model, trim domain, curve loop, segment, root endpoint, carrier,
# surface patch, profile curve, exact rational coordinate, with their tuple
# containers) uses 12 recipe nodes and 25 manifest levels; placements and offsets
# add one node each. Model recipes store one archive member per dynamic array leaf,
# so composite models admit 4,096 leaves (plus the manifest). Occurrence-qualified
# source identities and exact evidence also occupy manifest space: a complete
# layer/core model can exceed the generic 1 MiB allowance without large arrays.
# Bound that model metadata separately at 16 MiB; central-directory, member,
# aggregate-byte, dtype and shape limits retain their conservative defaults.
MODEL_ARCHIVE_LIMITS = ArrayArchiveLimits(
    max_manifest_nesting=64, max_members=4097, max_manifest_bytes=16_777_216
)


def _same_model_content(left: Any, right: Any, /) -> bool:
    """Compare canonical recipes and array payloads, streaming fidelity fields."""
    from ..geometry._source_fidelity_certificate import SourceFidelityCertificate

    if (
        type(left) is SourceFidelityCertificate
        and type(right) is SourceFidelityCertificate
    ):
        from ..meshing._archive_layer_columns import _COLUMNS, _encode_column

        columns = _COLUMNS["SourceFidelityCertificate"]
        for field in dataclasses.fields(left):
            a = object.__getattribute__(left, field.name)
            b = object.__getattribute__(right, field.name)
            if field.name in columns:
                a = _encode_column(a, columns[field.name])
                b = _encode_column(b, columns[field.name])
            if not _same_model_content(
                model_archive_projection(a), model_archive_projection(b)
            ):
                return False
        return True
    left = model_archive_root_projection(left)
    right = model_archive_root_projection(right)
    if type(left) is not type(right):
        return False
    recipe = model_structure_recipe(left, path="compare")
    if _canonical_recipe_payload(recipe) != _canonical_recipe_payload(
        model_structure_recipe(right, path="compare")
    ):
        return False
    # These are existing operands, not an archive admission. A caller may have
    # admitted them under a larger policy than the generic archive defaults.
    left_arrays = _pack_projected_model_array_tree(
        left, recipe, prefix="compare", limits=None
    )
    right_arrays = _pack_projected_model_array_tree(
        right, recipe, prefix="compare", limits=None
    )
    return left_arrays.keys() == right_arrays.keys() and all(
        array_payload_digest(left_arrays[key]) == array_payload_digest(right_arrays[key])
        for key in left_arrays
    )


def _same_restore_content(left: Any, right: Any, /) -> bool:
    """Compare projected model structure and array values under archive limits."""
    import numpy as np

    left = model_archive_root_projection(left)
    right = model_archive_root_projection(right)
    left_recipe = model_structure_recipe(left)
    if _canonical_recipe_payload(left_recipe) != _canonical_recipe_payload(
        model_structure_recipe(right)
    ):
        return False
    left_arrays = pack_model_array_tree(
        left, left_recipe, prefix="compare", limits=MODEL_ARCHIVE_LIMITS
    )
    right_arrays = pack_model_array_tree(
        right, left_recipe, prefix="compare", limits=MODEL_ARCHIVE_LIMITS
    )
    return left_arrays.keys() == right_arrays.keys() and all(
        np.array_equal(left_arrays[key], right_arrays[key]) for key in left_arrays
    )


def _same_implicit_archive(left: Any, right: Any, /) -> bool:
    """Compare implicit owner inputs directly, including every stored byte."""
    from ..geometry._source_boundary_records import SourceBoundaryChartWitness
    from ..geometry.implicit._adaptive_discovery import (
        AdaptiveImplicitSurfaceArchiveRecipe,
    )

    if type(left) not in (
        AdaptiveImplicitSurfaceArchiveRecipe,
        AdaptiveImplicitBoundarySourceArchiveRecipe,
        NativeImplicitBoundaryQueryArchiveRecipe,
        SourceBoundaryChartWitness,
    ) or type(right) is not type(left):
        return False
    if type(left) is SourceBoundaryChartWitness and not left.implicit_cell_keys.size:
        return False
    if left is right:
        return True
    recipe = model_structure_recipe(left, path="compare")
    if _canonical_recipe_payload(recipe) != _canonical_recipe_payload(
        model_structure_recipe(right, path="compare")
    ):
        return False
    left_arrays = _pack_projected_model_array_tree(
        left, recipe, prefix="compare", limits=None
    )
    right_arrays = _pack_projected_model_array_tree(
        right, recipe, prefix="compare", limits=None
    )
    return left_arrays.keys() == right_arrays.keys() and all(
        _same_array_bytes(left_arrays[key], right_arrays[key]) for key in left_arrays
    )


def _unaliased_recipe(node: Any, /) -> Any:
    """Copy a recipe so every occurrence is its own node (stack, no recursion)."""
    root: dict[str, Any] = {"node": None}
    pending: list[tuple[Any, dict[Any, Any] | list[Any], Any]] = [(node, root, "node")]
    while pending:
        value, parent, slot = pending.pop()
        if isinstance(value, dict):
            child: Any = dict.fromkeys(value)
            pending.extend((item, child, key) for key, item in value.items())
        elif isinstance(value, list):
            child = [None] * len(value)
            pending.extend((item, child, index) for index, item in enumerate(value))
        else:
            child = value
        parent[slot] = child
    return root["node"]


def write_model_archive(
    path: str | Path,
    /,
    *,
    manifest: dict[str, Any],
    arrays: dict[str, Any],
    limits: ArrayArchiveLimits | None,
) -> Path:
    """Write an expanded native model manifest in canonical shared form.

    ``manifest`` holds the full ``model_recipe`` and ``arrays`` its exact
    per-occurrence inventory, as returned by :func:`read_model_archive`. Every
    occurrence is keyed by its own content, so editing one occurrence or one
    definition is stored as exactly that content; the recipe is not validated
    here, so readers decide whether it is admissible.
    """
    if set(manifest) != {"kind", "model_recipe"} or manifest["kind"] != _MODEL_KIND:
        raise ValueError(
            "Native model archive manifests hold only kind and model_recipe."
        )
    return _write_model_archive_recipe(
        path, _unaliased_recipe(manifest["model_recipe"]), arrays, limits
    )


def _write_model_archive_recipe(
    path: str | Path,
    recipe: dict[str, Any],
    arrays: dict[str, Any],
    limits: ArrayArchiveLimits | None,
    /,
) -> Path:
    shared_recipe, members = share_model_archive_recipe(
        recipe, arrays, prefix=_MODEL_ARRAYS
    )
    return write_array_archive(
        path,
        manifest={"kind": _MODEL_KIND, "model_recipe": shared_recipe},
        limits=limits,
        arrays=members,
    )


def read_model_archive(
    path: str | Path,
    /,
    *,
    limits: ArrayArchiveLimits | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Read a native model archive as its expanded manifest and array inventory.

    This is the one expansion point of shared archive nodes: the returned
    ``model_recipe`` is the validated full recipe (equal definitions are one
    node), and ``arrays`` is its exact per-occurrence inventory. No reader of a
    native model archive sees a shared reference.
    """
    return _read_model_archive(path, limits=limits, immutable_arrays=False)


def _read_model_archive(
    path: str | Path,
    /,
    *,
    limits: ArrayArchiveLimits | None,
    immutable_arrays: bool,
    register_builtin_types: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from ._archive_registry import (
        _register_core_archive_types,
        _register_model_archive_types,
    )

    if register_builtin_types:
        _register_model_archive_types()
    else:
        _register_core_archive_types()
    manifest, members = (
        _read_array_archive(path, limits=limits, immutable_arrays=True)
        if immutable_arrays
        else read_array_archive(path, limits=limits)
    )
    if (
        set(manifest) != {"arrays", "kind", "model_recipe"}
        or manifest["kind"] != _MODEL_KIND
    ):
        raise ArrayArchiveCorruptionError(
            "Native model archive fields are not canonical."
        )
    shared_recipe = manifest["model_recipe"]
    if not isinstance(shared_recipe, dict) or shared_recipe.get("kind") != "dataclass":
        raise ArrayArchiveCorruptionError("Native model archive has no dataclass recipe.")
    try:
        if immutable_arrays:
            recipe, arrays = _expand_shared_immutable_model_archive_recipe(
                shared_recipe, members, _MODEL_ARRAYS, limits
            )
        else:
            recipe, arrays = expand_shared_model_archive_recipe(
                shared_recipe, members, prefix=_MODEL_ARRAYS, limits=limits
            )
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ArrayArchiveCorruptionError(
            "Native model archive is incompatible with its registered recipe."
        ) from error
    return {"kind": _MODEL_KIND, "model_recipe": recipe}, arrays


def _validate_archive_columns(
    recipe: dict[str, Any],
    payloads: dict[int, Any],
    limits: ArrayArchiveLimits | None,
    /,
    *,
    immutable_arrays: bool,
) -> None:
    """Admit every column record without rebuilding its enclosing geometry."""
    from .._archive_columns import (
        ExactTensorArchiveRecipe,
        IntegerRowsArchiveRecipe,
        StaticColumnArchiveRecipe,
        TextColumnArchiveRecipe,
        TextRowsArchiveRecipe,
    )

    layer_column_types: tuple[type[Any], ...] = ()
    if "phydrax.meshing._archive_layer_columns" in sys.modules:
        from ..meshing._archive_layer_columns import (
            ExactExpressionRowsArchiveRecipe,
            ImplicitChartRowsArchiveRecipe,
        )

        layer_column_types = (
            ExactExpressionRowsArchiveRecipe,
            ImplicitChartRowsArchiveRecipe,
        )

    row_types = _row_record_recipe_types()
    column_types = frozenset(
        (
            ExactTensorArchiveRecipe,
            IntegerRowsArchiveRecipe,
            StaticColumnArchiveRecipe,
            TextColumnArchiveRecipe,
            TextRowsArchiveRecipe,
            *layer_column_types,
        )
    )
    restore_arrays = (
        _model_from_shared_immutable_array_recipe
        if immutable_arrays
        else model_from_array_recipe
    )
    seen: set[int] = set()
    pending: list[Any] = [recipe]
    while pending:
        node = pending.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, dict):
            owner = (
                artifact_value(node["type"]) if node.get("kind") == "namedtuple" else None
            )
            if owner in row_types or owner in column_types:
                arrays = {
                    f"{_MODEL_ARRAYS}/{index:06d}": payloads[id(array)]
                    for index, array in enumerate(_recipe_array_nodes(node))
                }
                value = restore_arrays(
                    node,
                    arrays,
                    prefix=_MODEL_ARRAYS,
                    limits=limits,
                    validate=False,
                    restore_rows=False,
                )
                if type(value) is not owner or model_structure_recipe(value) != node:
                    raise ValueError(
                        "Restored column fields differ from the exact recipe."
                    )
                if owner in column_types:
                    value.decode()
                else:
                    restore_row_record_recipes(value)
                # Restore validates each column and local content identity.
                # Retain no unrequested record or decoded exact coordinate bank.
                del value
            else:
                pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)


def _selected_model_subtree(recipe: dict[str, Any], name: str, /) -> dict[str, Any]:
    """Navigate admitted structure without constructing unrelated model owners."""
    subtree = recipe
    for part in name.split("."):
        match subtree.get("kind"):
            case "dataclass" | "strict_value":
                subtree = subtree["fields"][part]
            case "namedtuple":
                field_names = vars(artifact_value(subtree["type"]))["_fields"]
                subtree = subtree["items"][field_names.index(part)]
            case "tuple":
                if (
                    not part.isascii()
                    or not part.isdecimal()
                    or (len(part) > 1 and part[0] == "0")
                ):
                    raise ValueError(
                        "Selected tuple indices must be canonical nonnegative decimals."
                    )
                index = int(part)
                if index >= len(subtree["items"]):
                    raise ValueError("Selected tuple index is out of range.")
                subtree = subtree["items"][index]
            case _:
                raise ValueError("Selected model path crosses a non-record value.")
    return subtree


def read_model_archive_fields(
    path: str | Path,
    /,
    *,
    expected_type: type,
    fields: tuple[str, ...],
    limits: ArrayArchiveLimits | None,
    immutable_arrays: bool = False,
) -> dict[str, Any]:
    """Decode selected registered field paths for prerequisite validation.

    The complete archive is admitted first. The returned fields are stored
    inputs, not certified authority; the owner must replay their mathematics.

    Dot-separated paths use declared record or registered named-tuple field
    names and canonical nonnegative decimal indices for ordinary tuples.
    Sequence position selects data, not its scientific identity; consumers
    must validate the selected owner and dependency bindings.

    ``immutable_arrays`` preserves authenticated shared array ownership and
    charges each immutable owner once, as the full model reader does. Returned
    numerical buffers then remain read-only. Mutable reads retain occurrence
    accounting and independent buffers.
    """
    from ._archive_registry import _register_model_archive_types

    _register_model_archive_types()
    _require_model_type(expected_type)
    if not isinstance(immutable_arrays, bool):
        raise TypeError("immutable_arrays must be a bool.")
    if (
        not fields
        or any(
            type(name) is not str or any(not part for part in name.split("."))
            for name in fields
        )
        or len(set(fields)) != len(fields)
    ):
        raise ValueError("Selected model fields must be distinct nonempty names.")
    manifest, arrays = _read_model_archive(
        path, limits=limits, immutable_arrays=immutable_arrays
    )
    recipe = manifest["model_recipe"]
    try:
        if artifact_value(recipe["type"]) is not expected_type:
            raise ValueError("Native model archive has a different registered root type.")
        subtrees = {}
        for name in fields:
            subtrees[name] = _selected_model_subtree(recipe, name)
        nodes = _recipe_array_nodes(recipe)
        if len(nodes) != len(arrays):
            raise ValueError("Model recipe array inventory is inconsistent.")
        payloads = {
            id(node): arrays[f"{_MODEL_ARRAYS}/{index:06d}"]
            for index, node in enumerate(nodes)
        }
        _validate_archive_columns(
            recipe, payloads, limits, immutable_arrays=immutable_arrays
        )
        restore_arrays = (
            _model_from_shared_immutable_array_recipe
            if immutable_arrays
            else model_from_array_recipe
        )
        selected = {}
        for name in fields:
            subtree = subtrees[name]
            subnodes = _recipe_array_nodes(subtree)
            subarrays = {
                f"{_MODEL_ARRAYS}/{index:06d}": payloads[id(node)]
                for index, node in enumerate(subnodes)
            }
            raw = restore_arrays(
                subtree,
                subarrays,
                prefix=_MODEL_ARRAYS,
                limits=limits,
                validate=False,
                restore_rows=False,
            )
            if model_structure_recipe(raw) != subtree:
                raise ValueError("Restored selected fields differ from the exact recipe.")
            selected[name] = restore_row_record_recipes(raw)
        return selected
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ArrayArchiveCorruptionError(
            "Native model archive is incompatible with its registered recipe."
        ) from error


def _model_archive_content_id(manifest: dict[str, Any], arrays: dict[str, Any], /) -> str:
    return canonical_fingerprint(
        {
            "kind": _MODEL_KIND,
            "model_recipe": manifest["model_recipe"],
            "arrays": array_collection_digest(arrays),
        }
    )


def model_archive_content_id(
    path: str | Path, /, *, limits: ArrayArchiveLimits | None
) -> str:
    """Return the canonical content ID of an admitted native model archive."""
    manifest, arrays = _read_model_archive(path, limits=limits, immutable_arrays=True)
    return _model_archive_content_id(manifest, arrays)


def write_model_artifact(
    path: str | Path,
    model: Any,
    /,
    *,
    limits: ArrayArchiveLimits | None,
    register_builtin_types: bool = True,
) -> Path:
    """Write one exact registered Strict dataclass and its dynamic array bank."""
    from ._archive_registry import (
        _register_core_archive_types,
        _register_model_archive_types,
    )

    if register_builtin_types:
        _register_model_archive_types()
    else:
        _register_core_archive_types()
    _require_model_type(type(model))
    archive_model = model_archive_root_projection(model)
    validate_tree(archive_model)
    recipe = model_structure_recipe(archive_model)
    if recipe.get("kind") != "dataclass" or recipe.get("type") != artifact_value_id(
        type(model)
    ):
        raise TypeError(
            "Native model recipe does not identify its exact registered root type."
        )
    arrays = _pack_owned_model_array_tree(
        model_archive_root_projection(archive_model),
        recipe,
        prefix=_MODEL_ARRAYS,
        limits=limits,
    )
    # model_structure_recipe creates a distinct node for every occurrence;
    # unlike an expanded shared archive, it needs no unaliasing copy.
    return _write_model_archive_recipe(path, recipe, arrays, limits)


def read_model_artifact(
    path: str | Path,
    /,
    *,
    expected_type: type,
    restore: Callable[[Any], Any],
    limits: ArrayArchiveLimits | None,
    expected_content_id: str | None = None,
    register_builtin_types: bool = True,
) -> Any:
    """Restore a root recipe, then delegate scientific reconstruction to its owner."""
    from ._archive_registry import (
        _register_core_archive_types,
        _register_model_archive_types,
    )

    if register_builtin_types:
        _register_model_archive_types()
    else:
        _register_core_archive_types()
    _require_model_type(expected_type)
    if not callable(restore):
        raise TypeError("restore must be the owning model's reconstruction function.")
    manifest, arrays = _read_model_archive(
        path,
        limits=limits,
        immutable_arrays=True,
        register_builtin_types=register_builtin_types,
    )
    if expected_content_id is not None and (
        not isinstance(expected_content_id, str)
        or _model_archive_content_id(manifest, arrays) != expected_content_id
    ):
        raise ArrayArchiveCorruptionError("Native model archive content ID differs.")
    recipe = manifest["model_recipe"]
    try:
        declared_type = artifact_value(recipe["type"])
        _require_model_type(declared_type)
        if declared_type is not expected_type:
            raise ValueError("Native model archive has a different registered root type.")
        raw = _model_from_shared_immutable_array_recipe(
            recipe,
            arrays,
            prefix=_MODEL_ARRAYS,
            limits=limits,
            validate=False,
            restore_rows=False,
        )
        if type(raw) is not expected_type or model_structure_recipe(raw) != recipe:
            raise ValueError("Restored model fields differ from the exact recipe.")
        raw = restore_row_record_recipes(raw)
        rebuilt = restore(raw)
        del raw
        if type(rebuilt) is not expected_type:
            raise TypeError(
                "The owning reconstruction function returned a different model type."
            )
        validate_tree(rebuilt)
        if not model_structure_matches_recipe(rebuilt, recipe):
            raise ValueError(
                "The owning constructor graph did not reproduce the model recipe."
            )
        _require_model_array_content(
            model_archive_root_projection(rebuilt), recipe, arrays, prefix=_MODEL_ARRAYS
        )
    except ArrayArchiveCorruptionError:
        raise
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ArrayArchiveCorruptionError(
            "Native model archive is incompatible with its registered recipe."
        ) from error
    return rebuilt


def _require_model_type(model_type: Any, /) -> None:
    if not isinstance(model_type, type) or not dataclasses.is_dataclass(model_type):
        raise TypeError("Native model archive roots must be registered dataclass types.")
    if not issubclass(model_type, Strict):
        raise TypeError("Native model archive roots must implement the Strict contract.")
    artifact_value_id(model_type)
    fields = dataclasses.fields(model_type)
    if not fields or len({field.name for field in fields}) != len(fields):
        raise TypeError("Native model archive root has no exact registered field set.")
