#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""O(1) type-dispatch registry and archive-type registration for model codecs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, TYPE_CHECKING

from ._artifacts import artifact_value_id, register_artifact_value


if TYPE_CHECKING:
    from ..discretization._cell_geometry import CellGeometrySpec
    from ..discretization._cell_mesh import CellMesh


type RestoreFn = Callable[[Any], Any]
type RestoreHandler = Callable[[Any, RestoreContext], Any]
type TypeRegistrar = Callable[[type, RestoreHandler], None]
type ArchiveTypeRegistrar = Callable[[], None]
type RestoreHandlerRegistrar = Callable[[TypeRegistrar], None]
type CellGeometryRebuilder = Callable[[CellGeometrySpec, CellMesh], CellGeometrySpec]


class RestoreContext:
    """Callable recursive restore dispatcher plus per-call composition state."""

    __slots__ = (
        "execution_group",
        "in_composition",
        "pending_graphs",
        "pending_selections",
        "pending_sided_scopes",
        "_dispatch",
        "_restore_container",
    )

    execution_group: Any | None
    in_composition: bool
    pending_graphs: list[Any]
    pending_selections: list[Any]
    pending_sided_scopes: list[Any]
    _dispatch: RestoreFn
    _restore_container: RestoreFn

    def __init__(
        self,
        dispatch: RestoreFn,
        restore_container: RestoreFn,
        /,
        *,
        execution_group: Any | None = None,
    ) -> None:
        self.execution_group = execution_group
        self.in_composition = False
        self.pending_graphs = []
        self.pending_selections = []
        self.pending_sided_scopes = []
        self._dispatch = dispatch
        self._restore_container = restore_container

    def __call__(self, item: Any, /) -> Any:
        return self._dispatch(item)

    def restore_container(self, item: Any, /) -> Any:
        return self._restore_container(item)


_PROVIDERS: list[tuple[ArchiveTypeRegistrar, RestoreHandlerRegistrar | None]] = []
_REGISTERED_PROVIDER_KEYS: set[
    tuple[ArchiveTypeRegistrar, RestoreHandlerRegistrar | None]
] = set()
_BUILTIN_PROVIDERS_LOADED: bool = False
_RESTORE_HANDLERS: dict[type, RestoreHandler] | None = None
_RESTORE_HANDLERS_PROVIDER_COUNT: int = 0
_CELL_GEOMETRY_REBUILDER: CellGeometryRebuilder | None = None


def register_cell_geometry_rebuilder(rebuilder: CellGeometryRebuilder, /) -> None:
    """Register the canonical stored CellGeometrySpec rebuilder."""
    global _CELL_GEOMETRY_REBUILDER
    if not callable(rebuilder):
        raise TypeError("rebuilder must be callable.")
    _CELL_GEOMETRY_REBUILDER = rebuilder


def rebuild_stored_cell_geometry(
    geometry: CellGeometrySpec, mesh: CellMesh, /
) -> CellGeometrySpec:
    """Verify and rebuild a stored CellGeometrySpec against its mesh owner."""
    if _CELL_GEOMETRY_REBUILDER is None:
        _load_builtin_providers()
        if _CELL_GEOMETRY_REBUILDER is None:
            _ensure_restore_handlers()
    if _CELL_GEOMETRY_REBUILDER is None:
        raise RuntimeError("No stored cell-geometry rebuilder is registered.")
    return _CELL_GEOMETRY_REBUILDER(geometry, mesh)


def register_model_archive_provider(
    register_types_fn: ArchiveTypeRegistrar,
    register_handlers_fn: RestoreHandlerRegistrar | None = None,
    /,
) -> None:
    """Register one domain archive provider's type and restore-handler hooks."""
    if not callable(register_types_fn):
        raise TypeError("register_types_fn must be callable.")
    if register_handlers_fn is not None and not callable(register_handlers_fn):
        raise TypeError("register_handlers_fn must be callable or None.")
    key = (register_types_fn, register_handlers_fn)
    if key in _REGISTERED_PROVIDER_KEYS:
        return
    _REGISTERED_PROVIDER_KEYS.add(key)
    _PROVIDERS.append(key)


def _register_artifact_types(types: tuple[tuple[str, type], ...], /) -> None:
    """Register (namespace, type) entries idempotently in the artifact registry."""
    for namespace, value in types:
        try:
            artifact_value_id(value)
        except TypeError:
            register_artifact_value(f"{namespace}:{value.__name__}", value)


def _register_core_archive_types() -> None:
    """Register core column archive recipes without loading domain codecs."""
    from .._archive_columns import (
        ExactTensorArchiveRecipe,
        IntegerRowsArchiveRecipe,
        StaticColumnArchiveRecipe,
        TextColumnArchiveRecipe,
        TextRowsArchiveRecipe,
    )

    _register_artifact_types(
        (
            ("phydrax.model.archive", StaticColumnArchiveRecipe),
            ("phydrax.model.archive", TextColumnArchiveRecipe),
            ("phydrax.model.archive", TextRowsArchiveRecipe),
            ("phydrax.model.archive", IntegerRowsArchiveRecipe),
            ("phydrax.model.archive", ExactTensorArchiveRecipe),
        )
    )


def _load_builtin_providers() -> None:
    """Lazily register built-in scientific domain archive providers once."""
    global _BUILTIN_PROVIDERS_LOADED
    if _BUILTIN_PROVIDERS_LOADED:
        return
    from ..interchange._cad_archive import _register_brep_types
    from ..meshing._codec import (
        _adaptation,
        _discretization,
        _geometry,
        _layers,
        _meshing,
        _overset_motion,
    )

    _BUILTIN_PROVIDERS_LOADED = True
    for domain in (
        _geometry,
        _discretization,
        _meshing,
        _adaptation,
        _layers,
        _overset_motion,
    ):
        register_model_archive_provider(
            domain.register_archive_types,
            domain.register_restore_handlers,
        )
    # B-Rep and T-spline classes are owned and registered by their CAD codec.
    register_model_archive_provider(_register_brep_types, None)


def _register_model_archive_types() -> None:
    """Register built-in scientific models supported by the generic recipe codec."""
    _register_core_archive_types()
    _load_builtin_providers()
    for register_types_fn, _ in _PROVIDERS:
        register_types_fn()


def _ensure_restore_handlers() -> dict[type, RestoreHandler]:
    """Build and cache the exact-type restore handler table lazily."""
    global _RESTORE_HANDLERS, _RESTORE_HANDLERS_PROVIDER_COUNT
    _load_builtin_providers()
    if _RESTORE_HANDLERS is not None and _RESTORE_HANDLERS_PROVIDER_COUNT == len(
        _PROVIDERS
    ):
        return _RESTORE_HANDLERS

    registry: dict[type, RestoreHandler] = (
        {} if _RESTORE_HANDLERS is None else _RESTORE_HANDLERS
    )

    def register(owner_type: type, handler: RestoreHandler, /) -> None:
        if owner_type in registry:
            raise RuntimeError(
                f"Duplicate restore handler registered for {owner_type.__qualname__}."
            )
        registry[owner_type] = handler

    start = 0 if _RESTORE_HANDLERS is None else _RESTORE_HANDLERS_PROVIDER_COUNT
    for _, register_handlers_fn in _PROVIDERS[start:]:
        if register_handlers_fn is not None:
            register_handlers_fn(register)

    _RESTORE_HANDLERS = registry
    _RESTORE_HANDLERS_PROVIDER_COUNT = len(_PROVIDERS)
    return registry


def _restore_container(item: Any, restore: RestoreContext, /) -> Any:
    """Recursively restore ordinary container values while preserving named tuples."""
    if isinstance(item, tuple):
        values = tuple(restore(value) for value in item)
        return type(item)(*values) if "_fields" in vars(type(item)) else values
    if isinstance(item, list):
        return [restore(value) for value in item]
    if isinstance(item, Mapping):
        return {restore(key): restore(value) for key, value in item.items()}
    return item


def restore_model_archive_value(
    value: Any,
    /,
    *,
    execution_group: Any | None = None,
) -> Any:
    """Rebuild projected FE/linalg models through their canonical constructors."""
    _register_model_archive_types()
    handlers = _ensure_restore_handlers()

    def dispatch(item: Any, /) -> Any:
        handler = handlers.get(type(item))
        if handler is not None:
            return handler(item, context)
        return _restore_container(item, context)

    context = RestoreContext(
        dispatch,
        lambda item: _restore_container(item, context),
        execution_group=execution_group,
    )
    return dispatch(value)
