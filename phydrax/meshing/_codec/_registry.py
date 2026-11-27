#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""O(1) type-dispatch registry and archive-type registration for model codecs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from ..._model._artifacts import artifact_value_id, register_artifact_value


type RestoreFn = Callable[[Any], Any]
type RestoreHandler = Callable[[Any, RestoreContext], Any]
type TypeRegistrar = Callable[[type, RestoreHandler], None]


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


_RESTORE_HANDLERS: dict[type, RestoreHandler] | None = None


def _register_artifact_types(types: tuple[tuple[str, type], ...], /) -> None:
    """Register (namespace, type) entries idempotently in the artifact registry."""
    for namespace, value in types:
        try:
            artifact_value_id(value)
        except TypeError:
            register_artifact_value(f"{namespace}:{value.__name__}", value)


def _register_model_archive_types() -> None:
    """Register built-in scientific models supported by the generic recipe codec."""
    from . import (
        _adaptation,
        _discretization,
        _geometry,
        _layers,
        _meshing,
        _overset_motion,
    )

    _geometry.register_archive_types()
    _discretization.register_archive_types()
    _meshing.register_archive_types()
    _adaptation.register_archive_types()
    _layers.register_archive_types()
    _overset_motion.register_archive_types()

    # B-Rep and T-spline classes are owned and registered by their CAD codec.
    from ...interchange._cad_archive import _register_brep_types

    _register_brep_types()


def _ensure_restore_handlers() -> dict[type, RestoreHandler]:
    """Build and cache the exact-type restore handler table lazily once."""
    global _RESTORE_HANDLERS
    if _RESTORE_HANDLERS is not None:
        return _RESTORE_HANDLERS

    from . import (
        _adaptation,
        _discretization,
        _geometry,
        _layers,
        _meshing,
        _overset_motion,
    )

    registry: dict[type, RestoreHandler] = {}

    def register(owner_type: type, handler: RestoreHandler, /) -> None:
        if owner_type in registry:
            raise RuntimeError(
                f"Duplicate restore handler registered for {owner_type.__qualname__}."
            )
        registry[owner_type] = handler

    _geometry.register_restore_handlers(register)
    _discretization.register_restore_handlers(register)
    _meshing.register_restore_handlers(register)
    _adaptation.register_restore_handlers(register)
    _layers.register_restore_handlers(register)
    _overset_motion.register_restore_handlers(register)

    _RESTORE_HANDLERS = registry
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
