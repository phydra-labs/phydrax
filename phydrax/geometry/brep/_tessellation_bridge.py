#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Explicit lazy inversion-of-control bridge from B-Rep to meshing tessellation."""

from __future__ import annotations

import importlib
from typing import Protocol, TYPE_CHECKING


if TYPE_CHECKING:
    from .._meshing_domain import SourcePreparation
    from .._source_fidelity_certificate import SourceFidelityCertificate
    from ._constructors import BRepTessellationPolicy
    from ._model import BRepModel, BRepTessellation


class BRepTessellator(Protocol):
    """Callable contract for realizing a B-Rep model into certified triangles."""

    def __call__(
        self,
        model: BRepModel,
        policy: BRepTessellationPolicy,
        /,
        *,
        preparation: SourcePreparation | None = None,
    ) -> tuple[BRepTessellation, SourceFidelityCertificate]: ...


_TESSELLATOR: BRepTessellator | None = None


def register_brep_tessellator(fn: BRepTessellator, /) -> None:
    """Register the B-Rep tessellation implementation."""
    if not callable(fn):
        raise TypeError("B-Rep tessellator must be callable.")
    global _TESSELLATOR
    _TESSELLATOR = fn


def invoke_brep_tessellator(
    model: BRepModel,
    policy: BRepTessellationPolicy,
    /,
    *,
    preparation: SourcePreparation | None = None,
) -> tuple[BRepTessellation, SourceFidelityCertificate]:
    """Invoke the registered B-Rep tessellator, loading meshing lazily once."""
    global _TESSELLATOR
    tessellator = _TESSELLATOR
    if tessellator is None:
        module = importlib.import_module("phydrax.meshing._brep_tessellation")
        tessellator = _TESSELLATOR
        if tessellator is None:
            candidate = module.__dict__.get("tessellate_brep_model")
            if not callable(candidate):
                raise RuntimeError(
                    "phydrax.meshing._brep_tessellation did not register "
                    "tessellate_brep_model."
                )
            _TESSELLATOR = candidate
            tessellator = candidate
    return tessellator(model, policy, preparation=preparation)


__all__ = [
    "BRepTessellator",
    "invoke_brep_tessellator",
    "register_brep_tessellator",
]
