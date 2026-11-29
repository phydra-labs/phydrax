#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified multi-section loft, Gordon surface, and guide-rail sweep constructors."""

from __future__ import annotations

from ._bspline_embedding import (
    certify_bspline_patches_embedding as certify_bspline_patches_embedding,
    certify_surface_regularity,
)
from ._loft import (
    brep_loft,
    BRepLoftResult,
    BRepLoftSpec,
    LoftContinuity,
    LoftParameterization,
    LoftSweepStatus,
    SweepCornerMode,
    SweepFrameMode,
    unify_bspline_curves,
)
from ._sweep import (
    brep_sweep,
    BRepSweepResult,
    BRepSweepSpec,
)


__all__ = [
    "BRepLoftResult",
    "BRepLoftSpec",
    "BRepSweepResult",
    "BRepSweepSpec",
    "LoftContinuity",
    "LoftParameterization",
    "LoftSweepStatus",
    "SweepCornerMode",
    "SweepFrameMode",
    "brep_loft",
    "brep_sweep",
    "certify_surface_regularity",
    "unify_bspline_curves",
]
