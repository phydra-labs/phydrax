#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified 3D B-Rep shelling and open-sheet thickening operations."""

from __future__ import annotations

from ._shell import (
    _attach_assembly_graph as _attach_assembly_graph,
    brep_shell,
    BRepShellResult,
    ShellCornerMode,
    ShellDirection,
    ShellThickenStatus,
)
from ._thicken import (
    brep_thicken,
    BRepThickenResult,
)


__all__ = [
    "BRepShellResult",
    "BRepThickenResult",
    "ShellCornerMode",
    "ShellDirection",
    "ShellThickenStatus",
    "brep_shell",
    "brep_thicken",
]
