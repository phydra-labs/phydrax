"""Native CAD fixtures and independent CAD file producers for tests."""

from __future__ import annotations

from math import tau
from pathlib import Path
from typing import Any

import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry.brep import (
    brep_planar_face,
    BRepModel,
    BRepTessellationPolicy,
    CircleCurve,
    PlanarProfile,
    ProfileCurveUse,
    ProfileLoop,
    ProfilePlane,
)


def perforated_plate(
    coordinate_contract: SpatialCoordinateContract,
    /,
    *,
    scale: float = 1.0,
    tessellation: BRepTessellationPolicy | None = None,
) -> BRepModel:
    half_extent = 2 * scale
    outer = ProfileLoop.polygon(
        (
            (-half_extent, -half_extent),
            (half_extent, -half_extent),
            (half_extent, half_extent),
            (-half_extent, half_extent),
        )
    )
    circle = CircleCurve((0.0, 0.0), (1.0, 0.0), (0.0, -1.0), scale)
    hole = ProfileLoop(((scale, 0.0),), (ProfileCurveUse(circle, 0.0, tau),))
    return brep_planar_face(
        PlanarProfile(ProfilePlane(), outer, holes=(hole,)),
        coordinate_contract=coordinate_contract,
        tessellation=tessellation,
    )


def write_occt_reference_brep(shape: Any, path: Path, /) -> None:
    """Author an independent BRep text input without cached triangulation."""
    tools = pytest.importorskip("OCP.BRepTools")
    options = pytest.importorskip("OCP.TopTools")
    assert tools.BRepTools.Write_s(
        shape, str(path), False, False, options.TopTools_FormatVersion_VERSION_1
    )


def occt_circle_loft() -> Any:
    """Independent noncoaxial loft used for import and measurement comparisons."""
    bd = pytest.importorskip("build123d")
    sections = (
        (1.0, (0.0, 0.0, 0.0)),
        (1.25, (0.15, -0.05, 0.8)),
        (0.9, (-0.1, 0.1, 1.7)),
    )
    wires = [
        bd.Wire.make_circle(radius, plane=bd.Plane(origin=center))
        for radius, center in sections
    ]
    return bd.Solid.make_loft(wires).wrapped
