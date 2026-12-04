#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native bounded CGNS/SIDS HDF5 codec on h5py (zero meshio)."""

from __future__ import annotations

import io
import json
import os
from collections.abc import Mapping, Sequence
from functools import lru_cache
from importlib import import_module
from math import factorial
from pathlib import Path
from typing import Any, final, Literal, TypeAlias

import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._external_resource import (
    content_source_identity,
    open_bounded_resource,
    ResourceLimits,
    ResourceReadError,
)
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._hdf5_resource import HDF5Limits, inspect_hdf5_resource
from .._physical import SpatialCoordinateContract
from .._publication import publish_bytes
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..discretization import (
    CellBlock,
    CellGeometrySpec,
    CellMesh,
    FiniteElementSpec,
    lagrange_element,
    PolyhedralBlock,
    PolyhedralConnectivity,
)
from ..discretization._cell_complex import polyhedral_connectivity
from ..discretization._cell_geometry import CellVertexGeometryElement
from ..discretization._cell_ordering import (
    meshio_reference_nodes,
    vtk_lagrange_reference_nodes,
)
from ..discretization._reference_cell import reference_cell_topology
from ..discretization.fem._high_order import ReferenceNodalFamily
from ..discretization.fem._reference import cubic_tetrahedron_geometry_element
from ..exterior._form_type import FormType, FormValueSpec
from ..meshing._organization import (
    MeshAttribute,
    MeshAttributeRole,
    MeshLabel,
    MeshPatch,
    MeshZone,
    MeshZoneRole,
    RegionRole,
    validate_mesh_labels,
    validate_mesh_zones,
)
from ..meshing._scope import MeshingEntityKind, MeshingScope
from ..typing import parse
from ..units import CENTIMETER, FOOT, INCH, METER, MILLIMETER, UnitDefinition
from ._mesh_exodus import _match_mesh_facets
from ._mesh_table import NativeCellBlock, NativeMeshData
from ._report import (
    _AdapterDirection,
    _AdapterLossCategory,
    AdapterCapability,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
    AdapterWaiver,
)


CgnsGridLocation: TypeAlias = Literal["Vertex", "EdgeCenter", "FaceCenter", "CellCenter"]
CgnsConnectivityKind: TypeAlias = Literal["Abutting", "Abutting1to1", "Overset"]
CgnsBCType: TypeAlias = Literal[
    "BCWall",
    "BCWallInviscid",
    "BCWallViscous",
    "BCInflow",
    "BCInflowSubsonic",
    "BCInflowSupersonic",
    "BCOutflow",
    "BCOutflowSubsonic",
    "BCOutflowSupersonic",
    "BCSymmetryPlane",
    "BCFarfield",
    "BCGeneral",
    "BCDirichlet",
    "BCNeumann",
    "BCExtrapolate",
    "BCUserDefined",
]

# Official CGNS/SIDS ElementType_t integer codes.
CGNS_BAR_2 = 3
CGNS_BAR_3 = 4
CGNS_TRI_3 = 5
CGNS_TRI_6 = 6
CGNS_QUAD_4 = 7
CGNS_QUAD_8 = 8
CGNS_QUAD_9 = 9
CGNS_TETRA_4 = 10
CGNS_TETRA_10 = 11
CGNS_PYRA_5 = 12
CGNS_PYRA_14 = 13
CGNS_PENTA_6 = 14
CGNS_PENTA_15 = 15
CGNS_PENTA_18 = 16
CGNS_HEXA_8 = 17
CGNS_HEXA_20 = 18
CGNS_HEXA_27 = 19
CGNS_MIXED = 20
CGNS_NGON_N = 22
CGNS_NFACE_N = 23
CGNS_PYRA_13 = 24
CGNS_BAR_4 = 25
CGNS_TRI_10 = 26
CGNS_QUAD_16 = 30
CGNS_TETRA_20 = 32
CGNS_PYRA_30 = 33
CGNS_PENTA_40 = 34
CGNS_HEXA_64 = 36

_CGNS_DATA_DATASET = " data"
_PHYDRAX_USER_DATA_NAME = "PhydraxMetadata"

_QUALIFIED_FAMILIES: dict[str, str] = {
    "simplex:1": "interval",
    "simplex:2": "triangle",
    "simplex:3": "tetrahedron",
    "tensor:1": "interval",
    "tensor:2": "quadrilateral",
    "tensor:3": "hexahedron",
}

_CGNS_LENGTH_UNITS: dict[str, UnitDefinition] = {
    "Meter": METER,
    "Millimeter": MILLIMETER,
    "Centimeter": CENTIMETER,
    "Foot": FOOT,
    "Inch": INCH,
}

_UNIT_ID_TO_CGNS_LENGTH: dict[str, str] = {
    unit.unit_id: name for name, unit in _CGNS_LENGTH_UNITS.items()
}

# Fixed CGNS element metadata: (cell_kind, order, serendipity, corner_count, node_count, dim).
_CGNS_ELEMENT_META: dict[int, tuple[str, int, bool, int, int, int]] = {
    CGNS_BAR_2: ("interval", 1, False, 2, 2, 1),
    CGNS_BAR_3: ("interval", 2, False, 2, 3, 1),
    CGNS_BAR_4: ("interval", 3, False, 2, 4, 1),
    CGNS_TRI_3: ("triangle", 1, False, 3, 3, 2),
    CGNS_TRI_6: ("triangle", 2, False, 3, 6, 2),
    CGNS_TRI_10: ("triangle", 3, False, 3, 10, 2),
    CGNS_QUAD_4: ("quadrilateral", 1, False, 4, 4, 2),
    CGNS_QUAD_8: ("quadrilateral", 2, True, 4, 8, 2),
    CGNS_QUAD_9: ("quadrilateral", 2, False, 4, 9, 2),
    CGNS_QUAD_16: ("quadrilateral", 3, False, 4, 16, 2),
    CGNS_TETRA_4: ("tetrahedron", 1, False, 4, 4, 3),
    CGNS_TETRA_10: ("tetrahedron", 2, False, 4, 10, 3),
    CGNS_TETRA_20: ("tetrahedron", 3, False, 4, 20, 3),
    CGNS_PYRA_5: ("pyramid", 1, False, 5, 5, 3),
    CGNS_PYRA_13: ("pyramid", 2, True, 5, 13, 3),
    CGNS_PYRA_14: ("pyramid", 2, False, 5, 14, 3),
    CGNS_PYRA_30: ("pyramid", 3, False, 5, 30, 3),
    CGNS_PENTA_6: ("prism", 1, False, 6, 6, 3),
    CGNS_PENTA_15: ("prism", 2, True, 6, 15, 3),
    CGNS_PENTA_18: ("prism", 2, False, 6, 18, 3),
    CGNS_PENTA_40: ("prism", 3, False, 6, 40, 3),
    CGNS_HEXA_8: ("hexahedron", 1, False, 8, 8, 3),
    CGNS_HEXA_20: ("hexahedron", 2, True, 8, 20, 3),
    CGNS_HEXA_27: ("hexahedron", 2, False, 8, 27, 3),
    CGNS_HEXA_64: ("hexahedron", 3, False, 8, 64, 3),
}

_KIND_SPEC_TO_CGNS: dict[tuple[str, int, bool], int] = {
    (kind, order, ser): code
    for code, (kind, order, ser, _, _, _) in _CGNS_ELEMENT_META.items()
}

_KIND_TO_CGNS_NAME: dict[int, str] = {
    CGNS_BAR_2: "BAR_2",
    CGNS_BAR_3: "BAR_3",
    CGNS_BAR_4: "BAR_4",
    CGNS_TRI_3: "TRI_3",
    CGNS_TRI_6: "TRI_6",
    CGNS_TRI_10: "TRI_10",
    CGNS_QUAD_4: "QUAD_4",
    CGNS_QUAD_8: "QUAD_8",
    CGNS_QUAD_9: "QUAD_9",
    CGNS_QUAD_16: "QUAD_16",
    CGNS_TETRA_4: "TETRA_4",
    CGNS_TETRA_10: "TETRA_10",
    CGNS_TETRA_20: "TETRA_20",
    CGNS_PYRA_5: "PYRA_5",
    CGNS_PYRA_13: "PYRA_13",
    CGNS_PYRA_14: "PYRA_14",
    CGNS_PYRA_30: "PYRA_30",
    CGNS_PENTA_6: "PENTA_6",
    CGNS_PENTA_15: "PENTA_15",
    CGNS_PENTA_18: "PENTA_18",
    CGNS_PENTA_40: "PENTA_40",
    CGNS_HEXA_8: "HEXA_8",
    CGNS_HEXA_20: "HEXA_20",
    CGNS_HEXA_27: "HEXA_27",
    CGNS_HEXA_64: "HEXA_64",
}


def _family_kind(cell_kind: str, /) -> str:
    return _QUALIFIED_FAMILIES.get(cell_kind, cell_kind)


def _positive_int(value: int, name: str, /) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return result


def _vec3(values: Sequence[float], name: str, /) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite 3-vector.")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


# ---------------------------------------------------------------------------
# Official CGNS/SIDS reference node coordinates (self-contained)
# ---------------------------------------------------------------------------


def _pyramid_ref(i: int, j: int, k: int, order: int, /) -> tuple[float, float, float]:
    z = float(k) / float(order)
    if k == order:
        return (0.5, 0.5, 1.0)
    span = order - k
    u = float(i) / float(span)
    v = float(j) / float(span)
    scale = 1.0 - z
    return (scale * u + 0.5 * z, scale * v + 0.5 * z, z)


def _cgns_penta_40_nodes() -> tuple[tuple[float, float, float], ...]:
    pts: tuple[tuple[int, int, int], ...] = (
        (0, 0, 0),
        (3, 0, 0),
        (0, 3, 0),
        (0, 0, 3),
        (3, 0, 3),
        (0, 3, 3),
        (1, 0, 0),
        (2, 0, 0),
        (2, 1, 0),
        (1, 2, 0),
        (0, 2, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0, 0, 2),
        (3, 0, 1),
        (3, 0, 2),
        (0, 3, 1),
        (0, 3, 2),
        (1, 0, 3),
        (2, 0, 3),
        (2, 1, 3),
        (1, 2, 3),
        (0, 2, 3),
        (0, 1, 3),
        (1, 1, 0),
        (1, 0, 1),
        (2, 0, 1),
        (2, 0, 2),
        (1, 0, 2),
        (2, 1, 1),
        (1, 2, 1),
        (1, 2, 2),
        (2, 1, 2),
        (0, 2, 1),
        (0, 1, 1),
        (0, 1, 2),
        (0, 2, 2),
        (1, 1, 3),
        (1, 1, 1),
        (1, 1, 2),
    )
    return tuple((a / 3.0, b / 3.0, c / 3.0) for a, b, c in pts)


def _cgns_hexa_64_nodes() -> tuple[tuple[float, float, float], ...]:
    pts: tuple[tuple[int, int, int], ...] = (
        (0, 0, 0),
        (3, 0, 0),
        (3, 3, 0),
        (0, 3, 0),
        (0, 0, 3),
        (3, 0, 3),
        (3, 3, 3),
        (0, 3, 3),
        (1, 0, 0),
        (2, 0, 0),
        (3, 1, 0),
        (3, 2, 0),
        (2, 3, 0),
        (1, 3, 0),
        (0, 2, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0, 0, 2),
        (3, 0, 1),
        (3, 0, 2),
        (3, 3, 1),
        (3, 3, 2),
        (0, 3, 1),
        (0, 3, 2),
        (1, 0, 3),
        (2, 0, 3),
        (3, 1, 3),
        (3, 2, 3),
        (2, 3, 3),
        (1, 3, 3),
        (0, 2, 3),
        (0, 1, 3),
        (1, 1, 0),
        (1, 2, 0),
        (2, 2, 0),
        (2, 1, 0),
        (1, 0, 1),
        (2, 0, 1),
        (2, 0, 2),
        (1, 0, 2),
        (3, 1, 1),
        (3, 2, 1),
        (3, 2, 2),
        (3, 1, 2),
        (2, 3, 1),
        (1, 3, 1),
        (1, 3, 2),
        (2, 3, 2),
        (0, 2, 1),
        (0, 1, 1),
        (0, 1, 2),
        (0, 2, 2),
        (1, 1, 3),
        (2, 1, 3),
        (2, 2, 3),
        (1, 2, 3),
        (1, 1, 1),
        (2, 1, 1),
        (2, 2, 1),
        (1, 2, 1),
        (1, 1, 2),
        (2, 1, 2),
        (2, 2, 2),
        (1, 2, 2),
    )
    return tuple((a / 3.0, b / 3.0, c / 3.0) for a, b, c in pts)


def _cgns_pyra_30_nodes() -> tuple[tuple[float, float, float], ...]:
    ijk: tuple[tuple[int, int, int], ...] = (
        (0, 0, 0),
        (3, 0, 0),
        (3, 3, 0),
        (0, 3, 0),
        (0, 0, 3),
        (1, 0, 0),
        (2, 0, 0),
        (3, 1, 0),
        (3, 2, 0),
        (2, 3, 0),
        (1, 3, 0),
        (0, 2, 0),
        (0, 1, 0),
        (0, 0, 1),
        (0, 0, 2),
        (2, 0, 1),
        (1, 0, 2),
        (2, 2, 1),
        (1, 1, 2),
        (0, 2, 1),
        (0, 1, 2),
        (1, 1, 0),
        (2, 1, 0),
        (2, 2, 0),
        (1, 2, 0),
        (1, 0, 1),
        (2, 1, 1),
        (1, 2, 1),
        (0, 1, 1),
        (1, 1, 1),
    )
    return tuple(_pyramid_ref(i, j, k, 3) for i, j, k in ijk)


_CGNS_REFERENCE_NODES: dict[int, tuple[tuple[float, ...], ...]] = {
    CGNS_BAR_2: ((0.0,), (1.0,)),
    CGNS_BAR_3: ((0.0,), (1.0,), (0.5,)),
    CGNS_BAR_4: ((0.0,), (1.0,), (1.0 / 3.0,), (2.0 / 3.0,)),
    CGNS_TRI_3: ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
    CGNS_TRI_6: (
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (0.5, 0.5),
        (0.0, 0.5),
    ),
    CGNS_TRI_10: (
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (1.0 / 3.0, 0.0),
        (2.0 / 3.0, 0.0),
        (2.0 / 3.0, 1.0 / 3.0),
        (1.0 / 3.0, 2.0 / 3.0),
        (0.0, 2.0 / 3.0),
        (0.0, 1.0 / 3.0),
        (1.0 / 3.0, 1.0 / 3.0),
    ),
    CGNS_QUAD_4: ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
    CGNS_QUAD_8: (
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (1.0, 0.5),
        (0.5, 1.0),
        (0.0, 0.5),
    ),
    CGNS_QUAD_9: (
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (1.0, 0.5),
        (0.5, 1.0),
        (0.0, 0.5),
        (0.5, 0.5),
    ),
    CGNS_QUAD_16: (
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (1.0 / 3.0, 0.0),
        (2.0 / 3.0, 0.0),
        (1.0, 1.0 / 3.0),
        (1.0, 2.0 / 3.0),
        (2.0 / 3.0, 1.0),
        (1.0 / 3.0, 1.0),
        (0.0, 2.0 / 3.0),
        (0.0, 1.0 / 3.0),
        (1.0 / 3.0, 1.0 / 3.0),
        (2.0 / 3.0, 1.0 / 3.0),
        (2.0 / 3.0, 2.0 / 3.0),
        (1.0 / 3.0, 2.0 / 3.0),
    ),
    CGNS_TETRA_4: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    CGNS_TETRA_10: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 0.0, 0.5),
        (0.5, 0.0, 0.5),
        (0.0, 0.5, 0.5),
    ),
    CGNS_TETRA_20: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0 / 3.0, 0.0, 0.0),
        (2.0 / 3.0, 0.0, 0.0),
        (2.0 / 3.0, 1.0 / 3.0, 0.0),
        (1.0 / 3.0, 2.0 / 3.0, 0.0),
        (0.0, 2.0 / 3.0, 0.0),
        (0.0, 1.0 / 3.0, 0.0),
        (0.0, 0.0, 1.0 / 3.0),
        (0.0, 0.0, 2.0 / 3.0),
        (2.0 / 3.0, 0.0, 1.0 / 3.0),
        (1.0 / 3.0, 0.0, 2.0 / 3.0),
        (0.0, 2.0 / 3.0, 1.0 / 3.0),
        (0.0, 1.0 / 3.0, 2.0 / 3.0),
        (1.0 / 3.0, 1.0 / 3.0, 0.0),
        (1.0 / 3.0, 0.0, 1.0 / 3.0),
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        (0.0, 1.0 / 3.0, 1.0 / 3.0),
    ),
    CGNS_PYRA_5: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.5, 0.5, 1.0),
    ),
    CGNS_PYRA_13: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.5, 0.5, 1.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.5, 0.0),
        (0.5, 1.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.25, 0.25, 0.5),
        (0.75, 0.25, 0.5),
        (0.75, 0.75, 0.5),
        (0.25, 0.75, 0.5),
    ),
    CGNS_PYRA_14: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.5, 0.5, 1.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.5, 0.0),
        (0.5, 1.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.25, 0.25, 0.5),
        (0.75, 0.25, 0.5),
        (0.75, 0.75, 0.5),
        (0.25, 0.75, 0.5),
        (0.5, 0.5, 0.0),
    ),
    CGNS_PYRA_30: _cgns_pyra_30_nodes(),
    CGNS_PENTA_6: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
    ),
    CGNS_PENTA_15: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.5),
        (0.0, 1.0, 0.5),
        (0.5, 0.0, 1.0),
        (0.5, 0.5, 1.0),
        (0.0, 0.5, 1.0),
    ),
    CGNS_PENTA_18: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.5, 0.0, 0.0),
        (0.5, 0.5, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.5),
        (0.0, 1.0, 0.5),
        (0.5, 0.0, 1.0),
        (0.5, 0.5, 1.0),
        (0.0, 0.5, 1.0),
        (0.5, 0.0, 0.5),
        (0.5, 0.5, 0.5),
        (0.0, 0.5, 0.5),
    ),
    CGNS_PENTA_40: _cgns_penta_40_nodes(),
    CGNS_HEXA_8: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ),
    CGNS_HEXA_20: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.5, 0.0),
        (0.5, 1.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.5),
        (1.0, 1.0, 0.5),
        (0.0, 1.0, 0.5),
        (0.5, 0.0, 1.0),
        (1.0, 0.5, 1.0),
        (0.5, 1.0, 1.0),
        (0.0, 0.5, 1.0),
    ),
    CGNS_HEXA_27: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
        (0.5, 0.0, 0.0),
        (1.0, 0.5, 0.0),
        (0.5, 1.0, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.5),
        (1.0, 1.0, 0.5),
        (0.0, 1.0, 0.5),
        (0.5, 0.0, 1.0),
        (1.0, 0.5, 1.0),
        (0.5, 1.0, 1.0),
        (0.0, 0.5, 1.0),
        (0.5, 0.5, 0.0),
        (0.5, 0.0, 0.5),
        (1.0, 0.5, 0.5),
        (0.5, 1.0, 0.5),
        (0.0, 0.5, 0.5),
        (0.5, 0.5, 1.0),
        (0.5, 0.5, 0.5),
    ),
    CGNS_HEXA_64: _cgns_hexa_64_nodes(),
}


def _cgns_reference_nodes(elem_type: int, /) -> np.ndarray:
    if elem_type not in _CGNS_REFERENCE_NODES:
        raise ValueError(f"Unsupported CGNS element type code {elem_type}.")
    return np.asarray(_CGNS_REFERENCE_NODES[elem_type], dtype=np.float64)


def _match_node_permutation(
    source_nodes: np.ndarray, target_nodes: np.ndarray, /
) -> np.ndarray:
    if source_nodes.shape != target_nodes.shape:
        raise ValueError("Source and target reference node counts disagree.")
    perm: list[int] = []
    for point in target_nodes:
        matches = np.flatnonzero(np.max(np.abs(source_nodes - point), axis=1) <= 2.0e-12)
        if matches.size != 1:
            raise ValueError(
                "Reference node ordering does not match equispaced CGNS nodes."
            )
        perm.append(int(matches[0]))
    return np.asarray(perm, dtype=np.int32)


def _cgns_serendipity_q8(points: Array, /) -> tuple[Array, Array]:
    def basis(pt: Array) -> Array:
        xi = 2.0 * pt[0] - 1.0
        eta = 2.0 * pt[1] - 1.0
        return jnp.asarray(
            [
                0.25 * (1.0 - xi) * (1.0 - eta) * (-xi - eta - 1.0),
                0.25 * (1.0 + xi) * (1.0 - eta) * (xi - eta - 1.0),
                0.25 * (1.0 + xi) * (1.0 + eta) * (xi + eta - 1.0),
                0.25 * (1.0 - xi) * (1.0 + eta) * (-xi + eta - 1.0),
                0.5 * (1.0 - xi * xi) * (1.0 - eta),
                0.5 * (1.0 + xi) * (1.0 - eta * eta),
                0.5 * (1.0 - xi * xi) * (1.0 + eta),
                0.5 * (1.0 - xi) * (1.0 - eta * eta),
            ],
            dtype=jnp.float64,
        )

    pts = jnp.asarray(points, dtype=jnp.float64)
    return jax.vmap(basis)(pts), jax.vmap(jax.jacfwd(basis))(pts)


def _cgns_serendipity_h20(points: Array, /) -> tuple[Array, Array]:
    corners = (
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    )

    def basis(pt: Array) -> Array:
        xi = 2.0 * pt[0] - 1.0
        eta = 2.0 * pt[1] - 1.0
        zeta = 2.0 * pt[2] - 1.0
        vals = [
            0.125
            * (1.0 + cx * xi)
            * (1.0 + cy * eta)
            * (1.0 + cz * zeta)
            * (cx * xi + cy * eta + cz * zeta - 2.0)
            for cx, cy, cz in corners
        ]
        vals.extend(
            [
                0.25 * (1.0 - xi * xi) * (1.0 - eta) * (1.0 - zeta),
                0.25 * (1.0 + xi) * (1.0 - eta * eta) * (1.0 - zeta),
                0.25 * (1.0 - xi * xi) * (1.0 + eta) * (1.0 - zeta),
                0.25 * (1.0 - xi) * (1.0 - eta * eta) * (1.0 - zeta),
                0.25 * (1.0 - xi) * (1.0 - eta) * (1.0 - zeta * zeta),
                0.25 * (1.0 + xi) * (1.0 - eta) * (1.0 - zeta * zeta),
                0.25 * (1.0 + xi) * (1.0 + eta) * (1.0 - zeta * zeta),
                0.25 * (1.0 - xi) * (1.0 + eta) * (1.0 - zeta * zeta),
                0.25 * (1.0 - xi * xi) * (1.0 - eta) * (1.0 + zeta),
                0.25 * (1.0 + xi) * (1.0 - eta * eta) * (1.0 + zeta),
                0.25 * (1.0 - xi * xi) * (1.0 + eta) * (1.0 + zeta),
                0.25 * (1.0 - xi) * (1.0 - eta * eta) * (1.0 + zeta),
            ]
        )
        return jnp.asarray(vals, dtype=jnp.float64)

    pts = jnp.asarray(points, dtype=jnp.float64)
    return jax.vmap(basis)(pts), jax.vmap(jax.jacfwd(basis))(pts)


def _cgns_serendipity_w15(points: Array, /) -> tuple[Array, Array]:
    def basis(pt: Array) -> Array:
        l1 = pt[0]
        l2 = pt[1]
        l0 = 1.0 - l1 - l2
        zeta = 2.0 * pt[2] - 1.0
        bary = (l0, l1, l2)
        vals = [0.5 * li * (1.0 - zeta) * (2.0 * li - 2.0 - zeta) for li in bary]
        vals.extend(0.5 * li * (1.0 + zeta) * (2.0 * li - 2.0 + zeta) for li in bary)
        vals.extend(
            [
                2.0 * l0 * l1 * (1.0 - zeta),
                2.0 * l1 * l2 * (1.0 - zeta),
                2.0 * l2 * l0 * (1.0 - zeta),
                l0 * (1.0 - zeta * zeta),
                l1 * (1.0 - zeta * zeta),
                l2 * (1.0 - zeta * zeta),
                2.0 * l0 * l1 * (1.0 + zeta),
                2.0 * l1 * l2 * (1.0 + zeta),
                2.0 * l2 * l0 * (1.0 + zeta),
            ]
        )
        return jnp.asarray(vals, dtype=jnp.float64)

    pts = jnp.asarray(points, dtype=jnp.float64)
    return jax.vmap(basis)(pts), jax.vmap(jax.jacfwd(basis))(pts)


def _cgns_serendipity_p13(points: Array, /) -> tuple[Array, Array]:
    base_signs = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))

    def basis(pt: Array) -> Array:
        r = 2.0 * pt[0] - 1.0
        s = 2.0 * pt[1] - 1.0
        z = pt[2]
        w = 1.0 - z
        safe_w = jnp.where(w > 1.0e-15, w, 1.0)
        u = jnp.where(w > 1.0e-15, r / safe_w, 0.0)
        v = jnp.where(w > 1.0e-15, s / safe_w, 0.0)
        corners = [
            0.25 * (1.0 + ua * u) * (1.0 + va * v) * w * (w * (ua * u + va * v) - 1.0)
            for ua, va in base_signs
        ]
        apex = z * (2.0 * z - 1.0)
        base_edges = [
            0.5 * (1.0 - u * u) * (1.0 - v) * w * w,
            0.5 * (1.0 + u) * (1.0 - v * v) * w * w,
            0.5 * (1.0 - u * u) * (1.0 + v) * w * w,
            0.5 * (1.0 - u) * (1.0 - v * v) * w * w,
        ]
        lat_edges = [z * w * (1.0 + ua * u) * (1.0 + va * v) for ua, va in base_signs]
        return jnp.asarray([*corners, apex, *base_edges, *lat_edges], dtype=jnp.float64)

    pts = jnp.asarray(points, dtype=jnp.float64)
    return jax.vmap(basis)(pts), jax.vmap(jax.jacfwd(basis))(pts)


@final
class _CgnsEquispacedSimplexTabulator(StrictModule, NonTrainableState):
    order: int = eqx.field(static=True)
    dimension: int = eqx.field(static=True)
    exponents: Array
    multinomial: Array
    coefficients: Array

    def __call__(self, points: Array, /) -> tuple[Array, Array]:
        def eval_single(pt: Array) -> Array:
            bary = jnp.concatenate((1.0 - jnp.sum(pt, keepdims=True), pt))
            modal = self.multinomial * jnp.prod(bary[None, :] ** self.exponents, axis=-1)
            return modal @ self.coefficients

        pts = jnp.asarray(points, dtype=jnp.float64)
        return jax.vmap(eval_single)(pts), jax.vmap(jax.jacfwd(eval_single))(pts)


@final
class _CgnsEquispacedPrismTabulator(StrictModule, NonTrainableState):
    triangle: _CgnsEquispacedSimplexTabulator
    axial_family: ReferenceNodalFamily

    def __call__(self, points: Array, /) -> tuple[Array, Array]:
        pts = jnp.asarray(points, dtype=jnp.float64)
        tri_val, tri_grad = self.triangle(pts[:, :2])
        ax_val, ax_grad = self.axial_family.tabulate(pts[:, 2:3])
        values = (tri_val[:, :, None] * ax_val[:, None, :]).reshape((pts.shape[0], -1))
        gx = (tri_grad[:, :, None, 0] * ax_val[:, None, :]).reshape((pts.shape[0], -1))
        gy = (tri_grad[:, :, None, 1] * ax_val[:, None, :]).reshape((pts.shape[0], -1))
        gz = (tri_val[:, :, None] * ax_grad[:, None, :, 0]).reshape((pts.shape[0], -1))
        return values, jnp.stack((gx, gy, gz), axis=-1)


@final
class _CgnsEquispacedPyramidTabulator(StrictModule, NonTrainableState):
    modal_indices: tuple[tuple[int, int, int], ...] = eqx.field(static=True)
    coefficients: Array

    def __call__(self, points: Array, /) -> tuple[Array, Array]:
        a_exp = jnp.asarray([item[0] for item in self.modal_indices], dtype=jnp.int32)
        b_exp = jnp.asarray([item[1] for item in self.modal_indices], dtype=jnp.int32)
        c_exp = jnp.asarray([item[2] for item in self.modal_indices], dtype=jnp.int32)
        m_exp = jnp.maximum(a_exp, b_exp)

        def eval_single(pt: Array) -> Array:
            z = pt[2]
            w = 1.0 - z
            safe_w = jnp.where(w > 1.0e-15, w, 1.0)
            u = jnp.where(w > 1.0e-15, (pt[0] - 0.5 * z) / safe_w, 0.5)
            v = jnp.where(w > 1.0e-15, (pt[1] - 0.5 * z) / safe_w, 0.5)
            modal = (u**a_exp) * (v**b_exp) * (w**m_exp) * (z**c_exp)
            return modal @ self.coefficients

        pts = jnp.asarray(points, dtype=jnp.float64)
        return jax.vmap(eval_single)(pts), jax.vmap(jax.jacfwd(eval_single))(pts)


def _node_entity_support(
    cell_kind: str, corners: np.ndarray, pt: np.ndarray, /
) -> frozenset[int]:
    tol = 1.0e-9
    if cell_kind in ("triangle", "tetrahedron"):
        bary = np.concatenate(([1.0 - float(np.sum(pt))], pt))
        return frozenset(i for i, v in enumerate(bary) if v > tol)
    if cell_kind == "interval":
        return frozenset(
            i for i, v in enumerate((1.0 - float(pt[0]), float(pt[0]))) if v > tol
        )
    if cell_kind in ("quadrilateral", "hexahedron"):
        return frozenset(
            ci
            for ci, corner in enumerate(corners)
            if all(
                (pt[d] < 1.0 - tol if corner[d] < 0.5 else pt[d] > tol)
                for d in range(corners.shape[1])
            )
        )
    if cell_kind == "prism":
        bary2 = (1.0 - float(pt[0]) - float(pt[1]), float(pt[0]), float(pt[1]))
        tri_sup = [i for i, v in enumerate(bary2) if v > tol]
        z = float(pt[2])
        if z <= tol:
            return frozenset(tri_sup)
        if z >= 1.0 - tol:
            return frozenset(i + 3 for i in tri_sup)
        return frozenset(v for i in tri_sup for v in (i, i + 3))
    z = float(pt[2])
    if z >= 1.0 - tol:
        return frozenset((4,))
    w = 1.0 - z
    u = (float(pt[0]) - 0.5 * z) / w
    v = (float(pt[1]) - 0.5 * z) / w
    weights = ((1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v)
    base_sup = [i for i, val in enumerate(weights) if val > tol]
    return frozenset(base_sup if z <= tol else (*base_sup, 4))


def _entity_dofs_from_nodes(
    cell_kind: str, nodes: np.ndarray, /
) -> tuple[tuple[tuple[int, ...], ...], ...]:
    topology = reference_cell_topology(cell_kind)
    corners = np.asarray(topology.vertices, dtype=np.float64)
    entity_sets = [
        tuple(frozenset(entity) for entity in level) for level in topology.entities
    ]
    buckets: list[list[list[int]]] = [[[] for _ in level] for level in topology.entities]
    for idx, pt in enumerate(nodes):
        support = _node_entity_support(cell_kind, corners, pt)
        dim_idx = next(d for d, level in enumerate(entity_sets) if support in level)
        ent_idx = entity_sets[dim_idx].index(support)
        buckets[dim_idx][ent_idx].append(idx)
    return tuple(tuple(tuple(dofs) for dofs in level) for level in buckets)


@lru_cache(maxsize=32)
def _fallback_serendipity_element(cell_kind: str, /) -> FiniteElementSpec:
    match cell_kind:
        case "quadrilateral":
            nodes = _cgns_reference_nodes(CGNS_QUAD_8)
            tabulator = _cgns_serendipity_q8
            dim = 2
        case "hexahedron":
            nodes = _cgns_reference_nodes(CGNS_HEXA_20)
            tabulator = _cgns_serendipity_h20
            dim = 3
        case "prism":
            nodes = _cgns_reference_nodes(CGNS_PENTA_15)
            tabulator = _cgns_serendipity_w15
            dim = 3
        case "pyramid":
            nodes = _cgns_reference_nodes(CGNS_PYRA_13)
            tabulator = _cgns_serendipity_p13
            dim = 3
        case _:
            raise ValueError(
                f"Serendipity P2 is unsupported for cell kind {cell_kind!r}."
            )
    return FiniteElementSpec(
        "Serendipity",
        cell_kind,
        2,
        nodes,
        _entity_dofs_from_nodes(cell_kind, nodes),
        value_spec=FormValueSpec(FormType(dim, 0, twist="untwisted"), proxy="scalar"),
        tabulator=tabulator,
        tabulator_id=f"phydrax:cgns-serendipity-p2:{cell_kind}",
    )


def _simplex_equispaced(
    dimension: int, order: int, /
) -> tuple[np.ndarray, _CgnsEquispacedSimplexTabulator]:
    tuples: list[tuple[int, ...]] = (
        [(order - i - j, i, j) for j in range(order + 1) for i in range(order + 1 - j)]
        if dimension == 2
        else [
            (order - i - j - k, i, j, k)
            for k in range(order + 1)
            for j in range(order + 1 - k)
            for i in range(order + 1 - j - k)
        ]
    )
    exponents = np.asarray(tuples, dtype=np.int32)
    nodes = exponents[:, 1:].astype(np.float64) / float(order)
    bary = exponents.astype(np.float64) / float(order)
    multinomial = np.asarray(
        [
            factorial(order) / float(np.prod([factorial(int(v)) for v in row]))
            for row in exponents
        ],
        dtype=np.float64,
    )
    modal = multinomial[None, :] * np.prod(
        bary[:, None, :] ** exponents[None, :, :], axis=-1
    )
    coefficients = np.linalg.solve(modal, np.eye(len(tuples), dtype=np.float64))
    return nodes, _CgnsEquispacedSimplexTabulator(
        order=order,
        dimension=dimension,
        exponents=jnp.asarray(exponents),
        multinomial=jnp.asarray(multinomial),
        coefficients=jnp.asarray(coefficients),
    )


@lru_cache(maxsize=64)
def _fallback_equispaced_element(cell_kind: str, order: int, /) -> FiniteElementSpec:
    if cell_kind in ("interval", "quadrilateral", "hexahedron"):
        return ReferenceNodalFamily(
            cell_kind, order, node_set="equispaced"
        ).finite_element()
    if cell_kind == "tetrahedron" and order == 3:
        return cubic_tetrahedron_geometry_element("tetrahedron")
    if cell_kind in ("triangle", "tetrahedron"):
        dim = 2 if cell_kind == "triangle" else 3
        nodes, tab = _simplex_equispaced(dim, order)
        return FiniteElementSpec(
            "EquispacedLagrange",
            cell_kind,
            order,
            nodes,
            _entity_dofs_from_nodes(cell_kind, nodes),
            value_spec=FormValueSpec(FormType(dim, 0, twist="untwisted"), proxy="scalar"),
            tabulator=tab,
            tabulator_id=f"phydrax:cgns-equispaced:{cell_kind}:p{order}",
        )
    if cell_kind == "prism":
        tri_nodes, tri_tab = _simplex_equispaced(2, order)
        axial = ReferenceNodalFamily("interval", order, node_set="equispaced")
        z_nodes = np.asarray(axial.nodes_by_axis[0], dtype=np.float64)
        nodes = np.asarray(
            [(float(p[0]), float(p[1]), float(z)) for p in tri_nodes for z in z_nodes],
            dtype=np.float64,
        )
        return FiniteElementSpec(
            "EquispacedLagrange",
            "prism",
            order,
            nodes,
            _entity_dofs_from_nodes("prism", nodes),
            value_spec=FormValueSpec(FormType(3, 0, twist="untwisted"), proxy="scalar"),
            tabulator=_CgnsEquispacedPrismTabulator(triangle=tri_tab, axial_family=axial),
            tabulator_id=f"phydrax:cgns-equispaced:prism:p{order}",
        )
    if cell_kind == "pyramid":
        nodes = np.asarray(
            [
                _pyramid_ref(i, j, k, order)
                for k in range(order + 1)
                for j in range(order - k + 1)
                for i in range(order - k + 1)
            ],
            dtype=np.float64,
        )
        modal_indices = tuple(
            (a, b, c)
            for a in range(order + 1)
            for b in range(order + 1)
            for c in range(order - max(a, b) + 1)
        )
        modal = np.empty((nodes.shape[0], len(modal_indices)), dtype=np.float64)
        for row_idx, pt in enumerate(nodes):
            z = float(pt[2])
            w = 1.0 - z
            u = 0.5 if w <= 1.0e-15 else (float(pt[0]) - 0.5 * z) / w
            v = 0.5 if w <= 1.0e-15 else (float(pt[1]) - 0.5 * z) / w
            for col_idx, (a, b, c) in enumerate(modal_indices):
                modal[row_idx, col_idx] = (u**a) * (v**b) * (w ** max(a, b)) * (z**c)
        coefficients = np.linalg.solve(modal, np.eye(nodes.shape[0], dtype=np.float64))
        return FiniteElementSpec(
            "EquispacedLagrange",
            "pyramid",
            order,
            nodes,
            _entity_dofs_from_nodes("pyramid", nodes),
            value_spec=FormValueSpec(FormType(3, 0, twist="untwisted"), proxy="scalar"),
            tabulator=_CgnsEquispacedPyramidTabulator(
                modal_indices=modal_indices, coefficients=jnp.asarray(coefficients)
            ),
            tabulator_id=f"phydrax:cgns-equispaced:pyramid:p{order}",
        )
    raise ValueError(
        f"Unsupported equispaced geometry element {cell_kind!r} order {order}."
    )


def _geometry_element(
    cell_kind: str, order: int, /, *, serendipity: bool = False
) -> FiniteElementSpec:
    """Resolve an equispaced Lagrange or serendipity coordinate element."""
    ref_module = import_module("phydrax.discretization.fem._reference")
    if serendipity:
        serendipity_fn = getattr(ref_module, "serendipity_element", None)
        if callable(serendipity_fn):
            element = serendipity_fn(cell_kind, order)
            if isinstance(element, FiniteElementSpec):
                return element
        if order != 2:
            raise ValueError("Only order-2 serendipity elements are supported.")
        return _fallback_serendipity_element(cell_kind)
    if order in (1, 2):
        return lagrange_element(cell_kind, order)
    equi_fn = getattr(ref_module, "equispaced_lagrange_element", None)
    if callable(equi_fn):
        element = equi_fn(cell_kind, order)
        if isinstance(element, FiniteElementSpec):
            return element
    return _fallback_equispaced_element(cell_kind, order)


# ---------------------------------------------------------------------------
# Public StrictModule policy & data records
# ---------------------------------------------------------------------------


@final
class CgnsInteropPolicy(StrictModule, NonTrainableState):
    """Explicit coordinate contract and structural bounds for CGNS/HDF5 I/O."""

    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    allow_lossy: bool = eqx.field(static=True)
    maximum_file_bytes: int = eqx.field(static=True)
    maximum_data_bytes: int = eqx.field(static=True)
    maximum_vertices: int = eqx.field(static=True)
    maximum_cells: int = eqx.field(static=True)
    maximum_objects: int = eqx.field(static=True)
    maximum_datasets: int = eqx.field(static=True)
    maximum_attributes: int = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        coordinate_contract: SpatialCoordinateContract | None = None,
        /,
        *,
        allow_lossy: bool = False,
        maximum_file_bytes: int = 1_000_000_000,
        maximum_data_bytes: int = 4_000_000_000,
        maximum_vertices: int = 20_000_000,
        maximum_cells: int = 50_000_000,
        maximum_objects: int = 8_192,
        maximum_datasets: int = 4_096,
        maximum_attributes: int = 32_768,
    ) -> None:
        contract = (
            SpatialCoordinateContract.si()
            if coordinate_contract is None
            else coordinate_contract
        )
        if not isinstance(contract, SpatialCoordinateContract):
            raise TypeError("coordinate_contract must be SpatialCoordinateContract.")
        if not isinstance(allow_lossy, bool):
            raise TypeError("allow_lossy must be a bool.")
        file_bytes = _positive_int(maximum_file_bytes, "maximum_file_bytes")
        data_bytes = _positive_int(maximum_data_bytes, "maximum_data_bytes")
        vertices = _positive_int(maximum_vertices, "maximum_vertices")
        cells = _positive_int(maximum_cells, "maximum_cells")
        objects = _positive_int(maximum_objects, "maximum_objects")
        datasets = _positive_int(maximum_datasets, "maximum_datasets")
        attributes = _positive_int(maximum_attributes, "maximum_attributes")
        self.coordinate_contract = contract
        self.allow_lossy = allow_lossy
        self.maximum_file_bytes = file_bytes
        self.maximum_data_bytes = data_bytes
        self.maximum_vertices = vertices
        self.maximum_cells = cells
        self.maximum_objects = objects
        self.maximum_datasets = datasets
        self.maximum_attributes = attributes
        self.policy_id = canonical_fingerprint(
            {
                "kind": "cgns-interop-policy",
                "coordinate_contract": contract.spatial_id,
                "allow_lossy": allow_lossy,
                "maximum_file_bytes": file_bytes,
                "maximum_data_bytes": data_bytes,
                "maximum_vertices": vertices,
                "maximum_cells": cells,
                "maximum_objects": objects,
                "maximum_datasets": datasets,
                "maximum_attributes": attributes,
            }
        )

    def resource_limits(self) -> ResourceLimits:
        return ResourceLimits(
            self.maximum_file_bytes,
            64,
            self.maximum_objects + self.maximum_cells + self.maximum_vertices,
            self.maximum_attributes,
            1024,
        )

    def hdf5_limits(self) -> HDF5Limits:
        max_axis = max(self.maximum_vertices * 4, self.maximum_cells * 128, 1_048_576)
        max_elements = max(self.maximum_data_bytes, max_axis)
        return HDF5Limits(
            max_objects=self.maximum_objects,
            max_datasets=self.maximum_datasets,
            max_attributes=self.maximum_attributes,
            max_attribute_bytes=min(self.maximum_data_bytes, 16_777_216),
            max_rank=8,
            max_axis_length=max_axis,
            max_dataset_elements=max_elements,
            max_dataset_bytes=self.maximum_data_bytes,
            max_total_dataset_bytes=self.maximum_data_bytes,
            max_dtype_itemsize=64,
        )


@final
class CgnsBoundaryCondition(StrictModule, NonTrainableState):
    """Typed CGNS BC_t boundary condition bound to one Phydrax MeshPatch."""

    name: str = eqx.field(static=True)
    bc_type: CgnsBCType = eqx.field(static=True)
    grid_location: CgnsGridLocation = eqx.field(static=True)
    patch: MeshPatch
    bc_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        bc_type: CgnsBCType,
        grid_location: CgnsGridLocation,
        patch: MeshPatch,
        /,
    ) -> None:
        name_ = str(name).strip()
        if not name_:
            raise ValueError("CGNS boundary condition name must be non-empty.")
        bc_kind = parse(bc_type, CgnsBCType, "bc_type")
        loc = parse(grid_location, CgnsGridLocation, "grid_location")
        if not isinstance(patch, MeshPatch):
            raise TypeError("patch must be MeshPatch.")
        self.name = name_
        self.bc_type = bc_kind
        self.grid_location = loc
        self.patch = patch
        self.bc_id = canonical_fingerprint(
            {
                "kind": "cgns-boundary-condition",
                "name": name_,
                "bc_type": bc_kind,
                "grid_location": loc,
                "patch": patch.patch_id,
            }
        )


@final
class CgnsPeriodicTransform(StrictModule, NonTrainableState):
    """Rigid periodic transformation from CGNS Periodic_t."""

    rotation_center: tuple[float, float, float] = eqx.field(static=True)
    rotation_angle: tuple[float, float, float] = eqx.field(static=True)
    translation: tuple[float, float, float] = eqx.field(static=True)
    transform_id: str = eqx.field(static=True)

    def __init__(
        self,
        rotation_center: Sequence[float] = (0.0, 0.0, 0.0),
        rotation_angle: Sequence[float] = (0.0, 0.0, 0.0),
        translation: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        center = _vec3(rotation_center, "rotation_center")
        angle = _vec3(rotation_angle, "rotation_angle")
        shift = _vec3(translation, "translation")
        self.rotation_center = center
        self.rotation_angle = angle
        self.translation = shift
        self.transform_id = canonical_fingerprint(
            {
                "kind": "cgns-periodic-transform",
                "rotation_center": list(center),
                "rotation_angle": list(angle),
                "translation": list(shift),
            }
        )


@final
class CgnsOversetLink(StrictModule, NonTrainableState):
    """Chimera/overset receiver-to-donor links and interpolation weights."""

    receiver_ids: Array
    donor_ids: Array
    interpolants: Array
    link_id: str = eqx.field(static=True)

    def __init__(
        self,
        receiver_ids: ArrayLike,
        donor_ids: ArrayLike,
        interpolants: ArrayLike,
        /,
    ) -> None:
        recv = np.asarray(receiver_ids)
        donor = np.asarray(donor_ids)
        weights = np.asarray(interpolants, dtype=np.float64)
        if recv.dtype.kind not in "iu" or donor.dtype.kind not in "iu":
            raise TypeError("Overset receiver_ids and donor_ids must be integer vectors.")
        recv_i64 = recv.astype(np.int64, copy=False)
        donor_i64 = donor.astype(np.int64, copy=False)
        if recv_i64.ndim != 1 or donor_i64.shape != recv_i64.shape or recv_i64.size == 0:
            raise ValueError(
                "Overset receiver_ids and donor_ids must share a non-empty 1D shape."
            )
        if np.any(recv_i64 < 0) or np.any(donor_i64 < 0):
            raise ValueError("Overset entity IDs must be nonnegative.")
        if weights.ndim not in (1, 2) or weights.shape[0] != recv_i64.size:
            raise ValueError("Overset interpolants leading axis must match receiver_ids.")
        if not np.all(np.isfinite(weights)):
            raise ValueError("Overset interpolants must be finite.")
        self.receiver_ids = jnp.asarray(recv_i64)
        self.donor_ids = jnp.asarray(donor_i64)
        self.interpolants = jnp.asarray(weights)
        self.link_id = canonical_fingerprint(
            {
                "kind": "cgns-overset-link",
                "receiver_ids": array_tree_fingerprint(recv_i64),
                "donor_ids": array_tree_fingerprint(donor_i64),
                "interpolants": array_tree_fingerprint(weights),
            }
        )


@final
class CgnsGridConnectivity(StrictModule, NonTrainableState):
    """CGNS GridConnectivity_t record for abutting, periodic, or overset coupling."""

    name: str = eqx.field(static=True)
    donor_zone_name: str = eqx.field(static=True)
    connectivity_kind: CgnsConnectivityKind = eqx.field(static=True)
    grid_location: CgnsGridLocation = eqx.field(static=True)
    point_list: Array
    donor_point_list: Array
    periodic: CgnsPeriodicTransform | None = eqx.field(static=True)
    overset: CgnsOversetLink | None
    connectivity_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        donor_zone_name: str,
        connectivity_kind: CgnsConnectivityKind,
        grid_location: CgnsGridLocation,
        point_list: ArrayLike,
        donor_point_list: ArrayLike,
        /,
        *,
        periodic: CgnsPeriodicTransform | None = None,
        overset: CgnsOversetLink | None = None,
    ) -> None:
        name_ = str(name).strip()
        donor_ = str(donor_zone_name).strip()
        if not name_ or not donor_:
            raise ValueError(
                "GridConnectivity name and donor_zone_name must be non-empty."
            )
        kind = parse(connectivity_kind, CgnsConnectivityKind, "connectivity_kind")
        loc = parse(grid_location, CgnsGridLocation, "grid_location")
        pts = np.asarray(point_list)
        d_pts = np.asarray(donor_point_list)
        if pts.dtype.kind not in "iu" or d_pts.dtype.kind not in "iu":
            raise TypeError("point_list and donor_point_list must be integer vectors.")
        pts_i64 = pts.astype(np.int64, copy=False)
        d_pts_i64 = d_pts.astype(np.int64, copy=False)
        if pts_i64.ndim != 1 or d_pts_i64.shape != pts_i64.shape or pts_i64.size == 0:
            raise ValueError(
                "point_list and donor_point_list must share one non-empty 1D shape."
            )
        if np.any(pts_i64 < 0) or np.any(d_pts_i64 < 0):
            raise ValueError("Connectivity point lists must contain nonnegative IDs.")
        if periodic is not None and not isinstance(periodic, CgnsPeriodicTransform):
            raise TypeError("periodic must be CgnsPeriodicTransform or None.")
        if overset is not None and not isinstance(overset, CgnsOversetLink):
            raise TypeError("overset must be CgnsOversetLink or None.")
        if overset is not None and kind != "Overset":
            raise ValueError(
                "CgnsOversetLink is valid only when connectivity_kind == 'Overset'."
            )
        self.name = name_
        self.donor_zone_name = donor_
        self.connectivity_kind = kind
        self.grid_location = loc
        self.point_list = jnp.asarray(pts_i64)
        self.donor_point_list = jnp.asarray(d_pts_i64)
        self.periodic = periodic
        self.overset = overset
        self.connectivity_id = canonical_fingerprint(
            {
                "kind": "cgns-grid-connectivity",
                "name": name_,
                "donor_zone_name": donor_,
                "connectivity_kind": kind,
                "grid_location": loc,
                "point_list": array_tree_fingerprint(pts_i64),
                "donor_point_list": array_tree_fingerprint(d_pts_i64),
                "periodic": None if periodic is None else periodic.transform_id,
                "overset": None if overset is None else overset.link_id,
            }
        )


@final
class CgnsZoneData(StrictModule, NonTrainableState):
    """One unstructured CGNS zone with mesh, geometry, fields, BCs, and interfaces."""

    name: str = eqx.field(static=True)
    mesh: CellMesh
    geometry: CellGeometrySpec | None
    attributes: tuple[MeshAttribute, ...]
    zones: tuple[MeshZone, ...]
    labels: tuple[MeshLabel, ...]
    patches: tuple[MeshPatch, ...]
    boundary_conditions: tuple[CgnsBoundaryCondition, ...]
    connectivities: tuple[CgnsGridConnectivity, ...]
    zone_data_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        mesh: CellMesh,
        /,
        *,
        geometry: CellGeometrySpec | None = None,
        attributes: Sequence[MeshAttribute] = (),
        zones: Sequence[MeshZone] = (),
        labels: Sequence[MeshLabel] = (),
        patches: Sequence[MeshPatch] = (),
        boundary_conditions: Sequence[CgnsBoundaryCondition] = (),
        connectivities: Sequence[CgnsGridConnectivity] = (),
    ) -> None:
        name_ = str(name).strip()
        if not name_:
            raise ValueError("CGNS zone name must be non-empty.")
        if not isinstance(mesh, CellMesh):
            raise TypeError("mesh must be CellMesh.")
        if geometry is not None and not isinstance(geometry, CellGeometrySpec):
            raise TypeError("geometry must be CellGeometrySpec or None.")
        attrs = tuple(attributes)
        zones_ = validate_mesh_zones(tuple(zones))
        labels_ = validate_mesh_labels(tuple(labels))
        patches_ = tuple(patches)
        bcs = tuple(boundary_conditions)
        conns = tuple(connectivities)
        if not all(isinstance(item, MeshAttribute) for item in attrs):
            raise TypeError("attributes must contain MeshAttribute values.")
        if not all(isinstance(item, MeshPatch) for item in patches_):
            raise TypeError("patches must contain MeshPatch values.")
        if not all(isinstance(item, CgnsBoundaryCondition) for item in bcs):
            raise TypeError(
                "boundary_conditions must contain CgnsBoundaryCondition values."
            )
        if not all(isinstance(item, CgnsGridConnectivity) for item in conns):
            raise TypeError("connectivities must contain CgnsGridConnectivity values.")
        self.name = name_
        self.mesh = mesh
        self.geometry = geometry
        self.attributes = attrs
        self.zones = zones_
        self.labels = labels_
        self.patches = patches_
        self.boundary_conditions = bcs
        self.connectivities = conns
        self.zone_data_id = canonical_fingerprint(
            {
                "kind": "cgns-zone-data",
                "name": name_,
                "mesh": mesh.mesh_id,
                "geometry": None if geometry is None else geometry.geometry_layout_id,
                "attributes": [item.attribute_id for item in attrs],
                "zones": [item.zone_id for item in zones_],
                "labels": [item.label_id for item in labels_],
                "patches": [item.patch_id for item in patches_],
                "boundary_conditions": [item.bc_id for item in bcs],
                "connectivities": [item.connectivity_id for item in conns],
            }
        )


@final
class CgnsImportResult(StrictModule, NonTrainableState):
    """Decoded multi-zone CGNS/HDF5 archive with coordinate contract and report."""

    base_name: str = eqx.field(static=True)
    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    zones: tuple[CgnsZoneData, ...]
    report: AdapterReport = eqx.field(static=True)
    source_id: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        base_name: str,
        coordinate_contract: SpatialCoordinateContract,
        zones: Sequence[CgnsZoneData],
        report: AdapterReport,
        source_id: str,
        /,
    ) -> None:
        base_ = str(base_name).strip()
        source_ = str(source_id).strip()
        if not base_ or not source_:
            raise ValueError("base_name and source_id must be non-empty.")
        if not isinstance(coordinate_contract, SpatialCoordinateContract):
            raise TypeError("coordinate_contract must be SpatialCoordinateContract.")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be AdapterReport.")
        zones_ = tuple(zones)
        if not zones_ or not all(isinstance(item, CgnsZoneData) for item in zones_):
            raise ValueError("CgnsImportResult requires at least one CgnsZoneData.")
        self.base_name = base_
        self.coordinate_contract = coordinate_contract
        self.zones = zones_
        self.report = report
        self.source_id = source_
        self.result_id = canonical_fingerprint(
            {
                "kind": "cgns-import-result",
                "base_name": base_,
                "coordinate_contract": coordinate_contract.spatial_id,
                "zones": [item.zone_data_id for item in zones_],
                "report": report.report_id,
                "source_id": source_,
            }
        )


@final
class CgnsExportResult(StrictModule, NonTrainableState):
    """Durable publication receipt and report of one CGNS/HDF5 export."""

    path: Path = eqx.field(static=True)
    base_name: str = eqx.field(static=True)
    zone_count: int = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: Path,
        base_name: str,
        zone_count: int,
        report: AdapterReport,
        /,
    ) -> None:
        if not isinstance(path, Path):
            raise TypeError("path must be Path.")
        base_ = str(base_name).strip()
        if not base_:
            raise ValueError("base_name must be non-empty.")
        count = _positive_int(zone_count, "zone_count")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be AdapterReport.")
        self.path = path
        self.base_name = base_
        self.zone_count = count
        self.report = report
        self.result_id = canonical_fingerprint(
            {
                "kind": "cgns-export-result",
                "path": str(path),
                "base_name": base_,
                "zone_count": count,
                "report": report.report_id,
            }
        )


# ---------------------------------------------------------------------------
# CGNS/HDF5 low-level node, report, and scope helpers
# ---------------------------------------------------------------------------


def _write_cgns_node(
    parent: h5py.Group | h5py.File,
    name: str,
    label: str,
    cgns_type: str,
    /,
    *,
    data: np.ndarray | None = None,
) -> h5py.Group:
    group = parent.create_group(name)
    group.attrs["name"] = np.bytes_(name.encode("ascii"))
    group.attrs["label"] = np.bytes_(label.encode("ascii"))
    group.attrs["type"] = np.bytes_(cgns_type.encode("ascii"))
    group.attrs["flags"] = np.asarray([1], dtype=np.int32)
    if data is not None:
        group.create_dataset(_CGNS_DATA_DATASET, data=data)
    return group


def _write_cgns_string_node(
    parent: h5py.Group, name: str, label: str, text: str, /
) -> h5py.Group:
    return _write_cgns_node(
        parent, name, label, "C1", data=np.frombuffer(text.encode("ascii"), dtype=np.int8)
    )


def _decode_ascii_value(value: object, /) -> str:
    arr = np.asarray(value)
    if arr.dtype.kind in ("i", "u"):
        return (
            arr.astype(np.uint8)
            .tobytes()
            .decode("ascii", errors="strict")
            .rstrip("\x00")
            .strip()
        )
    if arr.size == 1:
        scalar = arr.reshape(()).item()
        if isinstance(scalar, bytes):
            return scalar.decode("ascii", errors="strict").rstrip("\x00").strip()
        if isinstance(scalar, str):
            return scalar.rstrip("\x00").strip()
    raise ResourceReadError("malformed", "Expected CGNS ASCII string data.")


def _cgns_label(group: h5py.Group, /) -> str:
    return "" if "label" not in group.attrs else _decode_ascii_value(group.attrs["label"])


def _cgns_name(group: h5py.Group, fallback: str, /) -> str:
    if "name" not in group.attrs:
        return fallback
    return _decode_ascii_value(group.attrs["name"]) or fallback


def _cgns_data(group: h5py.Group, /) -> np.ndarray:
    if _CGNS_DATA_DATASET not in group:
        raise ResourceReadError(
            "malformed", f"CGNS node {group.name!r} lacks required ' data' dataset."
        )
    item = group[_CGNS_DATA_DATASET]
    if not isinstance(item, h5py.Dataset):
        raise ResourceReadError(
            "malformed", f"CGNS node {group.name!r} ' data' is not a dataset."
        )
    return np.asarray(item[()])


def _cgns_string_data(group: h5py.Group, /) -> str:
    return _decode_ascii_value(_cgns_data(group))


def _cgns_children_with_label(
    parent: h5py.Group | h5py.File, label: str, /
) -> list[tuple[str, h5py.Group]]:
    found: list[tuple[str, h5py.Group]] = []
    for key in sorted(parent.keys()):
        if key == _CGNS_DATA_DATASET:
            continue
        item = parent[key]
        if isinstance(item, h5py.Group) and _cgns_label(item) == label:
            found.append((_cgns_name(item, key), item))
    return found


def _cgns_child_by_label(parent: h5py.Group, label: str, /) -> h5py.Group | None:
    matches = _cgns_children_with_label(parent, label)
    return None if not matches else matches[0][1]


def _cgns_dtype_code(dtype: np.dtype[Any], /) -> str:
    if dtype == np.dtype(np.int32):
        return "I4"
    if dtype == np.dtype(np.int64):
        return "I8"
    if dtype == np.dtype(np.float32):
        return "R4"
    if dtype == np.dtype(np.float64):
        return "R8"
    return "R8" if dtype.kind == "f" else "I8"


def _loss(
    path: str,
    direction: _AdapterDirection,
    rationale: str,
    /,
    *,
    category: _AdapterLossCategory = "dropped",
    changes_interpretation: bool = True,
) -> AdapterLoss:
    return AdapterLoss(
        path,
        direction,
        category,
        rationale,
        changes_interpretation=changes_interpretation,
    )


def _build_report(
    source_format: str,
    target_format: str,
    source_id: str,
    target_id: str,
    losses: Sequence[AdapterLoss],
    policy: CgnsInteropPolicy,
    /,
    *,
    preserved: Sequence[str] = (),
    assumptions: Sequence[str] = (),
) -> AdapterReport:
    changing = tuple(item for item in losses if item.changes_interpretation)
    if changing and not policy.allow_lossy:
        raise ValueError(
            "CGNS interchange requires allow_lossy=True for interpretation-changing losses: "
            + ", ".join(item.path for item in changing)
            + "."
        )
    waivers = tuple(
        AdapterWaiver(item, "Explicit CgnsInteropPolicy.allow_lossy") for item in changing
    )
    return AdapterReport(
        AdapterStatus.DECLARED_LOSS if losses else AdapterStatus.LOSSLESS,
        source_format,
        target_format,
        source_id=source_id,
        target_id=target_id,
        coordinate_mapping=("identity",),
        preserved_fields=tuple(dict.fromkeys(preserved)),
        assumptions=tuple(dict.fromkeys(assumptions)),
        losses=tuple(losses),
        waivers=waivers,
        capabilities=tuple(
            AdapterCapability(name)
            for name in (
                "multi_zone",
                "cell_connectivity",
                "high_order_geometry",
                "polyhedral_ngon_nface",
                "boundary_conditions",
                "periodic_connectivity",
                "overset_connectivity",
                "flow_solutions",
                "dimensional_units",
            )
        ),
    )


def _mesh_scope(
    mesh: CellMesh, dimension: int, entity_ids: np.ndarray, kind: str = "mesh", /
) -> MeshingScope:
    entities = mesh.entity_set(dimension)
    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind(kind),
        dimension,
        entities.entity_set_id,
        entity_ids,
    )


def _validate_mesh_scope(scope: MeshingScope, mesh: CellMesh, /) -> None:
    if scope.source_id != mesh.mesh_id or scope.source_revision != mesh.numeric_version:
        raise ValueError("CGNS scope belongs to a different mesh or revision.")
    entities = mesh.entity_set(scope.entity_dimension)
    if scope.entity_set_id != entities.entity_set_id:
        raise ValueError("CGNS scope does not match the mesh entity set.")


def _facet_vertices_for_mesh(
    mesh: CellMesh, /
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    dim = mesh.topological_dimension
    if dim < 2:
        v_ids = np.asarray(mesh.entity_set(0).entity_ids, dtype=np.int64)
        return v_ids, [(int(i),) for i in range(v_ids.size)]
    facet_ids = np.asarray(mesh.entity_set(dim - 1).entity_ids, dtype=np.int64)
    conn = mesh.connectivity
    if isinstance(conn, PolyhedralConnectivity):
        f_off = np.asarray(conn.face_vertex_offsets, dtype=np.int64)
        f_val = np.asarray(conn.face_vertex_values, dtype=np.int64)
        return facet_ids, [
            tuple(int(v) for v in f_val[int(f_off[i]) : int(f_off[i + 1])].tolist())
            for i in range(conn.face_count)
        ]
    if hasattr(conn, "faces"):
        return facet_ids, [
            tuple(int(v) for v in row.tolist())
            for row in np.asarray(conn.faces, dtype=np.int64)
        ]
    if hasattr(conn, "edges") and dim == 2:
        return facet_ids, [
            tuple(int(v) for v in row.tolist())
            for row in np.asarray(conn.edges, dtype=np.int64)
        ]
    entity_rows: list[list[int]] = [[i] for i in range(mesh.entity_set(0).count)]
    for deg in range(1, dim):
        inc = mesh.topology.incidences[deg - 1]
        valid = np.asarray(inc.relation.valid, dtype=np.bool_)
        src = np.asarray(inc.relation.source_indices, dtype=np.int64)[valid]
        tgt = np.asarray(inc.relation.target_indices, dtype=np.int64)[valid]
        next_rows: list[set[int]] = [set() for _ in range(mesh.entity_set(deg).count)]
        for s_i, t_i in zip(src.tolist(), tgt.tolist(), strict=True):
            next_rows[int(t_i)].update(entity_rows[int(s_i)])
        entity_rows = [sorted(item) for item in next_rows]
    return facet_ids, [tuple(row) for row in entity_rows]


# ---------------------------------------------------------------------------
# Writer implementation
# ---------------------------------------------------------------------------


def _select_cgns_type(cell_kind: str, element: FiniteElementSpec, /) -> int:
    family = _family_kind(cell_kind)
    order = element.degree
    dof_count = element.local_dof_count
    if order == 2:
        ser_key = (family, 2, True)
        if ser_key in _KIND_SPEC_TO_CGNS:
            code = _KIND_SPEC_TO_CGNS[ser_key]
            if _CGNS_ELEMENT_META[code][4] == dof_count:
                return code
    key = (family, order, False)
    if key in _KIND_SPEC_TO_CGNS:
        code = _KIND_SPEC_TO_CGNS[key]
        if _CGNS_ELEMENT_META[code][4] == dof_count:
            return code
    raise ValueError(
        f"No CGNS ElementType_t matches cell_kind={cell_kind!r}, degree={order}, dofs={dof_count}."
    )


def _write_polyhedral_sections(
    zone_group: h5py.Group, mesh: CellMesh, /
) -> tuple[list[dict[str, Any]], dict[int, int], dict[int, int], int]:
    if not isinstance(mesh.connectivity, PolyhedralConnectivity):
        raise ValueError("Polyhedral CGNS zone requires PolyhedralConnectivity.")
    conn = mesh.connectivity
    f_off = np.asarray(conn.face_vertex_offsets, dtype=np.int64)
    f_val = np.asarray(conn.face_vertex_values, dtype=np.int64) + 1
    face_start = 1
    face_end = conn.face_count
    ngon_grp = _write_cgns_node(
        zone_group,
        "NGON_Faces",
        "Elements_t",
        "I4",
        data=np.asarray([CGNS_NGON_N, 0], dtype=np.int32),
    )
    _write_cgns_node(
        ngon_grp,
        "ElementRange",
        "IndexRange_t",
        "I8",
        data=np.asarray([face_start, face_end], dtype=np.int64),
    )
    _write_cgns_node(ngon_grp, "ElementStartOffset", "DataArray_t", "I8", data=f_off)
    _write_cgns_node(ngon_grp, "ElementConnectivity", "DataArray_t", "I8", data=f_val)
    face_gid_to_cgns_id = {
        int(fgid): face_start + row_idx
        for row_idx, fgid in enumerate(
            np.asarray(conn.face_global_ids, dtype=np.int64).tolist()
        )
    }
    c_off = np.asarray(conn.cell_face_offsets, dtype=np.int64)
    c_faces = np.asarray(conn.cell_face_values, dtype=np.int64) + face_start
    c_signs = np.asarray(conn.cell_face_sign_values, dtype=np.float64)
    signed_faces = np.where(c_signs < 0.0, -c_faces, c_faces).astype(np.int64)
    cell_start = face_end + 1
    cell_end = cell_start + conn.cell_count - 1
    nface_grp = _write_cgns_node(
        zone_group,
        "NFACE_Cells",
        "Elements_t",
        "I4",
        data=np.asarray([CGNS_NFACE_N, 0], dtype=np.int32),
    )
    _write_cgns_node(
        nface_grp,
        "ElementRange",
        "IndexRange_t",
        "I8",
        data=np.asarray([cell_start, cell_end], dtype=np.int64),
    )
    _write_cgns_node(nface_grp, "ElementStartOffset", "DataArray_t", "I8", data=c_off)
    _write_cgns_node(
        nface_grp, "ElementConnectivity", "DataArray_t", "I8", data=signed_faces
    )
    vertex_nodes_map = {i: i for i in range(mesh.coordinates.shape[0])}
    block_meta = [
        {
            "name": block.name,
            "cell_kind": block.cell_kind,
            "count": block.cell_count,
            "arity": block.arity,
            "order": 1,
            "serendipity": False,
        }
        for block in mesh.blocks
    ]
    return block_meta, face_gid_to_cgns_id, vertex_nodes_map, cell_end + 1


def _write_standard_sections(
    zone_group: h5py.Group,
    mesh: CellMesh,
    elements: Sequence[object],
    routes: Sequence[Array],
    /,
) -> tuple[list[dict[str, Any]], dict[int, int], int]:
    next_eid = 1
    block_meta: list[dict[str, Any]] = []
    vertex_nodes_map: dict[int, int] = {}
    for b_idx, (block, element, route) in enumerate(
        zip(mesh.blocks, elements, routes, strict=True)
    ):
        if not isinstance(element, FiniteElementSpec):
            raise TypeError(
                "Standard CGNS export requires FiniteElementSpec coordinate elements."
            )
        cgns_code = _select_cgns_type(block.cell_kind, element)
        cgns_ref = _cgns_reference_nodes(cgns_code)
        elem_ref = np.asarray(element.reference_nodes, dtype=np.float64)
        perm = _match_node_permutation(cgns_ref, elem_ref)
        route_arr = np.asarray(route, dtype=np.int64)
        cgns_conn = (route_arr[:, np.argsort(perm)] + 1).reshape(-1)
        start_id = next_eid
        end_id = start_id + block.cell_count - 1
        sec_grp = _write_cgns_node(
            zone_group,
            f"Elements_{b_idx}_{_KIND_TO_CGNS_NAME[cgns_code]}",
            "Elements_t",
            "I4",
            data=np.asarray([cgns_code, 0], dtype=np.int32),
        )
        _write_cgns_node(
            sec_grp,
            "ElementRange",
            "IndexRange_t",
            "I8",
            data=np.asarray([start_id, end_id], dtype=np.int64),
        )
        _write_cgns_node(
            sec_grp, "ElementConnectivity", "DataArray_t", "I8", data=cgns_conn
        )
        next_eid = end_id + 1
        ref_corners = np.asarray(
            reference_cell_topology(block.cell_kind).vertices, dtype=np.float64
        )
        corner_in_elem = np.asarray(
            [
                int(np.flatnonzero(np.max(np.abs(elem_ref - pt), axis=1) <= 2.0e-12)[0])
                for pt in ref_corners
            ],
            dtype=np.int64,
        )
        corner_geo = route_arr[:, corner_in_elem]
        for mv, gv in zip(
            np.asarray(block.vertices, dtype=np.int64).reshape(-1).tolist(),
            corner_geo.reshape(-1).tolist(),
            strict=True,
        ):
            vertex_nodes_map[int(mv)] = int(gv)
        block_meta.append(
            {
                "name": block.name,
                "cell_kind": block.cell_kind,
                "count": block.cell_count,
                "arity": block.arity,
                "order": element.degree,
                "serendipity": _CGNS_ELEMENT_META[cgns_code][2],
            }
        )
    return block_meta, vertex_nodes_map, next_eid


def _write_zone_elements(
    zone_group: h5py.Group, zone: CgnsZoneData, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], dict[int, int], int]:
    mesh = zone.mesh
    effective_geo = (
        CellGeometrySpec.affine(mesh) if zone.geometry is None else zone.geometry
    )
    elements, routes, geo_coords = effective_geo.resolve(mesh)
    points = np.asarray(geo_coords, dtype=np.float64)
    if any(block.cell_kind == "polyhedron" for block in mesh.blocks):
        block_meta, face_gid_to_cgns_id, vertex_nodes_map, next_eid = (
            _write_polyhedral_sections(zone_group, mesh)
        )
    else:
        block_meta, vertex_nodes_map, next_eid = _write_standard_sections(
            zone_group, mesh, elements, routes
        )
        face_gid_to_cgns_id = {}
    vpi = np.full((mesh.coordinates.shape[0],), -1, dtype=np.int64)
    for mv, gv in vertex_nodes_map.items():
        vpi[mv] = gv
    missing = np.flatnonzero(vpi < 0)
    if missing.size:
        vpi[missing] = missing
    cell_global_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    )
    return points, vpi, cell_global_ids, block_meta, face_gid_to_cgns_id, next_eid


def _write_boundary_face_sections(
    zone_group: h5py.Group,
    mesh: CellMesh,
    vpi: np.ndarray,
    need_bndry_faces: set[int],
    face_gid_to_cgns_id: dict[int, int],
    next_eid: int,
    /,
) -> int:
    dim = mesh.topological_dimension
    facet_ids, facet_loops = _facet_vertices_for_mesh(mesh)
    facet_row_by_gid = {int(gid): row for row, gid in enumerate(facet_ids.tolist())}
    grouped: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    for fgid in sorted(need_bndry_faces):
        verts = tuple(int(vpi[v]) + 1 for v in facet_loops[facet_row_by_gid[fgid]])
        if dim == 2 and len(verts) == 2:
            code = CGNS_BAR_2
        elif dim == 3 and len(verts) == 3:
            code = CGNS_TRI_3
        elif dim == 3 and len(verts) == 4:
            code = CGNS_QUAD_4
        else:
            code = CGNS_NGON_N
        grouped.setdefault(code, []).append((fgid, verts))
    for sec_i, (code, entries) in enumerate(sorted(grouped.items())):
        start_id = next_eid
        end_id = start_id + len(entries) - 1
        sec_grp = _write_cgns_node(
            zone_group,
            f"BoundaryElements_{sec_i}",
            "Elements_t",
            "I4",
            data=np.asarray([code, 0], dtype=np.int32),
        )
        _write_cgns_node(
            sec_grp,
            "ElementRange",
            "IndexRange_t",
            "I8",
            data=np.asarray([start_id, end_id], dtype=np.int64),
        )
        if code == CGNS_NGON_N:
            offs = np.zeros((len(entries) + 1,), dtype=np.int64)
            flat: list[int] = []
            for idx, (_, loop) in enumerate(entries):
                flat.extend(loop)
                offs[idx + 1] = len(flat)
            _write_cgns_node(
                sec_grp, "ElementStartOffset", "DataArray_t", "I8", data=offs
            )
            _write_cgns_node(
                sec_grp,
                "ElementConnectivity",
                "DataArray_t",
                "I8",
                data=np.asarray(flat, dtype=np.int64),
            )
        else:
            _write_cgns_node(
                sec_grp,
                "ElementConnectivity",
                "DataArray_t",
                "I8",
                data=np.asarray([v for _, loop in entries for v in loop], dtype=np.int64),
            )
        for offset_i, (fgid, _) in enumerate(entries):
            face_gid_to_cgns_id[fgid] = start_id + offset_i
        next_eid = end_id + 1
    return next_eid


def _write_boundary_elements_and_bcs(
    zone_group: h5py.Group,
    zone: CgnsZoneData,
    vpi: np.ndarray,
    face_gid_to_cgns_id: dict[int, int],
    next_eid: int,
    /,
) -> int:
    if not zone.boundary_conditions:
        return next_eid
    mesh = zone.mesh
    need_bndry_faces: set[int] = set()
    for bc in zone.boundary_conditions:
        _validate_mesh_scope(bc.patch.scope, mesh)
        if bc.grid_location == "FaceCenter" and not face_gid_to_cgns_id:
            need_bndry_faces.update(
                int(eid)
                for eid in np.asarray(bc.patch.scope.entity_ids, dtype=np.int64).tolist()
            )
    if need_bndry_faces:
        next_eid = _write_boundary_face_sections(
            zone_group, mesh, vpi, need_bndry_faces, face_gid_to_cgns_id, next_eid
        )
    v_gid_to_cgns = {
        int(gid): int(vpi[row]) + 1
        for row, gid in enumerate(
            np.asarray(mesh.vertex_global_ids, dtype=np.int64).tolist()
        )
    }
    zbc_grp = _write_cgns_node(zone_group, "ZoneBC", "ZoneBC_t", "MT")
    for bc in zone.boundary_conditions:
        bc_grp = _write_cgns_string_node(zbc_grp, bc.name, "BC_t", bc.bc_type)
        _write_cgns_string_node(
            bc_grp, "GridLocation", "GridLocation_t", bc.grid_location
        )
        scope_ids = np.asarray(bc.patch.scope.entity_ids, dtype=np.int64)
        if bc.grid_location == "FaceCenter":
            cgns_ids = np.asarray(
                [face_gid_to_cgns_id[int(eid)] for eid in scope_ids.tolist()],
                dtype=np.int64,
            )
        elif bc.grid_location == "Vertex":
            cgns_ids = np.asarray(
                [v_gid_to_cgns[int(eid)] for eid in scope_ids.tolist()], dtype=np.int64
            )
        else:
            cgns_ids = scope_ids + 1
        _write_cgns_node(
            bc_grp, "PointList", "IndexArray_t", "I8", data=cgns_ids.reshape((1, -1))
        )
    return next_eid


def _write_zone_connectivities(zone_group: h5py.Group, zone: CgnsZoneData, /) -> None:
    if not zone.connectivities:
        return
    zgc_grp = _write_cgns_node(
        zone_group, "ZoneGridConnectivity", "ZoneGridConnectivity_t", "MT"
    )
    for conn in zone.connectivities:
        gc_grp = _write_cgns_string_node(
            zgc_grp, conn.name, "GridConnectivity_t", conn.donor_zone_name
        )
        _write_cgns_string_node(
            gc_grp,
            "GridConnectivityType",
            "GridConnectivityType_t",
            conn.connectivity_kind,
        )
        _write_cgns_string_node(
            gc_grp, "GridLocation", "GridLocation_t", conn.grid_location
        )
        pts = np.asarray(conn.point_list, dtype=np.int64) + 1
        d_pts = np.asarray(conn.donor_point_list, dtype=np.int64) + 1
        _write_cgns_node(
            gc_grp, "PointList", "IndexArray_t", "I8", data=pts.reshape((1, -1))
        )
        _write_cgns_node(
            gc_grp, "PointListDonor", "IndexArray_t", "I8", data=d_pts.reshape((1, -1))
        )
        if conn.periodic is not None:
            prop_grp = _write_cgns_node(
                gc_grp, "GridConnectivityProperty", "GridConnectivityProperty_t", "MT"
            )
            per_grp = _write_cgns_node(prop_grp, "Periodic", "Periodic_t", "MT")
            for field_name, vec in (
                ("RotationCenter", conn.periodic.rotation_center),
                ("RotationAngle", conn.periodic.rotation_angle),
                ("Translation", conn.periodic.translation),
            ):
                _write_cgns_node(
                    per_grp,
                    field_name,
                    "DataArray_t",
                    "R8",
                    data=np.asarray(vec, dtype=np.float64),
                )
        if conn.overset is not None:
            _write_cgns_node(
                gc_grp,
                "InterpolantsDonor",
                "DataArray_t",
                "R8",
                data=np.asarray(conn.overset.interpolants, dtype=np.float64),
            )


def _write_flow_solution_nodes(
    zone_group: h5py.Group,
    zone: CgnsZoneData,
    n_points: int,
    vpi: np.ndarray,
    cell_global_ids: np.ndarray,
    /,
) -> tuple[
    list[dict[str, Any]],
    list[tuple[str, np.ndarray, str, np.ndarray]],
    list[str],
]:
    mesh = zone.mesh
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    vertex_fields: list[tuple[str, np.ndarray]] = []
    cell_fields: list[tuple[str, np.ndarray]] = []
    extra_attr_data: list[tuple[str, np.ndarray, str, np.ndarray]] = []
    attr_meta: list[dict[str, Any]] = []
    preserved: list[str] = []

    for idx, attr in enumerate(zone.attributes):
        _validate_mesh_scope(attr.scope, mesh)
        scope_ids = np.asarray(attr.scope.entity_ids, dtype=np.int64)
        vals = np.asarray(attr.values)
        meta: dict[str, Any] = {
            "name": attr.name,
            "role": attr.role.value,
            "unit": None if attr.unit is None else attr.unit.to_dict(),
            "entity_dimension": attr.scope.entity_dimension,
            "entity_kind": attr.scope.entity_kind.value,
        }
        if (
            attr.scope.entity_dimension == 0
            and attr.scope.entity_kind is MeshingEntityKind.MESH
            and scope_ids.size == vertex_ids.size
            and n_points == vertex_ids.size
        ):
            pos = {int(eid): row for row, eid in enumerate(scope_ids.tolist())}
            ordered = np.empty((n_points, *vals.shape[1:]), dtype=vals.dtype)
            for v_row, vid in enumerate(vertex_ids.tolist()):
                ordered[int(vpi[v_row])] = vals[pos[int(vid)]]
            vertex_fields.append((attr.name, ordered))
            meta["storage"] = "FlowSolution_Vertex"
        elif (
            attr.scope.entity_dimension == mesh.topological_dimension
            and attr.scope.entity_kind is MeshingEntityKind.MESH
            and scope_ids.size == cell_global_ids.size
        ):
            pos = {int(eid): row for row, eid in enumerate(scope_ids.tolist())}
            ordered = np.empty((cell_global_ids.size, *vals.shape[1:]), dtype=vals.dtype)
            for c_row, cid in enumerate(cell_global_ids.tolist()):
                ordered[c_row] = vals[pos[int(cid)]]
            cell_fields.append((attr.name, ordered))
            meta["storage"] = "FlowSolution_CellCenter"
        else:
            val_key = f"attr_{idx}_values"
            id_key = f"attr_{idx}_ids"
            extra_attr_data.append((val_key, vals, id_key, scope_ids))
            meta["storage"] = "UserDefinedData"
            meta["values_key"] = val_key
            meta["ids_key"] = id_key
        attr_meta.append(meta)
        preserved.append(attr.name)

    for sol_name, loc, fields in (
        ("FlowSolution_Vertex", "Vertex", vertex_fields),
        ("FlowSolution_CellCenter", "CellCenter", cell_fields),
    ):
        if fields:
            sol_grp = _write_cgns_node(zone_group, sol_name, "FlowSolution_t", "MT")
            _write_cgns_string_node(sol_grp, "GridLocation", "GridLocation_t", loc)
            for name, arr in fields:
                _write_cgns_node(
                    sol_grp, name, "DataArray_t", _cgns_dtype_code(arr.dtype), data=arr
                )
    return attr_meta, extra_attr_data, preserved


def _write_zone_organization_userdata(
    ud_grp: h5py.Group,
    zone: CgnsZoneData,
    losses: list[AdapterLoss],
    /,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    mesh = zone.mesh
    zones_meta: list[dict[str, Any]] = []
    for idx, mzone in enumerate(zone.zones):
        _validate_mesh_scope(mzone.scope, mesh)
        id_key = f"zone_{idx}_ids"
        _write_cgns_node(
            ud_grp,
            id_key,
            "DataArray_t",
            "I8",
            data=np.asarray(mzone.scope.entity_ids, dtype=np.int64),
        )
        zones_meta.append(
            {
                "name": mzone.name,
                "role": mzone.role.value,
                "entity_dimension": mzone.scope.entity_dimension,
                "entity_kind": mzone.scope.entity_kind.value,
                "material_id": mzone.material_id,
                "region_role": None
                if mzone.region_role is None
                else mzone.region_role.value,
                "ids_key": id_key,
            }
        )
    labels_meta: list[dict[str, Any]] = []
    for idx, label in enumerate(zone.labels):
        _validate_mesh_scope(label.scope, mesh)
        id_key = f"label_{idx}_ids"
        _write_cgns_node(
            ud_grp,
            id_key,
            "DataArray_t",
            "I8",
            data=np.asarray(label.scope.entity_ids, dtype=np.int64),
        )
        labels_meta.append(
            {
                "name": label.name,
                "entity_dimension": label.scope.entity_dimension,
                "entity_kind": label.scope.entity_kind.value,
                "ids_key": id_key,
            }
        )
    patches_meta: list[dict[str, Any]] = []
    for idx, patch in enumerate(zone.patches):
        _validate_mesh_scope(patch.scope, mesh)
        if (
            patch.source_adjacent_region_ids is not None
            or patch.source_adjacent_region_occurrence_paths is not None
        ):
            losses.append(
                _loss(
                    f"zones.{zone.name}.patches.{patch.name}.source_adjacent_regions",
                    "export",
                    "CGNS metadata does not encode CAD source-region occurrence paths.",
                )
            )
        id_key = f"patch_{idx}_ids"
        _write_cgns_node(
            ud_grp,
            id_key,
            "DataArray_t",
            "I8",
            data=np.asarray(patch.scope.entity_ids, dtype=np.int64),
        )
        patches_meta.append(
            {
                "name": patch.name,
                "entity_dimension": patch.scope.entity_dimension,
                "entity_kind": patch.scope.entity_kind.value,
                "connected": patch.connected,
                "adjacent_zone_ids": list(patch.adjacent_zone_ids),
                "ids_key": id_key,
            }
        )
    return zones_meta, labels_meta, patches_meta


def _write_zone_solutions_and_metadata(
    zone_group: h5py.Group,
    zone: CgnsZoneData,
    points: np.ndarray,
    vpi: np.ndarray,
    cell_global_ids: np.ndarray,
    block_meta: list[dict[str, Any]],
    /,
) -> tuple[list[str], list[AdapterLoss]]:
    mesh = zone.mesh
    losses: list[AdapterLoss] = []
    attr_meta, extra_attr_data, preserved = _write_flow_solution_nodes(
        zone_group, zone, points.shape[0], vpi, cell_global_ids
    )
    ud_grp = _write_cgns_node(
        zone_group, _PHYDRAX_USER_DATA_NAME, "UserDefinedData_t", "MT"
    )
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    point_global_ids = np.full((points.shape[0],), -1, dtype=np.int64)
    point_global_ids[vpi] = vertex_ids
    extra_pts = np.flatnonzero(point_global_ids < 0)
    if extra_pts.size:
        next_id = int(np.max(vertex_ids, initial=-1)) + 1
        point_global_ids[extra_pts] = np.arange(
            next_id, next_id + extra_pts.size, dtype=np.int64
        )
    _write_cgns_node(
        ud_grp, "phydrax_point_global_ids", "DataArray_t", "I8", data=point_global_ids
    )
    _write_cgns_node(
        ud_grp, "phydrax_cell_global_ids", "DataArray_t", "I8", data=cell_global_ids
    )
    _write_cgns_node(
        ud_grp, "phydrax_vertex_point_indices", "DataArray_t", "I8", data=vpi
    )
    for val_key, vals, id_key, eids in extra_attr_data:
        _write_cgns_node(
            ud_grp, val_key, "DataArray_t", _cgns_dtype_code(vals.dtype), data=vals
        )
        _write_cgns_node(ud_grp, id_key, "DataArray_t", "I8", data=eids)

    entity_dims: list[int] = []
    for dim in range(1, mesh.topological_dimension):
        _write_cgns_node(
            ud_grp,
            f"phydrax_entity_ids_d{dim}",
            "DataArray_t",
            "I8",
            data=np.asarray(mesh.entity_set(dim).entity_ids, dtype=np.int64),
        )
        entity_dims.append(dim)
    zones_meta, labels_meta, patches_meta = _write_zone_organization_userdata(
        ud_grp, zone, losses
    )
    payload = {
        "ambient_dimension": mesh.ambient_dimension,
        "numeric_version": mesh.numeric_version,
        "blocks": block_meta,
        "entity_id_dimensions": entity_dims,
        "attributes": attr_meta,
        "zones": zones_meta,
        "labels": labels_meta,
        "patches": patches_meta,
        "has_explicit_geometry": zone.geometry is not None,
        "bc_patch_meta": {
            bc.name: {
                "connected": bc.patch.connected,
                "adjacent_zone_ids": list(bc.patch.adjacent_zone_ids),
            }
            for bc in zone.boundary_conditions
        },
    }
    encoded = np.frombuffer(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        dtype=np.uint8,
    )
    _write_cgns_node(ud_grp, "phydrax_zone_metadata", "DataArray_t", "I1", data=encoded)
    return preserved, losses


def _write_cgns_root_and_base(
    handle: h5py.File,
    base_name: str,
    cell_dim: int,
    phys_dim: int,
    policy: CgnsInteropPolicy,
    losses: list[AdapterLoss],
    /,
) -> h5py.Group:
    handle.attrs["name"] = np.bytes_(b"HDF5 MotherNode")
    handle.attrs["label"] = np.bytes_(b"Root Node of HDF5 File")
    handle.attrs["type"] = np.bytes_(b"MT")
    handle.attrs["format"] = np.bytes_(b"IEEE_LITTLE_32")
    hdf5_ver = f"HDF5 Version {h5py.version.hdf5_version}".encode("ascii")
    handle.attrs["hdf5version"] = np.bytes_(hdf5_ver)
    _write_cgns_node(
        handle,
        "CGNSLibraryVersion",
        "CGNSLibraryVersion_t",
        "R4",
        data=np.asarray([4.4], dtype=np.float32),
    )
    base_grp = _write_cgns_node(
        handle,
        base_name,
        "CGNSBase_t",
        "I4",
        data=np.asarray([cell_dim, phys_dim], dtype=np.int32),
    )
    cgns_len_unit = _UNIT_ID_TO_CGNS_LENGTH.get(
        policy.coordinate_contract.length_unit.unit_id
    )
    if cgns_len_unit is not None:
        units_grp = _write_cgns_node(
            base_grp, "DimensionalUnits", "DimensionalUnits_t", "MT"
        )
        _write_cgns_string_node(units_grp, "LengthUnits", "LengthUnits_t", cgns_len_unit)
        _write_cgns_string_node(units_grp, "MassUnits", "MassUnits_t", "Kilogram")
        _write_cgns_string_node(units_grp, "TimeUnits", "TimeUnits_t", "Second")
        _write_cgns_string_node(
            units_grp, "TemperatureUnits", "TemperatureUnits_t", "Kelvin"
        )
        _write_cgns_string_node(units_grp, "AngleUnits", "AngleUnits_t", "Radian")
    else:
        losses.append(
            _loss(
                "DimensionalUnits.LengthUnits",
                "export",
                f"Length unit {policy.coordinate_contract.length_unit.symbol!r} has no standard CGNS LengthUnits_t.",
            )
        )
    base_ud = _write_cgns_node(
        base_grp, _PHYDRAX_USER_DATA_NAME, "UserDefinedData_t", "MT"
    )
    cc_bytes = np.frombuffer(
        json.dumps(
            policy.coordinate_contract.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8"),
        dtype=np.uint8,
    )
    _write_cgns_node(
        base_ud, "phydrax_coordinate_contract", "DataArray_t", "I1", data=cc_bytes
    )
    return base_grp


def _write_single_cgns_zone(
    base_grp: h5py.Group,
    zone: CgnsZoneData,
    phys_dim: int,
    losses: list[AdapterLoss],
    /,
) -> list[str]:
    mesh = zone.mesh
    if mesh.periodic_topology is not None:
        losses.append(
            _loss(
                f"zones.{zone.name}.periodic_topology",
                "export",
                "CGNS stores lifted coordinates; represent periodic links via CgnsGridConnectivity.",
            )
        )
    if zone.geometry is not None and (
        zone.geometry.exact_coordinate_bank is not None
        or zone.geometry.source_map is not None
    ):
        losses.append(
            _loss(
                f"zones.{zone.name}.geometry.exact_coordinate_bank",
                "export",
                "CGNS stores binary64 coordinates and omits exact rational source banks.",
            )
        )
    eff_geo = CellGeometrySpec.affine(mesh) if zone.geometry is None else zone.geometry
    n_points = eff_geo.coordinates.shape[0]
    n_cells = sum(block.cell_count for block in mesh.blocks)
    zone_grp = _write_cgns_node(
        base_grp,
        zone.name,
        "Zone_t",
        "I4",
        data=np.asarray([[n_points, n_cells, 0]], dtype=np.int32),
    )
    _write_cgns_string_node(zone_grp, "ZoneType", "ZoneType_t", "Unstructured")
    points, vpi, cids, block_meta, face_map, next_eid = _write_zone_elements(
        zone_grp, zone
    )
    gc_grp = _write_cgns_node(zone_grp, "GridCoordinates", "GridCoordinates_t", "MT")
    _write_cgns_node(
        gc_grp,
        "CoordinateX",
        "DataArray_t",
        "R8",
        data=np.ascontiguousarray(points[:, 0]),
    )
    if phys_dim >= 2:
        col_y = (
            points[:, 1]
            if points.shape[1] >= 2
            else np.zeros((n_points,), dtype=np.float64)
        )
        _write_cgns_node(
            gc_grp, "CoordinateY", "DataArray_t", "R8", data=np.ascontiguousarray(col_y)
        )
    if phys_dim >= 3:
        col_z = (
            points[:, 2]
            if points.shape[1] >= 3
            else np.zeros((n_points,), dtype=np.float64)
        )
        _write_cgns_node(
            gc_grp, "CoordinateZ", "DataArray_t", "R8", data=np.ascontiguousarray(col_z)
        )
    _write_boundary_elements_and_bcs(zone_grp, zone, vpi, face_map, next_eid)
    _write_zone_connectivities(zone_grp, zone)
    z_preserved, z_losses = _write_zone_solutions_and_metadata(
        zone_grp, zone, points, vpi, cids, block_meta
    )
    losses.extend(z_losses)
    return z_preserved


def write_cgns(
    path: str | os.PathLike[str],
    zones: CgnsZoneData | Sequence[CgnsZoneData],
    policy: CgnsInteropPolicy,
    /,
    *,
    base_name: str = "Base",
) -> CgnsExportResult:
    """Write a native CGNS/SIDS HDF5 file (single-zone or multi-zone) atomically."""
    if not isinstance(policy, CgnsInteropPolicy):
        raise TypeError("policy must be CgnsInteropPolicy.")
    base_ = str(base_name).strip()
    if not base_:
        raise ValueError("base_name must be non-empty.")
    zone_list = (zones,) if isinstance(zones, CgnsZoneData) else tuple(zones)
    if not zone_list or not all(isinstance(item, CgnsZoneData) for item in zone_list):
        raise TypeError(
            "zones must be a CgnsZoneData or non-empty Sequence[CgnsZoneData]."
        )
    if len({z.name for z in zone_list}) != len(zone_list):
        raise ValueError("CGNS zone names must be unique within one CGNSBase.")

    losses: list[AdapterLoss] = []
    preserved: list[str] = []
    cell_dim = max(z.mesh.topological_dimension for z in zone_list)
    phys_dim = max(z.mesh.ambient_dimension for z in zone_list)
    if phys_dim > 3:
        raise ValueError("CGNS supports at most three physical spatial dimensions.")

    buffer = io.BytesIO()
    with h5py.File(buffer, mode="w") as handle:
        base_grp = _write_cgns_root_and_base(
            handle, base_, cell_dim, phys_dim, policy, losses
        )
        for zone in zone_list:
            preserved.extend(_write_single_cgns_zone(base_grp, zone, phys_dim, losses))

    destination = Path(os.fspath(path)).expanduser()
    receipt = publish_bytes(
        destination,
        buffer.getvalue(),
        maximum_bytes=policy.maximum_file_bytes,
        mode="atomic_replace",
    )
    source_id = canonical_fingerprint(
        {"kind": "cgns-export-source", "zones": [z.zone_data_id for z in zone_list]}
    )
    report = _build_report(
        "phydrax-cgns-zones",
        "cgns-sids-hdf5",
        source_id,
        content_source_identity("cgns", receipt.content_sha256),
        losses,
        policy,
        preserved=preserved,
    )
    return CgnsExportResult(destination, base_, len(zone_list), report)


# ---------------------------------------------------------------------------
# Reader implementation
# ---------------------------------------------------------------------------


def _read_cgns_index_list(node: h5py.Group, /) -> np.ndarray:
    if "PointList" in node and isinstance(node["PointList"], h5py.Group):
        return _cgns_data(node["PointList"]).reshape(-1).astype(np.int64, copy=False)
    if "PointRange" in node and isinstance(node["PointRange"], h5py.Group):
        rng = _cgns_data(node["PointRange"]).reshape(-1).astype(np.int64, copy=False)
        if rng.size != 2 or int(rng[1]) < int(rng[0]):
            raise ResourceReadError(
                "malformed", f"CGNS PointRange in {node.name!r} is invalid."
            )
        return np.arange(int(rng[0]), int(rng[1]) + 1, dtype=np.int64)
    raise ResourceReadError(
        "malformed", f"CGNS node {node.name!r} lacks PointList or PointRange."
    )


def _read_cgns_donor_list(node: h5py.Group, /) -> np.ndarray:
    for key in ("PointListDonor", "CellListDonor"):
        if key in node and isinstance(node[key], h5py.Group):
            return _cgns_data(node[key]).reshape(-1).astype(np.int64, copy=False)
    if "PointRangeDonor" in node and isinstance(node["PointRangeDonor"], h5py.Group):
        rng = _cgns_data(node["PointRangeDonor"]).reshape(-1).astype(np.int64, copy=False)
        if rng.size != 2 or int(rng[1]) < int(rng[0]):
            raise ResourceReadError(
                "malformed", f"CGNS PointRangeDonor in {node.name!r} is invalid."
            )
        return np.arange(int(rng[0]), int(rng[1]) + 1, dtype=np.int64)
    raise ResourceReadError(
        "malformed", f"CGNS connectivity {node.name!r} lacks donor list."
    )


def _decode_variable_section(sec_grp: h5py.Group, count: int, /) -> list[np.ndarray]:
    if "ElementConnectivity" not in sec_grp or not isinstance(
        sec_grp["ElementConnectivity"], h5py.Group
    ):
        raise ResourceReadError(
            "malformed", f"CGNS section {sec_grp.name!r} lacks ElementConnectivity."
        )
    conn = (
        _cgns_data(sec_grp["ElementConnectivity"])
        .reshape(-1)
        .astype(np.int64, copy=False)
    )
    if "ElementStartOffset" in sec_grp and isinstance(
        sec_grp["ElementStartOffset"], h5py.Group
    ):
        offs = (
            _cgns_data(sec_grp["ElementStartOffset"])
            .reshape(-1)
            .astype(np.int64, copy=False)
        )
        if offs.size != count + 1 or int(offs[0]) != 0 or int(offs[-1]) != conn.size:
            raise ResourceReadError(
                "malformed", f"CGNS ElementStartOffset in {sec_grp.name!r} is invalid."
            )
        return [conn[int(offs[i]) : int(offs[i + 1])] for i in range(count)]
    rows: list[np.ndarray] = []
    cursor = 0
    for _ in range(count):
        if cursor >= conn.size:
            raise ResourceReadError(
                "malformed", f"CGNS section {sec_grp.name!r} is truncated."
            )
        size = int(conn[cursor])
        cursor += 1
        if size <= 0 or cursor + size > conn.size:
            raise ResourceReadError(
                "malformed", f"CGNS inline entry in {sec_grp.name!r} is invalid."
            )
        rows.append(conn[cursor : cursor + size])
        cursor += size
    if cursor != conn.size:
        raise ResourceReadError(
            "malformed", f"CGNS section {sec_grp.name!r} has trailing entries."
        )
    return rows


def _decode_mixed_section(
    sec_grp: h5py.Group, count: int, start_eid: int, /
) -> list[tuple[int, int, np.ndarray]]:
    conn = (
        _cgns_data(sec_grp["ElementConnectivity"])
        .reshape(-1)
        .astype(np.int64, copy=False)
    )
    entries: list[tuple[int, int, np.ndarray]] = []
    if "ElementStartOffset" in sec_grp and isinstance(
        sec_grp["ElementStartOffset"], h5py.Group
    ):
        offs = (
            _cgns_data(sec_grp["ElementStartOffset"])
            .reshape(-1)
            .astype(np.int64, copy=False)
        )
        if offs.size != count + 1 or int(offs[0]) != 0 or int(offs[-1]) != conn.size:
            raise ResourceReadError(
                "malformed", "CGNS MIXED ElementStartOffset is invalid."
            )
        for i in range(count):
            seg = conn[int(offs[i]) : int(offs[i + 1])]
            if seg.size < 2:
                raise ResourceReadError("malformed", "CGNS MIXED entry is truncated.")
            entries.append((start_eid + i, int(seg[0]), seg[1:]))
        return entries
    cursor = 0
    for i in range(count):
        if cursor >= conn.size:
            raise ResourceReadError("malformed", "CGNS MIXED section is truncated.")
        code = int(conn[cursor])
        cursor += 1
        if code not in _CGNS_ELEMENT_META:
            raise ResourceReadError(
                "malformed", f"Unsupported CGNS MIXED element code {code}."
            )
        n_nodes = _CGNS_ELEMENT_META[code][4]
        if cursor + n_nodes > conn.size:
            raise ResourceReadError("malformed", "CGNS MIXED connectivity is truncated.")
        entries.append((start_eid + i, code, conn[cursor : cursor + n_nodes]))
        cursor += n_nodes
    return entries


def _read_zone_coordinates(
    zone_grp: h5py.Group, n_points: int, phys_dim: int, /
) -> np.ndarray:
    gc_grp = _cgns_child_by_label(zone_grp, "GridCoordinates_t")
    if gc_grp is None:
        raise ResourceReadError(
            "malformed", f"CGNS zone {zone_grp.name!r} lacks GridCoordinates_t."
        )
    cols: list[np.ndarray] = []
    for axis_name in ("CoordinateX", "CoordinateY", "CoordinateZ")[:phys_dim]:
        if axis_name not in gc_grp or not isinstance(gc_grp[axis_name], h5py.Group):
            raise ResourceReadError(
                "malformed", f"CGNS zone {zone_grp.name!r} lacks {axis_name}."
            )
        col = _cgns_data(gc_grp[axis_name]).reshape(-1).astype(np.float64, copy=False)
        if col.size != n_points or not np.all(np.isfinite(col)):
            raise ResourceReadError(
                "malformed", f"CGNS {axis_name} length or finiteness invalid."
            )
        cols.append(col)
    return np.column_stack(cols)


def _read_zone_user_metadata(
    zone_grp: h5py.Group, /
) -> tuple[dict[str, Any] | None, h5py.Group | None]:
    if _PHYDRAX_USER_DATA_NAME not in zone_grp:
        return None, None
    ud_grp = zone_grp[_PHYDRAX_USER_DATA_NAME]
    if not isinstance(ud_grp, h5py.Group) or _cgns_label(ud_grp) != "UserDefinedData_t":
        return None, None
    if "phydrax_zone_metadata" not in ud_grp or not isinstance(
        ud_grp["phydrax_zone_metadata"], h5py.Group
    ):
        return None, ud_grp
    raw = _cgns_data(ud_grp["phydrax_zone_metadata"]).astype(np.uint8).tobytes()
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ResourceReadError(
            "malformed", "Malformed Phydrax CGNS zone metadata."
        ) from error
    if not isinstance(parsed, dict):
        raise ResourceReadError(
            "malformed", "Phydrax CGNS zone metadata must be a JSON object."
        )
    return parsed, ud_grp


def _read_element_section_header(sec_grp: h5py.Group, /) -> tuple[int, int, int]:
    header = _cgns_data(sec_grp).reshape(-1).astype(np.int64, copy=False)
    if header.size < 1:
        raise ResourceReadError(
            "malformed", f"CGNS Elements_t {sec_grp.name!r} lacks header."
        )
    if "ElementRange" not in sec_grp or not isinstance(
        sec_grp["ElementRange"], h5py.Group
    ):
        raise ResourceReadError(
            "malformed", f"CGNS Elements_t {sec_grp.name!r} lacks ElementRange."
        )
    erange = _cgns_data(sec_grp["ElementRange"]).reshape(-1).astype(np.int64, copy=False)
    if erange.size != 2 or int(erange[1]) < int(erange[0]):
        raise ResourceReadError(
            "malformed", f"CGNS ElementRange in {sec_grp.name!r} is invalid."
        )
    start_eid, end_eid = int(erange[0]), int(erange[1])
    return int(header[0]), start_eid, end_eid - start_eid + 1


def _decode_standard_element_section(
    sec_grp: h5py.Group,
    etype: int,
    start_eid: int,
    count: int,
    n_points: int,
    cell_dim: int,
    standard_cells: list[tuple[int, int, np.ndarray]],
    boundary_elements: dict[int, np.ndarray],
    /,
) -> None:
    _, _, _, corners, n_nodes, edim = _CGNS_ELEMENT_META[etype]
    conn_raw = (
        _cgns_data(sec_grp["ElementConnectivity"])
        .reshape(-1)
        .astype(np.int64, copy=False)
    )
    if conn_raw.size != count * n_nodes:
        raise ResourceReadError(
            "malformed", f"CGNS {sec_grp.name!r} connectivity size invalid."
        )
    conn_mat = conn_raw.reshape((count, n_nodes)) - 1
    if np.any(conn_mat < 0) or np.any(conn_mat >= n_points):
        raise ResourceReadError(
            "malformed", f"CGNS {sec_grp.name!r} vertex index out of range."
        )
    if edim == cell_dim:
        standard_cells.extend(
            (start_eid + idx, etype, conn_mat[idx]) for idx in range(count)
        )
    elif edim == cell_dim - 1:
        for idx in range(count):
            boundary_elements[start_eid + idx] = conn_mat[idx, :corners].astype(
                np.int32, copy=False
            )


def _decode_mixed_element_entries(
    sec_grp: h5py.Group,
    start_eid: int,
    count: int,
    n_points: int,
    cell_dim: int,
    standard_cells: list[tuple[int, int, np.ndarray]],
    boundary_elements: dict[int, np.ndarray],
    /,
) -> None:
    for eid, code, nodes1 in _decode_mixed_section(sec_grp, count, start_eid):
        nodes0 = nodes1 - 1
        if np.any(nodes0 < 0) or np.any(nodes0 >= n_points):
            raise ResourceReadError("malformed", "CGNS MIXED vertex index out of range.")
        _, _, _, corners, _, edim = _CGNS_ELEMENT_META[code]
        if edim == cell_dim:
            standard_cells.append((eid, code, nodes0))
        elif edim == cell_dim - 1:
            boundary_elements[eid] = nodes0[:corners].astype(np.int32, copy=False)


def _read_zone_element_sections(
    zone_name: str,
    zone_grp: h5py.Group,
    n_points: int,
    cell_dim: int,
    losses: list[AdapterLoss],
    /,
) -> tuple[
    dict[int, np.ndarray],
    list[tuple[int, np.ndarray]],
    list[tuple[int, int, np.ndarray]],
    dict[int, np.ndarray],
]:
    ngon_faces: dict[int, np.ndarray] = {}
    nface_cells: list[tuple[int, np.ndarray]] = []
    standard_cells: list[tuple[int, int, np.ndarray]] = []
    boundary_elements: dict[int, np.ndarray] = {}

    for _, sec_grp in _cgns_children_with_label(zone_grp, "Elements_t"):
        etype, start_eid, count = _read_element_section_header(sec_grp)
        if etype == CGNS_NGON_N:
            for idx, loop in enumerate(_decode_variable_section(sec_grp, count)):
                verts0 = loop - 1
                if np.any(verts0 < 0) or np.any(verts0 >= n_points):
                    raise ResourceReadError(
                        "malformed", "CGNS NGON_n vertex index out of range."
                    )
                v32 = verts0.astype(np.int32, copy=False)
                ngon_faces[start_eid + idx] = v32
                boundary_elements[start_eid + idx] = v32
        elif etype == CGNS_NFACE_N:
            for idx, signed_faces in enumerate(_decode_variable_section(sec_grp, count)):
                nface_cells.append((start_eid + idx, signed_faces))
        elif etype == CGNS_MIXED:
            _decode_mixed_element_entries(
                sec_grp,
                start_eid,
                count,
                n_points,
                cell_dim,
                standard_cells,
                boundary_elements,
            )
        elif etype in _CGNS_ELEMENT_META:
            _decode_standard_element_section(
                sec_grp,
                etype,
                start_eid,
                count,
                n_points,
                cell_dim,
                standard_cells,
                boundary_elements,
            )
        else:
            losses.append(
                _loss(
                    f"zones.{zone_name}.elements.{sec_grp.name}",
                    "import",
                    f"CGNS element type {etype} is unsupported.",
                )
            )
    return ngon_faces, nface_cells, standard_cells, boundary_elements


def _resolve_zone_identities(
    zone_name: str,
    n_points: int,
    total_volume_cells: int,
    zone_meta: Mapping[str, Any] | None,
    ud_grp: h5py.Group | None,
    losses: list[AdapterLoss],
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[int, np.ndarray]]:
    if (
        ud_grp is not None
        and "phydrax_point_global_ids" in ud_grp
        and isinstance(ud_grp["phydrax_point_global_ids"], h5py.Group)
    ):
        point_global_ids = _cgns_data(ud_grp["phydrax_point_global_ids"]).astype(
            np.int64, copy=False
        )
    else:
        point_global_ids = np.arange(n_points, dtype=np.int64)
        losses.append(
            _loss(
                f"zones.{zone_name}.point_global_ids",
                "import",
                "CGNS zone supplied no Phydrax point global IDs.",
                category="synthesized",
                changes_interpretation=False,
            )
        )
    if (
        ud_grp is not None
        and "phydrax_cell_global_ids" in ud_grp
        and isinstance(ud_grp["phydrax_cell_global_ids"], h5py.Group)
    ):
        cell_global_ids = _cgns_data(ud_grp["phydrax_cell_global_ids"]).astype(
            np.int64, copy=False
        )
    else:
        cell_global_ids = np.arange(total_volume_cells, dtype=np.int64)
        losses.append(
            _loss(
                f"zones.{zone_name}.cell_global_ids",
                "import",
                "CGNS zone supplied no Phydrax cell global IDs.",
                category="synthesized",
                changes_interpretation=False,
            )
        )
    vpi_override = (
        _cgns_data(ud_grp["phydrax_vertex_point_indices"]).astype(np.int64, copy=False)
        if ud_grp is not None
        and "phydrax_vertex_point_indices" in ud_grp
        and isinstance(ud_grp["phydrax_vertex_point_indices"], h5py.Group)
        else None
    )
    entity_global_ids: dict[int, np.ndarray] = {}
    if zone_meta is not None and ud_grp is not None:
        for dim in zone_meta.get("entity_id_dimensions", ()):
            key = f"phydrax_entity_ids_d{int(dim)}"
            if key in ud_grp and isinstance(ud_grp[key], h5py.Group):
                entity_global_ids[int(dim)] = _cgns_data(ud_grp[key]).astype(
                    np.int64, copy=False
                )
    return point_global_ids, cell_global_ids, vpi_override, entity_global_ids


def _assemble_polyhedral_zone_mesh(
    points: np.ndarray,
    point_global_ids: np.ndarray,
    cell_global_ids: np.ndarray,
    ngon_faces: Mapping[int, np.ndarray],
    nface_cells: Sequence[tuple[int, np.ndarray]],
    zone_meta: Mapping[str, Any] | None,
    vpi_override: np.ndarray | None,
    entity_global_ids: Mapping[int, np.ndarray],
    numeric_version: str,
    /,
) -> tuple[CellMesh, CellGeometrySpec | None, np.ndarray, np.ndarray]:
    loops_per_cell: list[tuple[np.ndarray, ...]] = []
    verts_per_cell: list[np.ndarray] = []
    for _, signed_ids in nface_cells:
        cell_loops: list[np.ndarray] = []
        for sfid in signed_ids.tolist():
            fid = abs(int(sfid))
            if fid not in ngon_faces:
                raise ResourceReadError(
                    "malformed", f"CGNS NFACE_n references absent face {fid}."
                )
            loop = ngon_faces[fid]
            cell_loops.append(loop[::-1] if int(sfid) < 0 else loop)
        loops_per_cell.append(tuple(cell_loops))
        verts_per_cell.append(np.unique(np.concatenate(cell_loops)))

    corner_indices = (
        np.arange(points.shape[0], dtype=np.int64)
        if vpi_override is None
        else vpi_override
    )
    meta_blocks = None if zone_meta is None else zone_meta.get("blocks")
    blocks_out: list[PolyhedralBlock] = []
    ordered_loops: list[tuple[np.ndarray, ...]] = []
    ordered_cids: list[np.ndarray] = []
    cell_order_list: list[int] = []
    if (
        isinstance(meta_blocks, list)
        and meta_blocks
        and sum(int(item["count"]) for item in meta_blocks) == len(nface_cells)
    ):
        cursor = 0
        for item in meta_blocks:
            cnt = int(item["count"])
            idxs = list(range(cursor, cursor + cnt))
            mat = np.asarray([verts_per_cell[i] for i in idxs], dtype=np.int32)
            cids = cell_global_ids[cursor : cursor + cnt]
            blocks_out.append(PolyhedralBlock(str(item["name"]), mat, global_ids=cids))
            ordered_loops.extend(loops_per_cell[i] for i in idxs)
            ordered_cids.append(cids)
            cell_order_list.extend(idxs)
            cursor += cnt
    else:
        by_arity: dict[int, list[int]] = {}
        for i, verts in enumerate(verts_per_cell):
            by_arity.setdefault(int(verts.size), []).append(i)
        for b_idx, (arity, idxs) in enumerate(sorted(by_arity.items())):
            mat = np.asarray([verts_per_cell[i] for i in idxs], dtype=np.int32)
            cids = cell_global_ids[np.asarray(idxs, dtype=np.int64)]
            blocks_out.append(
                PolyhedralBlock(f"polyhedron_a{arity}_{b_idx}", mat, global_ids=cids)
            )
            ordered_loops.extend(loops_per_cell[i] for i in idxs)
            ordered_cids.append(cids)
            cell_order_list.extend(idxs)

    mesh_vids = point_global_ids[corner_indices]
    poly_conn = polyhedral_connectivity(
        tuple(ordered_loops),
        corner_indices.size,
        vertex_global_ids=mesh_vids,
        edge_global_ids=entity_global_ids.get(1),
        face_global_ids=entity_global_ids.get(2),
        cell_global_ids=np.concatenate(ordered_cids),
    )
    mesh = CellMesh(
        points[corner_indices],
        tuple(blocks_out),
        vertex_global_ids=mesh_vids,
        entity_global_ids=dict(entity_global_ids) if entity_global_ids else None,
        polyhedral_connectivity=poly_conn,
        numeric_version=numeric_version,
    )
    geo = (
        CellGeometrySpec.affine(mesh)
        if zone_meta is not None and zone_meta.get("has_explicit_geometry", False)
        else None
    )
    return mesh, geo, corner_indices, np.asarray(cell_order_list, dtype=np.int64)


def _assemble_standard_zone_mesh(
    points: np.ndarray,
    point_global_ids: np.ndarray,
    cell_global_ids: np.ndarray,
    standard_cells: Sequence[tuple[int, int, np.ndarray]],
    zone_meta: Mapping[str, Any] | None,
    vpi_override: np.ndarray | None,
    entity_global_ids: Mapping[int, np.ndarray],
    numeric_version: str,
    /,
) -> tuple[CellMesh, CellGeometrySpec | None, np.ndarray, np.ndarray]:
    meta_blocks = None if zone_meta is None else zone_meta.get("blocks")
    block_specs: list[tuple[str, str, int, bool, list[int]]] = []
    if (
        isinstance(meta_blocks, list)
        and meta_blocks
        and sum(int(item["count"]) for item in meta_blocks) == len(standard_cells)
    ):
        cursor = 0
        for item in meta_blocks:
            cnt = int(item["count"])
            block_specs.append(
                (
                    str(item["name"]),
                    str(item["cell_kind"]),
                    int(item["order"]),
                    bool(item.get("serendipity", False)),
                    list(range(cursor, cursor + cnt)),
                )
            )
            cursor += cnt
    else:
        grouped: dict[int, list[int]] = {}
        for i, (_, code, _) in enumerate(standard_cells):
            grouped.setdefault(code, []).append(i)
        for b_idx, (code, idxs) in enumerate(grouped.items()):
            kind, order, ser, _, _, _ = _CGNS_ELEMENT_META[code]
            block_specs.append(
                (f"{kind}_{_KIND_TO_CGNS_NAME[code]}_{b_idx}", kind, order, ser, idxs)
            )
        if _CGNS_ELEMENT_META[standard_cells[0][1]][5] == 2:
            block_specs.sort(
                key=lambda item: len(reference_cell_topology(item[1]).vertices)
            )

    elements_map: dict[str, FiniteElementSpec | CellVertexGeometryElement] = {}
    routes_map: dict[str, np.ndarray] = {}
    corner_rows: list[np.ndarray] = []
    has_high_order = False
    for b_name, b_kind, b_order, b_ser, idxs in block_specs:
        if b_order > 1 or b_ser:
            has_high_order = True
        family = _family_kind(b_kind)
        element = _geometry_element(family, b_order, serendipity=b_ser)
        elem_ref = np.asarray(element.reference_nodes, dtype=np.float64)
        ref_corners = np.asarray(
            reference_cell_topology(family).vertices, dtype=np.float64
        )
        corner_in_elem = np.asarray(
            [
                int(np.flatnonzero(np.max(np.abs(elem_ref - pt), axis=1) <= 2.0e-12)[0])
                for pt in ref_corners
            ],
            dtype=np.int32,
        )
        perm = _match_node_permutation(
            _cgns_reference_nodes(standard_cells[idxs[0]][1]), elem_ref
        )
        elem_mat = np.asarray([standard_cells[i][2] for i in idxs], dtype=np.int32)[
            :, perm
        ]
        elements_map[b_name] = element
        routes_map[b_name] = elem_mat
        corner_rows.append(elem_mat[:, corner_in_elem])

    corner_indices = vpi_override
    if corner_indices is None:
        corner_indices = (
            np.unique(np.concatenate([rows.reshape(-1) for rows in corner_rows])).astype(
                np.int64
            )
            if has_high_order
            else np.arange(points.shape[0], dtype=np.int64)
        )
    point_to_vertex = np.full((points.shape[0],), -1, dtype=np.int32)
    point_to_vertex[corner_indices] = np.arange(corner_indices.size, dtype=np.int32)
    blocks_std: list[CellBlock] = []
    cell_order_std: list[int] = []
    for (b_name, b_kind, _, _, idxs), c_pts in zip(block_specs, corner_rows, strict=True):
        cids = cell_global_ids[np.asarray(idxs, dtype=np.int64)]
        blocks_std.append(
            CellBlock(b_name, b_kind, point_to_vertex[c_pts], global_ids=cids)
        )
        cell_order_std.extend(idxs)

    mesh = CellMesh(
        points[corner_indices],
        tuple(blocks_std),
        vertex_global_ids=point_global_ids[corner_indices],
        entity_global_ids=dict(entity_global_ids) if entity_global_ids else None,
        numeric_version=numeric_version,
    )
    has_geo = bool(
        has_high_order
        or (zone_meta is not None and zone_meta.get("has_explicit_geometry", False))
    )
    geometry = CellGeometrySpec(elements_map, routes_map, points) if has_geo else None
    return mesh, geometry, corner_indices, np.asarray(cell_order_std, dtype=np.int64)


def _decode_zone_bcs(
    zone_grp: h5py.Group,
    mesh: CellMesh,
    n_points: int,
    corner_point_indices: np.ndarray,
    boundary_elements: Mapping[int, np.ndarray],
    zone_meta: Mapping[str, Any] | None,
    /,
) -> tuple[tuple[CgnsBoundaryCondition, ...], tuple[MeshPatch, ...]]:
    zbc_grp = _cgns_child_by_label(zone_grp, "ZoneBC_t")
    if zbc_grp is None:
        return (), ()
    point_to_vertex = np.full((n_points,), -1, dtype=np.int64)
    point_to_vertex[corner_point_indices] = np.arange(
        corner_point_indices.size, dtype=np.int64
    )
    cgns_elem_to_facet_gid: dict[int, int] = {}
    if boundary_elements:
        q_eids: list[int] = []
        q_off_list = [0]
        q_vert_parts: list[np.ndarray] = []
        for eid, raw_verts in boundary_elements.items():
            mapped = point_to_vertex[raw_verts]
            if np.any(mapped < 0):
                continue
            q_eids.append(eid)
            mapped_i32 = np.asarray(mapped, dtype=np.int32)
            q_vert_parts.append(mapped_i32)
            q_off_list.append(q_off_list[-1] + mapped_i32.size)
        if q_eids:
            matched_fids = _match_mesh_facets(
                mesh,
                np.asarray(q_off_list, dtype=np.int64),
                np.concatenate(q_vert_parts),
                mode=0,
                not_found_id=-1,
            )
            for eid, fgid in zip(q_eids, matched_fids.tolist(), strict=True):
                if fgid >= 0:
                    cgns_elem_to_facet_gid[eid] = fgid

    bc_meta = {} if zone_meta is None else zone_meta.get("bc_patch_meta", {})
    mesh_vids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    bcs_out: list[CgnsBoundaryCondition] = []
    bc_patches_out: list[MeshPatch] = []
    for bc_name, bc_grp in _cgns_children_with_label(zbc_grp, "BC_t"):
        bc_type = parse(_cgns_string_data(bc_grp), CgnsBCType, "bc_type")
        loc_grp = _cgns_child_by_label(bc_grp, "GridLocation_t")
        grid_loc = parse(
            "FaceCenter" if loc_grp is None else _cgns_string_data(loc_grp),
            CgnsGridLocation,
            "grid_location",
        )
        raw_ids = _read_cgns_index_list(bc_grp)
        if grid_loc == "FaceCenter":
            target_dim = mesh.topological_dimension - 1
            resolved_ids = np.asarray(
                [cgns_elem_to_facet_gid[int(eid)] for eid in raw_ids.tolist()],
                dtype=np.int64,
            )
        elif grid_loc == "Vertex":
            target_dim = 0
            resolved_ids = mesh_vids[point_to_vertex[raw_ids - 1]]
        else:
            target_dim = mesh.topological_dimension if grid_loc == "CellCenter" else 1
            resolved_ids = raw_ids - 1
        meta_entry = bc_meta.get(bc_name, {})
        patch = MeshPatch(
            bc_name,
            _mesh_scope(mesh, target_dim, resolved_ids),
            connected=bool(meta_entry.get("connected", True)),
            adjacent_zone_ids=tuple(
                str(z) for z in meta_entry.get("adjacent_zone_ids", ())
            ),
        )
        bcs_out.append(CgnsBoundaryCondition(bc_name, bc_type, grid_loc, patch))
        bc_patches_out.append(patch)
    return tuple(bcs_out), tuple(bc_patches_out)


def _decode_zone_connectivities(
    zone_grp: h5py.Group, /
) -> tuple[CgnsGridConnectivity, ...]:
    zgc_grp = _cgns_child_by_label(zone_grp, "ZoneGridConnectivity_t")
    if zgc_grp is None:
        return ()
    conns: list[CgnsGridConnectivity] = []
    for gc_name, gc_grp in _cgns_children_with_label(zgc_grp, "GridConnectivity_t"):
        donor_zone = _cgns_string_data(gc_grp)
        kind_grp = _cgns_child_by_label(gc_grp, "GridConnectivityType_t")
        kind = parse(
            "Abutting" if kind_grp is None else _cgns_string_data(kind_grp),
            CgnsConnectivityKind,
            "connectivity_kind",
        )
        loc_grp = _cgns_child_by_label(gc_grp, "GridLocation_t")
        grid_loc = parse(
            "Vertex" if loc_grp is None else _cgns_string_data(loc_grp),
            CgnsGridLocation,
            "grid_location",
        )
        pts = _read_cgns_index_list(gc_grp) - 1
        d_pts = _read_cgns_donor_list(gc_grp) - 1
        periodic: CgnsPeriodicTransform | None = None
        prop_grp = _cgns_child_by_label(gc_grp, "GridConnectivityProperty_t")
        per_grp = (
            None if prop_grp is None else _cgns_child_by_label(prop_grp, "Periodic_t")
        )
        if per_grp is not None:
            vecs = tuple(
                tuple(
                    float(v)
                    for v in (
                        _cgns_data(per_grp[key]).reshape(-1)
                        if key in per_grp and isinstance(per_grp[key], h5py.Group)
                        else np.zeros((3,), dtype=np.float64)
                    ).tolist()
                )
                for key in ("RotationCenter", "RotationAngle", "Translation")
            )
            periodic = CgnsPeriodicTransform(vecs[0], vecs[1], vecs[2])
        overset = (
            CgnsOversetLink(
                pts,
                d_pts,
                _cgns_data(gc_grp["InterpolantsDonor"]).astype(np.float64, copy=False),
            )
            if kind == "Overset"
            and "InterpolantsDonor" in gc_grp
            and isinstance(gc_grp["InterpolantsDonor"], h5py.Group)
            else None
        )
        conns.append(
            CgnsGridConnectivity(
                gc_name,
                donor_zone,
                kind,
                grid_loc,
                pts,
                d_pts,
                periodic=periodic,
                overset=overset,
            )
        )
    return tuple(conns)


def _decode_flow_solution_group(
    sol_name: str,
    sol_grp: h5py.Group,
    mesh: CellMesh,
    meta_by_name: Mapping[tuple[str, str], Mapping[str, Any]],
    point_global_ids: np.ndarray,
    corner_indices: np.ndarray,
    cell_order: np.ndarray,
    n_points: int,
    n_cells: int,
    losses: list[AdapterLoss],
    /,
) -> tuple[list[MeshAttribute], list[str]]:
    attrs: list[MeshAttribute] = []
    preserved: list[str] = []
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    cell_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    )
    loc_grp = _cgns_child_by_label(sol_grp, "GridLocation_t")
    grid_loc = parse(
        "Vertex" if loc_grp is None else _cgns_string_data(loc_grp),
        CgnsGridLocation,
        "grid_location",
    )
    for field_name, arr_grp in _cgns_children_with_label(sol_grp, "DataArray_t"):
        raw = _cgns_data(arr_grp)
        if raw.dtype.kind not in "biuf" or (
            raw.dtype.kind == "f" and not np.all(np.isfinite(raw))
        ):
            losses.append(
                _loss(
                    f"FlowSolution.{sol_name}.{field_name}",
                    "import",
                    "Non-numeric or non-finite CGNS FlowSolution field dropped.",
                )
            )
            continue
        meta = meta_by_name.get((sol_name, field_name))
        role = (
            MeshAttributeRole.USER
            if meta is None
            else MeshAttributeRole(str(meta["role"]))
        )
        unit = (
            None
            if meta is None or meta.get("unit") is None
            else UnitDefinition.from_dict(meta["unit"])
        )
        if grid_loc == "Vertex":
            if raw.shape[0] != n_points:
                raise ResourceReadError(
                    "malformed", f"CGNS Vertex field {field_name!r} length mismatch."
                )
            vals = raw[corner_indices]
            if corner_indices.size != point_global_ids.size:
                losses.append(
                    _loss(
                        f"FlowSolution.{sol_name}.{field_name}.nonvertex",
                        "import",
                        "High-order non-vertex solution values restricted to mesh vertices.",
                    )
                )
            order = np.argsort(vertex_ids, kind="stable")
            attrs.append(
                MeshAttribute(
                    field_name,
                    role,
                    _mesh_scope(mesh, 0, vertex_ids[order]),
                    vals[order],
                    unit=unit,
                )
            )
            preserved.append(field_name)
        elif grid_loc == "CellCenter":
            if raw.shape[0] != n_cells:
                raise ResourceReadError(
                    "malformed", f"CGNS CellCenter field {field_name!r} length mismatch."
                )
            reordered = raw[cell_order]
            order = np.argsort(cell_ids, kind="stable")
            attrs.append(
                MeshAttribute(
                    field_name,
                    role,
                    _mesh_scope(mesh, mesh.topological_dimension, cell_ids[order]),
                    reordered[order],
                    unit=unit,
                )
            )
            preserved.append(field_name)
        else:
            losses.append(
                _loss(
                    f"FlowSolution.{sol_name}.{field_name}",
                    "import",
                    f"CGNS FlowSolution GridLocation {grid_loc!r} is unsupported.",
                )
            )
    return attrs, preserved


def _decode_zone_solutions(
    zone_grp: h5py.Group,
    mesh: CellMesh,
    zone_meta: Mapping[str, Any] | None,
    ud_grp: h5py.Group | None,
    point_global_ids: np.ndarray,
    corner_indices: np.ndarray,
    cell_order: np.ndarray,
    n_points: int,
    n_cells: int,
    losses: list[AdapterLoss],
    /,
) -> tuple[tuple[MeshAttribute, ...], list[str]]:
    attrs: list[MeshAttribute] = []
    preserved: list[str] = []
    meta_by_name: dict[tuple[str, str], Mapping[str, Any]] = (
        {
            (str(item["storage"]), str(item["name"])): item
            for item in zone_meta.get("attributes", ())
        }
        if zone_meta is not None
        else {}
    )
    for sol_name, sol_grp in _cgns_children_with_label(zone_grp, "FlowSolution_t"):
        s_attrs, s_preserved = _decode_flow_solution_group(
            sol_name,
            sol_grp,
            mesh,
            meta_by_name,
            point_global_ids,
            corner_indices,
            cell_order,
            n_points,
            n_cells,
            losses,
        )
        attrs.extend(s_attrs)
        preserved.extend(s_preserved)
    if zone_meta is not None and ud_grp is not None:
        for meta in zone_meta.get("attributes", ()):
            if str(meta.get("storage")) != "UserDefinedData":
                continue
            val_grp = ud_grp[str(meta["values_key"])]
            id_grp = ud_grp[str(meta["ids_key"])]
            if not isinstance(val_grp, h5py.Group) or not isinstance(id_grp, h5py.Group):
                raise ResourceReadError(
                    "malformed", "Malformed Phydrax CGNS attribute node."
                )
            vals = _cgns_data(val_grp)
            eids = _cgns_data(id_grp).astype(np.int64, copy=False)
            order = np.argsort(eids, kind="stable")
            unit = (
                None
                if meta.get("unit") is None
                else UnitDefinition.from_dict(meta["unit"])
            )
            attrs.append(
                MeshAttribute(
                    str(meta["name"]),
                    MeshAttributeRole(str(meta["role"])),
                    _mesh_scope(
                        mesh,
                        int(meta["entity_dimension"]),
                        eids[order],
                        str(meta["entity_kind"]),
                    ),
                    vals[order],
                    unit=unit,
                )
            )
            preserved.append(str(meta["name"]))
    return tuple(attrs), preserved


def _decode_zone_organization(
    mesh: CellMesh,
    zone_meta: Mapping[str, Any] | None,
    ud_grp: h5py.Group | None,
    bc_patches: tuple[MeshPatch, ...],
    /,
) -> tuple[tuple[MeshZone, ...], tuple[MeshLabel, ...], tuple[MeshPatch, ...]]:
    if zone_meta is None or ud_grp is None:
        return (), (), bc_patches

    def _read_ids(key: str) -> np.ndarray:
        grp = ud_grp[key]
        if not isinstance(grp, h5py.Group):
            raise ResourceReadError("malformed", f"Malformed CGNS IDs node {key!r}.")
        return _cgns_data(grp).astype(np.int64, copy=False)

    zones_out = [
        MeshZone(
            str(item["name"]),
            MeshZoneRole(str(item["role"])),
            _mesh_scope(
                mesh,
                int(item["entity_dimension"]),
                _read_ids(str(item["ids_key"])),
                str(item["entity_kind"]),
            ),
            material_id=item.get("material_id"),
            region_role=None
            if item.get("region_role") is None
            else RegionRole(str(item["region_role"])),
        )
        for item in zone_meta.get("zones", ())
    ]
    labels_out = [
        MeshLabel(
            str(item["name"]),
            _mesh_scope(
                mesh,
                int(item["entity_dimension"]),
                _read_ids(str(item["ids_key"])),
                str(item["entity_kind"]),
            ),
        )
        for item in zone_meta.get("labels", ())
    ]
    patches_out = [
        MeshPatch(
            str(item["name"]),
            _mesh_scope(
                mesh,
                int(item["entity_dimension"]),
                _read_ids(str(item["ids_key"])),
                str(item["entity_kind"]),
            ),
            connected=bool(item.get("connected", True)),
            adjacent_zone_ids=tuple(str(z) for z in item.get("adjacent_zone_ids", ())),
        )
        for item in zone_meta.get("patches", ())
    ]
    return (
        validate_mesh_zones(tuple(zones_out)),
        validate_mesh_labels(tuple(labels_out)),
        tuple(patches_out),
    )


def _decode_cgns_zone(
    zone_name: str,
    zone_grp: h5py.Group,
    cell_dim: int,
    phys_dim: int,
    policy: CgnsInteropPolicy,
    losses: list[AdapterLoss],
    /,
) -> tuple[CgnsZoneData, list[str]]:
    ztype_grp = _cgns_child_by_label(zone_grp, "ZoneType_t")
    if ztype_grp is None or _cgns_string_data(ztype_grp) != "Unstructured":
        raise ResourceReadError(
            "malformed", f"CGNS zone {zone_name!r} must have ZoneType = Unstructured."
        )
    zone_size = _cgns_data(zone_grp).reshape(-1).astype(np.int64, copy=False)
    if zone_size.size < 2:
        raise ResourceReadError(
            "malformed", f"CGNS zone {zone_name!r} size header is malformed."
        )
    n_points, n_cells_declared = int(zone_size[0]), int(zone_size[1])
    if n_points <= 0 or n_cells_declared <= 0:
        raise ResourceReadError(
            "malformed", f"CGNS zone {zone_name!r} must have vertices and cells."
        )
    if n_points > policy.maximum_vertices:
        raise ResourceReadError(
            "limit", f"CGNS zone {zone_name!r} exceeds maximum_vertices."
        )
    if n_cells_declared > policy.maximum_cells:
        raise ResourceReadError(
            "limit", f"CGNS zone {zone_name!r} exceeds maximum_cells."
        )

    points_raw = _read_zone_coordinates(zone_grp, n_points, phys_dim)
    zone_meta, ud_grp = _read_zone_user_metadata(zone_grp)
    ambient_dim = (
        phys_dim
        if zone_meta is None
        else int(zone_meta.get("ambient_dimension", phys_dim))
    )
    numeric_version = (
        "0" if zone_meta is None else str(zone_meta.get("numeric_version", "0"))
    )
    points = points_raw[:, :ambient_dim]
    ngon_faces, nface_cells, standard_cells, boundary_elements = (
        _read_zone_element_sections(zone_name, zone_grp, n_points, cell_dim, losses)
    )
    total_volume_cells = len(nface_cells) + len(standard_cells)
    if total_volume_cells == 0:
        raise ResourceReadError(
            "malformed", f"CGNS zone {zone_name!r} contains no volume cells."
        )
    point_global_ids, cell_global_ids, vpi_override, entity_global_ids = (
        _resolve_zone_identities(
            zone_name, n_points, total_volume_cells, zone_meta, ud_grp, losses
        )
    )
    if nface_cells:
        mesh, geometry, corner_point_indices, cell_order = _assemble_polyhedral_zone_mesh(
            points,
            point_global_ids,
            cell_global_ids,
            ngon_faces,
            nface_cells,
            zone_meta,
            vpi_override,
            entity_global_ids,
            numeric_version,
        )
    else:
        mesh, geometry, corner_point_indices, cell_order = _assemble_standard_zone_mesh(
            points,
            point_global_ids,
            cell_global_ids,
            standard_cells,
            zone_meta,
            vpi_override,
            entity_global_ids,
            numeric_version,
        )
    bcs_out, bc_patches_out = _decode_zone_bcs(
        zone_grp, mesh, n_points, corner_point_indices, boundary_elements, zone_meta
    )
    conns_out = _decode_zone_connectivities(zone_grp)
    attrs_out, preserved = _decode_zone_solutions(
        zone_grp,
        mesh,
        zone_meta,
        ud_grp,
        point_global_ids,
        corner_point_indices,
        cell_order,
        n_points,
        total_volume_cells,
        losses,
    )
    org_zones, org_labels, org_patches = _decode_zone_organization(
        mesh, zone_meta, ud_grp, bc_patches_out
    )
    return (
        CgnsZoneData(
            zone_name,
            mesh,
            geometry=geometry,
            attributes=attrs_out,
            zones=org_zones,
            labels=org_labels,
            patches=org_patches,
            boundary_conditions=bcs_out,
            connectivities=conns_out,
        ),
        preserved,
    )


def _resolve_base_coordinate_contract(
    base_grp: h5py.Group, policy: CgnsInteropPolicy, assumptions: list[str], /
) -> SpatialCoordinateContract:
    if _PHYDRAX_USER_DATA_NAME in base_grp and isinstance(
        base_grp[_PHYDRAX_USER_DATA_NAME], h5py.Group
    ):
        ud = base_grp[_PHYDRAX_USER_DATA_NAME]
        if "phydrax_coordinate_contract" in ud and isinstance(
            ud["phydrax_coordinate_contract"], h5py.Group
        ):
            raw = _cgns_data(ud["phydrax_coordinate_contract"]).astype(np.uint8).tobytes()
            return SpatialCoordinateContract.from_dict(json.loads(raw.decode("utf-8")))
    units_grp = _cgns_child_by_label(base_grp, "DimensionalUnits_t")
    if units_grp is not None:
        len_grp = _cgns_child_by_label(units_grp, "LengthUnits_t")
        if len_grp is not None:
            len_name = _cgns_string_data(len_grp)
            unit = _CGNS_LENGTH_UNITS.get(len_name)
            if unit is None:
                raise ResourceReadError(
                    "malformed", f"Unsupported CGNS LengthUnits {len_name!r}."
                )
            return SpatialCoordinateContract(
                unit,
                length_coordinate_kind=policy.coordinate_contract.length_coordinate_kind,
                coordinate_system=policy.coordinate_contract.coordinate_system,
                reference_frame=policy.coordinate_contract.reference_frame,
            )
    assumptions.append(
        f"coordinate-contract-supplied-by-caller:{policy.coordinate_contract.spatial_id}"
    )
    return policy.coordinate_contract


def read_cgns(
    path: str | os.PathLike[str],
    policy: CgnsInteropPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
) -> CgnsImportResult:
    """Read and validate a native CGNS/SIDS HDF5 file with bounded admission."""
    if not isinstance(policy, CgnsInteropPolicy):
        raise TypeError("policy must be CgnsInteropPolicy.")
    if trusted_root is None:
        source_path = Path(os.fspath(path)).expanduser().absolute()
        open_target: str | os.PathLike[str] = source_path.name
        root_dir: str | os.PathLike[str] = source_path.parent
    else:
        open_target = path
        root_dir = trusted_root

    with open_bounded_resource(
        open_target, trusted_root=root_dir, limits=policy.resource_limits()
    ) as resource:
        inspect_hdf5_resource(resource, limits=policy.hdf5_limits())
        source_id = content_source_identity("cgns", resource.manifest.content_sha256)
        resource.stream.seek(0)
        try:
            handle = h5py.File(resource.stream, mode="r")
        except (OSError, RuntimeError, ValueError) as error:
            raise ResourceReadError("malformed", "CGNS file cannot be opened.") from error
        with handle:
            if not _cgns_children_with_label(handle, "CGNSLibraryVersion_t"):
                raise ResourceReadError(
                    "malformed", "CGNS file lacks required CGNSLibraryVersion_t node."
                )
            bases = _cgns_children_with_label(handle, "CGNSBase_t")
            if not bases:
                raise ResourceReadError("malformed", "CGNS file lacks a CGNSBase_t node.")
            base_name, base_grp = bases[0]
            base_dims = _cgns_data(base_grp).reshape(-1).astype(np.int64, copy=False)
            if base_dims.size != 2:
                raise ResourceReadError(
                    "malformed", "CGNSBase_t must declare [cell_dim, phys_dim]."
                )
            cell_dim, phys_dim = int(base_dims[0]), int(base_dims[1])
            if not (1 <= cell_dim <= phys_dim <= 3):
                raise ResourceReadError(
                    "malformed", f"Invalid CGNSBase dimensions ({cell_dim}, {phys_dim})."
                )
            losses: list[AdapterLoss] = []
            assumptions: list[str] = []
            preserved: list[str] = []
            contract = _resolve_base_coordinate_contract(base_grp, policy, assumptions)
            zone_nodes = _cgns_children_with_label(base_grp, "Zone_t")
            if not zone_nodes:
                raise ResourceReadError(
                    "malformed", f"CGNS base {base_name!r} has no Zone_t nodes."
                )
            decoded_zones: list[CgnsZoneData] = []
            for zone_name, zone_grp in zone_nodes:
                z_data, z_preserved = _decode_cgns_zone(
                    zone_name, zone_grp, cell_dim, phys_dim, policy, losses
                )
                decoded_zones.append(z_data)
                preserved.extend(z_preserved)

    target_id = canonical_fingerprint(
        {"kind": "cgns-import-zones", "zones": [z.zone_data_id for z in decoded_zones]}
    )
    report = _build_report(
        "cgns-sids-hdf5",
        "phydrax-cgns-zones",
        source_id,
        target_id,
        losses,
        policy,
        preserved=preserved,
        assumptions=assumptions,
    )
    return CgnsImportResult(base_name, contract, decoded_zones, report, source_id)


# ---------------------------------------------------------------------------
# Native Byte-Level NativeMeshData Bridge (In-Memory CGNS/SIDS HDF5)
# ---------------------------------------------------------------------------

CGNS_NODE = 2
CGNS_BAR_5 = 40
CGNS_TRI_15 = 42
CGNS_QUAD_25 = 44
CGNS_TETRA_35 = 47
CGNS_HEXA_125 = 56

_PHYDRAX_FIELD_DATA_UD = "PhydraxFieldData"


def _cgns_tri_15_nodes() -> tuple[tuple[float, float], ...]:
    pts = (
        (0, 0),
        (4, 0),
        (0, 4),
        (1, 0),
        (2, 0),
        (3, 0),
        (3, 1),
        (2, 2),
        (1, 3),
        (0, 3),
        (0, 2),
        (0, 1),
        (1, 1),
        (2, 1),
        (1, 2),
    )
    return tuple((a / 4.0, b / 4.0) for a, b in pts)


def _cgns_quad_25_nodes() -> tuple[tuple[float, float], ...]:
    pts = (
        (0, 0),
        (4, 0),
        (4, 4),
        (0, 4),
        (1, 0),
        (2, 0),
        (3, 0),
        (4, 1),
        (4, 2),
        (4, 3),
        (3, 4),
        (2, 4),
        (1, 4),
        (0, 3),
        (0, 2),
        (0, 1),
        (1, 1),
        (2, 1),
        (3, 1),
        (3, 2),
        (3, 3),
        (2, 3),
        (1, 3),
        (1, 2),
        (2, 2),
    )
    return tuple((a / 4.0, b / 4.0) for a, b in pts)


def _cgns_tetra_35_nodes() -> tuple[tuple[float, float, float], ...]:
    corners = ((0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4))
    pts: list[tuple[int, int, int]] = list(corners)
    for a, b in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)):
        ca, cb = corners[a], corners[b]
        for s in (1, 2, 3):
            pts.append(
                (
                    ((4 - s) * ca[0] + s * cb[0]) // 4,
                    ((4 - s) * ca[1] + s * cb[1]) // 4,
                    ((4 - s) * ca[2] + s * cb[2]) // 4,
                )
            )
    for a, b, c in ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)):
        ca, cb, cc = corners[a], corners[b], corners[c]
        for wa, wb, wc in ((2, 1, 1), (1, 2, 1), (1, 1, 2)):
            pts.append(
                (
                    (wa * ca[0] + wb * cb[0] + wc * cc[0]) // 4,
                    (wa * ca[1] + wb * cb[1] + wc * cc[1]) // 4,
                    (wa * ca[2] + wb * cb[2] + wc * cc[2]) // 4,
                )
            )
    pts.append((1, 1, 1))
    return tuple((a / 4.0, b / 4.0, c / 4.0) for a, b, c in pts)


def _cgns_hexa_125_nodes() -> tuple[tuple[float, float, float], ...]:
    corners = (
        (0, 0, 0),
        (4, 0, 0),
        (4, 4, 0),
        (0, 4, 0),
        (0, 0, 4),
        (4, 0, 4),
        (4, 4, 4),
        (0, 4, 4),
    )
    pts: list[tuple[int, int, int]] = list(corners)
    edges = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
    )
    for a, b in edges:
        ca, cb = corners[a], corners[b]
        for s in (1, 2, 3):
            pts.append(
                (
                    ((4 - s) * ca[0] + s * cb[0]) // 4,
                    ((4 - s) * ca[1] + s * cb[1]) // 4,
                    ((4 - s) * ca[2] + s * cb[2]) // 4,
                )
            )
    faces = (
        (0, 3, 2, 1),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
        (4, 5, 6, 7),
    )
    for a, b, _c, d in faces:
        ca, cb, cd = corners[a], corners[b], corners[d]
        du = ((cb[0] - ca[0]) // 4, (cb[1] - ca[1]) // 4, (cb[2] - ca[2]) // 4)
        dv = ((cd[0] - ca[0]) // 4, (cd[1] - ca[1]) // 4, (cd[2] - ca[2]) // 4)
        for j in (1, 2, 3):
            for i in (1, 2, 3):
                pts.append(
                    (
                        ca[0] + i * du[0] + j * dv[0],
                        ca[1] + i * du[1] + j * dv[1],
                        ca[2] + i * du[2] + j * dv[2],
                    )
                )
    for k in (1, 2, 3):
        for j in (1, 2, 3):
            for i in (1, 2, 3):
                pts.append((i, j, k))
    return tuple((a / 4.0, b / 4.0, c / 4.0) for a, b, c in pts)


_CGNS_NATIVE_EXTRA_META: Mapping[int, tuple[str, int, bool, int, int, int]] = {
    CGNS_NODE: ("point", 1, False, 1, 1, 0),
    CGNS_BAR_5: ("interval", 4, False, 2, 5, 1),
    CGNS_TRI_15: ("triangle", 4, False, 3, 15, 2),
    CGNS_QUAD_25: ("quadrilateral", 4, False, 4, 25, 2),
    CGNS_TETRA_35: ("tetrahedron", 4, False, 4, 35, 3),
    CGNS_HEXA_125: ("hexahedron", 4, False, 8, 125, 3),
}

_CGNS_NATIVE_EXTRA_NODES: Mapping[int, tuple[tuple[float, ...], ...]] = {
    CGNS_BAR_5: ((0.0,), (1.0,), (0.25,), (0.5,), (0.75,)),
    CGNS_TRI_15: _cgns_tri_15_nodes(),
    CGNS_QUAD_25: _cgns_quad_25_nodes(),
    CGNS_TETRA_35: _cgns_tetra_35_nodes(),
    CGNS_HEXA_125: _cgns_hexa_125_nodes(),
}

_CGNS_NATIVE_CODE_TO_CELL: Mapping[int, str] = {
    CGNS_NODE: "vertex",
    CGNS_BAR_2: "line",
    CGNS_BAR_3: "line3",
    CGNS_BAR_4: "line4",
    CGNS_BAR_5: "line5",
    CGNS_TRI_3: "triangle",
    CGNS_TRI_6: "triangle6",
    CGNS_TRI_10: "triangle10",
    CGNS_TRI_15: "triangle15",
    CGNS_QUAD_4: "quad",
    CGNS_QUAD_8: "quad8",
    CGNS_QUAD_9: "quad9",
    CGNS_QUAD_16: "quad16",
    CGNS_QUAD_25: "quad25",
    CGNS_TETRA_4: "tetra",
    CGNS_TETRA_10: "tetra10",
    CGNS_TETRA_20: "tetra20",
    CGNS_TETRA_35: "tetra35",
    CGNS_PYRA_5: "pyramid",
    CGNS_PYRA_13: "pyramid13",
    CGNS_PYRA_14: "pyramid14",
    CGNS_PYRA_30: "pyramid30",
    CGNS_PENTA_6: "wedge",
    CGNS_PENTA_15: "wedge15",
    CGNS_PENTA_18: "wedge18",
    CGNS_PENTA_40: "wedge40",
    CGNS_HEXA_8: "hexahedron",
    CGNS_HEXA_20: "hexahedron20",
    CGNS_HEXA_27: "hexahedron27",
    CGNS_HEXA_64: "hexahedron64",
    CGNS_HEXA_125: "hexahedron125",
}

_CGNS_NATIVE_CELL_TO_CODE: Mapping[str, int] = {
    name: code for code, name in _CGNS_NATIVE_CODE_TO_CELL.items()
}

_CGNS_NATIVE_CODE_NAMES: Mapping[int, str] = {
    **_KIND_TO_CGNS_NAME,
    CGNS_NODE: "NODE",
    CGNS_BAR_5: "BAR_5",
    CGNS_TRI_15: "TRI_15",
    CGNS_QUAD_25: "QUAD_25",
    CGNS_TETRA_35: "TETRA_35",
    CGNS_HEXA_125: "HEXA_125",
}

_CGNS_VTK_LAGRANGE_KIND: Mapping[str, str] = {
    "VTK_LAGRANGE_CURVE": "interval",
    "VTK_LAGRANGE_TRIANGLE": "triangle",
    "VTK_LAGRANGE_QUADRILATERAL": "quadrilateral",
    "VTK_LAGRANGE_TETRAHEDRON": "tetrahedron",
    "VTK_LAGRANGE_HEXAHEDRON": "hexahedron",
    "VTK_LAGRANGE_WEDGE": "prism",
    "VTK_LAGRANGE_PYRAMID": "pyramid",
}


def _cgns_native_meta(code: int, /) -> tuple[str, int, bool, int, int, int]:
    if code in _CGNS_ELEMENT_META:
        return _CGNS_ELEMENT_META[code]
    if code in _CGNS_NATIVE_EXTRA_META:
        return _CGNS_NATIVE_EXTRA_META[code]
    raise ValueError(f"Unsupported CGNS element type code {code}.")


def _cgns_native_reference_nodes(code: int, /) -> np.ndarray:
    if code in _CGNS_REFERENCE_NODES:
        return np.asarray(_CGNS_REFERENCE_NODES[code], dtype=np.float64)
    if code in _CGNS_NATIVE_EXTRA_NODES:
        return np.asarray(_CGNS_NATIVE_EXTRA_NODES[code], dtype=np.float64)
    raise ValueError(f"Unsupported CGNS element type code {code}.")


@lru_cache(maxsize=64)
def _cgns_to_table_permutation(code: int, /) -> np.ndarray:
    if code == CGNS_NODE:
        return np.asarray((0,), dtype=np.int32)
    cell_type = _CGNS_NATIVE_CODE_TO_CELL[code]
    return _match_node_permutation(
        _cgns_native_reference_nodes(code),
        meshio_reference_nodes(cell_type),
    )


def _table_to_cgns_code_and_perm(cell_type: str, width: int, /) -> tuple[int, np.ndarray]:
    if cell_type in _CGNS_NATIVE_CELL_TO_CODE:
        code = _CGNS_NATIVE_CELL_TO_CODE[cell_type]
        expected = _cgns_native_meta(code)[4]
        if width != expected:
            raise ValueError(
                f"CGNS cell type {cell_type!r} expects {expected} nodes, got {width}."
            )
        return code, np.argsort(_cgns_to_table_permutation(code)).astype(np.int32)
    if cell_type in _CGNS_VTK_LAGRANGE_KIND:
        kind = _CGNS_VTK_LAGRANGE_KIND[cell_type]
        for code in _CGNS_NATIVE_CODE_TO_CELL:
            meta = _cgns_native_meta(code)
            if meta[0] == kind and not meta[2] and meta[4] == width:
                src_nodes = vtk_lagrange_reference_nodes(kind, meta[1])
                return code, _match_node_permutation(
                    src_nodes, _cgns_native_reference_nodes(code)
                )
        raise ValueError(
            f"Unsupported CGNS Lagrange cell {cell_type!r} with {width} nodes."
        )
    raise ValueError(f"Unsupported CGNS cell type {cell_type!r}.")


def _native_cgns_dtype_code(dtype: np.dtype[Any], /) -> str:
    table: Mapping[np.dtype[Any], str] = {
        np.dtype(np.bool_): "I1",
        np.dtype(np.int8): "I1",
        np.dtype(np.uint8): "U1",
        np.dtype(np.int16): "I2",
        np.dtype(np.uint16): "U2",
        np.dtype(np.int32): "I4",
        np.dtype(np.uint32): "U4",
        np.dtype(np.int64): "I8",
        np.dtype(np.uint64): "U8",
        np.dtype(np.float32): "R4",
        np.dtype(np.float64): "R8",
    }
    return table.get(dtype, _cgns_dtype_code(dtype))


def _read_cgns_native_coords(
    zone_grp: h5py.Group, n_points: int, phys_dim: int, /
) -> np.ndarray:
    gc_grp = _cgns_child_by_label(zone_grp, "GridCoordinates_t")
    if gc_grp is None:
        raise ValueError(f"CGNS zone {zone_grp.name!r} lacks GridCoordinates_t.")
    cols: list[np.ndarray] = []
    for axis_name in ("CoordinateX", "CoordinateY", "CoordinateZ")[:phys_dim]:
        if axis_name not in gc_grp or not isinstance(gc_grp[axis_name], h5py.Group):
            raise ValueError(f"CGNS zone {zone_grp.name!r} lacks {axis_name}.")
        col = _cgns_data(gc_grp[axis_name]).reshape((-1,))
        if col.shape[0] != n_points:
            raise ValueError(f"CGNS {axis_name} length mismatches zone vertex count.")
        cols.append(col)
    if not cols:
        return np.zeros((n_points, phys_dim), dtype=np.float64)
    return np.column_stack(cols)


def _decode_cgns_mixed_native_runs(
    sec_grp: h5py.Group, count: int, start_eid: int, n_points: int, /
) -> list[tuple[NativeCellBlock, int]]:
    entries = _decode_mixed_section(sec_grp, count, start_eid)
    out: list[tuple[NativeCellBlock, int]] = []
    idx = 0
    total = len(entries)
    while idx < total:
        code = entries[idx][1]
        end = idx + 1
        while end < total and entries[end][1] == code:
            end += 1
        conn = np.stack([entries[i][2] - 1 for i in range(idx, end)], axis=0).astype(
            np.int64
        )
        if conn.size and (np.any(conn < 0) or np.any(conn >= n_points)):
            raise ValueError("CGNS MIXED vertex index out of range.")
        perm = _cgns_to_table_permutation(code)
        cell_type = _CGNS_NATIVE_CODE_TO_CELL[code]
        edim = _cgns_native_meta(code)[5]
        out.append((NativeCellBlock(cell_type, conn[:, perm]), edim))
        idx = end
    return out


def _pack_cgns_polyhedron_block(
    ngon_faces: Mapping[int, np.ndarray],
    nface_cells: Sequence[np.ndarray],
    /,
) -> NativeCellBlock:
    streams: list[np.ndarray] = []
    vert_lists: list[np.ndarray] = []
    for signed_fids in nface_cells:
        stream: list[int] = [signed_fids.shape[0]]
        seen: set[int] = set()
        verts_ordered: list[int] = []
        for sfid_raw in signed_fids.tolist():
            sfid = int(sfid_raw)
            fid = abs(sfid)
            if fid not in ngon_faces:
                raise ValueError(f"CGNS NFACE_n references undeclared face ID {fid}.")
            loop = ngon_faces[fid][::-1] if sfid < 0 else ngon_faces[fid]
            stream.append(loop.shape[0])
            for v in loop.tolist():
                vi = int(v)
                stream.append(vi)
                if vi not in seen:
                    seen.add(vi)
                    verts_ordered.append(vi)
        streams.append(np.asarray(stream, dtype=np.int64))
        vert_lists.append(np.asarray(verts_ordered, dtype=np.int64))
    faces_flat = np.concatenate(streams) if streams else np.zeros((0,), dtype=np.int64)
    face_offs = np.cumsum(
        np.asarray([s.shape[0] for s in streams], dtype=np.int64), dtype=np.int64
    )
    widths = [v.shape[0] for v in vert_lists]
    if widths and all(w == widths[0] for w in widths):
        return NativeCellBlock(
            "polyhedron",
            np.stack(vert_lists, axis=0),
            faces=faces_flat,
            face_offsets=face_offs,
        )
    data_flat = (
        np.concatenate(vert_lists) if vert_lists else np.zeros((0,), dtype=np.int64)
    )
    v_offs = np.cumsum(np.asarray(widths, dtype=np.int64), dtype=np.int64)
    return NativeCellBlock(
        "polyhedron", data_flat, offsets=v_offs, faces=faces_flat, face_offsets=face_offs
    )


def _decode_cgns_native_sections(
    zone_grp: h5py.Group, n_points: int, /
) -> tuple[list[NativeCellBlock], list[int]]:
    raw_sections: list[tuple[int, int, int, h5py.Group]] = []
    for _, sec_grp in _cgns_children_with_label(zone_grp, "Elements_t"):
        etype, start_eid, count = _read_element_section_header(sec_grp)
        raw_sections.append((start_eid, etype, count, sec_grp))
    raw_sections.sort(key=lambda item: item[0])

    ngon_faces: dict[int, np.ndarray] = {}
    ngon_ordered: list[np.ndarray] = []
    nface_cells: list[np.ndarray] = []
    blocks: list[NativeCellBlock] = []
    block_dims: list[int] = []
    for start_eid, etype, count, sec_grp in raw_sections:
        if etype == CGNS_NGON_N:
            for offset_i, loop in enumerate(_decode_variable_section(sec_grp, count)):
                verts0 = (loop - 1).astype(np.int64)
                if verts0.size and (np.any(verts0 < 0) or np.any(verts0 >= n_points)):
                    raise ValueError("CGNS NGON_n vertex index out of range.")
                ngon_faces[start_eid + offset_i] = verts0
                ngon_ordered.append(verts0)
        elif etype == CGNS_NFACE_N:
            nface_cells.extend(_decode_variable_section(sec_grp, count))
        elif etype == CGNS_MIXED:
            for blk, edim in _decode_cgns_mixed_native_runs(
                sec_grp, count, start_eid, n_points
            ):
                blocks.append(blk)
                block_dims.append(edim)
        elif etype in _CGNS_NATIVE_CODE_TO_CELL:
            _, _, _, _, n_nodes, edim = _cgns_native_meta(etype)
            raw_conn = _cgns_data(sec_grp["ElementConnectivity"]).reshape((-1,))
            if raw_conn.shape[0] != count * n_nodes:
                raise ValueError(
                    f"CGNS section {sec_grp.name!r} connectivity size mismatch."
                )
            conn0 = raw_conn.astype(np.int64).reshape((count, n_nodes)) - 1
            if conn0.size and (np.any(conn0 < 0) or np.any(conn0 >= n_points)):
                raise ValueError(
                    f"CGNS section {sec_grp.name!r} vertex index out of range."
                )
            perm = _cgns_to_table_permutation(etype)
            blocks.append(
                NativeCellBlock(_CGNS_NATIVE_CODE_TO_CELL[etype], conn0[:, perm])
            )
            block_dims.append(edim)
        else:
            raise ValueError(f"Unsupported CGNS element type code {etype}.")

    if nface_cells:
        blocks.append(_pack_cgns_polyhedron_block(ngon_faces, nface_cells))
        block_dims.append(3)
    elif ngon_ordered:
        widths = [r.shape[0] for r in ngon_ordered]
        if all(w == widths[0] for w in widths):
            blocks.append(NativeCellBlock("polygon", np.stack(ngon_ordered, axis=0)))
        else:
            offs = np.cumsum(np.asarray(widths, dtype=np.int64), dtype=np.int64)
            blocks.append(
                NativeCellBlock("polygon", np.concatenate(ngon_ordered), offsets=offs)
            )
        block_dims.append(2)
    return blocks, block_dims


def _decode_cgns_native_solutions(
    zone_grp: h5py.Group,
    n_points: int,
    blocks: Sequence[NativeCellBlock],
    block_dims: Sequence[int],
    cell_dim: int,
    /,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, ...]]]:
    point_data: dict[str, np.ndarray] = {}
    cell_data: dict[str, tuple[np.ndarray, ...]] = {}
    total_cells = sum(blk.cell_count for blk in blocks)
    vol_cells = sum(
        blk.cell_count
        for blk, dim in zip(blocks, block_dims, strict=True)
        if dim == cell_dim
    )
    for _, sol_grp in _cgns_children_with_label(zone_grp, "FlowSolution_t"):
        loc_grp = _cgns_child_by_label(sol_grp, "GridLocation_t")
        grid_loc = "Vertex" if loc_grp is None else _cgns_string_data(loc_grp)
        for field_name, arr_grp in _cgns_children_with_label(sol_grp, "DataArray_t"):
            arr = _cgns_data(arr_grp)
            if grid_loc == "Vertex":
                if arr.ndim == 0 or arr.shape[0] != n_points:
                    raise ValueError(
                        f"CGNS Vertex field {field_name!r} leading extent mismatch."
                    )
                point_data[field_name] = arr
            elif grid_loc == "CellCenter":
                if arr.ndim == 0:
                    raise ValueError(
                        f"CGNS CellCenter field {field_name!r} cannot be 0D."
                    )
                if arr.shape[0] == total_cells:
                    per_block: list[np.ndarray] = []
                    cursor = 0
                    for blk in blocks:
                        per_block.append(arr[cursor : cursor + blk.cell_count])
                        cursor += blk.cell_count
                    cell_data[field_name] = tuple(per_block)
                elif arr.shape[0] == vol_cells:
                    per_block = []
                    cursor = 0
                    for blk, dim in zip(blocks, block_dims, strict=True):
                        if dim == cell_dim:
                            per_block.append(arr[cursor : cursor + blk.cell_count])
                            cursor += blk.cell_count
                        else:
                            per_block.append(
                                np.zeros(
                                    (blk.cell_count, *arr.shape[1:]), dtype=arr.dtype
                                )
                            )
                    cell_data[field_name] = tuple(per_block)
                else:
                    raise ValueError(
                        f"CGNS CellCenter field {field_name!r} length {arr.shape[0]} "
                        f"mismatches cell count {total_cells}."
                    )
    return point_data, cell_data


def _read_cgns_native_field_data(zone_grp: h5py.Group, /) -> dict[str, np.ndarray]:
    if _PHYDRAX_FIELD_DATA_UD not in zone_grp:
        return {}
    ud = zone_grp[_PHYDRAX_FIELD_DATA_UD]
    if not isinstance(ud, h5py.Group):
        return {}
    return {
        name: _cgns_data(arr_grp)
        for name, arr_grp in _cgns_children_with_label(ud, "DataArray_t")
    }


def decode_cgns_bytes(data: bytes, /) -> NativeMeshData:
    """Decode in-memory CGNS/SIDS HDF5 bytes into `NativeMeshData`."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("CGNS payload must be bytes.")
    try:
        handle = h5py.File(io.BytesIO(bytes(data)), mode="r")
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"CGNS payload cannot be opened: {error}") from error
    with handle:
        if not _cgns_children_with_label(handle, "CGNSLibraryVersion_t"):
            raise ValueError("CGNS file lacks required CGNSLibraryVersion_t node.")
        bases = _cgns_children_with_label(handle, "CGNSBase_t")
        if not bases:
            raise ValueError("CGNS file lacks a CGNSBase_t node.")
        _, base_grp = bases[0]
        base_dims = _cgns_data(base_grp).reshape((-1,)).astype(np.int64, copy=False)
        if base_dims.shape[0] != 2:
            raise ValueError("CGNSBase_t must declare [cell_dim, phys_dim].")
        cell_dim, phys_dim = int(base_dims[0]), int(base_dims[1])
        zone_nodes = _cgns_children_with_label(base_grp, "Zone_t")
        if not zone_nodes:
            raise ValueError("CGNS base has no Zone_t nodes.")
        zone_name, zone_grp = zone_nodes[0]
        ztype_grp = _cgns_child_by_label(zone_grp, "ZoneType_t")
        if ztype_grp is None or _cgns_string_data(ztype_grp) != "Unstructured":
            raise ValueError(
                f"CGNS zone {zone_name!r} must have ZoneType = Unstructured."
            )
        zone_size = _cgns_data(zone_grp).reshape((-1,)).astype(np.int64, copy=False)
        n_points = int(zone_size[0])
        points = _read_cgns_native_coords(zone_grp, n_points, phys_dim)
        blocks, block_dims = _decode_cgns_native_sections(zone_grp, n_points)
        point_data, cell_data = _decode_cgns_native_solutions(
            zone_grp, n_points, blocks, block_dims, cell_dim
        )
        field_data = _read_cgns_native_field_data(zone_grp)
    return NativeMeshData(
        points=points,
        cells=tuple(blocks),
        point_data=point_data,
        cell_data=cell_data,
        field_data=field_data,
    )


def _encode_cgns_native_polyhedron(
    zone_grp: h5py.Group,
    block: NativeCellBlock,
    block_idx: int,
    next_eid: int,
    n_points: int,
    /,
) -> int:
    if block.faces is None or block.face_offsets is None:
        raise ValueError(
            "Polyhedron NativeCellBlock requires faces and face_offsets for CGNS encoding."
        )
    face_loops: list[np.ndarray] = []
    cell_face_refs: list[list[int]] = []
    face_start = next_eid
    start = 0
    for stop_raw in block.face_offsets.tolist():
        stop = int(stop_raw)
        stream = np.asarray(block.faces[start:stop], dtype=np.int64)
        n_faces = int(stream[0])
        cursor = 1
        refs: list[int] = []
        for _ in range(n_faces):
            k = int(stream[cursor])
            cursor += 1
            loop = stream[cursor : cursor + k]
            if np.any(loop < 0) or np.any(loop >= n_points):
                raise ValueError("CGNS polyhedron face vertex index out of range.")
            cursor += k
            face_id = face_start + len(face_loops)
            face_loops.append(loop + 1)
            refs.append(face_id)
        cell_face_refs.append(refs)
        start = stop
    face_end = face_start + len(face_loops) - 1
    ngon_grp = _write_cgns_node(
        zone_grp,
        f"Elements_{block_idx:04d}_NGON",
        "Elements_t",
        "I4",
        data=np.asarray([CGNS_NGON_N, 0], dtype=np.int32),
    )
    _write_cgns_node(
        ngon_grp,
        "ElementRange",
        "IndexRange_t",
        "I8",
        data=np.asarray([face_start, face_end], dtype=np.int64),
    )
    f_offs = np.concatenate(
        (
            np.asarray([0], dtype=np.int64),
            np.cumsum(np.asarray([lp.shape[0] for lp in face_loops], dtype=np.int64)),
        )
    )
    _write_cgns_node(ngon_grp, "ElementStartOffset", "DataArray_t", "I8", data=f_offs)
    _write_cgns_node(
        ngon_grp,
        "ElementConnectivity",
        "DataArray_t",
        "I8",
        data=np.concatenate(face_loops),
    )
    cell_start = face_end + 1
    cell_end = cell_start + len(cell_face_refs) - 1
    nface_grp = _write_cgns_node(
        zone_grp,
        f"Elements_{block_idx:04d}_NFACE",
        "Elements_t",
        "I4",
        data=np.asarray([CGNS_NFACE_N, 0], dtype=np.int32),
    )
    _write_cgns_node(
        nface_grp,
        "ElementRange",
        "IndexRange_t",
        "I8",
        data=np.asarray([cell_start, cell_end], dtype=np.int64),
    )
    c_offs = np.concatenate(
        (
            np.asarray([0], dtype=np.int64),
            np.cumsum(np.asarray([len(r) for r in cell_face_refs], dtype=np.int64)),
        )
    )
    _write_cgns_node(nface_grp, "ElementStartOffset", "DataArray_t", "I8", data=c_offs)
    _write_cgns_node(
        nface_grp,
        "ElementConnectivity",
        "DataArray_t",
        "I8",
        data=np.asarray([fid for refs in cell_face_refs for fid in refs], dtype=np.int64),
    )
    return cell_end + 1


def _encode_cgns_native_block(
    zone_grp: h5py.Group,
    block: NativeCellBlock,
    block_idx: int,
    next_eid: int,
    n_points: int,
    /,
) -> int:
    if block.cell_count == 0:
        return next_eid
    if block.cell_type == "polyhedron" or block.cell_type.startswith("polyhedron"):
        return _encode_cgns_native_polyhedron(
            zone_grp, block, block_idx, next_eid, n_points
        )
    if block.cell_type == "polygon" or block.cell_type.startswith("polygon"):
        if block.offsets is not None:
            flat = np.asarray(block.data, dtype=np.int64)
            offs = np.concatenate((np.asarray([0], dtype=np.int64), block.offsets))
        else:
            mat = np.asarray(block.data, dtype=np.int64)
            flat = mat.reshape((-1,))
            offs = np.arange(0, block.cell_count + 1, dtype=np.int64) * mat.shape[1]
        if flat.size and (np.any(flat < 0) or np.any(flat >= n_points)):
            raise ValueError("CGNS polygon vertex index out of range.")
        end_eid = next_eid + block.cell_count - 1
        sec = _write_cgns_node(
            zone_grp,
            f"Elements_{block_idx:04d}_NGON",
            "Elements_t",
            "I4",
            data=np.asarray([CGNS_NGON_N, 0], dtype=np.int32),
        )
        _write_cgns_node(
            sec,
            "ElementRange",
            "IndexRange_t",
            "I8",
            data=np.asarray([next_eid, end_eid], dtype=np.int64),
        )
        _write_cgns_node(sec, "ElementStartOffset", "DataArray_t", "I8", data=offs)
        _write_cgns_node(sec, "ElementConnectivity", "DataArray_t", "I8", data=flat + 1)
        return end_eid + 1
    if block.offsets is not None or block.faces is not None:
        raise ValueError(
            f"Non-polygonal CGNS block {block.cell_type!r} cannot be ragged."
        )
    code, perm = _table_to_cgns_code_and_perm(block.cell_type, block.data.shape[1])
    mat = np.asarray(block.data, dtype=np.int64)
    if mat.size and (np.any(mat < 0) or np.any(mat >= n_points)):
        raise ValueError("CGNS element connectivity contains out-of-range point index.")
    cgns_conn = (mat[:, perm] + 1).reshape((-1,))
    end_eid = next_eid + block.cell_count - 1
    sec_grp = _write_cgns_node(
        zone_grp,
        f"Elements_{block_idx:04d}_{_CGNS_NATIVE_CODE_NAMES[code]}",
        "Elements_t",
        "I4",
        data=np.asarray([code, 0], dtype=np.int32),
    )
    _write_cgns_node(
        sec_grp,
        "ElementRange",
        "IndexRange_t",
        "I8",
        data=np.asarray([next_eid, end_eid], dtype=np.int64),
    )
    _write_cgns_node(sec_grp, "ElementConnectivity", "DataArray_t", "I8", data=cgns_conn)
    return end_eid + 1


def _native_cgns_block_dimension(block: NativeCellBlock, /) -> int:
    if block.cell_type == "polyhedron" or block.cell_type.startswith("polyhedron"):
        return 3
    if block.cell_type == "polygon" or block.cell_type.startswith("polygon"):
        return 2
    code, _ = _table_to_cgns_code_and_perm(block.cell_type, block.data.shape[1])
    return _cgns_native_meta(code)[5]


def encode_cgns_bytes(
    mesh: NativeMeshData,
    /,
    *,
    binary: bool | None = None,
) -> bytes:
    """Encode `NativeMeshData` into in-memory CGNS/SIDS HDF5 bytes."""
    if not isinstance(mesh, NativeMeshData):
        raise TypeError("mesh must be NativeMeshData.")
    if binary is False:
        raise ValueError("CGNS only supports binary HDF5 encoding.")
    if binary is not None and not isinstance(binary, bool):
        raise TypeError("binary must be a boolean or None.")

    raw_pts = np.asarray(mesh.points)
    if raw_pts.ndim != 2 or raw_pts.shape[1] not in (1, 2, 3):
        raise ValueError("CGNS points must have 1, 2, or 3 spatial dimensions.")
    pts_dtype = (
        raw_pts.dtype
        if raw_pts.dtype in (np.dtype(np.float32), np.dtype(np.float64))
        else np.dtype(np.float64)
    )
    points = np.ascontiguousarray(raw_pts, dtype=pts_dtype)
    dims = [_native_cgns_block_dimension(blk) for blk in mesh.cells]
    max_dim = max(dims, default=points.shape[1])
    cell_dim = max(1, min(3, max_dim))
    phys_dim = max(cell_dim, points.shape[1])
    n_points = points.shape[0]
    total_cells = sum(blk.cell_count for blk in mesh.cells)

    buffer = io.BytesIO()
    with h5py.File(buffer, mode="w") as handle:
        handle.attrs["name"] = np.bytes_(b"HDF5 MotherNode")
        handle.attrs["label"] = np.bytes_(b"Root Node of HDF5 File")
        handle.attrs["type"] = np.bytes_(b"MT")
        handle.attrs["format"] = np.bytes_(b"IEEE_LITTLE_32")
        hdf5_ver = f"HDF5 Version {h5py.version.hdf5_version}".encode("ascii")
        handle.attrs["hdf5version"] = np.bytes_(hdf5_ver)
        _write_cgns_node(
            handle,
            "CGNSLibraryVersion",
            "CGNSLibraryVersion_t",
            "R4",
            data=np.asarray([4.4], dtype=np.float32),
        )
        base_grp = _write_cgns_node(
            handle,
            "Base",
            "CGNSBase_t",
            "I4",
            data=np.asarray([cell_dim, phys_dim], dtype=np.int32),
        )
        zone_grp = _write_cgns_node(
            base_grp,
            "Zone",
            "Zone_t",
            "I4",
            data=np.asarray([[n_points, total_cells, 0]], dtype=np.int32),
        )
        _write_cgns_string_node(zone_grp, "ZoneType", "ZoneType_t", "Unstructured")
        gc_grp = _write_cgns_node(zone_grp, "GridCoordinates", "GridCoordinates_t", "MT")
        coord_type = _native_cgns_dtype_code(pts_dtype)
        for ax, axis_name in enumerate(
            ("CoordinateX", "CoordinateY", "CoordinateZ")[:phys_dim]
        ):
            col = (
                points[:, ax]
                if ax < points.shape[1]
                else np.zeros((n_points,), dtype=pts_dtype)
            )
            _write_cgns_node(
                gc_grp,
                axis_name,
                "DataArray_t",
                coord_type,
                data=np.ascontiguousarray(col),
            )
        next_eid = 1
        for block_idx, block in enumerate(mesh.cells):
            next_eid = _encode_cgns_native_block(
                zone_grp, block, block_idx, next_eid, n_points
            )
        if mesh.point_data:
            v_sol = _write_cgns_node(
                zone_grp, "FlowSolution_Vertex", "FlowSolution_t", "MT"
            )
            _write_cgns_string_node(v_sol, "GridLocation", "GridLocation_t", "Vertex")
            for name, arr in mesh.point_data.items():
                _write_cgns_node(
                    v_sol,
                    name,
                    "DataArray_t",
                    _native_cgns_dtype_code(arr.dtype),
                    data=np.ascontiguousarray(arr),
                )
        if mesh.cell_data:
            c_sol = _write_cgns_node(
                zone_grp, "FlowSolution_CellCenter", "FlowSolution_t", "MT"
            )
            _write_cgns_string_node(c_sol, "GridLocation", "GridLocation_t", "CellCenter")
            for name, block_arrs in mesh.cell_data.items():
                if block_arrs:
                    combined = np.ascontiguousarray(np.concatenate(block_arrs, axis=0))
                    _write_cgns_node(
                        c_sol,
                        name,
                        "DataArray_t",
                        _native_cgns_dtype_code(combined.dtype),
                        data=combined,
                    )
        if mesh.field_data:
            ud = _write_cgns_node(
                zone_grp, _PHYDRAX_FIELD_DATA_UD, "UserDefinedData_t", "MT"
            )
            for name, arr in mesh.field_data.items():
                _write_cgns_node(
                    ud,
                    name,
                    "DataArray_t",
                    _native_cgns_dtype_code(arr.dtype),
                    data=np.ascontiguousarray(arr),
                )
    return buffer.getvalue()


__all__ = [
    "CgnsBCType",
    "CgnsBoundaryCondition",
    "CgnsConnectivityKind",
    "CgnsExportResult",
    "CgnsGridConnectivity",
    "CgnsGridLocation",
    "CgnsImportResult",
    "CgnsInteropPolicy",
    "CgnsOversetLink",
    "CgnsPeriodicTransform",
    "CgnsZoneData",
    "decode_cgns_bytes",
    "encode_cgns_bytes",
    "read_cgns",
    "write_cgns",
]
