#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native bounded VTKHDF UnstructuredGrid codec on h5py (zero meshio)."""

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
from .._fingerprint import canonical_fingerprint
from .._hdf5_resource import HDF5Limits, inspect_hdf5_resource
from .._meshcore import _codecs as _native_codecs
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
from ..units import UnitDefinition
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


VtkHdfPolyhedronEncoding: TypeAlias = Literal["face_stream", "explicit_faces"]

# Official VTK cell type identifiers (vtkCellType.h).
VTK_LINE = 3
VTK_TRIANGLE = 5
VTK_POLYGON = 7
VTK_QUAD = 9
VTK_TETRA = 10
VTK_HEXAHEDRON = 12
VTK_WEDGE = 13
VTK_PYRAMID = 14
VTK_QUADRATIC_EDGE = 21
VTK_QUADRATIC_TRIANGLE = 22
VTK_QUADRATIC_QUAD = 23
VTK_QUADRATIC_TETRA = 24
VTK_QUADRATIC_HEXAHEDRON = 25
VTK_QUADRATIC_WEDGE = 26
VTK_QUADRATIC_PYRAMID = 27
VTK_BIQUADRATIC_QUAD = 28
VTK_TRIQUADRATIC_HEXAHEDRON = 29
VTK_BIQUADRATIC_QUADRATIC_WEDGE = 32
VTK_TRIQUADRATIC_PYRAMID = 37
VTK_POLYHEDRON = 42
VTK_LAGRANGE_CURVE = 68
VTK_LAGRANGE_TRIANGLE = 69
VTK_LAGRANGE_QUADRILATERAL = 70
VTK_LAGRANGE_TETRAHEDRON = 71
VTK_LAGRANGE_HEXAHEDRON = 72
VTK_LAGRANGE_WEDGE = 73
VTK_LAGRANGE_PYRAMID = 74

_POINT_GLOBAL_IDS_NAME = "phydrax_point_global_ids"
_CELL_GLOBAL_IDS_NAME = "phydrax_cell_global_ids"
_METADATA_FIELD_NAME = "phydrax_metadata"
_VERTEX_INDICES_FIELD_NAME = "phydrax_vertex_point_indices"
_BASE_VERTEX_IDS_FIELD_NAME = "phydrax_base_vertex_global_ids"
_ENTITY_IDS_PREFIX = "phydrax_entity_global_ids_d"

_QUALIFIED_FAMILIES: dict[str, str] = {
    "simplex:1": "interval",
    "simplex:2": "triangle",
    "simplex:3": "tetrahedron",
    "tensor:1": "interval",
    "tensor:2": "quadrilateral",
    "tensor:3": "hexahedron",
}

_LAGRANGE_TYPE_TO_KIND: dict[int, str] = {
    VTK_LAGRANGE_CURVE: "interval",
    VTK_LAGRANGE_TRIANGLE: "triangle",
    VTK_LAGRANGE_QUADRILATERAL: "quadrilateral",
    VTK_LAGRANGE_TETRAHEDRON: "tetrahedron",
    VTK_LAGRANGE_HEXAHEDRON: "hexahedron",
    VTK_LAGRANGE_WEDGE: "prism",
    VTK_LAGRANGE_PYRAMID: "pyramid",
}

_KIND_TO_LAGRANGE_TYPE: dict[str, int] = {
    kind: code for code, kind in _LAGRANGE_TYPE_TO_KIND.items()
}

_KIND_TO_LINEAR_TYPE: dict[str, int] = {
    "interval": VTK_LINE,
    "triangle": VTK_TRIANGLE,
    "quadrilateral": VTK_QUAD,
    "tetrahedron": VTK_TETRA,
    "hexahedron": VTK_HEXAHEDRON,
    "prism": VTK_WEDGE,
    "pyramid": VTK_PYRAMID,
}

_KIND_TO_QUADRATIC_TYPE: dict[str, int] = {
    "interval": VTK_QUADRATIC_EDGE,
    "triangle": VTK_QUADRATIC_TRIANGLE,
    "quadrilateral": VTK_BIQUADRATIC_QUAD,
    "tetrahedron": VTK_QUADRATIC_TETRA,
    "hexahedron": VTK_TRIQUADRATIC_HEXAHEDRON,
    "prism": VTK_BIQUADRATIC_QUADRATIC_WEDGE,
    "pyramid": VTK_TRIQUADRATIC_PYRAMID,
}

_KIND_TO_SERENDIPITY_TYPE: dict[str, int] = {
    "quadrilateral": VTK_QUADRATIC_QUAD,
    "hexahedron": VTK_QUADRATIC_HEXAHEDRON,
    "prism": VTK_QUADRATIC_WEDGE,
    "pyramid": VTK_QUADRATIC_PYRAMID,
}

# Fixed VTK cell descriptor: (cell_kind, order, serendipity, corner_count, node_count).
_FIXED_VTK_CELLS: dict[int, tuple[str, int, bool, int, int]] = {
    VTK_LINE: ("interval", 1, False, 2, 2),
    VTK_TRIANGLE: ("triangle", 1, False, 3, 3),
    VTK_QUAD: ("quadrilateral", 1, False, 4, 4),
    VTK_TETRA: ("tetrahedron", 1, False, 4, 4),
    VTK_HEXAHEDRON: ("hexahedron", 1, False, 8, 8),
    VTK_WEDGE: ("prism", 1, False, 6, 6),
    VTK_PYRAMID: ("pyramid", 1, False, 5, 5),
    VTK_QUADRATIC_EDGE: ("interval", 2, False, 2, 3),
    VTK_QUADRATIC_TRIANGLE: ("triangle", 2, False, 3, 6),
    VTK_QUADRATIC_QUAD: ("quadrilateral", 2, True, 4, 8),
    VTK_QUADRATIC_TETRA: ("tetrahedron", 2, False, 4, 10),
    VTK_QUADRATIC_HEXAHEDRON: ("hexahedron", 2, True, 8, 20),
    VTK_QUADRATIC_WEDGE: ("prism", 2, True, 6, 15),
    VTK_QUADRATIC_PYRAMID: ("pyramid", 2, True, 5, 13),
    VTK_BIQUADRATIC_QUAD: ("quadrilateral", 2, False, 4, 9),
    VTK_TRIQUADRATIC_HEXAHEDRON: ("hexahedron", 2, False, 8, 27),
    VTK_BIQUADRATIC_QUADRATIC_WEDGE: ("prism", 2, False, 6, 18),
    VTK_TRIQUADRATIC_PYRAMID: ("pyramid", 2, False, 5, 14),
}

_KIND_DIMENSION: dict[str, int] = {
    "interval": 1,
    "triangle": 2,
    "quadrilateral": 2,
    "polygon": 2,
    "tetrahedron": 3,
    "hexahedron": 3,
    "prism": 3,
    "pyramid": 3,
    "polyhedron": 3,
}

_KIND_CORNER_COUNT: dict[str, int] = {
    "interval": 2,
    "triangle": 3,
    "quadrilateral": 4,
    "tetrahedron": 4,
    "hexahedron": 8,
    "prism": 6,
    "pyramid": 5,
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


def _nonnegative_int(value: int, name: str, /) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be a non-negative integer.")
    return result


# ---------------------------------------------------------------------------
# Self-contained VTK reference node generators & equispaced/serendipity specs
# ---------------------------------------------------------------------------


def _vtk_triangle_lattice(order: int, /) -> list[tuple[int, int]]:
    nodes: list[tuple[int, int]] = []
    q = order
    oi = 0
    oj = 0
    while q > 0:
        nodes.extend(((oi, oj), (oi + q, oj), (oi, oj + q)))
        nodes.extend((oi + t, oj) for t in range(1, q))
        nodes.extend((oi + q - t, oj + t) for t in range(1, q))
        nodes.extend((oi, oj + q - t) for t in range(1, q))
        q -= 3
        oi += 1
        oj += 1
    if q == 0:
        nodes.append((oi, oj))
    return nodes


def _vtk_triangle_face_interior(
    order: int,
    v0: tuple[int, int, int],
    v1: tuple[int, int, int],
    v2: tuple[int, int, int],
    /,
) -> list[tuple[int, int, int]]:
    if order < 3:
        return []
    inner = _vtk_triangle_lattice(order - 3)
    result: list[tuple[int, int, int]] = []
    for a, b in inner:
        w1 = a + 1
        w2 = b + 1
        w0 = order - w1 - w2
        result.append(
            (
                (w0 * v0[0] + w1 * v1[0] + w2 * v2[0]) // order,
                (w0 * v0[1] + w1 * v1[1] + w2 * v2[1]) // order,
                (w0 * v0[2] + w1 * v1[2] + w2 * v2[2]) // order,
            )
        )
    return result


def _vtk_tetra_lattice(order: int, /) -> list[tuple[int, int, int]]:
    nodes: list[tuple[int, int, int]] = []
    q = order
    oi = oj = ok = 0
    while q > 0:
        c0 = (oi, oj, ok)
        c1 = (oi + q, oj, ok)
        c2 = (oi, oj + q, ok)
        c3 = (oi, oj, ok + q)
        nodes.extend((c0, c1, c2, c3))
        nodes.extend((oi + t, oj, ok) for t in range(1, q))
        nodes.extend((oi + q - t, oj + t, ok) for t in range(1, q))
        nodes.extend((oi, oj + q - t, ok) for t in range(1, q))
        nodes.extend((oi, oj, ok + t) for t in range(1, q))
        nodes.extend((oi + q - t, oj, ok + t) for t in range(1, q))
        nodes.extend((oi, oj + q - t, ok + t) for t in range(1, q))
        for f0, f1, f2 in (
            (c0, c1, c3),
            (c1, c2, c3),
            (c2, c0, c3),
            (c0, c2, c1),
        ):
            nodes.extend(_vtk_triangle_face_interior(q, f0, f1, f2))
        q -= 4
        oi += 1
        oj += 1
        ok += 1
    if q == 0:
        nodes.append((oi, oj, ok))
    return nodes


def _vtk_lagrange_quad_nodes(order: int, /) -> np.ndarray:
    p = order
    pts: list[tuple[int, int]] = [(0, 0), (p, 0), (p, p), (0, p)]
    pts.extend((t, 0) for t in range(1, p))
    pts.extend((p, t) for t in range(1, p))
    pts.extend((t, p) for t in range(1, p))
    pts.extend((0, t) for t in range(1, p))
    pts.extend((i, j) for j in range(1, p) for i in range(1, p))
    return np.asarray(pts, dtype=np.float64) / float(p)


def _vtk_lagrange_hex_nodes(order: int, /) -> np.ndarray:
    p = order
    pts: list[tuple[int, int, int]] = [
        (0, 0, 0),
        (p, 0, 0),
        (p, p, 0),
        (0, p, 0),
        (0, 0, p),
        (p, 0, p),
        (p, p, p),
        (0, p, p),
    ]
    pts.extend((t, 0, 0) for t in range(1, p))
    pts.extend((p, t, 0) for t in range(1, p))
    pts.extend((t, p, 0) for t in range(1, p))
    pts.extend((0, t, 0) for t in range(1, p))
    pts.extend((t, 0, p) for t in range(1, p))
    pts.extend((p, t, p) for t in range(1, p))
    pts.extend((t, p, p) for t in range(1, p))
    pts.extend((0, t, p) for t in range(1, p))
    pts.extend((0, 0, t) for t in range(1, p))
    pts.extend((p, 0, t) for t in range(1, p))
    pts.extend((0, p, t) for t in range(1, p))
    pts.extend((p, p, t) for t in range(1, p))
    pts.extend((0, j, k) for k in range(1, p) for j in range(1, p))
    pts.extend((p, j, k) for k in range(1, p) for j in range(1, p))
    pts.extend((i, 0, k) for k in range(1, p) for i in range(1, p))
    pts.extend((i, p, k) for k in range(1, p) for i in range(1, p))
    pts.extend((i, j, 0) for j in range(1, p) for i in range(1, p))
    pts.extend((i, j, p) for j in range(1, p) for i in range(1, p))
    pts.extend((i, j, k) for k in range(1, p) for j in range(1, p) for i in range(1, p))
    return np.asarray(pts, dtype=np.float64) / float(p)


def _vtk_lagrange_wedge_nodes(order: int, /) -> np.ndarray:
    """VTK_LAGRANGE_WEDGE in Phydrax prism coordinates (VTK v1=(0,1,0), v2=(1,0,0))."""
    p = order
    pts: list[tuple[int, int, int]] = [
        (0, 0, 0),
        (0, p, 0),
        (p, 0, 0),
        (0, 0, p),
        (0, p, p),
        (p, 0, p),
    ]
    pts.extend((0, t, 0) for t in range(1, p))
    pts.extend((t, p - t, 0) for t in range(1, p))
    pts.extend((p - t, 0, 0) for t in range(1, p))
    pts.extend((0, t, p) for t in range(1, p))
    pts.extend((t, p - t, p) for t in range(1, p))
    pts.extend((p - t, 0, p) for t in range(1, p))
    pts.extend((0, 0, t) for t in range(1, p))
    pts.extend((0, p, t) for t in range(1, p))
    pts.extend((p, 0, t) for t in range(1, p))
    inner_tri = _vtk_triangle_lattice(p - 3) if p >= 3 else []
    pts.extend((b + 1, a + 1, 0) for a, b in inner_tri)
    pts.extend((b + 1, a + 1, p) for a, b in inner_tri)
    pts.extend((0, t, k) for k in range(1, p) for t in range(1, p))
    pts.extend((t, p - t, k) for k in range(1, p) for t in range(1, p))
    pts.extend((t, 0, k) for k in range(1, p) for t in range(1, p))
    for k in range(1, p):
        pts.extend((b + 1, a + 1, k) for a, b in inner_tri)
    return np.asarray(pts, dtype=np.float64) / float(p)


def _pyramid_lattice_to_ref(
    i: int, j: int, k: int, order: int, /
) -> tuple[float, float, float]:
    z = float(k) / float(order)
    if k == order:
        return (0.5, 0.5, 1.0)
    span = order - k
    u = float(i) / float(span)
    v = float(j) / float(span)
    scale = 1.0 - z
    return (scale * u + 0.5 * z, scale * v + 0.5 * z, z)


def _vtk_lagrange_pyramid_nodes(order: int, /) -> np.ndarray:
    p = order
    ijk: list[tuple[int, int, int]] = [
        (0, 0, 0),
        (p, 0, 0),
        (p, p, 0),
        (0, p, 0),
        (0, 0, p),
    ]
    ijk.extend((t, 0, 0) for t in range(1, p))
    ijk.extend((p, t, 0) for t in range(1, p))
    ijk.extend((t, p, 0) for t in range(1, p))
    ijk.extend((0, t, 0) for t in range(1, p))
    ijk.extend((0, 0, t) for t in range(1, p))
    ijk.extend((p - t, 0, t) for t in range(1, p))
    ijk.extend((p - t, p - t, t) for t in range(1, p))
    ijk.extend((0, p - t, t) for t in range(1, p))
    ijk.extend((i, j, 0) for j in range(1, p) for i in range(1, p))
    if p >= 3:
        inner_tri = _vtk_triangle_lattice(p - 3)
        ijk.extend((a + 1, 0, b + 1) for a, b in inner_tri)
        ijk.extend((p - (b + 1), a + 1, b + 1) for a, b in inner_tri)
        ijk.extend((p - (b + 1) - (a + 1), p - (b + 1), b + 1) for a, b in inner_tri)
        ijk.extend((0, p - (b + 1) - (a + 1), b + 1) for a, b in inner_tri)
    ijk.extend(
        (i, j, k)
        for k in range(1, p - 1)
        for j in range(1, p - k)
        for i in range(1, p - k)
    )
    return np.asarray(
        [_pyramid_lattice_to_ref(i, j, k, p) for i, j, k in ijk], dtype=np.float64
    )


@lru_cache(maxsize=128)
def _vtk_lagrange_reference_nodes(cell_kind: str, order: int, /) -> np.ndarray:
    if order < 1:
        raise ValueError("Lagrange element order must be at least 1.")
    match cell_kind:
        case "interval":
            pts = [0, order, *range(1, order)]
            return np.asarray(pts, dtype=np.float64)[:, None] / float(order)
        case "triangle":
            return np.asarray(_vtk_triangle_lattice(order), dtype=np.float64) / float(
                order
            )
        case "quadrilateral":
            return _vtk_lagrange_quad_nodes(order)
        case "tetrahedron":
            return np.asarray(_vtk_tetra_lattice(order), dtype=np.float64) / float(order)
        case "hexahedron":
            return _vtk_lagrange_hex_nodes(order)
        case "prism":
            return _vtk_lagrange_wedge_nodes(order)
        case "pyramid":
            return _vtk_lagrange_pyramid_nodes(order)
        case _:
            raise ValueError(f"Unsupported VTK Lagrange cell kind {cell_kind!r}.")


def _vtk_lagrange_node_count(cell_kind: str, order: int, /) -> int:
    match cell_kind:
        case "interval":
            return order + 1
        case "triangle":
            return (order + 1) * (order + 2) // 2
        case "quadrilateral":
            return (order + 1) ** 2
        case "tetrahedron":
            return (order + 1) * (order + 2) * (order + 3) // 6
        case "hexahedron":
            return (order + 1) ** 3
        case "prism":
            return ((order + 1) * (order + 2) // 2) * (order + 1)
        case "pyramid":
            return (order + 1) * (order + 2) * (2 * order + 3) // 6
        case _:
            raise ValueError(f"Unsupported Lagrange cell kind {cell_kind!r}.")


def _infer_lagrange_order(cell_kind: str, node_count: int, /) -> int:
    for order in range(1, 33):
        if _vtk_lagrange_node_count(cell_kind, order) == node_count:
            return order
    raise ValueError(
        f"Node count {node_count} does not correspond to a valid {cell_kind} Lagrange order."
    )


_VTK_FIXED_REFERENCE_NODES: dict[int, tuple[tuple[float, ...], ...]] = {
    VTK_LINE: ((0.0,), (1.0,)),
    VTK_QUADRATIC_EDGE: ((0.0,), (1.0,), (0.5,)),
    VTK_TRIANGLE: ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
    VTK_QUADRATIC_TRIANGLE: (
        (0.0, 0.0),
        (1.0, 0.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (0.5, 0.5),
        (0.0, 0.5),
    ),
    VTK_QUAD: ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
    VTK_QUADRATIC_QUAD: (
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (0.5, 0.0),
        (1.0, 0.5),
        (0.5, 1.0),
        (0.0, 0.5),
    ),
    VTK_BIQUADRATIC_QUAD: (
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
    VTK_TETRA: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    ),
    VTK_QUADRATIC_TETRA: (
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
    VTK_HEXAHEDRON: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ),
    VTK_QUADRATIC_HEXAHEDRON: (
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
        (0.5, 0.0, 1.0),
        (1.0, 0.5, 1.0),
        (0.5, 1.0, 1.0),
        (0.0, 0.5, 1.0),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.5),
        (1.0, 1.0, 0.5),
        (0.0, 1.0, 0.5),
    ),
    VTK_TRIQUADRATIC_HEXAHEDRON: (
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
        (0.5, 0.0, 1.0),
        (1.0, 0.5, 1.0),
        (0.5, 1.0, 1.0),
        (0.0, 0.5, 1.0),
        (0.0, 0.0, 0.5),
        (1.0, 0.0, 0.5),
        (1.0, 1.0, 0.5),
        (0.0, 1.0, 0.5),
        (0.0, 0.5, 0.5),
        (1.0, 0.5, 0.5),
        (0.5, 0.0, 0.5),
        (0.5, 1.0, 0.5),
        (0.5, 0.5, 0.0),
        (0.5, 0.5, 1.0),
        (0.5, 0.5, 0.5),
    ),
    # VTK wedge bottom triangle (0,1,2) has outward normal -z: v1=(0,1,0), v2=(1,0,0).
    VTK_WEDGE: (
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (1.0, 0.0, 1.0),
    ),
    VTK_QUADRATIC_WEDGE: (
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 0.5, 0.0),
        (0.5, 0.5, 0.0),
        (0.5, 0.0, 0.0),
        (0.0, 0.5, 1.0),
        (0.5, 0.5, 1.0),
        (0.5, 0.0, 1.0),
        (0.0, 0.0, 0.5),
        (0.0, 1.0, 0.5),
        (1.0, 0.0, 0.5),
    ),
    VTK_BIQUADRATIC_QUADRATIC_WEDGE: (
        (0.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (1.0, 0.0, 1.0),
        (0.0, 0.5, 0.0),
        (0.5, 0.5, 0.0),
        (0.5, 0.0, 0.0),
        (0.0, 0.5, 1.0),
        (0.5, 0.5, 1.0),
        (0.5, 0.0, 1.0),
        (0.0, 0.0, 0.5),
        (0.0, 1.0, 0.5),
        (1.0, 0.0, 0.5),
        (0.0, 0.5, 0.5),
        (0.5, 0.5, 0.5),
        (0.5, 0.0, 0.5),
    ),
    VTK_PYRAMID: (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.5, 0.5, 1.0),
    ),
    VTK_QUADRATIC_PYRAMID: (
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
    VTK_TRIQUADRATIC_PYRAMID: (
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
}


def _vtk_reference_nodes(vtk_type: int, node_count: int, /) -> np.ndarray:
    if vtk_type in _VTK_FIXED_REFERENCE_NODES:
        nodes = np.asarray(_VTK_FIXED_REFERENCE_NODES[vtk_type], dtype=np.float64)
        if nodes.shape[0] != node_count:
            raise ValueError(
                f"VTK cell type {vtk_type} expects {nodes.shape[0]} nodes, got {node_count}."
            )
        return nodes
    if vtk_type in _LAGRANGE_TYPE_TO_KIND:
        kind = _LAGRANGE_TYPE_TO_KIND[vtk_type]
        return _vtk_lagrange_reference_nodes(
            kind, _infer_lagrange_order(kind, node_count)
        )
    raise ValueError(f"Unsupported VTK cell type {vtk_type}.")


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
                "Reference node ordering does not match equispaced VTK nodes."
            )
        perm.append(int(matches[0]))
    return np.asarray(perm, dtype=np.int32)


def _serendipity_q8_tabulate(points: Array, /) -> tuple[Array, Array]:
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


def _serendipity_h20_tabulate(points: Array, /) -> tuple[Array, Array]:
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
                0.25 * (1.0 - xi * xi) * (1.0 - eta) * (1.0 + zeta),
                0.25 * (1.0 + xi) * (1.0 - eta * eta) * (1.0 + zeta),
                0.25 * (1.0 - xi * xi) * (1.0 + eta) * (1.0 + zeta),
                0.25 * (1.0 - xi) * (1.0 - eta * eta) * (1.0 + zeta),
                0.25 * (1.0 - xi) * (1.0 - eta) * (1.0 - zeta * zeta),
                0.25 * (1.0 + xi) * (1.0 - eta) * (1.0 - zeta * zeta),
                0.25 * (1.0 + xi) * (1.0 + eta) * (1.0 - zeta * zeta),
                0.25 * (1.0 - xi) * (1.0 + eta) * (1.0 - zeta * zeta),
            ]
        )
        return jnp.asarray(vals, dtype=jnp.float64)

    pts = jnp.asarray(points, dtype=jnp.float64)
    return jax.vmap(basis)(pts), jax.vmap(jax.jacfwd(basis))(pts)


def _serendipity_w15_tabulate(points: Array, /) -> tuple[Array, Array]:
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
                2.0 * l0 * l1 * (1.0 + zeta),
                2.0 * l1 * l2 * (1.0 + zeta),
                2.0 * l2 * l0 * (1.0 + zeta),
                l0 * (1.0 - zeta * zeta),
                l1 * (1.0 - zeta * zeta),
                l2 * (1.0 - zeta * zeta),
            ]
        )
        return jnp.asarray(vals, dtype=jnp.float64)

    pts = jnp.asarray(points, dtype=jnp.float64)
    return jax.vmap(basis)(pts), jax.vmap(jax.jacfwd(basis))(pts)


def _serendipity_p13_tabulate(points: Array, /) -> tuple[Array, Array]:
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
class _EquispacedSimplexTabulator(StrictModule, NonTrainableState):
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
class _EquispacedPrismTabulator(StrictModule, NonTrainableState):
    triangle: _EquispacedSimplexTabulator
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
class _EquispacedPyramidTabulator(StrictModule, NonTrainableState):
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
    entity_lookup: dict[frozenset[int], tuple[int, int]] = {}
    for dim_idx, level in enumerate(topology.entities):
        for ent_idx, entity in enumerate(level):
            entity_lookup.setdefault(frozenset(entity), (dim_idx, ent_idx))
    buckets: list[list[list[int]]] = [[[] for _ in level] for level in topology.entities]
    for idx, pt in enumerate(nodes):
        support = _node_entity_support(cell_kind, corners, pt)
        location = entity_lookup.get(support)
        if location is None:
            raise ValueError(
                f"Reference node support {sorted(support)} does not match any "
                f"{cell_kind!r} entity."
            )
        dim_idx, ent_idx = location
        buckets[dim_idx][ent_idx].append(idx)
    return tuple(tuple(tuple(dofs) for dofs in level) for level in buckets)


@lru_cache(maxsize=64)
def _fallback_serendipity_element(cell_kind: str, /) -> FiniteElementSpec:
    match cell_kind:
        case "quadrilateral":
            nodes = np.asarray(
                _VTK_FIXED_REFERENCE_NODES[VTK_QUADRATIC_QUAD], dtype=np.float64
            )
            tabulator = _serendipity_q8_tabulate
            dim = 2
        case "hexahedron":
            nodes = np.asarray(
                _VTK_FIXED_REFERENCE_NODES[VTK_QUADRATIC_HEXAHEDRON], dtype=np.float64
            )
            tabulator = _serendipity_h20_tabulate
            dim = 3
        case "prism":
            nodes = np.asarray(
                (
                    (0.0, 0.0, 0.0),
                    (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0),
                    (1.0, 0.0, 1.0),
                    (0.0, 1.0, 1.0),
                    (0.5, 0.0, 0.0),
                    (0.5, 0.5, 0.0),
                    (0.0, 0.5, 0.0),
                    (0.5, 0.0, 1.0),
                    (0.5, 0.5, 1.0),
                    (0.0, 0.5, 1.0),
                    (0.0, 0.0, 0.5),
                    (1.0, 0.0, 0.5),
                    (0.0, 1.0, 0.5),
                ),
                dtype=np.float64,
            )
            tabulator = _serendipity_w15_tabulate
            dim = 3
        case "pyramid":
            nodes = np.asarray(
                _VTK_FIXED_REFERENCE_NODES[VTK_QUADRATIC_PYRAMID], dtype=np.float64
            )
            tabulator = _serendipity_p13_tabulate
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
        tabulator_id=f"phydrax:serendipity-p2:{cell_kind}",
    )


def _simplex_equispaced_tabulator(
    dimension: int, order: int, /
) -> tuple[np.ndarray, _EquispacedSimplexTabulator]:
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
    return nodes, _EquispacedSimplexTabulator(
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
        nodes, tab = _simplex_equispaced_tabulator(dim, order)
        return FiniteElementSpec(
            "EquispacedLagrange",
            cell_kind,
            order,
            nodes,
            _entity_dofs_from_nodes(cell_kind, nodes),
            value_spec=FormValueSpec(FormType(dim, 0, twist="untwisted"), proxy="scalar"),
            tabulator=tab,
            tabulator_id=f"phydrax:equispaced-lagrange:{cell_kind}:p{order}",
        )
    if cell_kind == "prism":
        tri_nodes, tri_tab = _simplex_equispaced_tabulator(2, order)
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
            tabulator=_EquispacedPrismTabulator(triangle=tri_tab, axial_family=axial),
            tabulator_id=f"phydrax:equispaced-lagrange:prism:p{order}",
        )
    if cell_kind == "pyramid":
        nodes = np.asarray(
            [
                _pyramid_lattice_to_ref(i, j, k, order)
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
            tabulator=_EquispacedPyramidTabulator(
                modal_indices=modal_indices, coefficients=jnp.asarray(coefficients)
            ),
            tabulator_id=f"phydrax:equispaced-lagrange:pyramid:p{order}",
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
# Public StrictModule policy & result records
# ---------------------------------------------------------------------------


@final
class VtkHdfInteropPolicy(StrictModule, NonTrainableState):
    """Explicit coordinate contract, limits, and encoding policy for VTKHDF I/O."""

    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    allow_lossy: bool = eqx.field(static=True)
    maximum_file_bytes: int = eqx.field(static=True)
    maximum_data_bytes: int = eqx.field(static=True)
    maximum_vertices: int = eqx.field(static=True)
    maximum_cells: int = eqx.field(static=True)
    maximum_objects: int = eqx.field(static=True)
    maximum_datasets: int = eqx.field(static=True)
    maximum_attributes: int = eqx.field(static=True)
    polyhedron_encoding: VtkHdfPolyhedronEncoding = eqx.field(static=True)
    use_lagrange_for_quadratic: bool = eqx.field(static=True)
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
        maximum_objects: int = 4_096,
        maximum_datasets: int = 2_048,
        maximum_attributes: int = 4_096,
        polyhedron_encoding: VtkHdfPolyhedronEncoding = "face_stream",
        use_lagrange_for_quadratic: bool = False,
    ) -> None:
        contract = (
            SpatialCoordinateContract.si()
            if coordinate_contract is None
            else coordinate_contract
        )
        if not isinstance(contract, SpatialCoordinateContract):
            raise TypeError("coordinate_contract must be SpatialCoordinateContract.")
        if not isinstance(allow_lossy, bool) or not isinstance(
            use_lagrange_for_quadratic, bool
        ):
            raise TypeError("Policy boolean flags must be bool.")
        file_bytes = _positive_int(maximum_file_bytes, "maximum_file_bytes")
        data_bytes = _positive_int(maximum_data_bytes, "maximum_data_bytes")
        vertices = _positive_int(maximum_vertices, "maximum_vertices")
        cells = _positive_int(maximum_cells, "maximum_cells")
        objects = _positive_int(maximum_objects, "maximum_objects")
        datasets = _positive_int(maximum_datasets, "maximum_datasets")
        attributes = _positive_int(maximum_attributes, "maximum_attributes")
        encoding = parse(
            polyhedron_encoding, VtkHdfPolyhedronEncoding, "polyhedron_encoding"
        )
        self.coordinate_contract = contract
        self.allow_lossy = allow_lossy
        self.maximum_file_bytes = file_bytes
        self.maximum_data_bytes = data_bytes
        self.maximum_vertices = vertices
        self.maximum_cells = cells
        self.maximum_objects = objects
        self.maximum_datasets = datasets
        self.maximum_attributes = attributes
        self.polyhedron_encoding = encoding
        self.use_lagrange_for_quadratic = use_lagrange_for_quadratic
        self.policy_id = canonical_fingerprint(
            {
                "kind": "vtkhdf-interop-policy",
                "coordinate_contract": contract.spatial_id,
                "allow_lossy": allow_lossy,
                "maximum_file_bytes": file_bytes,
                "maximum_data_bytes": data_bytes,
                "maximum_vertices": vertices,
                "maximum_cells": cells,
                "maximum_objects": objects,
                "maximum_datasets": datasets,
                "maximum_attributes": attributes,
                "polyhedron_encoding": encoding,
                "use_lagrange_for_quadratic": use_lagrange_for_quadratic,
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
class VtkHdfPartitionSummary(StrictModule, NonTrainableState):
    """Per-partition slice metadata for one distributed VTKHDF grid."""

    partition_index: int = eqx.field(static=True)
    point_offset: int = eqx.field(static=True)
    point_count: int = eqx.field(static=True)
    cell_offset: int = eqx.field(static=True)
    cell_count: int = eqx.field(static=True)
    connectivity_offset: int = eqx.field(static=True)
    connectivity_count: int = eqx.field(static=True)
    summary_id: str = eqx.field(static=True)

    def __init__(
        self,
        partition_index: int,
        point_offset: int,
        point_count: int,
        cell_offset: int,
        cell_count: int,
        connectivity_offset: int,
        connectivity_count: int,
        /,
    ) -> None:
        index_ = _nonnegative_int(partition_index, "partition_index")
        pt_off = _nonnegative_int(point_offset, "point_offset")
        pt_cnt = _nonnegative_int(point_count, "point_count")
        c_off = _nonnegative_int(cell_offset, "cell_offset")
        c_cnt = _nonnegative_int(cell_count, "cell_count")
        k_off = _nonnegative_int(connectivity_offset, "connectivity_offset")
        k_cnt = _nonnegative_int(connectivity_count, "connectivity_count")
        self.partition_index = index_
        self.point_offset = pt_off
        self.point_count = pt_cnt
        self.cell_offset = c_off
        self.cell_count = c_cnt
        self.connectivity_offset = k_off
        self.connectivity_count = k_cnt
        self.summary_id = canonical_fingerprint(
            {
                "kind": "vtkhdf-partition-summary",
                "partition_index": index_,
                "point_offset": pt_off,
                "point_count": pt_cnt,
                "cell_offset": c_off,
                "cell_count": c_cnt,
                "connectivity_offset": k_off,
                "connectivity_count": k_cnt,
            }
        )


@final
class VtkHdfTimeStep(StrictModule, NonTrainableState):
    """One transient time step with its mesh, optional geometry, and attributes."""

    time: float = eqx.field(static=True)
    mesh: CellMesh
    geometry: CellGeometrySpec | None
    attributes: tuple[MeshAttribute, ...]
    partitions: tuple[VtkHdfPartitionSummary, ...] = eqx.field(static=True)
    step_id: str = eqx.field(static=True)

    def __init__(
        self,
        time: float,
        mesh: CellMesh,
        /,
        *,
        geometry: CellGeometrySpec | None = None,
        attributes: Sequence[MeshAttribute] = (),
        partitions: Sequence[VtkHdfPartitionSummary] = (),
    ) -> None:
        if isinstance(time, (bool, np.bool_)) or not isinstance(
            time, (int, float, np.integer, np.floating)
        ):
            raise TypeError("time must be a finite real number.")
        time_val = float(time)
        if not np.isfinite(time_val):
            raise ValueError("time must be finite.")
        if not isinstance(mesh, CellMesh):
            raise TypeError("mesh must be CellMesh.")
        if geometry is not None and not isinstance(geometry, CellGeometrySpec):
            raise TypeError("geometry must be CellGeometrySpec or None.")
        attrs = tuple(attributes)
        if not all(isinstance(item, MeshAttribute) for item in attrs):
            raise TypeError("attributes must contain MeshAttribute values.")
        parts = tuple(partitions)
        if not all(isinstance(item, VtkHdfPartitionSummary) for item in parts):
            raise TypeError("partitions must contain VtkHdfPartitionSummary values.")
        self.time = time_val
        self.mesh = mesh
        self.geometry = geometry
        self.attributes = attrs
        self.partitions = parts
        self.step_id = canonical_fingerprint(
            {
                "kind": "vtkhdf-time-step",
                "time": time_val,
                "mesh": mesh.mesh_id,
                "geometry": None if geometry is None else geometry.geometry_layout_id,
                "attributes": [attr.attribute_id for attr in attrs],
                "partitions": [part.summary_id for part in parts],
            }
        )


@final
class VtkHdfImportResult(StrictModule, NonTrainableState):
    """Complete decoded result of reading one VTKHDF UnstructuredGrid file."""

    mesh: CellMesh
    geometry: CellGeometrySpec | None
    attributes: tuple[MeshAttribute, ...]
    zones: tuple[MeshZone, ...]
    labels: tuple[MeshLabel, ...]
    patches: tuple[MeshPatch, ...]
    time_steps: tuple[VtkHdfTimeStep, ...]
    partitions: tuple[VtkHdfPartitionSummary, ...] = eqx.field(static=True)
    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    source_id: str = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec | None,
        attributes: Sequence[MeshAttribute],
        zones: Sequence[MeshZone],
        labels: Sequence[MeshLabel],
        patches: Sequence[MeshPatch],
        time_steps: Sequence[VtkHdfTimeStep],
        partitions: Sequence[VtkHdfPartitionSummary],
        report: AdapterReport,
        source_id: str,
        /,
        *,
        coordinate_contract: SpatialCoordinateContract | None = None,
    ) -> None:
        if not isinstance(mesh, CellMesh):
            raise TypeError("mesh must be CellMesh.")
        if geometry is not None and not isinstance(geometry, CellGeometrySpec):
            raise TypeError("geometry must be CellGeometrySpec or None.")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be AdapterReport.")
        source = str(source_id).strip()
        if not source:
            raise ValueError("source_id must be non-empty.")
        contract = (
            SpatialCoordinateContract.si()
            if coordinate_contract is None
            else coordinate_contract
        )
        if not isinstance(contract, SpatialCoordinateContract):
            raise TypeError("coordinate_contract must be SpatialCoordinateContract.")
        attrs = tuple(attributes)
        zones_ = tuple(zones)
        labels_ = tuple(labels)
        patches_ = tuple(patches)
        steps_ = tuple(time_steps)
        parts_ = tuple(partitions)
        self.mesh = mesh
        self.geometry = geometry
        self.attributes = attrs
        self.zones = zones_
        self.labels = labels_
        self.patches = patches_
        self.time_steps = steps_
        self.partitions = parts_
        self.coordinate_contract = contract
        self.report = report
        self.source_id = source
        self.result_id = canonical_fingerprint(
            {
                "kind": "vtkhdf-import-result",
                "mesh": mesh.mesh_id,
                "geometry": None if geometry is None else geometry.geometry_layout_id,
                "attributes": [item.attribute_id for item in attrs],
                "zones": [item.zone_id for item in zones_],
                "labels": [item.label_id for item in labels_],
                "patches": [item.patch_id for item in patches_],
                "time_steps": [item.step_id for item in steps_],
                "partitions": [item.summary_id for item in parts_],
                "coordinate_contract": contract.spatial_id,
                "report": report.report_id,
                "source_id": source,
            }
        )


@final
class VtkHdfExportResult(StrictModule, NonTrainableState):
    """Durable publication receipt and report of one VTKHDF export."""

    path: Path = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    partition_count: int = eqx.field(static=True)
    step_count: int = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: Path,
        report: AdapterReport,
        partition_count: int,
        step_count: int,
        /,
    ) -> None:
        if not isinstance(path, Path):
            raise TypeError("path must be a Path.")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be AdapterReport.")
        parts = _positive_int(partition_count, "partition_count")
        steps = _nonnegative_int(step_count, "step_count")
        self.path = path
        self.report = report
        self.partition_count = parts
        self.step_count = steps
        self.result_id = canonical_fingerprint(
            {
                "kind": "vtkhdf-export-result",
                "path": str(path),
                "report": report.report_id,
                "partition_count": parts,
                "step_count": steps,
            }
        )


# ---------------------------------------------------------------------------
# Report, scope, and HDF5 helpers
# ---------------------------------------------------------------------------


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
    policy: VtkHdfInteropPolicy,
    /,
    *,
    preserved: Sequence[str] = (),
    assumptions: Sequence[str] = (),
) -> AdapterReport:
    changing = tuple(item for item in losses if item.changes_interpretation)
    if changing and not policy.allow_lossy:
        raise ValueError(
            "VTKHDF interchange requires allow_lossy=True for interpretation-changing losses: "
            + ", ".join(item.path for item in changing)
            + "."
        )
    waivers = tuple(
        AdapterWaiver(item, "Explicit VtkHdfInteropPolicy.allow_lossy")
        for item in changing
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
                "cell_connectivity",
                "high_order_geometry",
                "polyhedral_cells",
                "multi_partition",
                "transient_steps",
                "numeric_fields",
                "organization",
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
        raise ValueError("VTKHDF scope is bound to a different mesh or revision.")
    entities = mesh.entity_set(scope.entity_dimension)
    if scope.entity_set_id != entities.entity_set_id:
        raise ValueError("VTKHDF scope does not match the mesh entity set.")


def _require_group(parent: h5py.Group | h5py.File, name: str, /) -> h5py.Group:
    if name not in parent:
        raise ResourceReadError("malformed", f"Missing required VTKHDF group {name!r}.")
    item = parent[name]
    if not isinstance(item, h5py.Group):
        raise ResourceReadError("malformed", f"Expected HDF5 group at {name!r}.")
    return item


def _require_dataset(parent: h5py.Group, name: str, /) -> h5py.Dataset:
    if name not in parent:
        raise ResourceReadError("malformed", f"Missing required VTKHDF dataset {name!r}.")
    item = parent[name]
    if not isinstance(item, h5py.Dataset):
        raise ResourceReadError("malformed", f"Expected HDF5 dataset at {name!r}.")
    return item


def _decode_ascii_attr(value: object, name: str, /) -> str:
    array = np.asarray(value)
    if array.size != 1:
        raise ResourceReadError("malformed", f"VTKHDF attribute {name!r} must be scalar.")
    scalar = array.reshape(()).item()
    if isinstance(scalar, bytes):
        return scalar.decode("ascii", errors="strict").rstrip("\x00").strip()
    if isinstance(scalar, str):
        return scalar.rstrip("\x00").strip()
    raise ResourceReadError("malformed", f"VTKHDF attribute {name!r} must be ASCII text.")


def _read_vtk_data_span(dataset: h5py.Dataset, span: tuple[int, int], /) -> np.ndarray:
    start, stop = span
    shape = dataset.shape
    if not shape or not 0 <= start <= stop <= shape[0]:
        raise ResourceReadError(
            "malformed",
            f"VTKHDF dataset {dataset.name!r} span [{start}, {stop}) "
            f"is outside its row extent (shape {shape}).",
        )
    return np.asarray(dataset[start:stop, ...])


def _read_int_dataset(
    parent: h5py.Group,
    name: str,
    /,
    *,
    span: tuple[int, int] | None = None,
    shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    dataset = _require_dataset(parent, name)
    if dataset.dtype.kind not in "iu":
        raise ResourceReadError(
            "malformed", f"VTKHDF dataset {dataset.name!r} must be integer."
        )
    if shape is not None and dataset.shape != shape:
        raise ResourceReadError(
            "malformed",
            f"VTKHDF dataset {dataset.name!r} must have shape {shape}; "
            f"got {dataset.shape}.",
        )
    if span is not None:
        if dataset.ndim != 1:
            raise ResourceReadError(
                "malformed", f"VTKHDF dataset {dataset.name!r} must be 1D."
            )
        raw = _read_vtk_data_span(dataset, span)
    else:
        raw = np.asarray(dataset[()])
    # Temporal offsets and sliced IDs must fit the signed representation before
    # converting; in particular, a uint64 offset must never wrap into a slice.
    if (
        (span is not None or shape is not None)
        and raw.dtype.kind == "u"
        and raw.dtype.itemsize == 8
        and raw.max(initial=0) > np.uint64(np.iinfo(np.int64).max)
    ):
        raise ResourceReadError(
            "malformed", f"VTKHDF dataset {dataset.name!r} exceeds signed int64 range."
        )
    return raw.astype(np.int64, copy=False)


def _read_optional_group(parent: h5py.Group, name: str, /) -> h5py.Group | None:
    if name not in parent:
        return None
    item = parent[name]
    if not isinstance(item, h5py.Group):
        raise ResourceReadError("malformed", f"Expected HDF5 group at {name!r}.")
    return item


def _read_json_field(
    field_group: h5py.Group | None, name: str, /
) -> dict[str, Any] | None:
    if field_group is None or name not in field_group:
        return None
    item = field_group[name]
    if not isinstance(item, h5py.Dataset):
        return None
    raw = np.asarray(item[()], dtype=np.uint8).tobytes()
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ResourceReadError(
            "malformed", f"Malformed JSON metadata in {name!r}."
        ) from error
    if not isinstance(parsed, dict):
        raise ResourceReadError("malformed", f"Metadata {name!r} must be a JSON object.")
    return parsed


def _write_json_field(
    field_group: h5py.Group, name: str, payload: Mapping[str, Any], /
) -> None:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    field_group.create_dataset(name, data=np.frombuffer(encoded, dtype=np.uint8))


# ---------------------------------------------------------------------------
# Encoding helpers (Phydrax -> VTKHDF arrays)
# ---------------------------------------------------------------------------


def _select_vtk_type_for_element(
    cell_kind: str, element: FiniteElementSpec, policy: VtkHdfInteropPolicy, /
) -> tuple[int, np.ndarray]:
    family = _family_kind(cell_kind)
    order = element.degree
    elem_nodes = np.asarray(element.reference_nodes, dtype=np.float64)
    if order == 1 and family in _KIND_TO_LINEAR_TYPE:
        vtk_type = _KIND_TO_LINEAR_TYPE[family]
        return vtk_type, _vtk_reference_nodes(vtk_type, elem_nodes.shape[0])
    if order == 2 and family in _KIND_TO_SERENDIPITY_TYPE:
        ser_type = _KIND_TO_SERENDIPITY_TYPE[family]
        ser_count = _FIXED_VTK_CELLS[ser_type][4]
        if elem_nodes.shape[0] == ser_count:
            return ser_type, _vtk_reference_nodes(ser_type, ser_count)
    if (
        order == 2
        and not policy.use_lagrange_for_quadratic
        and family in _KIND_TO_QUADRATIC_TYPE
    ):
        quad_type = _KIND_TO_QUADRATIC_TYPE[family]
        quad_count = _FIXED_VTK_CELLS[quad_type][4]
        if elem_nodes.shape[0] == quad_count:
            return quad_type, _vtk_reference_nodes(quad_type, quad_count)
    if family in _KIND_TO_LAGRANGE_TYPE:
        lag_type = _KIND_TO_LAGRANGE_TYPE[family]
        expected_count = _vtk_lagrange_node_count(family, order)
        if elem_nodes.shape[0] == expected_count:
            return lag_type, _vtk_lagrange_reference_nodes(family, order)
    raise ValueError(
        f"No VTKHDF cell type matches cell_kind={cell_kind!r}, degree={order}, "
        f"local_dof_count={elem_nodes.shape[0]}."
    )


def _extract_polyhedron_face_loops(
    connectivity: PolyhedralConnectivity, cell_row: int, /
) -> tuple[np.ndarray, ...]:
    face_offsets = np.asarray(connectivity.face_vertex_offsets, dtype=np.int64)
    face_vertices = np.asarray(connectivity.face_vertex_values, dtype=np.int64)
    cell_face_offsets = np.asarray(connectivity.cell_face_offsets, dtype=np.int64)
    cell_face_values = np.asarray(connectivity.cell_face_values, dtype=np.int64)
    cell_face_signs = np.asarray(connectivity.cell_face_sign_values, dtype=np.float64)
    loops: list[np.ndarray] = []
    for occ in range(
        int(cell_face_offsets[cell_row]), int(cell_face_offsets[cell_row + 1])
    ):
        face_idx = int(cell_face_values[occ])
        loop = face_vertices[
            int(face_offsets[face_idx]) : int(face_offsets[face_idx + 1])
        ]
        if cell_face_signs[occ] < 0.0:
            loop = loop[::-1]
        loops.append(loop)
    return tuple(loops)


def _pad_points_3d(points: np.ndarray, /) -> np.ndarray:
    if points.shape[1] == 3:
        return np.ascontiguousarray(points, dtype=np.float64)
    if points.shape[1] > 3:
        raise ValueError("VTKHDF supports at most three spatial dimensions.")
    padded = np.zeros((points.shape[0], 3), dtype=np.float64)
    padded[:, : points.shape[1]] = points
    return padded


class _VtkHdfPartitionBuffers:
    __slots__ = (
        "types",
        "offsets",
        "connectivity",
        "conn_count",
        "face_offsets",
        "face_connectivity",
        "face_conn_count",
        "face_count",
        "poly_offsets",
        "poly_to_faces",
        "poly_to_faces_count",
    )

    def __init__(self) -> None:
        self.types: list[np.ndarray] = []
        self.offsets: list[np.ndarray] = [np.zeros((1,), dtype=np.int64)]
        self.connectivity: list[np.ndarray] = []
        self.conn_count = 0
        self.face_offsets: list[np.ndarray] = [np.zeros((1,), dtype=np.int64)]
        self.face_connectivity: list[np.ndarray] = []
        self.face_conn_count = 0
        self.face_count = 0
        self.poly_offsets: list[np.ndarray] = [np.zeros((1,), dtype=np.int64)]
        self.poly_to_faces: list[np.ndarray] = []
        self.poly_to_faces_count = 0


def _append_polyhedron_block(
    mesh: CellMesh,
    block: CellBlock | PolyhedralBlock,
    cell_row: int,
    policy: VtkHdfInteropPolicy,
    buffers: _VtkHdfPartitionBuffers,
    vertex_point_indices: np.ndarray,
    /,
) -> dict[str, Any]:
    if not isinstance(mesh.connectivity, PolyhedralConnectivity):
        raise ValueError("Polyhedral blocks require PolyhedralConnectivity.")
    verts_arr = np.asarray(block.vertices, dtype=np.int64)
    if verts_arr.size:
        flat_verts = verts_arr.reshape(-1)
        vertex_point_indices[flat_verts] = flat_verts
    if block.cell_count:
        buffers.types.append(np.full((block.cell_count,), VTK_POLYHEDRON, dtype=np.uint8))
    if (
        policy.polyhedron_encoding == "face_stream"
        and block.cell_count > 0
        and _native_codecs.mesh_io_available("phx_mc_vtk_encode_polyhedron_streams")
    ):
        cell_loops_all = [
            _extract_polyhedron_face_loops(mesh.connectivity, cell_row + local_i)
            for local_i in range(block.cell_count)
        ]
        cfo = np.empty((block.cell_count + 1,), dtype=np.int64)
        cfo[0] = 0
        flat_loops: list[np.ndarray] = []
        for idx, loops in enumerate(cell_loops_all):
            flat_loops.extend(loops)
            cfo[idx + 1] = len(flat_loops)
        fvo = np.empty((len(flat_loops) + 1,), dtype=np.int64)
        fvo[0] = 0
        pos = 0
        for fi, lp in enumerate(flat_loops):
            pos += lp.size
            fvo[fi + 1] = pos
        fv = (
            np.concatenate(flat_loops).astype(np.int64, copy=False)
            if pos > 0
            else np.empty((0,), dtype=np.int64)
        )
        encoded = _native_codecs.vtk_encode_polyhedron_streams(cfo, fvo, fv)
        if encoded is not None:
            st_off, st_data = encoded
            buffers.connectivity.append(st_data)
            buffers.offsets.append(st_off[1:] + buffers.conn_count)
            buffers.conn_count += int(st_data.size)
            return {
                "name": block.name,
                "cell_kind": "polyhedron",
                "count": block.cell_count,
                "arity": block.arity,
                "order": 1,
                "serendipity": False,
            }

    cell_offsets: list[int] = []
    face_offsets_local: list[int] = []
    poly_offsets_local: list[int] = []
    poly_to_faces_local: list[int] = []
    for local_i in range(block.cell_count):
        loops = _extract_polyhedron_face_loops(mesh.connectivity, cell_row + local_i)
        if policy.polyhedron_encoding == "face_stream":
            stream: list[int] = [len(loops)]
            for loop in loops:
                stream.append(loop.size)
                stream.extend(loop.tolist())
            stream_arr = np.asarray(stream, dtype=np.int64)
            buffers.connectivity.append(stream_arr)
            buffers.conn_count += stream_arr.size
            cell_offsets.append(buffers.conn_count)
        else:
            uniq_verts = np.unique(
                np.concatenate(loops) if loops else np.zeros((0,), dtype=np.int64)
            ).astype(np.int64, copy=False)
            buffers.connectivity.append(uniq_verts)
            buffers.conn_count += uniq_verts.size
            cell_offsets.append(buffers.conn_count)
            for loop in loops:
                face_idx = buffers.face_count
                loop_arr = np.asarray(loop, dtype=np.int64)
                buffers.face_connectivity.append(loop_arr)
                buffers.face_conn_count += loop_arr.size
                buffers.face_count += 1
                face_offsets_local.append(buffers.face_conn_count)
                poly_to_faces_local.append(face_idx)
            buffers.poly_to_faces_count += len(loops)
            poly_offsets_local.append(buffers.poly_to_faces_count)
    if cell_offsets:
        buffers.offsets.append(np.asarray(cell_offsets, dtype=np.int64))
    if face_offsets_local:
        buffers.face_offsets.append(np.asarray(face_offsets_local, dtype=np.int64))
    if poly_to_faces_local:
        buffers.poly_to_faces.append(np.asarray(poly_to_faces_local, dtype=np.int64))
    if poly_offsets_local:
        buffers.poly_offsets.append(np.asarray(poly_offsets_local, dtype=np.int64))
    return {
        "name": block.name,
        "cell_kind": "polyhedron",
        "count": block.cell_count,
        "arity": block.arity,
        "order": 1,
        "serendipity": False,
    }


def _append_standard_block(
    block: CellBlock | PolyhedralBlock,
    element: object,
    route_arr: np.ndarray,
    policy: VtkHdfInteropPolicy,
    buffers: _VtkHdfPartitionBuffers,
    vertex_point_indices: np.ndarray,
    /,
) -> dict[str, Any]:
    verts_arr = np.asarray(block.vertices, dtype=np.int64)
    if block.cell_kind == "polygon":
        n_cells, arity = verts_arr.shape
        if n_cells:
            buffers.types.append(np.full((n_cells,), VTK_POLYGON, dtype=np.uint8))
            buffers.connectivity.append(
                np.ascontiguousarray(verts_arr, dtype=np.int64).reshape(-1)
            )
            buffers.offsets.append(
                buffers.conn_count + np.arange(1, n_cells + 1, dtype=np.int64) * arity
            )
            buffers.conn_count += n_cells * arity
            flat_verts = verts_arr.reshape(-1)
            vertex_point_indices[flat_verts] = flat_verts
        return {
            "name": block.name,
            "cell_kind": "polygon",
            "count": block.cell_count,
            "arity": block.arity,
            "order": 1,
            "serendipity": False,
        }
    if not isinstance(element, FiniteElementSpec):
        raise TypeError(
            "VTKHDF export requires FiniteElementSpec for standard cell blocks."
        )
    vtk_type, vtk_ref = _select_vtk_type_for_element(block.cell_kind, element, policy)
    elem_ref = np.asarray(element.reference_nodes, dtype=np.float64)
    perm_vtk_to_elem = _match_node_permutation(vtk_ref, elem_ref)
    vtk_conn = np.ascontiguousarray(
        route_arr[:, np.argsort(perm_vtk_to_elem)], dtype=np.int64
    )
    n_cells, n_nodes = vtk_conn.shape
    if n_cells:
        buffers.types.append(np.full((n_cells,), vtk_type, dtype=np.uint8))
        buffers.connectivity.append(vtk_conn.reshape(-1))
        buffers.offsets.append(
            buffers.conn_count + np.arange(1, n_cells + 1, dtype=np.int64) * n_nodes
        )
        buffers.conn_count += n_cells * n_nodes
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
    flat_mv = verts_arr.reshape(-1)
    flat_gv = corner_geo.reshape(-1)
    if flat_mv.size != flat_gv.size:
        raise ValueError(
            "Geometry corner nodes do not align uniquely with mesh vertices."
        )
    if flat_mv.size:
        existing = vertex_point_indices[flat_mv]
        if np.any((existing >= 0) & (existing != flat_gv)):
            raise ValueError(
                "Geometry corner nodes do not align uniquely with mesh vertices."
            )
        vertex_point_indices[flat_mv] = flat_gv
        if np.any(vertex_point_indices[flat_mv] != flat_gv):
            raise ValueError(
                "Geometry corner nodes do not align uniquely with mesh vertices."
            )
    return {
        "name": block.name,
        "cell_kind": block.cell_kind,
        "count": block.cell_count,
        "arity": block.arity,
        "order": element.degree,
        "serendipity": vtk_type in _KIND_TO_SERENDIPITY_TYPE.values(),
    }


def _resolve_partition_point_ids(
    mesh: CellMesh, points: np.ndarray, vertex_point_indices: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    missing_verts = np.flatnonzero(vertex_point_indices < 0)
    if missing_verts.size:
        if points.shape == mesh.coordinates.shape and np.array_equal(
            points, np.asarray(mesh.coordinates, dtype=np.float64)
        ):
            vertex_point_indices[missing_verts] = missing_verts
        else:
            raise ValueError("High-order geometry omits isolated mesh vertices.")
    mesh_vids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    point_global_ids = np.full((points.shape[0],), -1, dtype=np.int64)
    point_global_ids[vertex_point_indices] = mesh_vids
    extra_pts = np.flatnonzero(point_global_ids < 0)
    if extra_pts.size:
        next_id = int(np.max(mesh_vids, initial=-1)) + 1
        point_global_ids[extra_pts] = np.arange(
            next_id, next_id + extra_pts.size, dtype=np.int64
        )
    return vertex_point_indices, point_global_ids


def _encode_single_mesh_partition(
    mesh: CellMesh,
    geometry: CellGeometrySpec | None,
    policy: VtkHdfInteropPolicy,
    /,
) -> dict[str, Any]:
    effective_geometry = CellGeometrySpec.affine(mesh) if geometry is None else geometry
    elements, routes, geo_coords = effective_geometry.resolve(mesh)
    points = np.asarray(geo_coords, dtype=np.float64)
    buffers = _VtkHdfPartitionBuffers()
    block_meta: list[dict[str, Any]] = []
    vertex_point_indices = np.full((mesh.coordinates.shape[0],), -1, dtype=np.int64)
    has_polyhedron = False
    cell_row = 0
    for block, element, route in zip(mesh.blocks, elements, routes, strict=True):
        if block.cell_kind == "polyhedron":
            has_polyhedron = True
            meta = _append_polyhedron_block(
                mesh, block, cell_row, policy, buffers, vertex_point_indices
            )
        else:
            meta = _append_standard_block(
                block,
                element,
                np.asarray(route, dtype=np.int64),
                policy,
                buffers,
                vertex_point_indices,
            )
        block_meta.append(meta)
        cell_row += block.cell_count
    vpi, point_global_ids = _resolve_partition_point_ids(
        mesh, points, vertex_point_indices
    )
    cell_global_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    )
    empty_i64 = np.zeros((0,), dtype=np.int64)
    return {
        "points": _pad_points_3d(points),
        "types": (
            np.concatenate(buffers.types)
            if buffers.types
            else np.zeros((0,), dtype=np.uint8)
        ),
        "offsets": np.concatenate(buffers.offsets),
        "connectivity": (
            np.concatenate(buffers.connectivity) if buffers.connectivity else empty_i64
        ),
        "point_global_ids": point_global_ids,
        "cell_global_ids": cell_global_ids,
        "vertex_point_indices": vpi,
        "block_meta": block_meta,
        "has_polyhedron": has_polyhedron,
        "face_offsets": np.concatenate(buffers.face_offsets),
        "face_connectivity": (
            np.concatenate(buffers.face_connectivity)
            if buffers.face_connectivity
            else empty_i64
        ),
        "poly_offsets": np.concatenate(buffers.poly_offsets),
        "poly_to_faces": (
            np.concatenate(buffers.poly_to_faces) if buffers.poly_to_faces else empty_i64
        ),
    }


def _extract_subpartition_mesh(mesh: CellMesh, cell_indices: np.ndarray, /) -> CellMesh:
    """Extract one cell-subset partition while preserving global vertex and cell IDs."""
    selected_mask = np.zeros(
        (sum(block.cell_count for block in mesh.blocks),), dtype=np.bool_
    )
    selected_mask[cell_indices] = True
    coords = np.asarray(mesh.coordinates, dtype=np.float64)
    vids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)

    sub_blocks_raw: list[tuple[str, str, np.ndarray, np.ndarray, bool]] = []
    used_vertices: set[int] = set()
    poly_entries: list[tuple[np.ndarray, ...]] = []
    has_poly = isinstance(mesh.connectivity, PolyhedralConnectivity)
    cursor = 0
    for block in mesh.blocks:
        local_rows = np.flatnonzero(selected_mask[cursor : cursor + block.cell_count])
        if local_rows.size:
            verts = np.asarray(block.vertices, dtype=np.int32)[local_rows]
            cids = np.asarray(block.global_ids, dtype=np.int64)[local_rows]
            used_vertices.update(int(v) for v in verts.reshape(-1).tolist())
            is_poly_block = isinstance(block, PolyhedralBlock)
            sub_blocks_raw.append(
                (block.name, block.cell_kind, verts, cids, is_poly_block)
            )
            if has_poly and isinstance(mesh.connectivity, PolyhedralConnectivity):
                for r in local_rows.tolist():
                    poly_entries.append(
                        _extract_polyhedron_face_loops(mesh.connectivity, cursor + int(r))
                    )
        cursor += block.cell_count

    local_verts = np.asarray(sorted(used_vertices), dtype=np.int64)
    remap = np.full((coords.shape[0],), -1, dtype=np.int32)
    remap[local_verts] = np.arange(local_verts.size, dtype=np.int32)
    blocks: list[CellBlock | PolyhedralBlock] = [
        PolyhedralBlock(name, remap[verts], global_ids=cids)
        if is_poly
        else CellBlock(name, kind, remap[verts], global_ids=cids)
        for name, kind, verts, cids, is_poly in sub_blocks_raw
    ]
    poly_conn: PolyhedralConnectivity | None = None
    if has_poly and any(item[4] for item in sub_blocks_raw):
        remapped_entries = tuple(
            tuple(remap[loop] for loop in loops) for loops in poly_entries
        )
        all_cids = np.concatenate([item[3] for item in sub_blocks_raw])
        poly_conn = polyhedral_connectivity(
            remapped_entries,
            local_verts.size,
            vertex_global_ids=vids[local_verts],
            cell_global_ids=all_cids,
        )
    return CellMesh(
        coords[local_verts],
        tuple(blocks),
        vertex_global_ids=vids[local_verts],
        polyhedral_connectivity=poly_conn,
        numeric_version=mesh.numeric_version,
    )


def _resolve_partitions_for_export(
    mesh: CellMesh,
    geometry: CellGeometrySpec | None,
    partitions: Sequence[CellMesh] | ArrayLike | None,
    /,
) -> tuple[tuple[CellMesh, ...], tuple[CellGeometrySpec | None, ...], bool]:
    if partitions is None:
        return (mesh,), (geometry,), False
    if (
        isinstance(partitions, Sequence)
        and partitions
        and isinstance(partitions[0], CellMesh)
    ):
        part_meshes = tuple(partitions)
        if not all(isinstance(item, CellMesh) for item in part_meshes):
            raise TypeError("partitions sequence must contain only CellMesh values.")
        return part_meshes, (None,) * len(part_meshes), False
    part_ids = np.asarray(partitions)
    total_cells = sum(block.cell_count for block in mesh.blocks)
    if (
        part_ids.ndim != 1
        or part_ids.shape != (total_cells,)
        or part_ids.dtype.kind not in "iu"
    ):
        raise ValueError(
            "partitions must be None, Sequence[CellMesh], or a 1D integer cell partition array."
        )
    if geometry is not None:
        raise ValueError(
            "Integer cell-partition splitting requires affine CellMesh; pass Sequence[CellMesh] for custom partitions."
        )
    unique_parts = np.unique(part_ids)
    extracted = tuple(
        _extract_subpartition_mesh(mesh, np.flatnonzero(part_ids == p))
        for p in unique_parts
    )
    return extracted, (None,) * len(extracted), True


def _prepare_attribute_arrays(
    mesh: CellMesh,
    encoded: Mapping[str, Any],
    attributes: Sequence[MeshAttribute],
    /,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    list[dict[str, Any]],
    dict[str, np.ndarray],
]:
    point_data: dict[str, np.ndarray] = {}
    cell_data: dict[str, np.ndarray] = {}
    attr_meta: list[dict[str, Any]] = []
    extra_fields: dict[str, np.ndarray] = {}
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    cell_ids = encoded["cell_global_ids"]
    vertex_point_indices = encoded["vertex_point_indices"]
    n_points = encoded["points"].shape[0]
    n_cells = cell_ids.size

    for idx, attr in enumerate(attributes):
        if not isinstance(attr, MeshAttribute):
            raise TypeError("attributes must contain MeshAttribute values.")
        _validate_mesh_scope(attr.scope, mesh)
        scope_ids = np.asarray(attr.scope.entity_ids, dtype=np.int64)
        values = np.asarray(attr.values)
        meta: dict[str, Any] = {
            "name": attr.name,
            "role": attr.role.value,
            "unit": None if attr.unit is None else attr.unit.to_dict(),
            "entity_dimension": attr.scope.entity_dimension,
            "entity_kind": attr.scope.entity_kind.value,
        }
        is_full_vertex = (
            attr.scope.entity_dimension == 0
            and attr.scope.entity_kind is MeshingEntityKind.MESH
            and scope_ids.size == vertex_ids.size
            and n_points == vertex_ids.size
            and attr.name != _POINT_GLOBAL_IDS_NAME
            and attr.name not in point_data
        )
        is_full_cell = (
            attr.scope.entity_dimension == mesh.topological_dimension
            and attr.scope.entity_kind is MeshingEntityKind.MESH
            and scope_ids.size == n_cells
            and attr.name != _CELL_GLOBAL_IDS_NAME
            and attr.name not in cell_data
        )
        if is_full_vertex:
            pos = {int(eid): row for row, eid in enumerate(scope_ids.tolist())}
            ordered = np.empty((n_points, *values.shape[1:]), dtype=values.dtype)
            for v_row, vid in enumerate(vertex_ids.tolist()):
                ordered[int(vertex_point_indices[v_row])] = values[pos[int(vid)]]
            point_data[attr.name] = ordered
            meta["storage"] = "PointData"
        elif is_full_cell:
            pos = {int(eid): row for row, eid in enumerate(scope_ids.tolist())}
            ordered = np.empty((n_cells, *values.shape[1:]), dtype=values.dtype)
            for c_row, cid in enumerate(cell_ids.tolist()):
                ordered[c_row] = values[pos[int(cid)]]
            cell_data[attr.name] = ordered
            meta["storage"] = "CellData"
        else:
            val_key = f"phydrax_attr_{idx}_values"
            id_key = f"phydrax_attr_{idx}_ids"
            extra_fields[val_key] = values
            extra_fields[id_key] = scope_ids
            meta["storage"] = "FieldData"
            meta["values_key"] = val_key
            meta["ids_key"] = id_key
        attr_meta.append(meta)
    return point_data, cell_data, attr_meta, extra_fields


def _write_multipartition_attributes(
    mesh: CellMesh,
    encoded_parts: Sequence[Mapping[str, Any]],
    attributes: Sequence[MeshAttribute],
    point_group: h5py.Group,
    cell_group: h5py.Group,
    field_group: h5py.Group,
    /,
) -> tuple[list[dict[str, Any]], list[str]]:
    all_pt_ids = np.concatenate(
        [item["point_global_ids"] for item in encoded_parts], axis=0
    )
    all_cell_ids = np.concatenate(
        [item["cell_global_ids"] for item in encoded_parts], axis=0
    )
    attr_meta: list[dict[str, Any]] = []
    preserved: list[str] = []
    for idx, attr in enumerate(attributes):
        if not isinstance(attr, MeshAttribute):
            raise TypeError("attributes must contain MeshAttribute values.")
        _validate_mesh_scope(attr.scope, mesh)
        scope_ids = np.asarray(attr.scope.entity_ids, dtype=np.int64)
        vals = np.asarray(attr.values)
        pos = {int(eid): row for row, eid in enumerate(scope_ids.tolist())}
        meta: dict[str, Any] = {
            "name": attr.name,
            "role": attr.role.value,
            "unit": None if attr.unit is None else attr.unit.to_dict(),
            "entity_dimension": attr.scope.entity_dimension,
            "entity_kind": attr.scope.entity_kind.value,
        }
        if attr.scope.entity_dimension == 0 and all(
            int(eid) in pos for eid in all_pt_ids.tolist()
        ):
            arr = np.asarray(
                [vals[pos[int(eid)]] for eid in all_pt_ids.tolist()], dtype=vals.dtype
            )
            point_group.create_dataset(attr.name, data=arr)
            meta["storage"] = "PointData"
        elif attr.scope.entity_dimension == mesh.topological_dimension and all(
            int(eid) in pos for eid in all_cell_ids.tolist()
        ):
            arr = np.asarray(
                [vals[pos[int(eid)]] for eid in all_cell_ids.tolist()], dtype=vals.dtype
            )
            cell_group.create_dataset(attr.name, data=arr)
            meta["storage"] = "CellData"
        else:
            val_key = f"phydrax_attr_{idx}_values"
            id_key = f"phydrax_attr_{idx}_ids"
            field_group.create_dataset(val_key, data=vals)
            field_group.create_dataset(id_key, data=scope_ids)
            meta["storage"] = "FieldData"
            meta["values_key"] = val_key
            meta["ids_key"] = id_key
        attr_meta.append(meta)
        preserved.append(attr.name)
    return attr_meta, preserved


def _write_organization_metadata(
    field_group: h5py.Group,
    mesh: CellMesh,
    zones: Sequence[MeshZone],
    labels: Sequence[MeshLabel],
    patches: Sequence[MeshPatch],
    losses: list[AdapterLoss],
    /,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    validated_zones = validate_mesh_zones(tuple(zones))
    validated_labels = validate_mesh_labels(tuple(labels))
    patches_tuple = tuple(patches)
    if not all(isinstance(p, MeshPatch) for p in patches_tuple):
        raise TypeError("patches must contain MeshPatch values.")
    for item in (*validated_zones, *validated_labels, *patches_tuple):
        _validate_mesh_scope(item.scope, mesh)
    zones_meta: list[dict[str, Any]] = []
    for idx, zone in enumerate(validated_zones):
        id_key = f"phydrax_zone_{idx}_ids"
        field_group.create_dataset(
            id_key, data=np.asarray(zone.scope.entity_ids, dtype=np.int64)
        )
        zones_meta.append(
            {
                "name": zone.name,
                "role": zone.role.value,
                "entity_dimension": zone.scope.entity_dimension,
                "entity_kind": zone.scope.entity_kind.value,
                "material_id": zone.material_id,
                "region_role": None
                if zone.region_role is None
                else zone.region_role.value,
                "ids_key": id_key,
            }
        )
    labels_meta: list[dict[str, Any]] = []
    for idx, label in enumerate(validated_labels):
        id_key = f"phydrax_label_{idx}_ids"
        field_group.create_dataset(
            id_key, data=np.asarray(label.scope.entity_ids, dtype=np.int64)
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
    for idx, patch in enumerate(patches_tuple):
        if (
            patch.source_adjacent_region_ids is not None
            or patch.source_adjacent_region_occurrence_paths is not None
        ):
            losses.append(
                _loss(
                    f"patches.{patch.name}.source_adjacent_regions",
                    "export",
                    "VTKHDF metadata does not encode CAD source-region occurrence paths.",
                )
            )
        id_key = f"phydrax_patch_{idx}_ids"
        field_group.create_dataset(
            id_key, data=np.asarray(patch.scope.entity_ids, dtype=np.int64)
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


def _flush_transient_series(
    data_group: h5py.Group,
    offsets_group: h5py.Group,
    series: Mapping[str, list[np.ndarray]],
    offsets: Mapping[str, list[int]],
    n_steps: int,
    label: str,
    /,
) -> None:
    for name, chunks in series.items():
        if len(chunks) != n_steps:
            raise ValueError(
                f"Transient {label} field {name!r} must exist at every step."
            )
        if name in data_group:
            del data_group[name]
        data_group.create_dataset(name, data=np.concatenate(chunks, axis=0))
        offsets_group.create_dataset(name, data=np.asarray(offsets[name], dtype=np.int64))


def _write_static_topology_steps(
    steps_group: h5py.Group,
    point_data_group: h5py.Group,
    cell_data_group: h5py.Group,
    field_group: h5py.Group,
    pt_off_group: h5py.Group,
    cell_off_group: h5py.Group,
    time_steps: tuple[VtkHdfTimeStep, ...],
    base_encoded: Mapping[str, Any],
    /,
) -> bool:
    n_steps = len(time_steps)
    zeros = np.zeros((n_steps,), dtype=np.int64)
    steps_group.create_dataset("PartOffsets", data=zeros)
    steps_group.create_dataset("NumberOfParts", data=np.ones((n_steps,), dtype=np.int64))
    steps_group.create_dataset("PointOffsets", data=zeros)
    steps_group.create_dataset("CellOffsets", data=zeros)
    steps_group.create_dataset("ConnectivityIdOffsets", data=zeros)
    pt_series: dict[str, list[np.ndarray]] = {}
    cell_series: dict[str, list[np.ndarray]] = {}
    pt_offsets: dict[str, list[int]] = {}
    cell_offsets: dict[str, list[int]] = {}
    step_attr_meta: list[list[dict[str, Any]]] = []
    for s_idx, step in enumerate(time_steps):
        p_map, c_map, a_meta, extra = _prepare_attribute_arrays(
            step.mesh, base_encoded, step.attributes
        )
        for key, val in extra.items():
            field_group.create_dataset(f"step{s_idx}_{key}", data=val)
        for item in a_meta:
            if item["storage"] == "FieldData":
                item["values_key"] = f"step{s_idx}_{item['values_key']}"
                item["ids_key"] = f"step{s_idx}_{item['ids_key']}"
        step_attr_meta.append(a_meta)
        for name, arr in p_map.items():
            pt_offsets.setdefault(name, []).append(
                sum(chunk.shape[0] for chunk in pt_series.get(name, []))
            )
            pt_series.setdefault(name, []).append(arr)
        for name, arr in c_map.items():
            cell_offsets.setdefault(name, []).append(
                sum(chunk.shape[0] for chunk in cell_series.get(name, []))
            )
            cell_series.setdefault(name, []).append(arr)
    _flush_transient_series(
        point_data_group, pt_off_group, pt_series, pt_offsets, n_steps, "point"
    )
    _flush_transient_series(
        cell_data_group, cell_off_group, cell_series, cell_offsets, n_steps, "cell"
    )
    _write_json_field(
        field_group,
        "phydrax_steps_metadata",
        {"static_topology": True, "step_attributes": step_attr_meta},
    )
    return bool(base_encoded["has_polyhedron"])


def _replace_evolving_core_datasets(
    root: h5py.Group,
    steps_group: h5py.Group,
    point_data_group: h5py.Group,
    cell_data_group: h5py.Group,
    pt_off_group: h5py.Group,
    cell_off_group: h5py.Group,
    encoded_steps: Sequence[Mapping[str, Any]],
    /,
) -> None:
    n_steps = len(encoded_steps)
    n_points_arr = np.asarray(
        [item["points"].shape[0] for item in encoded_steps], dtype=np.int64
    )
    n_cells_arr = np.asarray(
        [item["types"].shape[0] for item in encoded_steps], dtype=np.int64
    )
    n_conn_arr = np.asarray(
        [item["connectivity"].shape[0] for item in encoded_steps], dtype=np.int64
    )
    for ds_name in (
        "NumberOfPoints",
        "NumberOfCells",
        "NumberOfConnectivityIds",
        "Points",
        "Types",
        "Offsets",
        "Connectivity",
    ):
        if ds_name in root:
            del root[ds_name]
    root.create_dataset("NumberOfPoints", data=n_points_arr)
    root.create_dataset("NumberOfCells", data=n_cells_arr)
    root.create_dataset("NumberOfConnectivityIds", data=n_conn_arr)
    root.create_dataset(
        "Points", data=np.concatenate([item["points"] for item in encoded_steps], axis=0)
    )
    root.create_dataset(
        "Types", data=np.concatenate([item["types"] for item in encoded_steps], axis=0)
    )
    root.create_dataset(
        "Offsets",
        data=np.concatenate([item["offsets"] for item in encoded_steps], axis=0),
    )
    root.create_dataset(
        "Connectivity",
        data=np.concatenate([item["connectivity"] for item in encoded_steps], axis=0),
    )

    point_offsets = np.concatenate(([0], np.cumsum(n_points_arr[:-1]))).astype(np.int64)
    cell_offsets = np.concatenate(([0], np.cumsum(n_cells_arr[:-1]))).astype(np.int64)
    conn_offsets = np.concatenate(([0], np.cumsum(n_conn_arr[:-1]))).astype(np.int64)
    steps_group.create_dataset("PartOffsets", data=np.arange(n_steps, dtype=np.int64))
    steps_group.create_dataset("NumberOfParts", data=np.ones((n_steps,), dtype=np.int64))
    steps_group.create_dataset("PointOffsets", data=point_offsets)
    steps_group.create_dataset("CellOffsets", data=cell_offsets)
    steps_group.create_dataset("ConnectivityIdOffsets", data=conn_offsets)
    for grp, key, data, offs_grp, offs in (
        (
            point_data_group,
            _POINT_GLOBAL_IDS_NAME,
            np.concatenate([item["point_global_ids"] for item in encoded_steps], axis=0),
            pt_off_group,
            point_offsets,
        ),
        (
            cell_data_group,
            _CELL_GLOBAL_IDS_NAME,
            np.concatenate([item["cell_global_ids"] for item in encoded_steps], axis=0),
            cell_off_group,
            cell_offsets,
        ),
    ):
        if key in grp:
            del grp[key]
        grp.create_dataset(key, data=data)
        offs_grp.create_dataset(key, data=offs)


def _write_evolving_topology_steps(
    root: h5py.Group,
    steps_group: h5py.Group,
    point_data_group: h5py.Group,
    cell_data_group: h5py.Group,
    field_group: h5py.Group,
    pt_off_group: h5py.Group,
    cell_off_group: h5py.Group,
    time_steps: tuple[VtkHdfTimeStep, ...],
    policy: VtkHdfInteropPolicy,
    /,
) -> bool:
    n_steps = len(time_steps)
    encoded_steps = [
        _encode_single_mesh_partition(step.mesh, step.geometry, policy)
        for step in time_steps
    ]
    _replace_evolving_core_datasets(
        root,
        steps_group,
        point_data_group,
        cell_data_group,
        pt_off_group,
        cell_off_group,
        encoded_steps,
    )
    pt_series: dict[str, list[np.ndarray]] = {}
    cell_series: dict[str, list[np.ndarray]] = {}
    pt_offsets: dict[str, list[int]] = {}
    cell_offsets_map: dict[str, list[int]] = {}
    step_meta_list: list[dict[str, Any]] = []
    for s_idx, (step, enc) in enumerate(zip(time_steps, encoded_steps, strict=True)):
        p_map, c_map, a_meta, extra = _prepare_attribute_arrays(
            step.mesh, enc, step.attributes
        )
        for key, val in extra.items():
            field_group.create_dataset(f"step{s_idx}_{key}", data=val)
        for item in a_meta:
            if item["storage"] == "FieldData":
                item["values_key"] = f"step{s_idx}_{item['values_key']}"
                item["ids_key"] = f"step{s_idx}_{item['ids_key']}"
        vpi_key = f"step{s_idx}_vertex_point_indices"
        field_group.create_dataset(vpi_key, data=enc["vertex_point_indices"])
        step_meta_list.append(
            {
                "ambient_dimension": step.mesh.ambient_dimension,
                "numeric_version": step.mesh.numeric_version,
                "blocks": enc["block_meta"],
                "vertex_point_indices_key": vpi_key,
                "attributes": a_meta,
            }
        )
        for name, arr in p_map.items():
            pt_offsets.setdefault(name, []).append(
                sum(chunk.shape[0] for chunk in pt_series.get(name, []))
            )
            pt_series.setdefault(name, []).append(arr)
        for name, arr in c_map.items():
            cell_offsets_map.setdefault(name, []).append(
                sum(chunk.shape[0] for chunk in cell_series.get(name, []))
            )
            cell_series.setdefault(name, []).append(arr)
    _flush_transient_series(
        point_data_group, pt_off_group, pt_series, pt_offsets, n_steps, "point"
    )
    _flush_transient_series(
        cell_data_group, cell_off_group, cell_series, cell_offsets_map, n_steps, "cell"
    )
    _write_json_field(
        field_group,
        "phydrax_steps_metadata",
        {"static_topology": False, "steps": step_meta_list},
    )
    return any(item["has_polyhedron"] for item in encoded_steps)


def _write_steps_group(
    root: h5py.Group,
    time_steps: tuple[VtkHdfTimeStep, ...],
    policy: VtkHdfInteropPolicy,
    static_topology: bool,
    base_encoded: Mapping[str, Any],
    /,
) -> bool:
    steps_group = root.create_group("Steps")
    steps_group.attrs["NSteps"] = np.int64(len(time_steps))
    steps_group.create_dataset(
        "Values", data=np.asarray([step.time for step in time_steps], dtype=np.float64)
    )
    point_data_group = _require_group(root, "PointData")
    cell_data_group = _require_group(root, "CellData")
    field_group = _require_group(root, "FieldData")
    pt_off_group = steps_group.create_group("PointDataOffsets")
    cell_off_group = steps_group.create_group("CellDataOffsets")
    steps_group.create_group("FieldDataOffsets")
    if static_topology:
        return _write_static_topology_steps(
            steps_group,
            point_data_group,
            cell_data_group,
            field_group,
            pt_off_group,
            cell_off_group,
            time_steps,
            base_encoded,
        )
    return _write_evolving_topology_steps(
        root,
        steps_group,
        point_data_group,
        cell_data_group,
        field_group,
        pt_off_group,
        cell_off_group,
        time_steps,
        policy,
    )


def _collect_mesh_export_losses(
    mesh: CellMesh, geometry: CellGeometrySpec | None, /
) -> list[AdapterLoss]:
    losses: list[AdapterLoss] = []
    if mesh.periodic_topology is not None:
        losses.append(
            _loss(
                "periodic_topology",
                "export",
                "VTKHDF stores lifted coordinates and does not represent periodic quotients.",
            )
        )
    if geometry is not None and (
        geometry.exact_coordinate_bank is not None or geometry.source_map is not None
    ):
        losses.append(
            _loss(
                "geometry.exact_coordinate_bank",
                "export",
                "VTKHDF stores binary64 coordinates and omits exact rational source banks.",
            )
        )
    if geometry is not None and geometry.restriction_source is not None:
        losses.append(
            _loss(
                "geometry.restriction_source",
                "export",
                "VTKHDF does not encode cell geometry restriction ancestry.",
            )
        )
    return losses


def _write_core_grid_datasets(
    root: h5py.Group,
    encoded_parts: Sequence[Mapping[str, Any]],
    has_polyhedron: bool,
    policy: VtkHdfInteropPolicy,
    /,
) -> None:
    root.create_dataset(
        "NumberOfPoints",
        data=np.asarray(
            [item["points"].shape[0] for item in encoded_parts], dtype=np.int64
        ),
    )
    root.create_dataset(
        "NumberOfCells",
        data=np.asarray(
            [item["types"].shape[0] for item in encoded_parts], dtype=np.int64
        ),
    )
    root.create_dataset(
        "NumberOfConnectivityIds",
        data=np.asarray(
            [item["connectivity"].shape[0] for item in encoded_parts], dtype=np.int64
        ),
    )
    root.create_dataset(
        "Points", data=np.concatenate([item["points"] for item in encoded_parts], axis=0)
    )
    root.create_dataset(
        "Types", data=np.concatenate([item["types"] for item in encoded_parts], axis=0)
    )
    root.create_dataset(
        "Offsets",
        data=np.concatenate([item["offsets"] for item in encoded_parts], axis=0),
    )
    root.create_dataset(
        "Connectivity",
        data=np.concatenate([item["connectivity"] for item in encoded_parts], axis=0),
    )
    if has_polyhedron and policy.polyhedron_encoding == "explicit_faces":
        root.create_dataset(
            "NumberOfFaceConnectivityIds",
            data=np.asarray(
                [item["face_connectivity"].shape[0] for item in encoded_parts],
                dtype=np.int64,
            ),
        )
        root.create_dataset(
            "FaceOffsets",
            data=np.concatenate([item["face_offsets"] for item in encoded_parts], axis=0),
        )
        root.create_dataset(
            "FaceConnectivity",
            data=np.concatenate(
                [item["face_connectivity"] for item in encoded_parts], axis=0
            ),
        )
        root.create_dataset(
            "PolyhedronOffsets",
            data=np.concatenate([item["poly_offsets"] for item in encoded_parts], axis=0),
        )
        root.create_dataset(
            "PolyhedronToFaces",
            data=np.concatenate(
                [item["poly_to_faces"] for item in encoded_parts], axis=0
            ),
        )


def _write_vtkhdf_data_and_metadata(
    root: h5py.Group,
    mesh: CellMesh,
    geometry: CellGeometrySpec | None,
    encoded_parts: Sequence[Mapping[str, Any]],
    split_from_base: bool,
    attributes: Sequence[MeshAttribute],
    zones: Sequence[MeshZone],
    labels: Sequence[MeshLabel],
    patches: Sequence[MeshPatch],
    steps: tuple[VtkHdfTimeStep, ...],
    policy: VtkHdfInteropPolicy,
    losses: list[AdapterLoss],
    /,
) -> list[str]:
    n_parts = len(encoded_parts)
    point_group = root.create_group("PointData")
    cell_group = root.create_group("CellData")
    field_group = root.create_group("FieldData")
    point_group.create_dataset(
        _POINT_GLOBAL_IDS_NAME,
        data=np.concatenate([item["point_global_ids"] for item in encoded_parts], axis=0),
    )
    cell_group.create_dataset(
        _CELL_GLOBAL_IDS_NAME,
        data=np.concatenate([item["cell_global_ids"] for item in encoded_parts], axis=0),
    )

    preserved_names: list[str] = []
    attr_meta: list[dict[str, Any]] = []
    if n_parts == 1:
        p_map, c_map, attr_meta, extra_fields = _prepare_attribute_arrays(
            mesh, encoded_parts[0], attributes
        )
        for name, arr in p_map.items():
            point_group.create_dataset(name, data=arr)
            preserved_names.append(name)
        for name, arr in c_map.items():
            cell_group.create_dataset(name, data=arr)
            preserved_names.append(name)
        for key, arr in extra_fields.items():
            field_group.create_dataset(key, data=arr)
        preserved_names.extend(
            str(meta["name"]) for meta in attr_meta if meta["storage"] == "FieldData"
        )
        field_group.create_dataset(
            _VERTEX_INDICES_FIELD_NAME, data=encoded_parts[0]["vertex_point_indices"]
        )
    else:
        if attributes:
            attr_meta, preserved_names = _write_multipartition_attributes(
                mesh, encoded_parts, attributes, point_group, cell_group, field_group
            )
        if split_from_base:
            field_group.create_dataset(
                _BASE_VERTEX_IDS_FIELD_NAME,
                data=np.asarray(mesh.vertex_global_ids, dtype=np.int64),
            )

    entity_dims_written: list[int] = []
    for dim in range(1, mesh.topological_dimension):
        field_group.create_dataset(
            f"{_ENTITY_IDS_PREFIX}{dim}",
            data=np.asarray(mesh.entity_set(dim).entity_ids, dtype=np.int64),
        )
        entity_dims_written.append(dim)

    zones_meta, labels_meta, patches_meta = _write_organization_metadata(
        field_group, mesh, zones, labels, patches, losses
    )
    base_blocks_meta: list[dict[str, Any]] = (
        encoded_parts[0]["block_meta"]
        if n_parts == 1
        else [
            {
                "name": block.name,
                "cell_kind": block.cell_kind,
                "count": block.cell_count,
                "arity": block.arity,
                "order": 1,
                "serendipity": False,
                "cell_ids": np.asarray(block.global_ids, dtype=np.int64).tolist(),
            }
            for block in mesh.blocks
        ]
        if split_from_base
        else []
    )
    _write_json_field(
        field_group,
        _METADATA_FIELD_NAME,
        {
            "coordinate_contract": policy.coordinate_contract.to_dict(),
            "ambient_dimension": mesh.ambient_dimension,
            "numeric_version": mesh.numeric_version,
            "blocks": base_blocks_meta,
            "entity_id_dimensions": entity_dims_written,
            "attributes": attr_meta,
            "zones": zones_meta,
            "labels": labels_meta,
            "patches": patches_meta,
            "has_explicit_geometry": geometry is not None,
        },
    )
    if steps:
        static_topo = all(step.mesh.mesh_id == mesh.mesh_id for step in steps)
        if _write_steps_group(root, steps, policy, static_topo, encoded_parts[0]):
            root.attrs["Version"] = np.asarray([2, 3], dtype=np.int64)
    return preserved_names


def write_vtkhdf(
    path: str | os.PathLike[str],
    mesh: CellMesh,
    policy: VtkHdfInteropPolicy,
    /,
    *,
    geometry: CellGeometrySpec | None = None,
    attributes: Sequence[MeshAttribute] = (),
    zones: Sequence[MeshZone] = (),
    labels: Sequence[MeshLabel] = (),
    patches: Sequence[MeshPatch] = (),
    time_steps: Sequence[VtkHdfTimeStep] = (),
    partitions: Sequence[CellMesh] | ArrayLike | None = None,
) -> VtkHdfExportResult:
    """Write a native VTKHDF UnstructuredGrid file with atomic crash-safe publication."""
    if not isinstance(mesh, CellMesh):
        raise TypeError("mesh must be CellMesh.")
    if not isinstance(policy, VtkHdfInteropPolicy):
        raise TypeError("policy must be VtkHdfInteropPolicy.")
    if geometry is not None and not isinstance(geometry, CellGeometrySpec):
        raise TypeError("geometry must be CellGeometrySpec or None.")
    steps = tuple(time_steps)
    if not all(isinstance(step, VtkHdfTimeStep) for step in steps):
        raise TypeError("time_steps must contain VtkHdfTimeStep values.")
    if steps and partitions is not None:
        raise ValueError(
            "Specify either partitions or time_steps per VTKHDF export call."
        )

    losses = _collect_mesh_export_losses(mesh, geometry)
    part_meshes, part_geoms, split_from_base = _resolve_partitions_for_export(
        mesh, geometry, partitions
    )
    encoded_parts = [
        _encode_single_mesh_partition(pm, pg, policy)
        for pm, pg in zip(part_meshes, part_geoms, strict=True)
    ]
    n_parts = len(encoded_parts)
    has_polyhedron = any(item["has_polyhedron"] for item in encoded_parts)
    version = np.asarray([2, 3] if (has_polyhedron or steps) else [2, 1], dtype=np.int64)

    buffer = io.BytesIO()
    with h5py.File(buffer, mode="w") as handle:
        root = handle.create_group("VTKHDF")
        root.attrs["Version"] = version
        root.attrs["Type"] = np.bytes_(b"UnstructuredGrid")
        _write_core_grid_datasets(root, encoded_parts, has_polyhedron, policy)
        preserved_names = _write_vtkhdf_data_and_metadata(
            root,
            mesh,
            geometry,
            encoded_parts,
            split_from_base,
            attributes,
            zones,
            labels,
            patches,
            steps,
            policy,
            losses,
        )

    destination = Path(os.fspath(path)).expanduser()
    receipt = publish_bytes(
        destination,
        buffer.getvalue(),
        maximum_bytes=policy.maximum_file_bytes,
        mode="atomic_replace",
    )
    report = _build_report(
        "phydrax-cell-mesh",
        "vtkhdf-unstructured-grid",
        mesh.mesh_id,
        content_source_identity("vtkhdf", receipt.content_sha256),
        losses,
        policy,
        preserved=preserved_names,
    )
    return VtkHdfExportResult(destination, report, n_parts, len(steps))


# ---------------------------------------------------------------------------
# Decoding helpers (VTKHDF arrays -> Phydrax CellMesh / CellGeometrySpec)
# ---------------------------------------------------------------------------


def _decode_polyhedron_face_stream(
    stream: np.ndarray, point_offset: int, point_global_remap: np.ndarray | None, /
) -> tuple[np.ndarray, ...]:
    stream_i64 = np.ascontiguousarray(stream, dtype=np.int64)
    native = _native_codecs.vtk_decode_polyhedron_streams(
        np.asarray((0, stream_i64.size), dtype=np.int64),
        stream_i64,
        point_offset=point_offset,
        point_remap=point_global_remap,
        strict_min_faces=True,
    )
    if native is not None:
        if native.error_kind is not _native_codecs.MeshIoErrorKind.NONE:
            raise ResourceReadError(
                "malformed",
                native.error_message or "VTK_POLYHEDRON face stream is malformed.",
            )
        fvo = native.face_vertex_offsets.tolist()
        fv = native.face_vertices
        return tuple(fv[fvo[i] : fvo[i + 1]].copy() for i in range(len(fvo) - 1))

    if stream.size < 5:
        raise ResourceReadError("malformed", "VTK_POLYHEDRON face stream is truncated.")
    n_faces = int(stream[0])
    if n_faces < 4:
        raise ResourceReadError(
            "malformed", "VTK_POLYHEDRON requires at least four faces."
        )
    cursor = 1
    loops: list[np.ndarray] = []
    for _ in range(n_faces):
        if cursor >= stream.size:
            raise ResourceReadError(
                "malformed", "VTK_POLYHEDRON face stream is truncated."
            )
        arity = int(stream[cursor])
        cursor += 1
        if arity < 3 or cursor + arity > stream.size:
            raise ResourceReadError("malformed", "VTK_POLYHEDRON face loop is malformed.")
        raw_verts = stream[cursor : cursor + arity] + point_offset
        if point_global_remap is not None:
            raw_verts = point_global_remap[raw_verts]
        loops.append(raw_verts.astype(np.int32, copy=False))
        cursor += arity
    if cursor != stream.size:
        raise ResourceReadError(
            "malformed", "VTK_POLYHEDRON face stream has trailing data."
        )
    return tuple(loops)


def _deduplicate_partition_points(
    points_3d: np.ndarray,
    part_count: int,
    point_global_ids_raw: np.ndarray | None,
    field_group: h5py.Group | None,
    losses: list[AdapterLoss],
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if point_global_ids_raw is None:
        losses.append(
            _loss(
                "point_global_ids",
                "import",
                "VTKHDF source supplied no Phydrax point global IDs.",
                category="synthesized",
                changes_interpretation=False,
            )
        )
        return points_3d, np.arange(points_3d.shape[0], dtype=np.int64), None
    if part_count == 1:
        if np.unique(point_global_ids_raw).size != point_global_ids_raw.size:
            raise ResourceReadError("malformed", "Duplicate point global IDs in VTKHDF.")
        return points_3d, point_global_ids_raw, None
    uniq_ids, first_idx, inverse = np.unique(
        point_global_ids_raw, return_index=True, return_inverse=True
    )
    if field_group is not None and _BASE_VERTEX_IDS_FIELD_NAME in field_group:
        base_vids = _read_int_dataset(field_group, _BASE_VERTEX_IDS_FIELD_NAME)
        if base_vids.size == uniq_ids.size and np.array_equal(
            np.sort(base_vids), uniq_ids
        ):
            pos = {int(gid): i for i, gid in enumerate(uniq_ids.tolist())}
            order = np.asarray(
                [pos[int(gid)] for gid in base_vids.tolist()], dtype=np.int64
            )
        else:
            order = np.argsort(first_idx, kind="stable")
    else:
        order = np.argsort(first_idx, kind="stable")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(order.size, dtype=np.int64)
    return points_3d[first_idx[order]], uniq_ids[order], inv_order[inverse]


def _decode_single_cell_entry(
    vtype: int,
    seg: np.ndarray,
    p_off: int,
    point_remap: np.ndarray | None,
    cid: int,
    global_c: int,
    explicit_faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    poly_idx: int,
    losses: list[AdapterLoss],
    /,
) -> tuple[dict[str, Any] | None, int]:
    if vtype == VTK_POLYHEDRON:
        if explicit_faces is not None:
            f_offs, f_conn, p_offs, p_faces = explicit_faces
            face_ids = p_faces[int(p_offs[poly_idx]) : int(p_offs[poly_idx + 1])]
            loops_list: list[np.ndarray] = []
            for fid in face_ids.tolist():
                fv = f_conn[int(f_offs[int(fid)]) : int(f_offs[int(fid) + 1])] + p_off
                if point_remap is not None:
                    fv = point_remap[fv]
                loops_list.append(fv.astype(np.int32, copy=False))
            loops = tuple(loops_list)
            poly_idx += 1
        else:
            loops = _decode_polyhedron_face_stream(seg, p_off, point_remap)
        verts_sorted = np.unique(np.concatenate(loops))
        return (
            {
                "kind": "polyhedron",
                "order": 1,
                "serendipity": False,
                "vtk_type": vtype,
                "nodes": verts_sorted,
                "loops": loops,
                "arity": int(verts_sorted.size),
                "cid": cid,
                "cell_index": global_c,
            },
            poly_idx,
        )
    if vtype == VTK_POLYGON:
        raw_nodes = seg + p_off
        if point_remap is not None:
            raw_nodes = point_remap[raw_nodes]
        arity = int(raw_nodes.size)
        if arity < 3:
            raise ResourceReadError("malformed", "VTK_POLYGON requires >= 3 vertices.")
        poly_kind = (
            "triangle" if arity == 3 else "quadrilateral" if arity == 4 else "polygon"
        )
        resolved_type = VTK_TRIANGLE if arity == 3 else VTK_QUAD if arity == 4 else vtype
        return (
            {
                "kind": poly_kind,
                "order": 1,
                "serendipity": False,
                "vtk_type": resolved_type,
                "nodes": raw_nodes.astype(np.int64, copy=False),
                "loops": None,
                "arity": arity,
                "cid": cid,
                "cell_index": global_c,
            },
            poly_idx,
        )
    if vtype in _FIXED_VTK_CELLS or vtype in _LAGRANGE_TYPE_TO_KIND:
        raw_nodes = seg + p_off
        if point_remap is not None:
            raw_nodes = point_remap[raw_nodes]
        if vtype in _FIXED_VTK_CELLS:
            kind, order, ser, _, expected_n = _FIXED_VTK_CELLS[vtype]
            if raw_nodes.size != expected_n:
                raise ResourceReadError(
                    "malformed",
                    f"VTK cell {vtype} expected {expected_n} nodes, got {raw_nodes.size}.",
                )
        else:
            kind = _LAGRANGE_TYPE_TO_KIND[vtype]
            order = _infer_lagrange_order(kind, int(raw_nodes.size))
            ser = False
        return (
            {
                "kind": kind,
                "order": order,
                "serendipity": ser,
                "vtk_type": vtype,
                "nodes": raw_nodes.astype(np.int64, copy=False),
                "loops": None,
                "arity": _KIND_CORNER_COUNT[kind],
                "cid": cid,
                "cell_index": global_c,
            },
            poly_idx,
        )
    losses.append(
        _loss(f"cells[{global_c}]", "import", f"VTK cell type {vtype} is unsupported.")
    )
    return None, poly_idx


def _decode_partition_cells(
    types: np.ndarray,
    offsets: np.ndarray,
    connectivity: np.ndarray,
    part_summaries: tuple[VtkHdfPartitionSummary, ...],
    cell_global_ids: np.ndarray,
    point_remap: np.ndarray | None,
    explicit_faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    losses: list[AdapterLoss],
    /,
) -> list[dict[str, Any]]:
    decoded_cells: list[dict[str, Any]] = []
    poly_idx = 0
    for part_idx, part in enumerate(part_summaries):
        off_start = part.cell_offset + part_idx
        part_offsets = offsets[off_start : off_start + part.cell_count + 1]
        if (
            part_offsets.size != part.cell_count + 1
            or int(part_offsets[0]) != 0
            or int(part_offsets[-1]) != part.connectivity_count
        ):
            raise ResourceReadError("malformed", "VTKHDF Offsets array is inconsistent.")
        for local_c in range(part.cell_count):
            global_c = part.cell_offset + local_c
            c0 = part.connectivity_offset + int(part_offsets[local_c])
            c1 = part.connectivity_offset + int(part_offsets[local_c + 1])
            if c0 < 0 or c1 < c0 or c1 > connectivity.size:
                raise ResourceReadError(
                    "malformed", "VTKHDF Connectivity slice out of range."
                )
            entry, poly_idx = _decode_single_cell_entry(
                int(types[global_c]),
                connectivity[c0:c1],
                part.point_offset,
                point_remap,
                int(cell_global_ids[global_c]),
                global_c,
                explicit_faces,
                poly_idx,
                losses,
            )
            if entry is not None:
                decoded_cells.append(entry)
    return decoded_cells


def _group_decoded_cells(
    decoded_cells: list[dict[str, Any]],
    topo_dim: int,
    metadata: Mapping[str, Any] | None,
    /,
) -> list[tuple[str, str, int, bool, list[dict[str, Any]]]]:
    meta_blocks = metadata.get("blocks") if metadata is not None else None
    if (
        isinstance(meta_blocks, list)
        and meta_blocks
        and sum(int(item["count"]) for item in meta_blocks) == len(decoded_cells)
    ):
        by_cid = {int(cell["cid"]): cell for cell in decoded_cells}
        has_explicit_ids = all("cell_ids" in item for item in meta_blocks)
        specs: list[tuple[str, str, int, bool, list[dict[str, Any]]]] = []
        cursor = 0
        for item in meta_blocks:
            cnt = int(item["count"])
            chunk = (
                [by_cid[int(cid)] for cid in item["cell_ids"]]
                if has_explicit_ids
                else decoded_cells[cursor : cursor + cnt]
            )
            specs.append(
                (
                    str(item["name"]),
                    str(item["cell_kind"]),
                    int(item["order"]),
                    bool(item.get("serendipity", False)),
                    chunk,
                )
            )
            cursor += cnt
        return specs

    grouped: dict[tuple[str, int, bool, int], list[dict[str, Any]]] = {}
    for cell in decoded_cells:
        key = (
            str(cell["kind"]),
            int(cell["order"]),
            bool(cell["serendipity"]),
            int(cell["arity"]),
        )
        grouped.setdefault(key, []).append(cell)
    result: list[tuple[str, str, int, bool, list[dict[str, Any]]]] = []
    for idx, ((kind, order, ser, arity), chunk) in enumerate(grouped.items()):
        suffix = f"a{arity}" if kind in ("polygon", "polyhedron") else f"p{order}"
        result.append((f"{kind}_{suffix}_{idx}", kind, order, ser, chunk))
    if topo_dim == 2:
        result.sort(key=lambda item: item[4][0]["arity"])
    return result


def _prepare_block_routes(
    block_specs: Sequence[tuple[str, str, int, bool, list[dict[str, Any]]]], /
) -> tuple[
    dict[str, FiniteElementSpec | CellVertexGeometryElement],
    dict[str, np.ndarray],
    list[np.ndarray],
    bool,
]:
    elements_map: dict[str, FiniteElementSpec | CellVertexGeometryElement] = {}
    routes_map: dict[str, np.ndarray] = {}
    corner_rows_list: list[np.ndarray] = []
    has_high_order = False
    for b_name, b_kind, b_order, b_ser, chunk in block_specs:
        if b_kind in ("polyhedron", "polygon"):
            verts_mat = (
                np.stack([c["nodes"] for c in chunk], axis=0).astype(np.int32, copy=False)
                if chunk
                else np.empty((0, 0), dtype=np.int32)
            )
            corner_rows_list.append(verts_mat)
            elements_map[b_name] = CellVertexGeometryElement(b_kind, verts_mat.shape[1])
            routes_map[b_name] = verts_mat
            continue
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
        if not chunk:
            elem_conn_rows = np.empty((0, elem_ref.shape[0]), dtype=np.int32)
        else:
            first_vtype = int(chunk[0]["vtk_type"])
            first_n_nodes = chunk[0]["nodes"].size
            if all(
                int(cell["vtk_type"]) == first_vtype
                and cell["nodes"].size == first_n_nodes
                for cell in chunk
            ):
                perm = _match_node_permutation(
                    _vtk_reference_nodes(first_vtype, first_n_nodes), elem_ref
                )
                raw_mat = np.stack([cell["nodes"] for cell in chunk], axis=0)
                elem_conn_rows = raw_mat[:, perm].astype(np.int32, copy=False)
            else:
                elem_conn_rows = np.empty((len(chunk), elem_ref.shape[0]), dtype=np.int32)
                grouped_rows: dict[tuple[int, int], list[int]] = {}
                for row_i, cell in enumerate(chunk):
                    key = (int(cell["vtk_type"]), cell["nodes"].size)
                    grouped_rows.setdefault(key, []).append(row_i)
                for (vtype, n_nodes), row_indices in grouped_rows.items():
                    perm = _match_node_permutation(
                        _vtk_reference_nodes(vtype, n_nodes), elem_ref
                    )
                    sub_mat = np.stack(
                        [chunk[row_i]["nodes"] for row_i in row_indices], axis=0
                    )
                    elem_conn_rows[row_indices] = sub_mat[:, perm].astype(
                        np.int32, copy=False
                    )
        elements_map[b_name] = element
        routes_map[b_name] = elem_conn_rows
        corner_rows_list.append(elem_conn_rows[:, corner_in_elem])
    return elements_map, routes_map, corner_rows_list, has_high_order


def _resolve_cell_global_ids_for_slice(
    n_cells: int, cell_global_ids_raw: np.ndarray | None, losses: list[AdapterLoss], /
) -> np.ndarray:
    if cell_global_ids_raw is None:
        losses.append(
            _loss(
                "cell_global_ids",
                "import",
                "VTKHDF source supplied no Phydrax cell global IDs.",
                category="synthesized",
                changes_interpretation=False,
            )
        )
        return np.arange(n_cells, dtype=np.int64)
    if (
        cell_global_ids_raw.shape != (n_cells,)
        or np.unique(cell_global_ids_raw).size != n_cells
    ):
        raise ResourceReadError("malformed", "Invalid cell global IDs in VTKHDF.")
    return cell_global_ids_raw


def _assemble_decoded_mesh_and_geometry(
    points_nd: np.ndarray,
    point_global_ids: np.ndarray,
    block_specs: list[tuple[str, str, int, bool, list[dict[str, Any]]]],
    elements_map: dict[str, FiniteElementSpec | CellVertexGeometryElement],
    routes_map: dict[str, np.ndarray],
    corner_rows_list: list[np.ndarray],
    corner_point_indices: np.ndarray,
    has_high_order: bool,
    numeric_version: str,
    metadata: Mapping[str, Any] | None,
    field_group: h5py.Group | None,
    /,
) -> tuple[CellMesh, CellGeometrySpec | None, np.ndarray]:
    point_to_vertex = np.full((points_nd.shape[0],), -1, dtype=np.int32)
    point_to_vertex[corner_point_indices] = np.arange(
        corner_point_indices.size, dtype=np.int32
    )
    has_polyhedron = any(spec[1] == "polyhedron" for spec in block_specs)
    blocks_out: list[CellBlock | PolyhedralBlock] = []
    poly_entries_out: list[tuple[np.ndarray, ...] | tuple[str, np.ndarray]] = []
    ordered_cids: list[np.ndarray] = []
    ordered_cell_indices: list[int] = []
    for (b_name, b_kind, _, _, chunk), corner_pts in zip(
        block_specs, corner_rows_list, strict=True
    ):
        local_corners = point_to_vertex[corner_pts]
        if np.any(local_corners < 0):
            raise ResourceReadError(
                "malformed", "Cell corner references undeclared vertex."
            )
        cids = np.asarray([c["cid"] for c in chunk], dtype=np.int64)
        ordered_cids.append(cids)
        ordered_cell_indices.extend(int(c["cell_index"]) for c in chunk)
        if b_kind == "polyhedron":
            blocks_out.append(PolyhedralBlock(b_name, local_corners, global_ids=cids))
            poly_entries_out.extend(
                tuple(point_to_vertex[loop] for loop in cell["loops"]) for cell in chunk
            )
        else:
            blocks_out.append(CellBlock(b_name, b_kind, local_corners, global_ids=cids))
            if has_polyhedron:
                poly_entries_out.append((_family_kind(b_kind), local_corners))

    entity_global_ids = {
        int(dim): _read_int_dataset(field_group, f"{_ENTITY_IDS_PREFIX}{int(dim)}")
        for dim in (
            metadata.get("entity_id_dimensions", ()) if metadata is not None else ()
        )
        if field_group is not None and f"{_ENTITY_IDS_PREFIX}{int(dim)}" in field_group
    }
    mesh_vids = point_global_ids[corner_point_indices]
    poly_conn = (
        polyhedral_connectivity(
            tuple(poly_entries_out),
            corner_point_indices.size,
            vertex_global_ids=mesh_vids,
            edge_global_ids=entity_global_ids.get(1),
            face_global_ids=entity_global_ids.get(2),
            cell_global_ids=np.concatenate(ordered_cids),
        )
        if has_polyhedron
        else None
    )
    mesh = CellMesh(
        points_nd[corner_point_indices],
        tuple(blocks_out),
        vertex_global_ids=mesh_vids,
        entity_global_ids=entity_global_ids if entity_global_ids else None,
        polyhedral_connectivity=poly_conn,
        numeric_version=numeric_version,
    )
    has_explicit_geo = bool(
        has_high_order
        or (metadata is not None and metadata.get("has_explicit_geometry", False))
    )
    geometry_out: CellGeometrySpec | None = None
    if has_explicit_geo:
        geo_routes = {
            name: (
                point_to_vertex[route]
                if isinstance(elements_map[name], CellVertexGeometryElement)
                else route
            )
            for name, route in routes_map.items()
        }
        geo_points = (
            points_nd[corner_point_indices]
            if any(
                isinstance(el, CellVertexGeometryElement) for el in elements_map.values()
            )
            and not has_high_order
            else points_nd
        )
        geometry_out = CellGeometrySpec(elements_map, geo_routes, geo_points)
    return mesh, geometry_out, np.asarray(ordered_cell_indices, dtype=np.int64)


def _decode_partition_slice_to_cells(
    points_3d: np.ndarray,
    types: np.ndarray,
    offsets: np.ndarray,
    connectivity: np.ndarray,
    part_summaries: tuple[VtkHdfPartitionSummary, ...],
    point_global_ids_raw: np.ndarray | None,
    cell_global_ids_raw: np.ndarray | None,
    explicit_faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    metadata: Mapping[str, Any] | None,
    field_group: h5py.Group | None,
    policy: VtkHdfInteropPolicy,
    losses: list[AdapterLoss],
    /,
    *,
    vertex_point_indices_override: np.ndarray | None = None,
) -> tuple[CellMesh, CellGeometrySpec | None, np.ndarray, np.ndarray, np.ndarray]:
    if points_3d.shape[0] == 0 or types.shape[0] == 0:
        raise ResourceReadError("malformed", "VTKHDF grid must contain points and cells.")
    if points_3d.shape[0] > policy.maximum_vertices:
        raise ResourceReadError("limit", "VTKHDF point count exceeds maximum_vertices.")
    if types.shape[0] > policy.maximum_cells:
        raise ResourceReadError("limit", "VTKHDF cell count exceeds maximum_cells.")
    if not np.all(np.isfinite(points_3d)):
        raise ResourceReadError("malformed", "VTKHDF points contain non-finite values.")

    ambient_dim = 3 if metadata is None else int(metadata.get("ambient_dimension", 3))
    numeric_version = (
        "0" if metadata is None else str(metadata.get("numeric_version", "0"))
    )
    if ambient_dim not in (1, 2, 3):
        raise ResourceReadError(
            "malformed", "Invalid ambient_dimension in VTKHDF metadata."
        )

    unique_points_3d, point_global_ids, point_remap = _deduplicate_partition_points(
        points_3d, len(part_summaries), point_global_ids_raw, field_group, losses
    )
    cell_global_ids = _resolve_cell_global_ids_for_slice(
        types.shape[0], cell_global_ids_raw, losses
    )
    decoded_cells = _decode_partition_cells(
        types,
        offsets,
        connectivity,
        part_summaries,
        cell_global_ids,
        point_remap,
        explicit_faces,
        losses,
    )
    if not decoded_cells:
        raise ResourceReadError("malformed", "VTKHDF file contains no supported cells.")
    dims = {_KIND_DIMENSION[cell["kind"]] for cell in decoded_cells}
    if len(dims) != 1:
        raise ValueError(
            "VTKHDF CellMesh import requires one uniform topological dimension."
        )
    topo_dim = dims.pop()
    points_nd = unique_points_3d[:, : max(ambient_dim, topo_dim)]

    block_specs = _group_decoded_cells(decoded_cells, topo_dim, metadata)
    elements_map, routes_map, corner_rows_list, has_high_order = _prepare_block_routes(
        block_specs
    )
    corner_point_indices = vertex_point_indices_override
    if (
        corner_point_indices is None
        and field_group is not None
        and _VERTEX_INDICES_FIELD_NAME in field_group
    ):
        corner_point_indices = _read_int_dataset(field_group, _VERTEX_INDICES_FIELD_NAME)
    if corner_point_indices is None:
        corner_point_indices = (
            np.unique(
                np.concatenate([rows.reshape(-1) for rows in corner_rows_list])
            ).astype(np.int64)
            if has_high_order
            else np.arange(points_nd.shape[0], dtype=np.int64)
        )
    mesh, geometry_out, cell_order = _assemble_decoded_mesh_and_geometry(
        points_nd,
        point_global_ids,
        block_specs,
        elements_map,
        routes_map,
        corner_rows_list,
        corner_point_indices,
        has_high_order,
        numeric_version,
        metadata,
        field_group,
    )
    return mesh, geometry_out, point_global_ids, corner_point_indices, cell_order


def _slice_vtk_data_array(
    dataset: h5py.Dataset,
    name: str,
    offsets_map: Mapping[str, int] | None,
    count: int,
    fallback_slice: tuple[int, int] | None,
    static_data_cache: dict[str, np.ndarray] | None,
    /,
) -> np.ndarray:
    if offsets_map is not None and name in offsets_map:
        start = offsets_map[name]
        return _read_vtk_data_span(dataset, (start, start + count))
    if fallback_slice is not None:
        return _read_vtk_data_span(dataset, fallback_slice)
    if static_data_cache is None:
        return np.asarray(dataset[()])
    key = dataset.name
    if key not in static_data_cache:
        data = np.asarray(dataset[()])
        data.setflags(write=False)
        static_data_cache[key] = data
    return static_data_cache[key]


def _decode_point_data_attrs(
    mesh: CellMesh,
    point_group: h5py.Group | None,
    meta_by_name: Mapping[tuple[str, str], Mapping[str, Any]],
    point_global_ids: np.ndarray,
    corner_point_indices: np.ndarray,
    point_slice: tuple[int, int] | None,
    point_data_offsets: Mapping[str, int] | None,
    raw_point_count: int,
    raw_point_ids_for_dedup: np.ndarray | None,
    losses: list[AdapterLoss],
    static_data_cache: dict[str, np.ndarray] | None,
    /,
) -> list[MeshAttribute]:
    if point_group is None:
        return []
    attributes: list[MeshAttribute] = []
    vertex_ids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    for name in sorted(point_group.keys()):
        dataset = point_group[name]
        if name == _POINT_GLOBAL_IDS_NAME or not isinstance(dataset, h5py.Dataset):
            continue
        raw_vals = _slice_vtk_data_array(
            dataset,
            name,
            point_data_offsets,
            raw_point_count,
            point_slice,
            static_data_cache,
        )
        if raw_vals.dtype.kind not in "biuf" or (
            raw_vals.dtype.kind == "f" and not np.all(np.isfinite(raw_vals))
        ):
            losses.append(
                _loss(
                    f"PointData.{name}",
                    "import",
                    "Non-numeric or non-finite VTKHDF PointData array dropped.",
                )
            )
            continue
        if (
            raw_point_ids_for_dedup is not None
            and raw_vals.ndim > 0
            and raw_vals.shape[0] == raw_point_count == raw_point_ids_for_dedup.size
            and raw_vals.shape[0] != point_global_ids.size
        ):
            pos_by_gid = {
                int(gid): i for i, gid in enumerate(raw_point_ids_for_dedup.tolist())
            }
            raw_vals = np.asarray(
                [raw_vals[pos_by_gid[int(gid)]] for gid in point_global_ids.tolist()],
                dtype=raw_vals.dtype,
            )
        if raw_vals.ndim == 0 or raw_vals.shape[0] != point_global_ids.size:
            raise ResourceReadError(
                "malformed", f"VTKHDF PointData/{name} length mismatches point count."
            )
        vals = raw_vals[corner_point_indices]
        if corner_point_indices.size != point_global_ids.size:
            losses.append(
                _loss(
                    f"PointData.{name}.nonvertex_values",
                    "import",
                    "High-order non-vertex PointData values were restricted to mesh vertices.",
                )
            )
        order = np.argsort(vertex_ids, kind="stable")
        meta = meta_by_name.get(("PointData", name))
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
        attributes.append(
            MeshAttribute(
                name,
                role,
                _mesh_scope(mesh, 0, vertex_ids[order]),
                vals[order],
                unit=unit,
            )
        )
    return attributes


def _decode_cell_data_attrs(
    mesh: CellMesh,
    cell_group: h5py.Group | None,
    meta_by_name: Mapping[tuple[str, str], Mapping[str, Any]],
    cell_order: np.ndarray,
    cell_slice: tuple[int, int] | None,
    cell_data_offsets: Mapping[str, int] | None,
    raw_cell_count: int,
    losses: list[AdapterLoss],
    static_data_cache: dict[str, np.ndarray] | None,
    /,
) -> list[MeshAttribute]:
    if cell_group is None:
        return []
    attributes: list[MeshAttribute] = []
    cell_ids = np.concatenate(
        tuple(np.asarray(block.global_ids, dtype=np.int64) for block in mesh.blocks)
    )
    for name in sorted(cell_group.keys()):
        dataset = cell_group[name]
        if name == _CELL_GLOBAL_IDS_NAME or not isinstance(dataset, h5py.Dataset):
            continue
        raw_vals = _slice_vtk_data_array(
            dataset,
            name,
            cell_data_offsets,
            raw_cell_count,
            cell_slice,
            static_data_cache,
        )
        if raw_vals.dtype.kind not in "biuf" or (
            raw_vals.dtype.kind == "f" and not np.all(np.isfinite(raw_vals))
        ):
            losses.append(
                _loss(
                    f"CellData.{name}",
                    "import",
                    "Non-numeric or non-finite VTKHDF CellData array dropped.",
                )
            )
            continue
        if raw_vals.ndim == 0 or raw_vals.shape[0] != raw_cell_count:
            raise ResourceReadError(
                "malformed", f"VTKHDF CellData/{name} length mismatches cell count."
            )
        reordered = raw_vals[cell_order]
        order = np.argsort(cell_ids, kind="stable")
        meta = meta_by_name.get(("CellData", name))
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
        attributes.append(
            MeshAttribute(
                name,
                role,
                _mesh_scope(mesh, mesh.topological_dimension, cell_ids[order]),
                reordered[order],
                unit=unit,
            )
        )
    return attributes


def _decode_field_data_attrs(
    mesh: CellMesh,
    field_group: h5py.Group | None,
    attr_meta_list: Sequence[Mapping[str, Any]] | None,
    /,
) -> list[MeshAttribute]:
    if attr_meta_list is None or field_group is None:
        return []
    attributes: list[MeshAttribute] = []
    for meta in attr_meta_list:
        if str(meta.get("storage")) != "FieldData":
            continue
        vals = np.asarray(_require_dataset(field_group, str(meta["values_key"]))[()])
        eids = np.asarray(
            _require_dataset(field_group, str(meta["ids_key"]))[()], dtype=np.int64
        )
        order = np.argsort(eids, kind="stable")
        unit = (
            None if meta.get("unit") is None else UnitDefinition.from_dict(meta["unit"])
        )
        attributes.append(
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
    return attributes


def _decode_attributes(
    mesh: CellMesh,
    point_group: h5py.Group | None,
    cell_group: h5py.Group | None,
    field_group: h5py.Group | None,
    attr_meta_list: Sequence[Mapping[str, Any]] | None,
    point_global_ids: np.ndarray,
    corner_point_indices: np.ndarray,
    cell_order: np.ndarray,
    point_slice: tuple[int, int] | None,
    cell_slice: tuple[int, int] | None,
    point_data_offsets: Mapping[str, int] | None,
    cell_data_offsets: Mapping[str, int] | None,
    raw_point_count: int,
    raw_cell_count: int,
    raw_point_ids_for_dedup: np.ndarray | None,
    losses: list[AdapterLoss],
    /,
    *,
    static_data_cache: dict[str, np.ndarray] | None = None,
) -> tuple[MeshAttribute, ...]:
    meta_by_name: dict[tuple[str, str], Mapping[str, Any]] = (
        {(str(item["storage"]), str(item["name"])): item for item in attr_meta_list}
        if attr_meta_list is not None
        else {}
    )
    return tuple(
        [
            *_decode_point_data_attrs(
                mesh,
                point_group,
                meta_by_name,
                point_global_ids,
                corner_point_indices,
                point_slice,
                point_data_offsets,
                raw_point_count,
                raw_point_ids_for_dedup,
                losses,
                static_data_cache,
            ),
            *_decode_cell_data_attrs(
                mesh,
                cell_group,
                meta_by_name,
                cell_order,
                cell_slice,
                cell_data_offsets,
                raw_cell_count,
                losses,
                static_data_cache,
            ),
            *_decode_field_data_attrs(mesh, field_group, attr_meta_list),
        ]
    )


def _decode_organization(
    mesh: CellMesh, metadata: Mapping[str, Any] | None, field_group: h5py.Group | None, /
) -> tuple[tuple[MeshZone, ...], tuple[MeshLabel, ...], tuple[MeshPatch, ...]]:
    if metadata is None or field_group is None:
        return (), (), ()
    zones_out = [
        MeshZone(
            str(item["name"]),
            MeshZoneRole(str(item["role"])),
            _mesh_scope(
                mesh,
                int(item["entity_dimension"]),
                _read_int_dataset(field_group, str(item["ids_key"])),
                str(item["entity_kind"]),
            ),
            material_id=item.get("material_id"),
            region_role=None
            if item.get("region_role") is None
            else RegionRole(str(item["region_role"])),
        )
        for item in metadata.get("zones", ())
    ]
    labels_out = [
        MeshLabel(
            str(item["name"]),
            _mesh_scope(
                mesh,
                int(item["entity_dimension"]),
                _read_int_dataset(field_group, str(item["ids_key"])),
                str(item["entity_kind"]),
            ),
        )
        for item in metadata.get("labels", ())
    ]
    patches_out = [
        MeshPatch(
            str(item["name"]),
            _mesh_scope(
                mesh,
                int(item["entity_dimension"]),
                _read_int_dataset(field_group, str(item["ids_key"])),
                str(item["entity_kind"]),
            ),
            connected=bool(item.get("connected", True)),
            adjacent_zone_ids=tuple(str(z) for z in item.get("adjacent_zone_ids", ())),
        )
        for item in metadata.get("patches", ())
    ]
    return (
        validate_mesh_zones(tuple(zones_out)),
        validate_mesh_labels(tuple(labels_out)),
        tuple(patches_out),
    )


def _build_partition_summaries(
    n_points: np.ndarray, n_cells: np.ndarray, n_conn: np.ndarray, /
) -> tuple[VtkHdfPartitionSummary, ...]:
    if not (n_points.ndim == 1 and n_cells.ndim == 1 and n_conn.ndim == 1):
        raise ResourceReadError("malformed", "VTKHDF NumberOf* datasets must be 1D.")
    if not (n_points.size == n_cells.size == n_conn.size) or n_points.size == 0:
        raise ResourceReadError(
            "malformed", "VTKHDF NumberOf* datasets have mismatched sizes."
        )
    summaries: list[VtkHdfPartitionSummary] = []
    pt_off = cell_off = conn_off = 0
    for idx in range(n_points.size):
        pt_c, c_c, k_c = int(n_points[idx]), int(n_cells[idx]), int(n_conn[idx])
        if pt_c < 0 or c_c < 0 or k_c < 0:
            raise ResourceReadError(
                "malformed", "VTKHDF partition counts must be nonnegative."
            )
        summaries.append(
            VtkHdfPartitionSummary(idx, pt_off, pt_c, cell_off, c_c, conn_off, k_c)
        )
        pt_off += pt_c
        cell_off += c_c
        conn_off += k_c
    return tuple(summaries)


def _read_explicit_polyhedron_arrays(
    root: h5py.Group, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    if "FaceConnectivity" not in root or "FaceOffsets" not in root:
        return None
    if "PolyhedronToFaces" not in root or "PolyhedronOffsets" not in root:
        raise ResourceReadError(
            "malformed",
            "Explicit VTKHDF polyhedra require PolyhedronOffsets and PolyhedronToFaces.",
        )
    return (
        _read_int_dataset(root, "FaceOffsets"),
        _read_int_dataset(root, "FaceConnectivity"),
        _read_int_dataset(root, "PolyhedronOffsets"),
        _read_int_dataset(root, "PolyhedronToFaces"),
    )


def _read_step_headers(
    steps_group: h5py.Group, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if "NSteps" not in steps_group.attrs:
        raise ResourceReadError("malformed", "VTKHDF Steps group lacks NSteps attribute.")
    n_steps = int(np.asarray(steps_group.attrs["NSteps"]).reshape(()))
    values = np.asarray(_require_dataset(steps_group, "Values")[()], dtype=np.float64)
    if values.shape != (n_steps,) or not np.all(np.isfinite(values)):
        raise ResourceReadError("malformed", "VTKHDF Steps/Values is malformed.")
    part_offsets = _read_int_dataset(steps_group, "PartOffsets")
    num_parts = _read_int_dataset(steps_group, "NumberOfParts")
    point_offsets = _read_int_dataset(steps_group, "PointOffsets")
    cell_offsets = _read_int_dataset(steps_group, "CellOffsets")
    conn_offsets = _read_int_dataset(steps_group, "ConnectivityIdOffsets")
    for arr, label in (
        (part_offsets, "PartOffsets"),
        (num_parts, "NumberOfParts"),
        (point_offsets, "PointOffsets"),
        (cell_offsets, "CellOffsets"),
        (conn_offsets, "ConnectivityIdOffsets"),
    ):
        if arr.shape != (n_steps,):
            raise ResourceReadError(
                "malformed", f"VTKHDF Steps/{label} shape mismatches NSteps."
            )
    return values, part_offsets, num_parts, point_offsets, cell_offsets, conn_offsets


def _read_step_offset_vectors(
    steps_group: h5py.Group, name: str, n_steps: int, /
) -> dict[str, np.ndarray]:
    group = _read_optional_group(steps_group, name)
    if group is None:
        return {}
    return {key: _read_int_dataset(group, key, shape=(n_steps,)) for key in group}


def _decode_evolving_step(
    timestamp: float,
    p0: int,
    np_s: int,
    pt0: int,
    c0: int,
    k0: int,
    grid_arrays: Mapping[str, np.ndarray],
    explicit_faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    point_group: h5py.Group | None,
    cell_group: h5py.Group | None,
    field_group: h5py.Group | None,
    pt_off_map: Mapping[str, int],
    cell_off_map: Mapping[str, int],
    step_meta: Mapping[str, Any] | None,
    policy: VtkHdfInteropPolicy,
    losses: list[AdapterLoss],
    /,
) -> VtkHdfTimeStep:
    step_n_pts = grid_arrays["n_points"][p0 : p0 + np_s]
    step_n_cells = grid_arrays["n_cells"][p0 : p0 + np_s]
    step_n_conn = grid_arrays["n_conn"][p0 : p0 + np_s]
    pt_total = int(np.sum(step_n_pts))
    cell_total = int(np.sum(step_n_cells))
    conn_total = int(np.sum(step_n_conn))
    off_start = c0 + p0
    step_parts = _build_partition_summaries(step_n_pts, step_n_cells, step_n_conn)
    vpi_override = (
        _read_int_dataset(field_group, str(step_meta["vertex_point_indices_key"]))
        if step_meta is not None
        and field_group is not None
        and "vertex_point_indices_key" in step_meta
        else None
    )
    pt_ids_raw = (
        _read_int_dataset(point_group, _POINT_GLOBAL_IDS_NAME, span=(pt0, pt0 + pt_total))
        if point_group is not None and _POINT_GLOBAL_IDS_NAME in point_group
        else None
    )
    c_ids_raw = (
        _read_int_dataset(cell_group, _CELL_GLOBAL_IDS_NAME, span=(c0, c0 + cell_total))
        if cell_group is not None and _CELL_GLOBAL_IDS_NAME in cell_group
        else None
    )
    step_mesh, step_geo, step_pt_ids, step_corners, step_cell_order = (
        _decode_partition_slice_to_cells(
            grid_arrays["points"][pt0 : pt0 + pt_total],
            grid_arrays["types"][c0 : c0 + cell_total],
            grid_arrays["offsets"][off_start : off_start + cell_total + np_s],
            grid_arrays["connectivity"][k0 : k0 + conn_total],
            step_parts,
            pt_ids_raw,
            c_ids_raw,
            explicit_faces,
            step_meta,
            field_group,
            policy,
            losses,
            vertex_point_indices_override=vpi_override,
        )
    )
    step_attrs = _decode_attributes(
        step_mesh,
        point_group,
        cell_group,
        field_group,
        None if step_meta is None else step_meta.get("attributes"),
        step_pt_ids,
        step_corners,
        step_cell_order,
        (pt0, pt0 + pt_total),
        (c0, c0 + cell_total),
        pt_off_map,
        cell_off_map,
        pt_total,
        cell_total,
        pt_ids_raw if len(step_parts) > 1 else None,
        losses,
    )
    return VtkHdfTimeStep(
        timestamp,
        step_mesh,
        geometry=step_geo,
        attributes=step_attrs,
        partitions=step_parts,
    )


def _decode_steps(
    steps_group: h5py.Group,
    base_mesh: CellMesh,
    base_geometry: CellGeometrySpec | None,
    base_point_ids: np.ndarray,
    base_corner_indices: np.ndarray,
    base_cell_order: np.ndarray,
    base_partitions: tuple[VtkHdfPartitionSummary, ...],
    base_raw_point_ids_for_dedup: np.ndarray | None,
    grid_arrays: Mapping[str, np.ndarray],
    explicit_faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    point_group: h5py.Group | None,
    cell_group: h5py.Group | None,
    field_group: h5py.Group | None,
    policy: VtkHdfInteropPolicy,
    losses: list[AdapterLoss],
    /,
) -> tuple[VtkHdfTimeStep, ...]:
    values, part_offsets, num_parts, point_offsets, cell_offsets, conn_offsets = (
        _read_step_headers(steps_group)
    )
    point_offset_vectors = _read_step_offset_vectors(
        steps_group, "PointDataOffsets", values.size
    )
    cell_offset_vectors = _read_step_offset_vectors(
        steps_group, "CellDataOffsets", values.size
    )
    steps_meta = _read_json_field(field_group, "phydrax_steps_metadata")
    static_topo = bool(
        np.all(part_offsets == 0)
        and np.all(point_offsets == 0)
        and np.all(cell_offsets == 0)
        and np.all(conn_offsets == 0)
    )
    static_data_cache: dict[str, np.ndarray] | None = {} if static_topo else None
    time_steps_out: list[VtkHdfTimeStep] = []
    for s_idx in range(values.size):
        pt_off_map = {
            name: int(offsets[s_idx]) for name, offsets in point_offset_vectors.items()
        }
        cell_off_map = {
            name: int(offsets[s_idx]) for name, offsets in cell_offset_vectors.items()
        }
        if static_topo:
            step_attr_meta = (
                steps_meta["step_attributes"][s_idx]
                if steps_meta is not None and "step_attributes" in steps_meta
                else None
            )
            step_attrs = _decode_attributes(
                base_mesh,
                point_group,
                cell_group,
                field_group,
                step_attr_meta,
                base_point_ids,
                base_corner_indices,
                base_cell_order,
                None,
                None,
                pt_off_map,
                cell_off_map,
                grid_arrays["points"].shape[0],
                grid_arrays["types"].shape[0],
                base_raw_point_ids_for_dedup,
                losses,
                static_data_cache=static_data_cache,
            )
            time_steps_out.append(
                VtkHdfTimeStep(
                    float(values[s_idx]),
                    base_mesh,
                    geometry=base_geometry,
                    attributes=step_attrs,
                    partitions=base_partitions,
                )
            )
        else:
            step_meta = (
                steps_meta["steps"][s_idx]
                if steps_meta is not None and "steps" in steps_meta
                else None
            )
            time_steps_out.append(
                _decode_evolving_step(
                    float(values[s_idx]),
                    int(part_offsets[s_idx]),
                    int(num_parts[s_idx]),
                    int(point_offsets[s_idx]),
                    int(cell_offsets[s_idx]),
                    int(conn_offsets[s_idx]),
                    grid_arrays,
                    explicit_faces,
                    point_group,
                    cell_group,
                    field_group,
                    pt_off_map,
                    cell_off_map,
                    step_meta,
                    policy,
                    losses,
                )
            )
    return tuple(time_steps_out)


def _read_vtkhdf_core_arrays(
    handle: h5py.File, /
) -> tuple[h5py.Group, dict[str, np.ndarray]]:
    root = _require_group(handle, "VTKHDF")
    if "Version" not in root.attrs or "Type" not in root.attrs:
        raise ResourceReadError(
            "malformed", "VTKHDF group requires Version and Type attributes."
        )
    version = np.asarray(root.attrs["Version"])
    if version.shape != (2,) or version.dtype.kind not in "iu" or int(version[0]) != 2:
        raise ResourceReadError("malformed", "VTKHDF Version must be [2, minor].")
    grid_type = _decode_ascii_attr(root.attrs["Type"], "Type")
    if grid_type != "UnstructuredGrid":
        raise ResourceReadError(
            "malformed",
            f"Unsupported VTKHDF Type {grid_type!r}; expected UnstructuredGrid.",
        )
    n_points = _read_int_dataset(root, "NumberOfPoints")
    n_cells = _read_int_dataset(root, "NumberOfCells")
    n_conn = _read_int_dataset(root, "NumberOfConnectivityIds")
    points = np.asarray(_require_dataset(root, "Points")[()], dtype=np.float64)
    types = np.asarray(_require_dataset(root, "Types")[()], dtype=np.uint8)
    offsets = _read_int_dataset(root, "Offsets")
    connectivity = _read_int_dataset(root, "Connectivity")
    if points.ndim != 2 or points.shape[1] != 3:
        raise ResourceReadError("malformed", "VTKHDF Points must have shape (N, 3).")
    if types.ndim != 1 or offsets.ndim != 1 or connectivity.ndim != 1:
        raise ResourceReadError(
            "malformed", "VTKHDF Types, Offsets, and Connectivity must be 1D."
        )
    if (
        int(np.sum(n_points)) != points.shape[0]
        or int(np.sum(n_cells)) != types.shape[0]
        or int(np.sum(n_conn)) != connectivity.shape[0]
    ):
        raise ResourceReadError(
            "malformed", "VTKHDF partition totals do not match array lengths."
        )
    return root, {
        "n_points": n_points,
        "n_cells": n_cells,
        "n_conn": n_conn,
        "points": points,
        "types": types,
        "offsets": offsets,
        "connectivity": connectivity,
    }


def _decode_evolving_vtkhdf_root(
    steps_group: h5py.Group,
    grid_arrays: Mapping[str, np.ndarray],
    explicit_faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    point_group: h5py.Group | None,
    cell_group: h5py.Group | None,
    field_group: h5py.Group | None,
    metadata: Mapping[str, Any] | None,
    policy: VtkHdfInteropPolicy,
    losses: list[AdapterLoss],
    /,
) -> tuple[
    CellMesh,
    CellGeometrySpec | None,
    tuple[MeshAttribute, ...],
    tuple[VtkHdfTimeStep, ...],
    tuple[VtkHdfPartitionSummary, ...],
]:
    p0_cnt = int(_read_int_dataset(steps_group, "NumberOfParts")[0])
    base_parts = _build_partition_summaries(
        grid_arrays["n_points"][:p0_cnt],
        grid_arrays["n_cells"][:p0_cnt],
        grid_arrays["n_conn"][:p0_cnt],
    )
    steps_meta = _read_json_field(field_group, "phydrax_steps_metadata")
    base_step_meta = (
        steps_meta["steps"][0]
        if steps_meta is not None and "steps" in steps_meta
        else metadata
    )
    pt_tot = int(np.sum(grid_arrays["n_points"][:p0_cnt]))
    c_tot = int(np.sum(grid_arrays["n_cells"][:p0_cnt]))
    k_tot = int(np.sum(grid_arrays["n_conn"][:p0_cnt]))
    vpi_0 = (
        _read_int_dataset(field_group, str(base_step_meta["vertex_point_indices_key"]))
        if base_step_meta is not None
        and field_group is not None
        and "vertex_point_indices_key" in base_step_meta
        else None
    )
    mesh, geometry, pt_ids, corner_indices, cell_order = _decode_partition_slice_to_cells(
        grid_arrays["points"][:pt_tot],
        grid_arrays["types"][:c_tot],
        grid_arrays["offsets"][: c_tot + p0_cnt],
        grid_arrays["connectivity"][:k_tot],
        base_parts,
        _read_int_dataset(point_group, _POINT_GLOBAL_IDS_NAME, span=(0, pt_tot))
        if point_group is not None and _POINT_GLOBAL_IDS_NAME in point_group
        else None,
        _read_int_dataset(cell_group, _CELL_GLOBAL_IDS_NAME, span=(0, c_tot))
        if cell_group is not None and _CELL_GLOBAL_IDS_NAME in cell_group
        else None,
        explicit_faces,
        base_step_meta,
        field_group,
        policy,
        losses,
        vertex_point_indices_override=vpi_0,
    )
    time_steps = _decode_steps(
        steps_group,
        mesh,
        geometry,
        pt_ids,
        corner_indices,
        cell_order,
        base_parts,
        None,
        grid_arrays,
        explicit_faces,
        point_group,
        cell_group,
        field_group,
        policy,
        losses,
    )
    return (
        mesh,
        geometry,
        (time_steps[0].attributes if time_steps else ()),
        time_steps,
        base_parts,
    )


def _decode_static_vtkhdf_root(
    steps_group: h5py.Group | None,
    grid_arrays: Mapping[str, np.ndarray],
    explicit_faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    point_group: h5py.Group | None,
    cell_group: h5py.Group | None,
    field_group: h5py.Group | None,
    metadata: Mapping[str, Any] | None,
    policy: VtkHdfInteropPolicy,
    losses: list[AdapterLoss],
    /,
) -> tuple[
    CellMesh,
    CellGeometrySpec | None,
    tuple[MeshAttribute, ...],
    tuple[VtkHdfTimeStep, ...],
    tuple[VtkHdfPartitionSummary, ...],
]:
    partitions_out = _build_partition_summaries(
        grid_arrays["n_points"], grid_arrays["n_cells"], grid_arrays["n_conn"]
    )
    pt_ids_raw = (
        _read_int_dataset(point_group, _POINT_GLOBAL_IDS_NAME)
        if point_group is not None and _POINT_GLOBAL_IDS_NAME in point_group
        else None
    )
    c_ids_raw = (
        _read_int_dataset(cell_group, _CELL_GLOBAL_IDS_NAME)
        if cell_group is not None and _CELL_GLOBAL_IDS_NAME in cell_group
        else None
    )
    mesh, geometry, pt_ids, corner_indices, cell_order = _decode_partition_slice_to_cells(
        grid_arrays["points"],
        grid_arrays["types"],
        grid_arrays["offsets"],
        grid_arrays["connectivity"],
        partitions_out,
        pt_ids_raw,
        c_ids_raw,
        explicit_faces,
        metadata,
        field_group,
        policy,
        losses,
    )
    if steps_group is not None:
        time_steps = _decode_steps(
            steps_group,
            mesh,
            geometry,
            pt_ids,
            corner_indices,
            cell_order,
            partitions_out,
            pt_ids_raw if len(partitions_out) > 1 else None,
            grid_arrays,
            explicit_faces,
            point_group,
            cell_group,
            field_group,
            policy,
            losses,
        )
        attributes = time_steps[0].attributes if time_steps else ()
        return mesh, geometry, attributes, time_steps, partitions_out
    attributes = _decode_attributes(
        mesh,
        point_group,
        cell_group,
        field_group,
        None if metadata is None else metadata.get("attributes"),
        pt_ids,
        corner_indices,
        cell_order,
        None,
        None,
        None,
        None,
        grid_arrays["points"].shape[0],
        grid_arrays["types"].shape[0],
        pt_ids_raw if len(partitions_out) > 1 else None,
        losses,
    )
    return mesh, geometry, attributes, (), partitions_out


def read_vtkhdf(
    path: str | os.PathLike[str],
    policy: VtkHdfInteropPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
) -> VtkHdfImportResult:
    """Read and validate a native VTKHDF UnstructuredGrid file with bounded admission."""
    if not isinstance(policy, VtkHdfInteropPolicy):
        raise TypeError("policy must be VtkHdfInteropPolicy.")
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
        source_id = content_source_identity("vtkhdf", resource.manifest.content_sha256)
        resource.stream.seek(0)
        try:
            handle = h5py.File(resource.stream, mode="r")
        except (OSError, RuntimeError, ValueError) as error:
            raise ResourceReadError(
                "malformed", "VTKHDF file cannot be opened."
            ) from error
        with handle:
            root, grid_arrays = _read_vtkhdf_core_arrays(handle)
            explicit_faces = _read_explicit_polyhedron_arrays(root)
            point_group = _read_optional_group(root, "PointData")
            cell_group = _read_optional_group(root, "CellData")
            field_group = _read_optional_group(root, "FieldData")
            steps_group = _read_optional_group(root, "Steps")
            metadata = _read_json_field(field_group, _METADATA_FIELD_NAME)
            losses: list[AdapterLoss] = []
            assumptions: list[str] = []
            if metadata is not None and "coordinate_contract" in metadata:
                contract = SpatialCoordinateContract.from_dict(
                    metadata["coordinate_contract"]
                )
            else:
                contract = policy.coordinate_contract
                assumptions.append(
                    f"coordinate-contract-supplied-by-caller:{contract.spatial_id}"
                )
            evolving_steps = steps_group is not None and bool(
                np.any(_read_int_dataset(steps_group, "PointOffsets") != 0)
                or np.any(_read_int_dataset(steps_group, "CellOffsets") != 0)
            )
            if evolving_steps and steps_group is not None:
                mesh, geometry, attributes, time_steps, partitions_out = (
                    _decode_evolving_vtkhdf_root(
                        steps_group,
                        grid_arrays,
                        explicit_faces,
                        point_group,
                        cell_group,
                        field_group,
                        metadata,
                        policy,
                        losses,
                    )
                )
            else:
                mesh, geometry, attributes, time_steps, partitions_out = (
                    _decode_static_vtkhdf_root(
                        steps_group,
                        grid_arrays,
                        explicit_faces,
                        point_group,
                        cell_group,
                        field_group,
                        metadata,
                        policy,
                        losses,
                    )
                )
            zones, labels, patches = _decode_organization(mesh, metadata, field_group)

    report = _build_report(
        "vtkhdf-unstructured-grid",
        "phydrax-cell-mesh",
        source_id,
        mesh.mesh_id,
        losses,
        policy,
        preserved=[attr.name for attr in attributes],
        assumptions=assumptions,
    )
    return VtkHdfImportResult(
        mesh,
        geometry,
        attributes,
        zones,
        labels,
        patches,
        time_steps,
        partitions_out,
        report,
        source_id,
        coordinate_contract=contract,
    )


# ---------------------------------------------------------------------------
# Native Byte-Level NativeMeshData Bridge (In-Memory VTKHDF UnstructuredGrid)
# ---------------------------------------------------------------------------

VTK_VERTEX = 1

_VTK_FIXED_TO_CELL: Mapping[int, str] = {
    VTK_VERTEX: "vertex",
    VTK_LINE: "line",
    VTK_TRIANGLE: "triangle",
    VTK_QUAD: "quad",
    VTK_TETRA: "tetra",
    VTK_HEXAHEDRON: "hexahedron",
    VTK_WEDGE: "wedge",
    VTK_PYRAMID: "pyramid",
    VTK_QUADRATIC_EDGE: "line3",
    VTK_QUADRATIC_TRIANGLE: "triangle6",
    VTK_QUADRATIC_QUAD: "quad8",
    VTK_QUADRATIC_TETRA: "tetra10",
    VTK_QUADRATIC_HEXAHEDRON: "hexahedron20",
    VTK_QUADRATIC_WEDGE: "wedge15",
    VTK_QUADRATIC_PYRAMID: "pyramid13",
    VTK_BIQUADRATIC_QUAD: "quad9",
    VTK_TRIQUADRATIC_HEXAHEDRON: "hexahedron27",
    VTK_BIQUADRATIC_QUADRATIC_WEDGE: "wedge18",
    VTK_TRIQUADRATIC_PYRAMID: "pyramid14",
}

_CELL_TO_VTK_FIXED: Mapping[str, int] = {
    name: code for code, name in _VTK_FIXED_TO_CELL.items()
}

_LAGRANGE_VTK_NAMES: Mapping[int, str] = {
    VTK_LAGRANGE_CURVE: "VTK_LAGRANGE_CURVE",
    VTK_LAGRANGE_TRIANGLE: "VTK_LAGRANGE_TRIANGLE",
    VTK_LAGRANGE_QUADRILATERAL: "VTK_LAGRANGE_QUADRILATERAL",
    VTK_LAGRANGE_TETRAHEDRON: "VTK_LAGRANGE_TETRAHEDRON",
    VTK_LAGRANGE_HEXAHEDRON: "VTK_LAGRANGE_HEXAHEDRON",
    VTK_LAGRANGE_WEDGE: "VTK_LAGRANGE_WEDGE",
    VTK_LAGRANGE_PYRAMID: "VTK_LAGRANGE_PYRAMID",
}

_LAGRANGE_NAME_TO_VTK: Mapping[str, int] = {
    name: code for code, name in _LAGRANGE_VTK_NAMES.items()
}

_LAGRANGE_CANONICAL_NAMES: Mapping[tuple[str, int], str] = {
    ("interval", 1): "line",
    ("interval", 2): "line3",
    ("interval", 3): "line4",
    ("interval", 4): "line5",
    ("triangle", 1): "triangle",
    ("triangle", 2): "triangle6",
    ("triangle", 3): "triangle10",
    ("triangle", 4): "triangle15",
    ("quadrilateral", 1): "quad",
    ("quadrilateral", 2): "quad9",
    ("quadrilateral", 3): "quad16",
    ("quadrilateral", 4): "quad25",
    ("tetrahedron", 1): "tetra",
    ("tetrahedron", 2): "tetra10",
    ("tetrahedron", 3): "tetra20",
    ("tetrahedron", 4): "tetra35",
    ("hexahedron", 1): "hexahedron",
    ("hexahedron", 2): "hexahedron27",
    ("hexahedron", 3): "hexahedron64",
    ("hexahedron", 4): "hexahedron125",
    ("prism", 1): "wedge",
    ("prism", 2): "wedge18",
    ("prism", 3): "wedge40",
    ("pyramid", 1): "pyramid",
    ("pyramid", 2): "pyramid14",
    ("pyramid", 3): "pyramid30",
}

_HIGH_ORDER_CANONICAL_TO_KIND_ORDER: Mapping[str, tuple[str, int]] = {
    name: (kind, order)
    for (kind, order), name in _LAGRANGE_CANONICAL_NAMES.items()
    if order >= 3
}


@lru_cache(maxsize=128)
def _vtk_to_table_cell_spec(vtk_type: int, node_count: int, /) -> tuple[str, np.ndarray]:
    if vtk_type == VTK_VERTEX:
        if node_count != 1:
            raise ValueError(f"VTK_VERTEX expects 1 node, got {node_count}.")
        return "vertex", np.asarray((0,), dtype=np.int32)
    if vtk_type in _VTK_FIXED_TO_CELL:
        cell_type = _VTK_FIXED_TO_CELL[vtk_type]
        vtk_nodes = _vtk_reference_nodes(vtk_type, node_count)
        table_nodes = meshio_reference_nodes(cell_type)
        return cell_type, _match_node_permutation(vtk_nodes, table_nodes)
    if vtk_type in _LAGRANGE_TYPE_TO_KIND:
        kind = _LAGRANGE_TYPE_TO_KIND[vtk_type]
        order = _infer_lagrange_order(kind, node_count)
        vtk_nodes = _vtk_lagrange_reference_nodes(kind, order)
        canonical = _LAGRANGE_CANONICAL_NAMES.get((kind, order))
        if canonical is not None:
            table_nodes = meshio_reference_nodes(canonical)
            return canonical, _match_node_permutation(vtk_nodes, table_nodes)
        table_nodes = vtk_lagrange_reference_nodes(kind, order)
        return _LAGRANGE_VTK_NAMES[vtk_type], _match_node_permutation(
            vtk_nodes, table_nodes
        )
    raise ValueError(f"Unsupported VTKHDF cell type {vtk_type}.")


@lru_cache(maxsize=128)
def _table_to_vtk_cell_spec(cell_type: str, node_count: int, /) -> tuple[int, np.ndarray]:
    if cell_type == "vertex":
        if node_count != 1:
            raise ValueError(f"vertex cell expects 1 node, got {node_count}.")
        return VTK_VERTEX, np.asarray((0,), dtype=np.int32)
    if cell_type in _CELL_TO_VTK_FIXED:
        vtk_type = _CELL_TO_VTK_FIXED[cell_type]
        vtk_nodes = _vtk_reference_nodes(vtk_type, node_count)
        table_nodes = meshio_reference_nodes(cell_type)
        return vtk_type, _match_node_permutation(table_nodes, vtk_nodes)
    if cell_type in _HIGH_ORDER_CANONICAL_TO_KIND_ORDER:
        kind, order = _HIGH_ORDER_CANONICAL_TO_KIND_ORDER[cell_type]
        vtk_type = _KIND_TO_LAGRANGE_TYPE[kind]
        vtk_nodes = _vtk_lagrange_reference_nodes(kind, order)
        table_nodes = meshio_reference_nodes(cell_type)
        if node_count != vtk_nodes.shape[0]:
            raise ValueError(
                f"VTKHDF cell {cell_type!r} expects {vtk_nodes.shape[0]} nodes, got {node_count}."
            )
        return vtk_type, _match_node_permutation(table_nodes, vtk_nodes)
    if cell_type in _LAGRANGE_NAME_TO_VTK:
        vtk_type = _LAGRANGE_NAME_TO_VTK[cell_type]
        kind = _LAGRANGE_TYPE_TO_KIND[vtk_type]
        order = _infer_lagrange_order(kind, node_count)
        vtk_nodes = _vtk_lagrange_reference_nodes(kind, order)
        table_nodes = vtk_lagrange_reference_nodes(kind, order)
        return vtk_type, _match_node_permutation(table_nodes, vtk_nodes)
    raise ValueError(f"Unsupported VTKHDF cell type {cell_type!r}.")


def _shift_polyhedron_face_stream(stream: np.ndarray, point_offset: int, /) -> np.ndarray:
    loops = _decode_polyhedron_face_stream(stream, point_offset, None)
    out: list[int] = [len(loops)]
    for loop in loops:
        out.append(loop.shape[0])
        out.extend(int(v) for v in loop.tolist())
    return np.asarray(out, dtype=np.int64)


def _explicit_polyhedron_face_stream(
    explicit_faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    poly_idx: int,
    point_offset: int,
    /,
) -> np.ndarray:
    f_offs, f_conn, p_offs, p_faces = explicit_faces
    face_ids = p_faces[int(p_offs[poly_idx]) : int(p_offs[poly_idx + 1])]
    out: list[int] = [face_ids.shape[0]]
    for fid in face_ids.tolist():
        verts = f_conn[int(f_offs[int(fid)]) : int(f_offs[int(fid) + 1])] + point_offset
        out.append(verts.shape[0])
        out.extend(int(v) for v in verts.tolist())
    return np.asarray(out, dtype=np.int64)


def _unique_vertices_from_face_stream(stream: np.ndarray, /) -> np.ndarray:
    n_faces = int(stream[0])
    cursor = 1
    seen: set[int] = set()
    ordered: list[int] = []
    for _ in range(n_faces):
        k = int(stream[cursor])
        cursor += 1
        for vid_raw in stream[cursor : cursor + k].tolist():
            vid = int(vid_raw)
            if vid not in seen:
                seen.add(vid)
                ordered.append(vid)
        cursor += k
    return np.asarray(ordered, dtype=np.int64)


def _pack_native_polyhedron_block(streams: Sequence[np.ndarray], /) -> NativeCellBlock:
    faces_flat = np.concatenate(streams) if streams else np.zeros((0,), dtype=np.int64)
    face_offs = np.cumsum(
        np.asarray([s.shape[0] for s in streams], dtype=np.int64), dtype=np.int64
    )
    vert_lists: list[np.ndarray] | None = None
    if streams and _native_codecs.mesh_io_available(
        "phx_mc_vtk_decode_polyhedron_streams"
    ):
        stream_offs = np.empty((len(streams) + 1,), dtype=np.int64)
        stream_offs[0] = 0
        stream_offs[1:] = face_offs
        native = _native_codecs.vtk_decode_polyhedron_streams(
            stream_offs, faces_flat, strict_min_faces=False
        )
        if (
            native is not None
            and native.error_kind is _native_codecs.MeshIoErrorKind.NONE
        ):
            cuo = native.cell_unique_offsets.tolist()
            uv = native.unique_vertices
            vert_lists = [uv[cuo[i] : cuo[i + 1]].copy() for i in range(len(streams))]
    if vert_lists is None:
        vert_lists = [_unique_vertices_from_face_stream(s) for s in streams]
    widths = [v.shape[0] for v in vert_lists]
    if widths and all(w == widths[0] for w in widths):
        data = np.stack(vert_lists, axis=0)
        return NativeCellBlock(
            "polyhedron", data, faces=faces_flat, face_offsets=face_offs
        )
    data_flat = (
        np.concatenate(vert_lists) if vert_lists else np.zeros((0,), dtype=np.int64)
    )
    v_offs = np.cumsum(np.asarray(widths, dtype=np.int64), dtype=np.int64)
    return NativeCellBlock(
        "polyhedron", data_flat, offsets=v_offs, faces=faces_flat, face_offsets=face_offs
    )


def _pack_native_polygon_block(rows: Sequence[np.ndarray], /) -> NativeCellBlock:
    widths = [row.shape[0] for row in rows]
    if widths and all(w == widths[0] for w in widths):
        return NativeCellBlock("polygon", np.stack(rows, axis=0))
    data_flat = np.concatenate(rows) if rows else np.zeros((0,), dtype=np.int64)
    offs = np.cumsum(np.asarray(widths, dtype=np.int64), dtype=np.int64)
    return NativeCellBlock("polygon", data_flat, offsets=offs)


def _extract_flat_vtkhdf_cells(
    grid_arrays: Mapping[str, np.ndarray],
    explicit_faces: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None,
    /,
) -> list[tuple[int, np.ndarray]]:
    parts = _build_partition_summaries(
        grid_arrays["n_points"], grid_arrays["n_cells"], grid_arrays["n_conn"]
    )
    types = grid_arrays["types"]
    offsets = grid_arrays["offsets"]
    conn = grid_arrays["connectivity"]
    entries: list[tuple[int, np.ndarray]] = []
    poly_idx = 0
    for part_idx, part in enumerate(parts):
        off_start = part.cell_offset + part_idx
        part_offs = offsets[off_start : off_start + part.cell_count + 1]
        if (
            part_offs.shape[0] != part.cell_count + 1
            or int(part_offs[0]) != 0
            or int(part_offs[-1]) != part.connectivity_count
        ):
            raise ValueError(
                "VTKHDF Offsets array is inconsistent with partition counts."
            )
        for local_c in range(part.cell_count):
            global_c = part.cell_offset + local_c
            vtype = int(types[global_c])
            c0 = part.connectivity_offset + int(part_offs[local_c])
            c1 = part.connectivity_offset + int(part_offs[local_c + 1])
            seg = conn[c0:c1]
            if vtype == VTK_POLYHEDRON:
                if explicit_faces is not None:
                    stream = _explicit_polyhedron_face_stream(
                        explicit_faces, poly_idx, part.point_offset
                    )
                    poly_idx += 1
                else:
                    stream = _shift_polyhedron_face_stream(seg, part.point_offset)
                entries.append((vtype, stream))
            else:
                entries.append((vtype, (seg + part.point_offset).astype(np.int64)))
    return entries


def _group_native_vtkhdf_blocks(
    entries: Sequence[tuple[int, np.ndarray]], /
) -> tuple[tuple[NativeCellBlock, ...], tuple[tuple[int, int], ...]]:
    blocks: list[NativeCellBlock] = []
    spans: list[tuple[int, int]] = []
    total = len(entries)
    index = 0
    while index < total:
        vtype, first_arr = entries[index]
        if vtype == VTK_POLYHEDRON:
            end = index + 1
            while end < total and entries[end][0] == VTK_POLYHEDRON:
                end += 1
            blocks.append(
                _pack_native_polyhedron_block([entries[i][1] for i in range(index, end)])
            )
            spans.append((index, end))
            index = end
            continue
        if vtype == VTK_POLYGON:
            end = index + 1
            while end < total and entries[end][0] == VTK_POLYGON:
                end += 1
            blocks.append(
                _pack_native_polygon_block([entries[i][1] for i in range(index, end)])
            )
            spans.append((index, end))
            index = end
            continue
        width = first_arr.shape[0]
        end = index + 1
        while (
            end < total and entries[end][0] == vtype and entries[end][1].shape[0] == width
        ):
            end += 1
        cell_type, perm = _vtk_to_table_cell_spec(vtype, width)
        matrix = np.stack([entries[i][1] for i in range(index, end)], axis=0)[:, perm]
        blocks.append(NativeCellBlock(cell_type, matrix))
        spans.append((index, end))
        index = end
    return tuple(blocks), tuple(spans)


def _read_vtkhdf_native_data_groups(
    root: h5py.Group,
    n_points: int,
    n_cells: int,
    spans: Sequence[tuple[int, int]],
    has_steps: bool,
    /,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, tuple[np.ndarray, ...]],
    dict[str, np.ndarray],
]:
    point_data: dict[str, np.ndarray] = {}
    point_grp = _read_optional_group(root, "PointData")
    if point_grp is not None:
        for name in sorted(point_grp.keys()):
            item = point_grp[name]
            if not isinstance(item, h5py.Dataset):
                continue
            arr = np.asarray(item[()])
            if has_steps and arr.ndim >= 1 and arr.shape[0] > n_points:
                arr = arr[:n_points]
            if arr.ndim == 0 or arr.shape[0] != n_points:
                raise ValueError(
                    f"VTKHDF PointData/{name} leading extent {arr.shape} != {n_points}."
                )
            point_data[name] = arr

    cell_data: dict[str, tuple[np.ndarray, ...]] = {}
    cell_grp = _read_optional_group(root, "CellData")
    if cell_grp is not None:
        for name in sorted(cell_grp.keys()):
            item = cell_grp[name]
            if not isinstance(item, h5py.Dataset):
                continue
            arr = np.asarray(item[()])
            if has_steps and arr.ndim >= 1 and arr.shape[0] > n_cells:
                arr = arr[:n_cells]
            if arr.ndim == 0 or arr.shape[0] != n_cells:
                raise ValueError(
                    f"VTKHDF CellData/{name} leading extent {arr.shape} != {n_cells}."
                )
            cell_data[name] = tuple(arr[start:stop] for start, stop in spans)

    field_data: dict[str, np.ndarray] = {}
    field_grp = _read_optional_group(root, "FieldData")
    if field_grp is not None:
        for name in sorted(field_grp.keys()):
            item = field_grp[name]
            if isinstance(item, h5py.Dataset):
                field_data[name] = np.asarray(item[()])
    return point_data, cell_data, field_data


def decode_vtkhdf_bytes(data: bytes, /) -> NativeMeshData:
    """Decode in-memory VTKHDF UnstructuredGrid bytes into `NativeMeshData`."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("VTKHDF payload must be bytes.")
    try:
        handle = h5py.File(io.BytesIO(bytes(data)), mode="r")
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"VTKHDF payload cannot be opened: {error}") from error
    with handle:
        root, grid_arrays = _read_vtkhdf_core_arrays(handle)
        raw_points = np.asarray(_require_dataset(root, "Points")[()])
        explicit_faces = _read_explicit_polyhedron_arrays(root)
        has_steps = _read_optional_group(root, "Steps") is not None
        entries = _extract_flat_vtkhdf_cells(grid_arrays, explicit_faces)
        blocks, spans = _group_native_vtkhdf_blocks(entries)
        point_data, cell_data, field_data = _read_vtkhdf_native_data_groups(
            root, raw_points.shape[0], len(entries), spans, has_steps
        )
    return NativeMeshData(
        points=raw_points,
        cells=blocks,
        point_data=point_data,
        cell_data=cell_data,
        field_data=field_data,
    )


def _is_monotonic_offsets(offsets: np.ndarray, limit: int, /) -> bool:
    if offsets.size == 0:
        return True
    if int(offsets[0]) < 0 or int(offsets[-1]) > limit:
        return False
    return bool(offsets.size == 1 or np.all(offsets[1:] >= offsets[:-1]))


def _encode_native_vtkhdf_block(
    block: NativeCellBlock,
    n_points: int,
    conn_cursor: int,
    types_parts: list[np.ndarray],
    offsets_parts: list[np.ndarray],
    conn_parts: list[np.ndarray],
    /,
) -> tuple[bool, int]:
    if block.cell_type == "polyhedron" or block.cell_type.startswith("polyhedron"):
        if block.faces is None or block.face_offsets is None:
            raise ValueError(
                "Polyhedron NativeCellBlock requires faces and face_offsets for VTKHDF encoding."
            )
        face_offsets = np.asarray(block.face_offsets, dtype=np.int64)
        n_cells = face_offsets.shape[0]
        if n_cells == 0:
            return True, conn_cursor
        faces_arr = np.asarray(block.faces, dtype=np.int64)
        if _is_monotonic_offsets(face_offsets, faces_arr.size):
            end_pos = int(face_offsets[-1])
            types_parts.append(np.full((n_cells,), VTK_POLYHEDRON, dtype=np.uint8))
            conn_parts.append(faces_arr[:end_pos])
            offsets_parts.append(conn_cursor + face_offsets)
            return True, conn_cursor + end_pos
        local_offsets: list[int] = []
        start = 0
        for stop_raw in face_offsets.tolist():
            stop = int(stop_raw)
            stream = faces_arr[start:stop]
            conn_parts.append(stream)
            conn_cursor += stream.size
            local_offsets.append(conn_cursor)
            start = stop
        types_parts.append(np.full((n_cells,), VTK_POLYHEDRON, dtype=np.uint8))
        offsets_parts.append(np.asarray(local_offsets, dtype=np.int64))
        return True, conn_cursor
    if block.cell_type == "polygon" or block.cell_type.startswith("polygon"):
        if block.offsets is not None:
            block_offsets = np.asarray(block.offsets, dtype=np.int64)
            n_cells = block_offsets.shape[0]
            if n_cells == 0:
                return False, conn_cursor
            data_arr = np.asarray(block.data, dtype=np.int64)
            if _is_monotonic_offsets(block_offsets, data_arr.size):
                end_pos = int(block_offsets[-1])
                flat = data_arr[:end_pos]
                if flat.size and (np.any(flat < 0) or np.any(flat >= n_points)):
                    raise ValueError("VTKHDF polygon connectivity index out of range.")
                types_parts.append(np.full((n_cells,), VTK_POLYGON, dtype=np.uint8))
                conn_parts.append(flat)
                offsets_parts.append(conn_cursor + block_offsets)
                return False, conn_cursor + end_pos
            local_offsets = []
            start = 0
            for stop_raw in block_offsets.tolist():
                stop = int(stop_raw)
                row = data_arr[start:stop]
                if row.size and (np.any(row < 0) or np.any(row >= n_points)):
                    raise ValueError("VTKHDF polygon connectivity index out of range.")
                conn_parts.append(row)
                conn_cursor += row.size
                local_offsets.append(conn_cursor)
                start = stop
            types_parts.append(np.full((n_cells,), VTK_POLYGON, dtype=np.uint8))
            offsets_parts.append(np.asarray(local_offsets, dtype=np.int64))
        else:
            mat = np.ascontiguousarray(block.data, dtype=np.int64)
            if mat.size and (np.any(mat < 0) or np.any(mat >= n_points)):
                raise ValueError("VTKHDF polygon connectivity index out of range.")
            n_cells, arity = mat.shape
            if n_cells:
                types_parts.append(np.full((n_cells,), VTK_POLYGON, dtype=np.uint8))
                conn_parts.append(mat.reshape(-1))
                offsets_parts.append(
                    conn_cursor + np.arange(1, n_cells + 1, dtype=np.int64) * arity
                )
                conn_cursor += n_cells * arity
        return False, conn_cursor
    if block.offsets is not None or block.faces is not None:
        raise ValueError(
            f"Non-polygonal VTKHDF block {block.cell_type!r} cannot be ragged."
        )
    vtk_type, perm = _table_to_vtk_cell_spec(block.cell_type, block.data.shape[1])
    mat = np.asarray(block.data, dtype=np.int64)
    if mat.size and (np.any(mat < 0) or np.any(mat >= n_points)):
        raise ValueError("VTKHDF cell connectivity index out of range.")
    vtk_mat = np.ascontiguousarray(mat[:, perm], dtype=np.int64)
    n_cells, arity = vtk_mat.shape
    if n_cells:
        types_parts.append(np.full((n_cells,), vtk_type, dtype=np.uint8))
        conn_parts.append(vtk_mat.reshape(-1))
        offsets_parts.append(
            conn_cursor + np.arange(1, n_cells + 1, dtype=np.int64) * arity
        )
        conn_cursor += n_cells * arity
    return False, conn_cursor


def encode_vtkhdf_bytes(
    mesh: NativeMeshData,
    /,
    *,
    binary: bool | None = None,
) -> bytes:
    """Encode `NativeMeshData` into in-memory VTKHDF UnstructuredGrid HDF5 bytes."""
    if not isinstance(mesh, NativeMeshData):
        raise TypeError("mesh must be NativeMeshData.")
    if binary is False:
        raise ValueError("VTKHDF only supports binary HDF5 encoding.")
    if binary is not None and not isinstance(binary, bool):
        raise TypeError("binary must be a boolean or None.")

    raw_pts = np.asarray(mesh.points)
    if raw_pts.ndim != 2 or raw_pts.shape[1] not in (1, 2, 3):
        raise ValueError("VTKHDF points must have 1, 2, or 3 spatial dimensions.")
    pts_dtype = (
        raw_pts.dtype
        if raw_pts.dtype in (np.dtype(np.float32), np.dtype(np.float64))
        else np.dtype(np.float64)
    )
    if raw_pts.shape[1] == 3:
        points_3d = np.ascontiguousarray(raw_pts, dtype=pts_dtype)
    else:
        points_3d = np.zeros((raw_pts.shape[0], 3), dtype=pts_dtype)
        points_3d[:, : raw_pts.shape[1]] = raw_pts.astype(pts_dtype, copy=False)

    types_parts: list[np.ndarray] = []
    offsets_parts: list[np.ndarray] = [np.zeros((1,), dtype=np.int64)]
    conn_parts: list[np.ndarray] = []
    conn_cursor = 0
    has_polyhedron = False
    for block in mesh.cells:
        block_has_poly, conn_cursor = _encode_native_vtkhdf_block(
            block,
            points_3d.shape[0],
            conn_cursor,
            types_parts,
            offsets_parts,
            conn_parts,
        )
        if block_has_poly:
            has_polyhedron = True

    types_arr = (
        np.concatenate(types_parts) if types_parts else np.zeros((0,), dtype=np.uint8)
    )
    offsets_arr = np.concatenate(offsets_parts)
    conn_arr = (
        np.concatenate(conn_parts) if conn_parts else np.zeros((0,), dtype=np.int64)
    )

    buffer = io.BytesIO()
    with h5py.File(buffer, mode="w") as handle:
        root = handle.create_group("VTKHDF")
        root.attrs["Version"] = np.asarray(
            [2, 3] if has_polyhedron else [2, 1], dtype=np.int64
        )
        root.attrs["Type"] = np.bytes_(b"UnstructuredGrid")
        root.create_dataset(
            "NumberOfPoints", data=np.asarray([points_3d.shape[0]], dtype=np.int64)
        )
        root.create_dataset(
            "NumberOfCells", data=np.asarray([types_arr.shape[0]], dtype=np.int64)
        )
        root.create_dataset(
            "NumberOfConnectivityIds",
            data=np.asarray([conn_arr.shape[0]], dtype=np.int64),
        )
        root.create_dataset("Points", data=points_3d)
        root.create_dataset("Types", data=types_arr)
        root.create_dataset("Offsets", data=offsets_arr)
        root.create_dataset("Connectivity", data=conn_arr)
        if mesh.point_data:
            pgrp = root.create_group("PointData")
            for name, arr in mesh.point_data.items():
                pgrp.create_dataset(name, data=np.ascontiguousarray(arr))
        if mesh.cell_data:
            cgrp = root.create_group("CellData")
            for name, block_arrs in mesh.cell_data.items():
                if block_arrs:
                    cgrp.create_dataset(
                        name,
                        data=np.ascontiguousarray(np.concatenate(block_arrs, axis=0)),
                    )
        if mesh.field_data:
            fgrp = root.create_group("FieldData")
            for name, arr in mesh.field_data.items():
                fgrp.create_dataset(name, data=np.ascontiguousarray(arr))
    return buffer.getvalue()


__all__ = [
    "VtkHdfExportResult",
    "VtkHdfImportResult",
    "VtkHdfInteropPolicy",
    "VtkHdfPartitionSummary",
    "VtkHdfPolyhedronEncoding",
    "VtkHdfTimeStep",
    "decode_vtkhdf_bytes",
    "encode_vtkhdf_bytes",
    "read_vtkhdf",
    "write_vtkhdf",
]
