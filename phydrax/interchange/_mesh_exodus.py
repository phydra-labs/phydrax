#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native Exodus II (NetCDF-4/HDF5 and Classic NetCDF-3) mesh codec.

Reads and writes Sandia Exodus II files without meshio or netCDF4, supporting:
- NetCDF-4 / HDF5 (via ``h5py`` with ``inspect_hdf5_resource`` pre-read admission);
- Classic NetCDF-3 / CDF-2 (via ``scipy.io.netcdf_file`` with bounded inspection);
- Linear, quadratic Lagrange, serendipity P2, P3, and ``NFACED`` polyhedral blocks;
- Nodesets (``MeshLabel``), sidesets (``MeshPatch`` via exact SAND92-2137 local side
  numbering), and multi-step nodal, element, and global transient variables.
"""

from __future__ import annotations

import io
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import factorial
from pathlib import Path
from types import MappingProxyType
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.io import netcdf_file

from .._external_resource import (
    content_source_identity,
    open_bounded_resource,
    OpenedResource,
    ResourceLimits,
    ResourceReadError,
)
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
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
)
from ..discretization._cell_complex import (
    IntervalConnectivity,
    PolygonalConnectivity,
    PolyhedralConnectivity,
    TetrahedralConnectivity,
)
from ..discretization._cell_geometry import CellGeometryElement
from ..discretization._cell_mesh import SimplicialConnectivity
from ..discretization._cell_ordering import (
    meshio_reference_nodes,
    vtk_lagrange_reference_nodes,
)
from ..discretization._hexahedral import HexahedralConnectivity
from ..discretization._reference_cell import reference_cell_topology
from ..discretization.fem import _reference as _fem_reference
from ..discretization.fem._high_order import ReferenceNodalFamily
from ..discretization.fem._reference import cubic_tetrahedron_geometry_element
from ..discretization.fem._spectral_hp_completion import HybridReferenceFamily
from ..exterior._form_type import FormType, FormValueSpec
from ..meshing._organization import (
    MeshAttribute,
    MeshAttributeRole,
    MeshLabel,
    MeshPatch,
    MeshZone,
    MeshZoneRole,
    validate_mesh_labels,
    validate_mesh_zones,
)
from ..meshing._scope import MeshingEntityKind, MeshingScope
from ..typing import ConvertibleToArray, parse
from ._mesh_table import NativeCellBlock, NativeMeshData
from ._report import (
    _AdapterDirection,
    _AdapterLossCategory,
    AdapterCapability,
    AdapterError,
    AdapterFormatProfile,
    AdapterLoss,
    AdapterReport,
    AdapterStatus,
    AdapterWaiver,
)


ExodusFormatFlavor: TypeAlias = Literal["netcdf4", "netcdf3"]

_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_NETCDF3_MAGICS = (b"CDF\x01", b"CDF\x02")
_CONNECT_RE = re.compile(r"^connect(\d+)$")
_FBECONN_RE = re.compile(r"^(?:fbeconn|faconn)(\d+)$")
_NOD_VAR_RE = re.compile(r"^vals_nod_var(\d+)$")
_ELEM_VAR_RE = re.compile(r"^vals_elem_var(\d+)eb(\d+)$")

_QUALIFIED_FAMILY = MappingProxyType(
    {
        "simplex:1": "interval",
        "simplex:2": "triangle",
        "simplex:3": "tetrahedron",
        "tensor:1": "interval",
        "tensor:2": "quadrilateral",
        "tensor:3": "hexahedron",
    }
)


@dataclass(frozen=True, slots=True)
class _ExodusElementDescriptor:
    canonical_name: str
    cell_kind: str
    dimension: int
    order: int
    corner_count: int
    node_count: int
    serendipity: bool


_EXODUS_ELEMENTS: Mapping[str, _ExodusElementDescriptor] = MappingProxyType(
    {
        "BAR2": _ExodusElementDescriptor("BAR2", "interval", 1, 1, 2, 2, False),
        "BAR3": _ExodusElementDescriptor("BAR3", "interval", 1, 2, 2, 3, False),
        "TRI3": _ExodusElementDescriptor("TRI3", "triangle", 2, 1, 3, 3, False),
        "TRI6": _ExodusElementDescriptor("TRI6", "triangle", 2, 2, 3, 6, False),
        "TRI10": _ExodusElementDescriptor("TRI10", "triangle", 2, 3, 3, 10, False),
        "QUAD4": _ExodusElementDescriptor("QUAD4", "quadrilateral", 2, 1, 4, 4, False),
        "QUAD8": _ExodusElementDescriptor("QUAD8", "quadrilateral", 2, 2, 4, 8, True),
        "QUAD9": _ExodusElementDescriptor("QUAD9", "quadrilateral", 2, 2, 4, 9, False),
        "QUAD16": _ExodusElementDescriptor("QUAD16", "quadrilateral", 2, 3, 4, 16, False),
        "TETRA4": _ExodusElementDescriptor("TETRA4", "tetrahedron", 3, 1, 4, 4, False),
        "TETRA10": _ExodusElementDescriptor("TETRA10", "tetrahedron", 3, 2, 4, 10, False),
        "TETRA20": _ExodusElementDescriptor("TETRA20", "tetrahedron", 3, 3, 4, 20, False),
        "HEX8": _ExodusElementDescriptor("HEX8", "hexahedron", 3, 1, 8, 8, False),
        "HEX20": _ExodusElementDescriptor("HEX20", "hexahedron", 3, 2, 8, 20, True),
        "HEX27": _ExodusElementDescriptor("HEX27", "hexahedron", 3, 2, 8, 27, False),
        "HEX64": _ExodusElementDescriptor("HEX64", "hexahedron", 3, 3, 8, 64, False),
        "WEDGE6": _ExodusElementDescriptor("WEDGE6", "prism", 3, 1, 6, 6, False),
        "WEDGE15": _ExodusElementDescriptor("WEDGE15", "prism", 3, 2, 6, 15, True),
        "WEDGE18": _ExodusElementDescriptor("WEDGE18", "prism", 3, 2, 6, 18, False),
        "PYRAMID5": _ExodusElementDescriptor("PYRAMID5", "pyramid", 3, 1, 5, 5, False),
        "PYRAMID13": _ExodusElementDescriptor("PYRAMID13", "pyramid", 3, 2, 5, 13, True),
        "PYRAMID14": _ExodusElementDescriptor("PYRAMID14", "pyramid", 3, 2, 5, 14, False),
    }
)

_EXODUS_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "BAR": "BAR2",
        "BEAM": "BAR2",
        "BEAM2": "BAR2",
        "TRUSS": "BAR2",
        "TRUSS2": "BAR2",
        "BEAM3": "BAR3",
        "TRUSS3": "BAR3",
        "TRI": "TRI3",
        "TRIANGLE": "TRI3",
        "TRIANGLE3": "TRI3",
        "TRIANGLE6": "TRI6",
        "QUAD": "QUAD4",
        "SHELL": "QUAD4",
        "SHELL4": "QUAD4",
        "SHELL8": "QUAD8",
        "SHELL9": "QUAD9",
        "TET": "TETRA4",
        "TET4": "TETRA4",
        "TETRA": "TETRA4",
        "TET10": "TETRA10",
        "TET20": "TETRA20",
        "HEX": "HEX8",
        "HEXAHEDRON": "HEX8",
        "WEDGE": "WEDGE6",
        "PRISM": "WEDGE6",
        "PRISM6": "WEDGE6",
        "PRISM15": "WEDGE15",
        "PRISM18": "WEDGE18",
        "PYRAMID": "PYRAMID5",
        "PYRAMID5": "PYRAMID5",
    }
)

# Exact Sandia SAND92-2137 1-based local side vertex tables (0-based corners).
_EXODUS_LOCAL_SIDES: Mapping[str, tuple[tuple[int, ...], ...]] = MappingProxyType(
    {
        "interval": ((0,), (1,)),
        "triangle": ((0, 1), (1, 2), (2, 0)),
        "quadrilateral": ((0, 1), (1, 2), (2, 3), (3, 0)),
        "tetrahedron": ((0, 1, 3), (1, 2, 3), (0, 3, 2), (0, 2, 1)),
        "hexahedron": (
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (0, 4, 7, 3),
            (0, 3, 2, 1),
            (4, 5, 6, 7),
        ),
        "prism": (
            (0, 1, 4, 3),
            (1, 2, 5, 4),
            (0, 3, 5, 2),
            (0, 2, 1),
            (3, 4, 5),
        ),
        "pyramid": (
            (0, 1, 4),
            (1, 2, 4),
            (2, 3, 4),
            (3, 0, 4),
            (0, 3, 2, 1),
        ),
    }
)

_REVERSE_EXODUS_ELEMENT: Mapping[tuple[str, int, bool], str] = MappingProxyType(
    {
        (desc.cell_kind, desc.order, desc.serendipity): name
        for name, desc in _EXODUS_ELEMENTS.items()
    }
)


def _edge_midpoints(
    corners: tuple[tuple[float, ...], ...],
    edges: tuple[tuple[int, int], ...],
    order: int,
) -> list[tuple[float, ...]]:
    nodes: list[tuple[float, ...]] = []
    for start, stop in edges:
        a = corners[start]
        b = corners[stop]
        for step in range(1, order):
            t = step / order
            nodes.append(
                tuple((1.0 - t) * a[axis] + t * b[axis] for axis in range(len(a)))
            )
    return nodes


_HEX_EXODUS_EDGES = (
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


def _exodus_2d_or_1d_nodes(
    canonical_name: str, corners: tuple[tuple[float, ...], ...]
) -> list[tuple[float, ...]] | None:
    if canonical_name == "BAR3":
        return [(0.0,), (1.0,), (0.5,)]
    if canonical_name == "TRI6":
        return list(corners) + _edge_midpoints(corners, ((0, 1), (1, 2), (2, 0)), 2)
    if canonical_name == "TRI10":
        return (
            list(corners)
            + _edge_midpoints(corners, ((0, 1), (1, 2), (2, 0)), 3)
            + [(1.0 / 3.0, 1.0 / 3.0)]
        )
    if canonical_name in ("QUAD8", "QUAD9"):
        pts = list(corners) + _edge_midpoints(
            corners, ((0, 1), (1, 2), (2, 3), (3, 0)), 2
        )
        if canonical_name == "QUAD9":
            pts.append((0.5, 0.5))
        return pts
    if canonical_name == "QUAD16":
        return (
            list(corners)
            + _edge_midpoints(corners, ((0, 1), (1, 2), (2, 3), (3, 0)), 3)
            + [
                (1.0 / 3.0, 1.0 / 3.0),
                (2.0 / 3.0, 1.0 / 3.0),
                (2.0 / 3.0, 2.0 / 3.0),
                (1.0 / 3.0, 2.0 / 3.0),
            ]
        )
    return None


def _exodus_hex64_nodes(
    corners: tuple[tuple[float, ...], ...],
) -> list[tuple[float, ...]]:
    pts = list(corners) + _edge_midpoints(corners, _HEX_EXODUS_EDGES, 3)
    for face in _EXODUS_LOCAL_SIDES["hexahedron"]:
        c0, c1, c2, c3 = (np.asarray(corners[i], dtype=np.float64) for i in face)
        for u, v in (
            (1.0 / 3.0, 1.0 / 3.0),
            (2.0 / 3.0, 1.0 / 3.0),
            (2.0 / 3.0, 2.0 / 3.0),
            (1.0 / 3.0, 2.0 / 3.0),
        ):
            p = (
                (1.0 - u) * (1.0 - v) * c0
                + u * (1.0 - v) * c1
                + u * v * c2
                + (1.0 - u) * v * c3
            )
            pts.append((float(p[0]), float(p[1]), float(p[2])))
    pts.extend(
        (i, j, k)
        for k in (1.0 / 3.0, 2.0 / 3.0)
        for j in (1.0 / 3.0, 2.0 / 3.0)
        for i in (1.0 / 3.0, 2.0 / 3.0)
    )
    return pts


def _exodus_3d_nodes(
    canonical_name: str, corners: tuple[tuple[float, ...], ...]
) -> list[tuple[float, ...]]:
    if canonical_name == "TETRA10":
        edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
        return list(corners) + _edge_midpoints(corners, edges, 2)
    if canonical_name == "TETRA20":
        edges = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
        pts = list(corners) + _edge_midpoints(corners, edges, 3)
        for face in _EXODUS_LOCAL_SIDES["tetrahedron"]:
            pts.append(
                tuple(sum(corners[idx][ax] for idx in face) / 3.0 for ax in range(3))
            )
        return pts
    if canonical_name in ("HEX20", "HEX27"):
        pts = list(corners) + _edge_midpoints(corners, _HEX_EXODUS_EDGES, 2)
        if canonical_name == "HEX27":
            pts.extend(
                (
                    (0.5, 0.5, 0.5),
                    (0.5, 0.5, 0.0),
                    (0.5, 0.5, 1.0),
                    (0.0, 0.5, 0.5),
                    (1.0, 0.5, 0.5),
                    (0.5, 0.0, 0.5),
                    (0.5, 1.0, 0.5),
                )
            )
        return pts
    if canonical_name == "HEX64":
        return _exodus_hex64_nodes(corners)
    if canonical_name in ("WEDGE15", "WEDGE18"):
        edges = (
            (0, 1),
            (1, 2),
            (2, 0),
            (0, 3),
            (1, 4),
            (2, 5),
            (3, 4),
            (4, 5),
            (5, 3),
        )
        pts = list(corners) + _edge_midpoints(corners, edges, 2)
        if canonical_name == "WEDGE18":
            pts.extend(((0.5, 0.0, 0.5), (0.5, 0.5, 0.5), (0.0, 0.5, 0.5)))
        return pts
    if canonical_name in ("PYRAMID13", "PYRAMID14"):
        edges = ((0, 1), (1, 2), (2, 3), (3, 0), (0, 4), (1, 4), (2, 4), (3, 4))
        pts = list(corners) + _edge_midpoints(corners, edges, 2)
        if canonical_name == "PYRAMID14":
            pts.append((0.5, 0.5, 0.0))
        return pts
    raise ValueError(f"Unsupported Exodus II element type {canonical_name!r}.")


@lru_cache(maxsize=64)
def _exodus_reference_nodes(canonical_name: str, /) -> np.ndarray:
    """Exact Sandia Exodus II reference coordinates on Phydrax [0, 1]^d cells."""
    desc = _EXODUS_ELEMENTS[canonical_name]
    corners = reference_cell_topology(desc.cell_kind).vertices
    if desc.order == 1:
        return np.asarray(corners, dtype=np.float64)
    low = _exodus_2d_or_1d_nodes(canonical_name, corners)
    if low is not None:
        return np.asarray(low, dtype=np.float64)
    return np.asarray(_exodus_3d_nodes(canonical_name, corners), dtype=np.float64)


def _serendipity_quad8_tabulate(points: Array) -> tuple[Array, Array]:
    r = 2.0 * points[:, 0] - 1.0
    s = 2.0 * points[:, 1] - 1.0
    corners = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    vals: list[Array] = []
    grads: list[Array] = []
    for ri, si in corners:
        a = 1.0 + ri * r
        b = 1.0 + si * s
        c = ri * r + si * s - 1.0
        vals.append(0.25 * a * b * c)
        dr = 0.25 * ri * b * (c + a)
        ds = 0.25 * si * a * (c + b)
        grads.append(jnp.stack((2.0 * dr, 2.0 * ds), axis=-1))
    # Edge midpoints: (0,-1), (1,0), (0,1), (-1,0)
    vals.extend(
        (
            0.5 * (1.0 - r * r) * (1.0 - s),
            0.5 * (1.0 + r) * (1.0 - s * s),
            0.5 * (1.0 - r * r) * (1.0 + s),
            0.5 * (1.0 - r) * (1.0 - s * s),
        )
    )
    grads.extend(
        (
            jnp.stack((-2.0 * r * (1.0 - s), -(1.0 - r * r)), axis=-1),
            jnp.stack((1.0 - s * s, -2.0 * s * (1.0 + r)), axis=-1),
            jnp.stack((-2.0 * r * (1.0 + s), 1.0 - r * r), axis=-1),
            jnp.stack((-(1.0 - s * s), -2.0 * s * (1.0 - r)), axis=-1),
        )
    )
    return jnp.stack(tuple(vals), axis=-1), jnp.stack(tuple(grads), axis=1)


def _serendipity_hex20_tabulate(points: Array) -> tuple[Array, Array]:
    r = 2.0 * points[:, 0] - 1.0
    s = 2.0 * points[:, 1] - 1.0
    t = 2.0 * points[:, 2] - 1.0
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
    vals: list[Array] = []
    grads: list[Array] = []
    for ri, si, ti in corners:
        a = 1.0 + ri * r
        b = 1.0 + si * s
        c = 1.0 + ti * t
        d = ri * r + si * s + ti * t - 2.0
        vals.append(0.125 * a * b * c * d)
        dr = 0.125 * ri * b * c * (d + a)
        ds = 0.125 * si * a * c * (d + b)
        dt = 0.125 * ti * a * b * (d + c)
        grads.append(jnp.stack((2.0 * dr, 2.0 * ds, 2.0 * dt), axis=-1))
    # 12 edges in reference_cell_topology("hexahedron") order.
    edge_specs = (
        (0, 0.0, -1.0, -1.0),
        (1, 1.0, 0.0, -1.0),
        (0, 0.0, 1.0, -1.0),
        (1, -1.0, 0.0, -1.0),
        (0, 0.0, -1.0, 1.0),
        (1, 1.0, 0.0, 1.0),
        (0, 0.0, 1.0, 1.0),
        (1, -1.0, 0.0, 1.0),
        (2, -1.0, -1.0, 0.0),
        (2, 1.0, -1.0, 0.0),
        (2, 1.0, 1.0, 0.0),
        (2, -1.0, 1.0, 0.0),
    )
    for axis, ri, si, ti in edge_specs:
        if axis == 0:
            a, b = 1.0 + si * s, 1.0 + ti * t
            vals.append(0.25 * (1.0 - r * r) * a * b)
            grads.append(
                jnp.stack(
                    (
                        -r * a * b,
                        0.5 * si * (1.0 - r * r) * b,
                        0.5 * ti * (1.0 - r * r) * a,
                    ),
                    axis=-1,
                )
            )
        elif axis == 1:
            a, b = 1.0 + ri * r, 1.0 + ti * t
            vals.append(0.25 * a * (1.0 - s * s) * b)
            grads.append(
                jnp.stack(
                    (
                        0.5 * ri * (1.0 - s * s) * b,
                        -s * a * b,
                        0.5 * ti * a * (1.0 - s * s),
                    ),
                    axis=-1,
                )
            )
        else:
            a, b = 1.0 + ri * r, 1.0 + si * s
            vals.append(0.25 * a * b * (1.0 - t * t))
            grads.append(
                jnp.stack(
                    (
                        0.5 * ri * b * (1.0 - t * t),
                        0.5 * si * a * (1.0 - t * t),
                        -t * a * b,
                    ),
                    axis=-1,
                )
            )
    return jnp.stack(tuple(vals), axis=-1), jnp.stack(tuple(grads), axis=1)


def _serendipity_wedge15_tabulate(points: Array) -> tuple[Array, Array]:
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    lam = (1.0 - x - y, x, y)
    dlam = ((-1.0, -1.0), (1.0, 0.0), (0.0, 1.0))
    t = 2.0 * z - 1.0
    vals: list[Array] = []
    grads: list[Array] = []
    for sz in (-1.0, 1.0):
        az = 1.0 + sz * t
        for k in range(3):
            lk = lam[k]
            dx_l, dy_l = dlam[k]
            f = 2.0 * lk + sz * t - 2.0
            vals.append(0.5 * lk * az * f)
            df_dl = 4.0 * lk + sz * t - 2.0
            grads.append(
                jnp.stack(
                    (
                        0.5 * az * df_dl * dx_l,
                        0.5 * az * df_dl * dy_l,
                        lk * sz * (f + az),
                    ),
                    axis=-1,
                )
            )
    # 9 edges in reference_cell_topology("prism") order:
    # bottom (0,1),(1,2),(2,0); top (3,4),(4,5),(5,3); vertical (0,3),(1,4),(2,5)
    for sz in (-1.0, 1.0):
        az = 1.0 + sz * t
        for a, b in ((0, 1), (1, 2), (2, 0)):
            la, lb = lam[a], lam[b]
            dxa, dya = dlam[a]
            dxb, dyb = dlam[b]
            vals.append(2.0 * la * lb * az)
            grads.append(
                jnp.stack(
                    (
                        2.0 * (dxa * lb + la * dxb) * az,
                        2.0 * (dya * lb + la * dyb) * az,
                        4.0 * la * lb * sz,
                    ),
                    axis=-1,
                )
            )
    for k in range(3):
        lk = lam[k]
        dx_l, dy_l = dlam[k]
        vals.append(lk * (1.0 - t * t))
        grads.append(
            jnp.stack(
                (dx_l * (1.0 - t * t), dy_l * (1.0 - t * t), -4.0 * lk * t),
                axis=-1,
            )
        )
    return jnp.stack(tuple(vals), axis=-1), jnp.stack(tuple(grads), axis=1)


def _serendipity_pyramid13_projection() -> tuple[
    HybridReferenceFamily, np.ndarray, np.ndarray, tuple[tuple[tuple[int, ...], ...], ...]
]:
    family = HybridReferenceFamily("pyramid", 2)
    nodes14 = np.asarray(family.nodes, dtype=np.float64)
    center_hits = np.flatnonzero(
        np.max(np.abs(nodes14 - np.asarray((0.5, 0.5, 0.0))), axis=1) <= 1.0e-10
    )
    center_idx = int(center_hits[0])
    target_nodes = _exodus_reference_nodes("PYRAMID13")
    keep_indices = [
        int(np.flatnonzero(np.max(np.abs(nodes14 - pt), axis=1) <= 1.0e-10)[0])
        for pt in target_nodes
    ]
    proj = np.zeros((14, 13), dtype=np.float64)
    for col, src in enumerate(keep_indices):
        proj[src, col] = 1.0
    for corner_col in range(4):
        proj[center_idx, corner_col] = -0.25
    for edge_col in range(5, 9):
        proj[center_idx, edge_col] = 0.5
    entity_dofs = (
        tuple((i,) for i in range(5)),
        tuple((5 + i,) for i in range(8)),
        ((), (), (), (), ()),
        ((),),
    )
    return family, target_nodes, proj, entity_dofs


def _equispaced_simplex_element(cell_kind: str, degree: int) -> FiniteElementSpec:
    topo = reference_cell_topology(cell_kind)
    dim = topo.dimension
    tuples: list[tuple[int, ...]] = []
    if dim == 2:
        for j in range(degree + 1):
            for i in range(degree + 1 - j):
                tuples.append((degree - i - j, i, j))
    else:
        for k in range(degree + 1):
            for j in range(degree + 1 - k):
                for i in range(degree + 1 - j - k):
                    tuples.append((degree - i - j - k, i, j, k))
    exponents = np.asarray(tuples, dtype=np.int64)
    nodes = exponents[:, 1:].astype(np.float64) / float(degree)
    bary = exponents.astype(np.float64) / float(degree)
    multinom = np.asarray(
        [
            factorial(degree) / np.prod([factorial(int(v)) for v in row])
            for row in exponents
        ],
        dtype=np.float64,
    )
    modal = multinom[None, :] * np.prod(
        bary[:, None, :] ** exponents[None, :, :], axis=-1
    )
    coeffs = np.linalg.solve(modal, np.eye(exponents.shape[0], dtype=np.float64))
    exp_jax = jnp.asarray(exponents, dtype=jnp.int32)
    mul_jax = jnp.asarray(multinom, dtype=jnp.float64)
    coef_jax = jnp.asarray(coeffs, dtype=jnp.float64)

    def tabulate(points: Array) -> tuple[Array, Array]:
        pts = jnp.asarray(points, dtype=jnp.float64)
        b = jnp.concatenate((1.0 - jnp.sum(pts, axis=-1, keepdims=True), pts), axis=-1)
        m = mul_jax[None, :] * jnp.prod(b[:, None, :] ** exp_jax[None, :, :], axis=-1)
        vals = m @ coef_jax
        g_parts: list[Array] = []
        for axis in range(dim):
            z_exp = exp_jax.at[:, 0].add(-1)
            a_exp = exp_jax.at[:, axis + 1].add(-1)
            z_term = (
                mul_jax[None, :]
                * exp_jax[None, :, 0]
                * jnp.prod(b[:, None, :] ** jnp.maximum(z_exp, 0)[None, :, :], axis=-1)
            )
            a_term = (
                mul_jax[None, :]
                * exp_jax[None, :, axis + 1]
                * jnp.prod(b[:, None, :] ** jnp.maximum(a_exp, 0)[None, :, :], axis=-1)
            )
            dm = jnp.where(exp_jax[None, :, axis + 1] > 0, a_term, 0.0) - jnp.where(
                exp_jax[None, :, 0] > 0, z_term, 0.0
            )
            g_parts.append(dm @ coef_jax)
        return vals, jnp.stack(tuple(g_parts), axis=-1)

    entity_dofs: list[list[list[int]]] = [[[] for _ in lvl] for lvl in topo.entities]
    entity_sets = [tuple(frozenset(e) for e in lvl) for lvl in topo.entities]
    for dof, alpha in enumerate(tuples):
        support = frozenset(idx for idx, val in enumerate(alpha) if val > 0)
        edim = len(support) - 1
        entity_dofs[edim][entity_sets[edim].index(support)].append(dof)
    dofs_tuple = tuple(tuple(tuple(items) for items in lvl) for lvl in entity_dofs)
    return FiniteElementSpec(
        "EquispacedSimplexLagrange",
        cell_kind,
        degree,
        nodes,
        dofs_tuple,
        value_spec=FormValueSpec(FormType(dim, 0, twist="untwisted"), proxy="scalar"),
        tabulator=tabulate,
        tabulator_id=f"phydrax-equispaced-simplex-{cell_kind}-p{degree}",
    )


@lru_cache(maxsize=64)
def _fallback_serendipity_element(cell_kind: str) -> FiniteElementSpec:
    with jax.ensure_compile_time_eval():
        if cell_kind == "quadrilateral":
            nodes = _exodus_reference_nodes("QUAD8")
            dofs = (
                ((0,), (1,), (2,), (3,)),
                ((4,), (5,), (6,), (7,)),
                ((),),
            )
            return FiniteElementSpec(
                "Serendipity",
                "quadrilateral",
                2,
                nodes,
                dofs,
                value_spec=FormValueSpec(
                    FormType(2, 0, twist="untwisted"), proxy="scalar"
                ),
                tabulator=_serendipity_quad8_tabulate,
                tabulator_id="phydrax-serendipity-quadrilateral-p2",
            )
        if cell_kind == "hexahedron":
            topo = reference_cell_topology("hexahedron")
            nodes = np.asarray(
                list(topo.vertices) + _edge_midpoints(topo.vertices, topo.entities[1], 2),
                dtype=np.float64,
            )
            dofs = (
                tuple((i,) for i in range(8)),
                tuple((8 + i,) for i in range(12)),
                ((), (), (), (), (), ()),
                ((),),
            )
            return FiniteElementSpec(
                "Serendipity",
                "hexahedron",
                2,
                nodes,
                dofs,
                value_spec=FormValueSpec(
                    FormType(3, 0, twist="untwisted"), proxy="scalar"
                ),
                tabulator=_serendipity_hex20_tabulate,
                tabulator_id="phydrax-serendipity-hexahedron-p2",
            )
        if cell_kind == "prism":
            topo = reference_cell_topology("prism")
            nodes = np.asarray(
                list(topo.vertices) + _edge_midpoints(topo.vertices, topo.entities[1], 2),
                dtype=np.float64,
            )
            dofs = (
                tuple((i,) for i in range(6)),
                tuple((6 + i,) for i in range(9)),
                ((), (), (), (), ()),
                ((),),
            )
            return FiniteElementSpec(
                "Serendipity",
                "prism",
                2,
                nodes,
                dofs,
                value_spec=FormValueSpec(
                    FormType(3, 0, twist="untwisted"), proxy="scalar"
                ),
                tabulator=_serendipity_wedge15_tabulate,
                tabulator_id="phydrax-serendipity-prism-p2",
            )
        if cell_kind == "pyramid":
            family, nodes, proj, dofs = _serendipity_pyramid13_projection()
            proj_jax = jnp.asarray(proj, dtype=jnp.float64)

            def tabulate_pyr13(points: Array) -> tuple[Array, Array]:
                v14, g14 = family.tabulate_with_gradients(points)
                vals = v14 @ proj_jax
                grads = jnp.stack(
                    tuple(g14[..., axis] @ proj_jax for axis in range(3)), axis=-1
                )
                return vals, grads

            return FiniteElementSpec(
                "Serendipity",
                "pyramid",
                2,
                nodes,
                dofs,
                value_spec=FormValueSpec(
                    FormType(3, 0, twist="untwisted"), proxy="scalar"
                ),
                tabulator=tabulate_pyr13,
                tabulator_id="phydrax-serendipity-pyramid-p2",
            )
        raise ValueError(f"Unsupported serendipity cell kind {cell_kind!r}.")


def _geometry_element(
    cell_kind: str,
    order: int,
    /,
    *,
    serendipity: bool = False,
) -> FiniteElementSpec:
    """Resolve an exact equispaced Lagrange or serendipity P2 geometry element."""
    if serendipity:
        factory = vars(_fem_reference).get("serendipity_element")
        if callable(factory):
            candidate = factory(cell_kind, order)
            if isinstance(candidate, FiniteElementSpec):
                return candidate
        if order != 2:
            raise ValueError(f"Unsupported serendipity order {order}.")
        return _fallback_serendipity_element(cell_kind)
    if order <= 2:
        return lagrange_element(cell_kind, order)
    factory = vars(_fem_reference).get("equispaced_lagrange_element")
    if callable(factory):
        candidate = factory(cell_kind, order)
        if isinstance(candidate, FiniteElementSpec):
            return candidate
    if cell_kind in ("interval", "quadrilateral", "hexahedron"):
        return ReferenceNodalFamily(
            cell_kind, order, node_set="equispaced"
        ).finite_element()
    if cell_kind == "tetrahedron" and order == 3:
        return cubic_tetrahedron_geometry_element("tetrahedron")
    if cell_kind in ("triangle", "tetrahedron"):
        return _equispaced_simplex_element(cell_kind, order)
    raise ValueError(
        f"Unsupported equispaced high-order element ({cell_kind!r}, order={order})."
    )


def _node_permutation(
    source_nodes: np.ndarray,
    target_nodes: np.ndarray,
    /,
) -> np.ndarray:
    """Map target reference nodes to source node indices (exact or monotonic nearest)."""
    if source_nodes.shape != target_nodes.shape:
        raise ValueError("Reference node counts disagree between source and target.")
    # First attempt exact equispaced coordinate match.
    exact: list[int] = []
    for point in target_nodes:
        matches = np.flatnonzero(np.max(np.abs(source_nodes - point), axis=1) <= 1.0e-9)
        if matches.size != 1:
            exact = []
            break
        exact.append(int(matches[0]))
    if exact:
        return np.asarray(exact, dtype=np.int32)
    # Fallback for GLL / Warburton reference elements matched to equispaced lattices.
    used: set[int] = set()
    perm: list[int] = []
    for point in target_nodes:
        dists = np.linalg.norm(source_nodes - point, axis=1)
        idx = int(np.argmin(dists))
        if idx in used:
            raise ValueError("High-order reference node matching is ambiguous.")
        used.add(idx)
        perm.append(idx)
    return np.asarray(perm, dtype=np.int32)


def _is_serendipity_element(element: FiniteElementSpec) -> bool:
    return element.degree == 2 and (
        (element.cell_kind == "quadrilateral" and element.local_dof_count == 8)
        or (element.cell_kind == "hexahedron" and element.local_dof_count == 20)
        or (element.cell_kind == "prism" and element.local_dof_count == 15)
        or (element.cell_kind == "pyramid" and element.local_dof_count == 13)
    )


# ---------------------------------------------------------------------------
# Public StrictModule Records
# ---------------------------------------------------------------------------


@final
class ExodusInteropPolicy(StrictModule, NonTrainableState):
    """Finite bounds and semantic policy for native Exodus II interchange."""

    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    allow_lossy: bool = eqx.field(static=True)
    maximum_file_bytes: int = eqx.field(static=True)
    maximum_data_bytes: int = eqx.field(static=True)
    maximum_vertices: int = eqx.field(static=True)
    maximum_cells: int = eqx.field(static=True)
    maximum_time_steps: int = eqx.field(static=True)
    hdf5_limits: HDF5Limits = eqx.field(static=True)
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
        maximum_time_steps: int = 100_000,
        hdf5_limits: HDF5Limits | None = None,
    ) -> None:
        contract = (
            SpatialCoordinateContract.si()
            if coordinate_contract is None
            else coordinate_contract
        )
        if not isinstance(contract, SpatialCoordinateContract):
            raise TypeError("coordinate_contract must be SpatialCoordinateContract.")
        if not isinstance(allow_lossy, bool):
            raise TypeError("allow_lossy must be a boolean.")
        bounds = (
            maximum_file_bytes,
            maximum_data_bytes,
            maximum_vertices,
            maximum_cells,
            maximum_time_steps,
        )
        if any(type(v) is not int or v <= 0 for v in bounds):
            raise ValueError("Exodus interchange limits must be positive integers.")
        if hdf5_limits is None:
            max_elements = max(maximum_data_bytes // 8, 1)
            limits = HDF5Limits(
                max_objects=max(4096, maximum_time_steps * 4),
                max_datasets=max(4096, maximum_time_steps * 4),
                max_attributes=16_384,
                max_attribute_bytes=min(maximum_data_bytes, 64_000_000),
                max_rank=4,
                max_axis_length=max(
                    maximum_vertices, maximum_cells, maximum_time_steps, 4096
                ),
                max_dataset_elements=max_elements,
                max_dataset_bytes=maximum_data_bytes,
                max_total_dataset_bytes=maximum_data_bytes,
                max_dtype_itemsize=256,
            )
        else:
            if not isinstance(hdf5_limits, HDF5Limits):
                raise TypeError("hdf5_limits must be HDF5Limits or None.")
            limits = hdf5_limits
        self.coordinate_contract = contract
        self.allow_lossy = allow_lossy
        self.maximum_file_bytes = maximum_file_bytes
        self.maximum_data_bytes = maximum_data_bytes
        self.maximum_vertices = maximum_vertices
        self.maximum_cells = maximum_cells
        self.maximum_time_steps = maximum_time_steps
        self.hdf5_limits = limits
        self.policy_id = canonical_fingerprint(
            {
                "kind": "exodus-interop-policy",
                "coordinate_contract": contract.spatial_id,
                "allow_lossy": allow_lossy,
                "maximum_file_bytes": maximum_file_bytes,
                "maximum_data_bytes": maximum_data_bytes,
                "maximum_vertices": maximum_vertices,
                "maximum_cells": maximum_cells,
                "maximum_time_steps": maximum_time_steps,
            }
        )


@final
class ExodusNodeSet(StrictModule, NonTrainableState):
    """Exodus II nodeset with 0-based vertex indices and optional distribution factors."""

    set_id: int = eqx.field(static=True)
    name: str = eqx.field(static=True)
    node_indices: Array
    distribution_factors: Array | None
    nodeset_id: str = eqx.field(static=True)

    def __init__(
        self,
        set_id: int,
        name: str,
        node_indices: ConvertibleToArray,
        /,
        *,
        distribution_factors: ConvertibleToArray | None = None,
    ) -> None:
        if type(set_id) is not int or set_id <= 0:
            raise ValueError("ExodusNodeSet set_id must be a positive integer.")
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("ExodusNodeSet name must be non-empty.")
        nodes = np.asarray(node_indices)
        if nodes.ndim != 1 or nodes.dtype.kind not in "iu" or nodes.size == 0:
            raise ValueError("ExodusNodeSet node_indices must be a non-empty int vector.")
        nodes_i64 = nodes.astype(np.int64, copy=False)
        if np.any(nodes_i64 < 0):
            raise ValueError("ExodusNodeSet node_indices must be non-negative.")
        factors_arr: np.ndarray | None = None
        if distribution_factors is not None:
            factors_arr = np.asarray(distribution_factors, dtype=np.float64)
            if factors_arr.shape != nodes_i64.shape or not np.all(
                np.isfinite(factors_arr)
            ):
                raise ValueError(
                    "ExodusNodeSet distribution_factors must match node_indices and be finite."
                )
        self.set_id = set_id
        self.name = clean_name
        self.node_indices = jnp.asarray(nodes_i64, dtype=jnp.int64)
        self.distribution_factors = (
            None if factors_arr is None else jnp.asarray(factors_arr, dtype=jnp.float64)
        )
        self.nodeset_id = canonical_fingerprint(
            {
                "kind": "exodus-nodeset",
                "set_id": set_id,
                "name": clean_name,
                "node_indices": array_tree_fingerprint(nodes_i64),
                "distribution_factors": (
                    None if factors_arr is None else array_tree_fingerprint(factors_arr)
                ),
            }
        )


@final
class ExodusSideSet(StrictModule, NonTrainableState):
    """Exodus II sideset storing 0-based global element IDs and 1-based local sides."""

    set_id: int = eqx.field(static=True)
    name: str = eqx.field(static=True)
    element_indices: Array
    side_indices: Array
    distribution_factors: Array | None
    sideset_id: str = eqx.field(static=True)

    def __init__(
        self,
        set_id: int,
        name: str,
        element_indices: ConvertibleToArray,
        side_indices: ConvertibleToArray,
        /,
        *,
        distribution_factors: ConvertibleToArray | None = None,
    ) -> None:
        if type(set_id) is not int or set_id <= 0:
            raise ValueError("ExodusSideSet set_id must be a positive integer.")
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("ExodusSideSet name must be non-empty.")
        elems = np.asarray(element_indices)
        sides = np.asarray(side_indices)
        if (
            elems.ndim != 1
            or sides.ndim != 1
            or elems.shape != sides.shape
            or elems.size == 0
            or elems.dtype.kind not in "iu"
            or sides.dtype.kind not in "iu"
        ):
            raise ValueError(
                "ExodusSideSet element_indices and side_indices must be matching non-empty int vectors."
            )
        elems_i64 = elems.astype(np.int64, copy=False)
        sides_i32 = sides.astype(np.int32, copy=False)
        if np.any(elems_i64 < 0) or np.any(sides_i32 <= 0):
            raise ValueError(
                "ExodusSideSet element_indices must be >= 0 and side_indices >= 1."
            )
        factors_arr: np.ndarray | None = None
        if distribution_factors is not None:
            factors_arr = np.asarray(distribution_factors, dtype=np.float64)
            if factors_arr.ndim != 1 or not np.all(np.isfinite(factors_arr)):
                raise ValueError(
                    "ExodusSideSet distribution_factors must be a finite 1D vector."
                )
        self.set_id = set_id
        self.name = clean_name
        self.element_indices = jnp.asarray(elems_i64, dtype=jnp.int64)
        self.side_indices = jnp.asarray(sides_i32, dtype=jnp.int32)
        self.distribution_factors = (
            None if factors_arr is None else jnp.asarray(factors_arr, dtype=jnp.float64)
        )
        self.sideset_id = canonical_fingerprint(
            {
                "kind": "exodus-sideset",
                "set_id": set_id,
                "name": clean_name,
                "element_indices": array_tree_fingerprint(elems_i64),
                "side_indices": array_tree_fingerprint(sides_i32),
                "distribution_factors": (
                    None if factors_arr is None else array_tree_fingerprint(factors_arr)
                ),
            }
        )


@final
class ExodusTimeStep(StrictModule, NonTrainableState):
    """One Exodus II transient time step with nodal, element, and global variables."""

    time: float = eqx.field(static=True)
    nodal_variables: tuple[tuple[str, Array], ...]
    element_variables: tuple[tuple[str, tuple[tuple[str, Array], ...]], ...]
    global_variables: tuple[tuple[str, float], ...] = eqx.field(static=True)
    step_id: str = eqx.field(static=True)

    def __init__(
        self,
        time: float,
        /,
        *,
        nodal_variables: Mapping[str, ConvertibleToArray]
        | Sequence[tuple[str, ConvertibleToArray]] = (),
        element_variables: Mapping[str, Mapping[str, ConvertibleToArray]]
        | Sequence[
            tuple[
                str,
                Mapping[str, ConvertibleToArray]
                | Sequence[tuple[str, ConvertibleToArray]],
            ]
        ] = (),
        global_variables: Mapping[str, float] | Sequence[tuple[str, float]] = (),
    ) -> None:
        if isinstance(time, bool) or not isinstance(time, (int, float, np.number)):
            raise TypeError("ExodusTimeStep time must be a real number.")
        t_val = float(time)
        if not np.isfinite(t_val):
            raise ValueError("ExodusTimeStep time must be finite.")
        nod_items = (
            tuple(nodal_variables.items())
            if isinstance(nodal_variables, Mapping)
            else tuple(nodal_variables)
        )
        nod_dict: dict[str, np.ndarray] = {}
        for name, raw in nod_items:
            key = str(name).strip()
            if not key or key in nod_dict:
                raise ValueError("Nodal variable names must be unique and non-empty.")
            arr = np.asarray(raw, dtype=np.float64)
            if arr.ndim != 1 or not np.all(np.isfinite(arr)):
                raise ValueError(f"Nodal variable {key!r} must be a finite 1D array.")
            nod_dict[key] = arr
        elem_items = (
            tuple(element_variables.items())
            if isinstance(element_variables, Mapping)
            else tuple(element_variables)
        )
        elem_dict: dict[str, dict[str, np.ndarray]] = {}
        for var_name, per_block in elem_items:
            vkey = str(var_name).strip()
            if not vkey or vkey in elem_dict:
                raise ValueError("Element variable names must be unique and non-empty.")
            b_items = (
                tuple(per_block.items())
                if isinstance(per_block, Mapping)
                else tuple(per_block)
            )
            b_dict: dict[str, np.ndarray] = {}
            for block_name, raw in b_items:
                bkey = str(block_name).strip()
                if not bkey or bkey in b_dict:
                    raise ValueError(
                        "Element variable block names must be unique and non-empty."
                    )
                arr = np.asarray(raw, dtype=np.float64)
                if arr.ndim != 1 or not np.all(np.isfinite(arr)):
                    raise ValueError(
                        f"Element variable {vkey!r} for block {bkey!r} must be a finite 1D array."
                    )
                b_dict[bkey] = arr
            elem_dict[vkey] = b_dict
        glo_items = (
            tuple(global_variables.items())
            if isinstance(global_variables, Mapping)
            else tuple(global_variables)
        )
        glo_dict: dict[str, float] = {}
        for name, val in glo_items:
            gkey = str(name).strip()
            if not gkey or gkey in glo_dict:
                raise ValueError("Global variable names must be unique and non-empty.")
            fval = float(val)
            if not np.isfinite(fval):
                raise ValueError(f"Global variable {gkey!r} must be finite.")
            glo_dict[gkey] = fval
        self.time = t_val
        self.nodal_variables = tuple(
            (k, jnp.asarray(nod_dict[k], dtype=jnp.float64)) for k in sorted(nod_dict)
        )
        self.element_variables = tuple(
            (
                vk,
                tuple(
                    (bk, jnp.asarray(elem_dict[vk][bk], dtype=jnp.float64))
                    for bk in sorted(elem_dict[vk])
                ),
            )
            for vk in sorted(elem_dict)
        )
        self.global_variables = tuple((k, glo_dict[k]) for k in sorted(glo_dict))
        self.step_id = canonical_fingerprint(
            {
                "kind": "exodus-time-step",
                "time": t_val,
                "nodal_variables": [
                    [k, array_tree_fingerprint(nod_dict[k])] for k in sorted(nod_dict)
                ],
                "element_variables": [
                    [
                        vk,
                        [
                            [bk, array_tree_fingerprint(elem_dict[vk][bk])]
                            for bk in sorted(elem_dict[vk])
                        ],
                    ]
                    for vk in sorted(elem_dict)
                ],
                "global_variables": [[k, glo_dict[k]] for k in sorted(glo_dict)],
            }
        )


@final
class ExodusImportResult(StrictModule, NonTrainableState):
    """Complete native Exodus II import payload and auditable conversion report."""

    mesh: CellMesh
    geometry: CellGeometrySpec
    attributes: tuple[MeshAttribute, ...]
    zones: tuple[MeshZone, ...]
    labels: tuple[MeshLabel, ...]
    patches: tuple[MeshPatch, ...]
    nodesets: tuple[ExodusNodeSet, ...]
    sidesets: tuple[ExodusSideSet, ...]
    time_steps: tuple[ExodusTimeStep, ...]
    title: str = eqx.field(static=True)
    format_flavor: ExodusFormatFlavor = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        mesh: CellMesh,
        geometry: CellGeometrySpec,
        attributes: Sequence[MeshAttribute],
        zones: Sequence[MeshZone],
        labels: Sequence[MeshLabel],
        patches: Sequence[MeshPatch],
        nodesets: Sequence[ExodusNodeSet],
        sidesets: Sequence[ExodusSideSet],
        time_steps: Sequence[ExodusTimeStep],
        title: str,
        format_flavor: ExodusFormatFlavor,
        report: AdapterReport,
        /,
    ) -> None:
        flavor = parse(format_flavor, ExodusFormatFlavor, "format_flavor")
        if not isinstance(mesh, CellMesh):
            raise TypeError("mesh must be CellMesh.")
        if not isinstance(geometry, CellGeometrySpec):
            raise TypeError("geometry must be CellGeometrySpec.")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be AdapterReport.")
        attrs_t = tuple(attributes)
        zones_t = tuple(zones)
        labels_t = tuple(labels)
        patches_t = tuple(patches)
        ns_t = tuple(nodesets)
        ss_t = tuple(sidesets)
        steps_t = tuple(time_steps)
        self.mesh = mesh
        self.geometry = geometry
        self.attributes = attrs_t
        self.zones = zones_t
        self.labels = labels_t
        self.patches = patches_t
        self.nodesets = ns_t
        self.sidesets = ss_t
        self.time_steps = steps_t
        self.title = str(title)
        self.format_flavor = flavor
        self.report = report
        self.result_id = canonical_fingerprint(
            {
                "kind": "exodus-import-result",
                "mesh": mesh.mesh_id,
                "geometry": geometry.geometry_layout_id,
                "attributes": [a.attribute_id for a in attrs_t],
                "zones": [z.zone_id for z in zones_t],
                "labels": [lb.label_id for lb in labels_t],
                "patches": [p.patch_id for p in patches_t],
                "nodesets": [ns.nodeset_id for ns in ns_t],
                "sidesets": [ss.sideset_id for ss in ss_t],
                "time_steps": [st.step_id for st in steps_t],
                "title": self.title,
                "format_flavor": flavor,
                "report": report.report_id,
            }
        )


@final
class ExodusExportResult(StrictModule, NonTrainableState):
    """Published Exodus II file path, format flavor, and conversion report."""

    path: Path = eqx.field(static=True)
    format_flavor: ExodusFormatFlavor = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: Path,
        format_flavor: ExodusFormatFlavor,
        report: AdapterReport,
        /,
    ) -> None:
        flavor = parse(format_flavor, ExodusFormatFlavor, "format_flavor")
        if not isinstance(path, Path):
            raise TypeError("path must be Path.")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be AdapterReport.")
        self.path = path
        self.format_flavor = flavor
        self.report = report
        self.result_id = canonical_fingerprint(
            {
                "kind": "exodus-export-result",
                "path": str(path),
                "format_flavor": flavor,
                "report": report.report_id,
            }
        )


# ---------------------------------------------------------------------------
# Internal Low-Level Exodus Container Abstraction (NetCDF-4 & NetCDF-3)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _RawExodusData:
    flavor: ExodusFormatFlavor
    title: str
    coordinates: np.ndarray
    blocks: list[_RawBlock]
    face_nodes: list[np.ndarray]
    nodesets: list[tuple[int, str, np.ndarray, np.ndarray | None]]
    sidesets: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray | None]]
    times: np.ndarray
    nodal_var_names: list[str]
    nodal_vars: dict[str, np.ndarray]
    elem_var_names: list[str]
    elem_vars: dict[tuple[str, int], np.ndarray]
    global_var_names: list[str]
    global_vars: np.ndarray | None


@dataclass(slots=True)
class _RawBlock:
    index: int  # 1-based block index
    block_id: int
    name: str
    elem_type: str
    connectivity: np.ndarray | None  # 0-based (n_elems, n_nodes) for standard
    face_counts: np.ndarray | None  # (n_elems,) for NFACED
    face_indices: np.ndarray | None  # 0-based flat face indices for NFACED


def _decode_attr_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("ascii", errors="replace").rstrip("\x00").strip()
    if isinstance(value, str):
        return value.rstrip("\x00").strip()
    arr = np.asarray(value)
    if arr.size == 0:
        return ""
    if arr.dtype.kind in ("S", "U"):
        raw = (
            b"".join(arr.reshape((-1,)).tolist())
            if arr.dtype.kind == "S"
            else "".join(arr.reshape((-1,)).tolist())
        )
        return (
            (raw.decode("ascii", errors="replace") if isinstance(raw, bytes) else raw)
            .rstrip("\x00")
            .strip()
        )
    return str(arr.reshape(()).item()).strip()


def _decode_char_table(raw: np.ndarray) -> list[str]:
    arr = np.asarray(raw)
    if arr.ndim == 0:
        return []
    if arr.ndim == 1:
        return [_decode_attr_text(item) for item in arr.tolist()]
    if arr.ndim == 2:
        names: list[str] = []
        for row in arr:
            if row.dtype.kind == "S":
                text = b"".join(row.tolist()).decode("ascii", errors="replace")
            elif row.dtype.kind == "U":
                text = "".join(row.tolist())
            else:
                text = bytes(int(v) for v in row.tolist() if int(v) > 0).decode(
                    "ascii", errors="replace"
                )
            names.append(text.split("\x00", 1)[0].strip())
        return names
    raise ResourceReadError("malformed", "Exodus string table must be 1D or 2D.")


def _encode_char_table(names: Sequence[str], min_width: int = 33) -> np.ndarray:
    width = max(
        min_width,
        max((len(n.encode("ascii", errors="replace")) + 1 for n in names), default=1),
    )
    table = np.zeros((len(names), width), dtype="S1")
    for idx, name in enumerate(names):
        encoded = name.encode("ascii", errors="replace")[: width - 1]
        for pos, byte_val in enumerate(encoded):
            table[idx, pos] = bytes((byte_val,))
    return table


def _detect_flavor(stream: Any) -> ExodusFormatFlavor:
    stream.seek(0)
    head = stream.read(8)
    stream.seek(0)
    if head == _HDF5_MAGIC:
        return "netcdf4"
    if len(head) >= 4 and head[:4] in _NETCDF3_MAGICS:
        return "netcdf3"
    raise ResourceReadError(
        "malformed",
        "Unrecognized Exodus II file header; expected NetCDF-4/HDF5 or NetCDF-3 magic.",
    )


def _read_coords_from_mapping(
    datasets: Mapping[str, np.ndarray], policy: ExodusInteropPolicy
) -> np.ndarray:
    if "coordx" in datasets:
        cols = [np.asarray(datasets["coordx"], dtype=np.float64)]
        if "coordy" in datasets:
            cols.append(np.asarray(datasets["coordy"], dtype=np.float64))
        if "coordz" in datasets:
            cols.append(np.asarray(datasets["coordz"], dtype=np.float64))
        if any(col.ndim != 1 or col.shape != cols[0].shape for col in cols):
            raise ResourceReadError(
                "malformed", "Exodus coordx/coordy/coordz shapes disagree."
            )
        coords = np.column_stack(cols)
    elif "coord" in datasets:
        raw = np.asarray(datasets["coord"], dtype=np.float64)
        if raw.ndim != 2 or raw.shape[0] not in (1, 2, 3):
            raise ResourceReadError(
                "malformed", "Exodus 2D coord array must have shape (dim, n_nodes)."
            )
        coords = np.ascontiguousarray(raw.T)
    else:
        raise ResourceReadError("malformed", "Exodus file is missing coordinate arrays.")
    if coords.shape[0] == 0 or not np.all(np.isfinite(coords)):
        raise ResourceReadError(
            "malformed", "Exodus coordinates must be non-empty finite."
        )
    if coords.shape[0] > policy.maximum_vertices:
        raise ResourceReadError("limit", "Exodus vertex count exceeds maximum_vertices.")
    return coords


def _parse_face_block(datasets: Mapping[str, np.ndarray]) -> list[np.ndarray]:
    conn_key = (
        "facconn1"
        if "facconn1" in datasets
        else ("fbconn1" if "fbconn1" in datasets else None)
    )
    cnt_key = (
        "faccnt1"
        if "faccnt1" in datasets
        else ("fbepe1" if "fbepe1" in datasets else None)
    )
    if conn_key is None or cnt_key is None:
        return []
    conn = np.asarray(datasets[conn_key], dtype=np.int64).reshape((-1,)) - 1
    counts = np.asarray(datasets[cnt_key], dtype=np.int64).reshape((-1,))
    if np.any(counts < 3) or int(np.sum(counts)) != conn.size:
        raise ResourceReadError(
            "malformed",
            "Exodus polyhedral face block counts/connectivity are inconsistent.",
        )
    faces: list[np.ndarray] = []
    offset = 0
    for count in counts.tolist():
        faces.append(conn[offset : offset + count].astype(np.int32))
        offset += count
    return faces


def _parse_raw_blocks(
    datasets: Mapping[str, np.ndarray],
    elem_types: Mapping[str, str],
    policy: ExodusInteropPolicy,
) -> list[_RawBlock]:
    eb_prop = (
        np.asarray(datasets["eb_prop1"], dtype=np.int64).reshape((-1,))
        if "eb_prop1" in datasets
        else None
    )
    eb_names = _decode_char_table(datasets["eb_names"]) if "eb_names" in datasets else []
    block_indices: set[int] = set()
    for key in datasets:
        m = _CONNECT_RE.match(key)
        if m:
            block_indices.add(int(m.group(1)))
        m2 = _FBECONN_RE.match(key)
        if m2:
            block_indices.add(int(m2.group(1)))
    if not block_indices:
        raise ResourceReadError("malformed", "Exodus file contains no element blocks.")
    blocks: list[_RawBlock] = []
    total_cells = 0
    for bidx in sorted(block_indices):
        pos = bidx - 1
        bid = int(eb_prop[pos]) if eb_prop is not None and pos < eb_prop.size else bidx
        bname = eb_names[pos] if pos < len(eb_names) and eb_names[pos] else f"block_{bid}"
        fbe_key = (
            f"fbeconn{bidx}"
            if f"fbeconn{bidx}" in datasets
            else (f"faconn{bidx}" if f"faconn{bidx}" in datasets else None)
        )
        cnt_key = (
            f"fbecnt{bidx}"
            if f"fbecnt{bidx}" in datasets
            else (f"ebepe{bidx}" if f"ebepe{bidx}" in datasets else None)
        )
        conn_key = f"connect{bidx}"
        if fbe_key is not None and cnt_key is not None:
            fconn = np.asarray(datasets[fbe_key], dtype=np.int64).reshape((-1,)) - 1
            fcnt = np.asarray(datasets[cnt_key], dtype=np.int64).reshape((-1,))
            if np.any(fcnt < 4) or int(np.sum(fcnt)) != fconn.size:
                raise ResourceReadError(
                    "malformed", f"Exodus NFACED block {bidx} face counts are invalid."
                )
            total_cells += fcnt.size
            if total_cells > policy.maximum_cells:
                raise ResourceReadError(
                    "limit", "Exodus cell count exceeds maximum_cells."
                )
            blocks.append(_RawBlock(bidx, bid, bname, "NFACED", None, fcnt, fconn))
        elif conn_key in datasets:
            conn = np.asarray(datasets[conn_key], dtype=np.int64)
            if conn.ndim != 2 or conn.shape[0] == 0 or conn.shape[1] == 0:
                raise ResourceReadError(
                    "malformed",
                    f"Exodus block connect{bidx} must be a non-empty 2D array.",
                )
            total_cells += conn.shape[0]
            if total_cells > policy.maximum_cells:
                raise ResourceReadError(
                    "limit", "Exodus cell count exceeds maximum_cells."
                )
            etype = elem_types.get(conn_key, "").upper()
            blocks.append(_RawBlock(bidx, bid, bname, etype, conn - 1, None, None))
        else:
            raise ResourceReadError(
                "malformed", f"Exodus element block {bidx} is incomplete."
            )
    return blocks


def _parse_raw_sets_and_vars(
    datasets: Mapping[str, np.ndarray], policy: ExodusInteropPolicy
) -> tuple[
    list[tuple[int, str, np.ndarray, np.ndarray | None]],
    list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray | None]],
    np.ndarray,
    list[str],
    dict[str, np.ndarray],
    list[str],
    dict[tuple[str, int], np.ndarray],
    list[str],
    np.ndarray | None,
]:
    # Nodesets
    ns_prop = (
        np.asarray(datasets["ns_prop1"], dtype=np.int64).reshape((-1,))
        if "ns_prop1" in datasets
        else np.empty((0,), dtype=np.int64)
    )
    ns_names = _decode_char_table(datasets["ns_names"]) if "ns_names" in datasets else []
    nodesets: list[tuple[int, str, np.ndarray, np.ndarray | None]] = []
    for idx in range(1, max(ns_prop.size, len(ns_names)) + 1):
        key = f"node_ns{idx}"
        if key not in datasets:
            continue
        arr = np.asarray(datasets[key], dtype=np.int64).reshape((-1,)) - 1
        sid = int(ns_prop[idx - 1]) if idx - 1 < ns_prop.size else idx
        name = (
            ns_names[idx - 1]
            if idx - 1 < len(ns_names) and ns_names[idx - 1]
            else f"nodeset_{sid}"
        )
        df_key = f"dist_fact_ns{idx}"
        df = (
            np.asarray(datasets[df_key], dtype=np.float64) if df_key in datasets else None
        )
        nodesets.append((sid, name, arr, df))

    # Sidesets
    ss_prop = (
        np.asarray(datasets["ss_prop1"], dtype=np.int64).reshape((-1,))
        if "ss_prop1" in datasets
        else np.empty((0,), dtype=np.int64)
    )
    ss_names = _decode_char_table(datasets["ss_names"]) if "ss_names" in datasets else []
    sidesets: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray | None]] = []
    for idx in range(1, max(ss_prop.size, len(ss_names)) + 1):
        ekey, skey = f"elem_ss{idx}", f"side_ss{idx}"
        if ekey not in datasets or skey not in datasets:
            continue
        earr = np.asarray(datasets[ekey], dtype=np.int64).reshape((-1,)) - 1
        sarr = np.asarray(datasets[skey], dtype=np.int32).reshape((-1,))
        sid = int(ss_prop[idx - 1]) if idx - 1 < ss_prop.size else idx
        name = (
            ss_names[idx - 1]
            if idx - 1 < len(ss_names) and ss_names[idx - 1]
            else f"sideset_{sid}"
        )
        df_key = f"dist_fact_ss{idx}"
        df = (
            np.asarray(datasets[df_key], dtype=np.float64) if df_key in datasets else None
        )
        sidesets.append((sid, name, earr, sarr, df))

    # Time series
    times = (
        np.asarray(datasets["time_whole"], dtype=np.float64).reshape((-1,))
        if "time_whole" in datasets
        else np.empty((0,), dtype=np.float64)
    )
    if times.size > policy.maximum_time_steps:
        raise ResourceReadError("limit", "Exodus time steps exceed maximum_time_steps.")
    if times.size and not np.all(np.isfinite(times)):
        raise ResourceReadError(
            "malformed", "Exodus time_whole contains non-finite values."
        )

    nod_names = (
        _decode_char_table(datasets["name_nod_var"]) if "name_nod_var" in datasets else []
    )
    nod_vars: dict[str, np.ndarray] = {}
    for key, arr in datasets.items():
        m = _NOD_VAR_RE.match(key)
        if m:
            vidx = int(m.group(1))
            vname = (
                nod_names[vidx - 1]
                if vidx - 1 < len(nod_names) and nod_names[vidx - 1]
                else f"nod_var_{vidx}"
            )
            nod_vars[vname] = np.asarray(arr, dtype=np.float64)

    elem_names = (
        _decode_char_table(datasets["name_elem_var"])
        if "name_elem_var" in datasets
        else []
    )
    elem_vars: dict[tuple[str, int], np.ndarray] = {}
    for key, arr in datasets.items():
        m = _ELEM_VAR_RE.match(key)
        if m:
            vidx, bidx = int(m.group(1)), int(m.group(2))
            vname = (
                elem_names[vidx - 1]
                if vidx - 1 < len(elem_names) and elem_names[vidx - 1]
                else f"elem_var_{vidx}"
            )
            elem_vars[(vname, bidx)] = np.asarray(arr, dtype=np.float64)

    glo_names = (
        _decode_char_table(datasets["name_glo_var"]) if "name_glo_var" in datasets else []
    )
    glo_vars = (
        np.asarray(datasets["vals_glo_var"], dtype=np.float64)
        if "vals_glo_var" in datasets
        else None
    )
    return (
        nodesets,
        sidesets,
        times,
        nod_names,
        nod_vars,
        elem_names,
        elem_vars,
        glo_names,
        glo_vars,
    )


def _read_raw_netcdf4(
    resource: OpenedResource, policy: ExodusInteropPolicy
) -> _RawExodusData:
    inspect_hdf5_resource(resource, limits=policy.hdf5_limits)
    resource.stream.seek(0)
    datasets: dict[str, np.ndarray] = {}
    elem_types: dict[str, str] = {}
    try:
        with h5py.File(resource.stream, mode="r") as handle:
            title = _decode_attr_text(handle.attrs.get("title", ""))
            for name in sorted(handle.keys()):
                item = handle[name]
                if not isinstance(item, h5py.Dataset):
                    continue
                if "elem_type" in item.attrs:
                    elem_types[name] = _decode_attr_text(item.attrs["elem_type"])
                datasets[name] = np.asarray(item[()])
    except ResourceReadError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ResourceReadError(
            "malformed", f"Invalid NetCDF-4 Exodus file: {exc}"
        ) from exc
    return _assemble_raw_exodus("netcdf4", title, datasets, elem_types, policy)


def _read_raw_netcdf3(
    resource: OpenedResource, policy: ExodusInteropPolicy
) -> _RawExodusData:
    resource.stream.seek(0)
    datasets: dict[str, np.ndarray] = {}
    elem_types: dict[str, str] = {}
    total_bytes = 0
    try:
        nc = netcdf_file(resource.stream, mode="r", mmap=False)
        try:
            nc_attrs: Mapping[str, Any] = vars(nc).get("_attributes", {})
            title = _decode_attr_text(nc_attrs.get("title", ""))
            for name in sorted(nc.variables.keys()):
                var = nc.variables[name]
                shape = tuple(int(dim) for dim in var.shape)
                itemsize = int(var.itemsize())
                count = 1
                for dim in shape:
                    if dim < 0:
                        raise ResourceReadError("malformed", "Negative NetCDF-3 extent.")
                    count *= dim
                nbytes = count * itemsize
                if nbytes > policy.maximum_data_bytes - total_bytes:
                    raise ResourceReadError(
                        "limit", "NetCDF-3 Exodus data exceeds maximum_data_bytes."
                    )
                total_bytes += nbytes
                var_attrs: Mapping[str, Any] = vars(var).get("_attributes", {})
                if "elem_type" in var_attrs:
                    elem_types[name] = _decode_attr_text(var_attrs["elem_type"])
                datasets[name] = np.array(var.data, copy=True)
        finally:
            nc.close()
    except ResourceReadError:
        raise
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ResourceReadError(
            "malformed", f"Invalid NetCDF-3 Exodus file: {exc}"
        ) from exc
    return _assemble_raw_exodus("netcdf3", title, datasets, elem_types, policy)


def _assemble_raw_exodus(
    flavor: ExodusFormatFlavor,
    title: str,
    datasets: Mapping[str, np.ndarray],
    elem_types: Mapping[str, str],
    policy: ExodusInteropPolicy,
) -> _RawExodusData:
    coords = _read_coords_from_mapping(datasets, policy)
    faces = _parse_face_block(datasets)
    blocks = _parse_raw_blocks(datasets, elem_types, policy)
    (
        nodesets,
        sidesets,
        times,
        nod_names,
        nod_vars,
        elem_names,
        elem_vars,
        glo_names,
        glo_vars,
    ) = _parse_raw_sets_and_vars(datasets, policy)
    return _RawExodusData(
        flavor=flavor,
        title=title,
        coordinates=coords,
        blocks=blocks,
        face_nodes=faces,
        nodesets=nodesets,
        sidesets=sidesets,
        times=times,
        nodal_var_names=nod_names,
        nodal_vars=nod_vars,
        elem_var_names=elem_names,
        elem_vars=elem_vars,
        global_var_names=glo_names,
        global_vars=glo_vars,
    )


# ---------------------------------------------------------------------------
# Polyhedral Outward Orientation & Topology Helpers
# ---------------------------------------------------------------------------


def _orient_polyhedron_faces(
    face_loops: Sequence[np.ndarray], coordinates: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Consistently orient a closed polyhedron's faces outward using edge-BFS + signed volume."""
    n_faces = len(face_loops)
    if n_faces == 0:
        return ()
    loops = [np.asarray(loop, dtype=np.int32).copy() for loop in face_loops]
    if coordinates.ndim == 2 and coordinates.shape[1] == 3:
        face_offsets = np.empty((n_faces + 1,), dtype=np.int64)
        face_offsets[0] = 0
        pos = 0
        for idx, lp in enumerate(loops):
            pos += lp.size
            face_offsets[idx + 1] = pos
        flat_verts = np.concatenate(loops) if pos > 0 else np.empty((0,), dtype=np.int32)
        cell_offsets = np.asarray((0, n_faces), dtype=np.int64)
        native = _native_codecs.orient_polyhedra_batch(
            coordinates, cell_offsets, face_offsets, flat_verts
        )
        if native is not None:
            _, oriented_flat = native
            if oriented_flat is not None:
                return tuple(
                    oriented_flat[
                        int(face_offsets[fi]) : int(face_offsets[fi + 1])
                    ].copy()
                    for fi in range(n_faces)
                )

    # Build undirected edge -> list of (face_idx, directed_start, directed_end)
    edge_map: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for fi, loop in enumerate(loops):
        k = loop.size
        for pos in range(k):
            u, v = int(loop[pos]), int(loop[(pos + 1) % k])
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append((fi, u, v))
    orient = np.zeros((n_faces,), dtype=np.int8)
    for start_f in range(n_faces):
        if orient[start_f] != 0:
            continue
        orient[start_f] = 1
        queue = [start_f]
        while queue:
            cur = queue.pop()
            cur_loop = loops[cur] if orient[cur] == 1 else loops[cur][::-1]
            k = cur_loop.size
            for pos in range(k):
                u, v = int(cur_loop[pos]), int(cur_loop[(pos + 1) % k])
                key = (u, v) if u < v else (v, u)
                for other, ou, ov in edge_map[key]:
                    if other == cur:
                        continue
                    # Adjacent faces on one closed shell must traverse shared edge oppositely.
                    needed = 1 if (ou == v and ov == u) else -1
                    if orient[other] == 0:
                        orient[other] = needed
                        queue.append(other)
    oriented = [
        loops[fi] if orient[fi] >= 0 else loops[fi][::-1] for fi in range(n_faces)
    ]
    # Compute signed volume relative to vertex centroid; flip all if negative.
    all_verts = np.unique(np.concatenate(oriented))
    origin = np.mean(coordinates[all_verts], axis=0)
    vol6 = 0.0
    for loop in oriented:
        pts = coordinates[loop] - origin
        p0 = pts[0]
        for j in range(1, pts.shape[0] - 1):
            vol6 += float(np.dot(p0, np.cross(pts[j], pts[j + 1])))
    if vol6 < 0.0:
        oriented = [loop[::-1] for loop in oriented]
    return tuple(oriented)


def _facet_lookup(mesh: CellMesh) -> dict[tuple[int, ...], int]:
    """Map canonical sorted corner-vertex tuple -> Phydrax facet entity ID (dim d-1)."""
    dim = mesh.topological_dimension
    facet_ids = np.asarray(mesh.entity_set(dim - 1).entity_ids, dtype=np.int64)
    conn = mesh.connectivity
    lookup: dict[tuple[int, ...], int] = {}
    if isinstance(conn, IntervalConnectivity):
        for row in range(facet_ids.size):
            lookup[(row,)] = int(facet_ids[row])
        return lookup
    if isinstance(conn, PolygonalConnectivity):
        edges = np.asarray(conn.edges, dtype=np.int32)
        for row in range(edges.shape[0]):
            lookup[tuple(sorted(int(v) for v in edges[row]))] = int(facet_ids[row])
        return lookup
    if isinstance(conn, (TetrahedralConnectivity, HexahedralConnectivity)):
        faces = np.asarray(conn.faces, dtype=np.int32)
        for row in range(faces.shape[0]):
            lookup[tuple(sorted(int(v) for v in faces[row]))] = int(facet_ids[row])
        return lookup
    if isinstance(conn, PolyhedralConnectivity):
        offsets = np.asarray(conn.face_vertex_offsets, dtype=np.int64)
        values = np.asarray(conn.face_vertex_values, dtype=np.int32)
        for row in range(conn.face_count):
            verts = values[int(offsets[row]) : int(offsets[row + 1])]
            lookup[tuple(sorted(int(v) for v in verts))] = int(facet_ids[row])
        return lookup
    if isinstance(conn, SimplicialConnectivity):
        entities = np.asarray(conn.entities[dim - 1], dtype=np.int32)
        for row in range(entities.shape[0]):
            lookup[tuple(sorted(int(v) for v in entities[row]))] = int(facet_ids[row])
        return lookup
    raise TypeError(f"Unsupported CellMesh connectivity {type(conn).__name__}.")


def _mesh_facet_csr(mesh: CellMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract mesh facets (dim d-1) as ``(offsets_i64, vertices_i32, facet_ids_i64)``."""
    dim = mesh.topological_dimension
    facet_ids = np.ascontiguousarray(mesh.entity_set(dim - 1).entity_ids, dtype=np.int64)
    conn = mesh.connectivity
    if isinstance(conn, IntervalConnectivity):
        n = facet_ids.size
        offsets = np.arange(n + 1, dtype=np.int64)
        verts = np.arange(n, dtype=np.int32)
        return offsets, verts, facet_ids
    if isinstance(conn, PolygonalConnectivity):
        edges = np.ascontiguousarray(conn.edges, dtype=np.int32)
        n, w = edges.shape
        offsets = np.arange(0, (n + 1) * w, w, dtype=np.int64)
        return offsets, edges.reshape((-1,)), facet_ids
    if isinstance(conn, (TetrahedralConnectivity, HexahedralConnectivity)):
        faces = np.ascontiguousarray(conn.faces, dtype=np.int32)
        n, w = faces.shape
        offsets = np.arange(0, (n + 1) * w, w, dtype=np.int64)
        return offsets, faces.reshape((-1,)), facet_ids
    if isinstance(conn, PolyhedralConnectivity):
        offsets = np.ascontiguousarray(conn.face_vertex_offsets, dtype=np.int64)
        verts = np.ascontiguousarray(conn.face_vertex_values, dtype=np.int32)
        return offsets, verts, facet_ids
    if isinstance(conn, SimplicialConnectivity):
        entities = np.ascontiguousarray(conn.entities[dim - 1], dtype=np.int32)
        n, w = entities.shape
        offsets = np.arange(0, (n + 1) * w, w, dtype=np.int64)
        return offsets, entities.reshape((-1,)), facet_ids
    raise TypeError(f"Unsupported CellMesh connectivity {type(conn).__name__}.")


def _match_mesh_facets(
    mesh: CellMesh,
    query_offsets: np.ndarray,
    query_vertices: np.ndarray,
    *,
    mode: int = 0,
    not_found_id: int = -1,
) -> np.ndarray:
    """Match CSR query facets against ``mesh`` facets via native flat-hash or Python fallback."""
    h_off, h_verts, h_ids = _mesh_facet_csr(mesh)
    native = _native_codecs.facet_lookup_match(
        mode,
        h_off,
        h_verts,
        h_ids,
        query_offsets,
        query_vertices,
        not_found_id=not_found_id,
    )
    if native is not None:
        return native[0]
    lookup = _facet_lookup(mesh)
    q_count = query_offsets.shape[0] - 1
    out = np.full((q_count,), not_found_id, dtype=np.int64)
    q_verts_list = query_vertices.tolist()
    q_off_list = query_offsets.tolist()
    for i in range(q_count):
        key = tuple(
            sorted(int(v) for v in q_verts_list[q_off_list[i] : q_off_list[i + 1]])
        )
        found = lookup.get(key)
        if found is not None:
            out[i] = found
    return out


def _resolve_exodus_descriptor(raw_type: str, width: int) -> _ExodusElementDescriptor:
    key = _EXODUS_ALIASES.get(raw_type.upper(), raw_type.upper())
    if key in _EXODUS_ELEMENTS:
        desc = _EXODUS_ELEMENTS[key]
        if desc.node_count != width:
            raise ResourceReadError(
                "malformed",
                f"Exodus element {raw_type!r} expects {desc.node_count} nodes, got {width}.",
            )
        return desc
    raise ResourceReadError(
        "malformed", f"Unsupported Exodus II element type {raw_type!r} (width={width})."
    )


# ---------------------------------------------------------------------------
# Report & Scope Helpers
# ---------------------------------------------------------------------------


def _loss(
    path: str,
    direction: _AdapterDirection,
    rationale: str,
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
    policy: ExodusInteropPolicy,
    *,
    preserved: Sequence[str] = (),
    qualifiers: Mapping[str, str] | Sequence[tuple[str, str]] = (),
) -> AdapterReport:
    changing = tuple(item for item in losses if item.changes_interpretation)
    if changing and not policy.allow_lossy:
        raise AdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Exodus interchange requires allow_lossy=True for: "
            + ", ".join(item.path for item in changing)
            + ".",
        )
    waivers = tuple(
        AdapterWaiver(item, "Explicit ExodusInteropPolicy.allow_lossy")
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
        losses=tuple(losses),
        waivers=waivers,
        source_profile=AdapterFormatProfile(
            source_format, qualifiers=qualifiers if source_format == "exodus-ii" else ()
        ),
        target_profile=AdapterFormatProfile(
            target_format, qualifiers=qualifiers if target_format == "exodus-ii" else ()
        ),
        capabilities=(
            AdapterCapability("cell_connectivity"),
            AdapterCapability("high_order_geometry"),
            AdapterCapability("polyhedral_connectivity"),
            AdapterCapability("nodesets"),
            AdapterCapability("sidesets"),
            AdapterCapability("transient_variables"),
        ),
    )


def _mesh_scope(mesh: CellMesh, dimension: int, ids: np.ndarray) -> MeshingScope:
    entity_set = mesh.entity_set(dimension)
    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind.MESH,
        dimension,
        entity_set.entity_set_id,
        np.unique(np.asarray(ids, dtype=np.int64)),
    )


# ---------------------------------------------------------------------------
# High-Level Reader
# ---------------------------------------------------------------------------


type _BlockMetaEntry = tuple[
    str, int, int, np.ndarray | None, list[tuple[np.ndarray, ...]] | None
]


def _build_standard_exodus_mesh(
    coords: np.ndarray,
    std_specs: Sequence[tuple[_RawBlock, _ExodusElementDescriptor]],
    top_dim: int,
    corner_nodes: np.ndarray,
    point_to_vertex: np.ndarray,
) -> tuple[CellMesh, CellGeometrySpec, dict[int, _BlockMetaEntry]]:
    elem_offset = 0
    block_meta: dict[int, _BlockMetaEntry] = {}
    cell_blocks: list[CellBlock] = []
    elements: dict[str, CellGeometryElement] = {}
    routes: dict[str, np.ndarray] = {}
    for blk, desc in std_specs:
        conn = blk.connectivity
        if conn is None:
            raise ResourceReadError("malformed", "Missing connectivity.")
        count = conn.shape[0]
        gids = np.arange(elem_offset, elem_offset + count, dtype=np.int64)
        corners = point_to_vertex[conn[:, : desc.corner_count]]
        cell_blocks.append(CellBlock(blk.name, desc.cell_kind, corners, global_ids=gids))
        elem_spec = _geometry_element(
            desc.cell_kind, desc.order, serendipity=desc.serendipity
        )
        src_ref = _exodus_reference_nodes(desc.canonical_name)
        perm = _node_permutation(
            src_ref, np.asarray(elem_spec.reference_nodes, dtype=np.float64)
        )
        elements[blk.name] = elem_spec
        routes[blk.name] = conn[:, perm].astype(np.int32)
        block_meta[blk.index] = (desc.cell_kind, elem_offset, count, corners, None)
        elem_offset += count
    if top_dim == 2:
        cell_blocks.sort(key=lambda b: b.arity)
    mesh = CellMesh(
        coords[corner_nodes], tuple(cell_blocks), vertex_global_ids=corner_nodes
    )
    return mesh, CellGeometrySpec(elements, routes, coords), block_meta


def _build_polyhedral_exodus_mesh(
    raw: _RawExodusData, has_std: bool
) -> tuple[CellMesh, CellGeometrySpec, dict[int, _BlockMetaEntry]]:
    coords = raw.coordinates
    if coords.shape[1] < 3:
        raise ResourceReadError("malformed", "NFACED polyhedra require 3D coordinates.")
    if not raw.face_nodes:
        raise ResourceReadError(
            "malformed", "NFACED blocks require a face block (facconn1/faccnt1)."
        )
    poly_by_block: dict[str, list[tuple[np.ndarray, ...]]] = {}
    poly_gids: dict[str, np.ndarray] = {}
    std_blocks: list[CellBlock] = []
    block_meta: dict[int, _BlockMetaEntry] = {}
    elem_offset = 0
    for blk in raw.blocks:
        if blk.elem_type == "NFACED":
            cells_loops = _decode_nfaced_block_loops(blk, raw.face_nodes, coords)
            count = len(cells_loops)
            gids = np.arange(elem_offset, elem_offset + count, dtype=np.int64)
            poly_by_block[blk.name] = cells_loops
            poly_gids[blk.name] = gids
            block_meta[blk.index] = ("polyhedron", elem_offset, count, None, cells_loops)
            elem_offset += count
        else:
            if blk.connectivity is None:
                raise ResourceReadError("malformed", "Missing connectivity.")
            desc = _resolve_exodus_descriptor(blk.elem_type, blk.connectivity.shape[1])
            count = blk.connectivity.shape[0]
            gids = np.arange(elem_offset, elem_offset + count, dtype=np.int64)
            corners = blk.connectivity[:, : desc.corner_count]
            std_blocks.append(
                CellBlock(blk.name, desc.cell_kind, corners, global_ids=gids)
            )
            block_meta[blk.index] = (desc.cell_kind, elem_offset, count, corners, None)
            elem_offset += count
    if not has_std and len(poly_by_block) == 1:
        only_name, only_cells = next(iter(poly_by_block.items()))
        mesh = CellMesh.from_polyhedra(
            coords, only_cells, block_name=only_name, cell_global_ids=poly_gids[only_name]
        )
    else:
        mesh = CellMesh.from_mixed_3d(
            coords,
            tuple(std_blocks),
            polyhedra=poly_by_block,
            polyhedral_cell_global_ids=poly_gids,
        )
    return mesh, CellGeometrySpec.affine(mesh), block_meta


def _decode_nfaced_block_loops(
    blk: _RawBlock, face_nodes: Sequence[np.ndarray], coords: np.ndarray
) -> list[tuple[np.ndarray, ...]]:
    if blk.face_counts is None or blk.face_indices is None:
        raise ResourceReadError("malformed", "NFACED block missing face tables.")
    counts = blk.face_counts.tolist()
    n_cells = len(counts)
    if n_cells == 0:
        return []
    n_global_faces = len(face_nodes)
    if np.any(blk.face_indices < 0) or np.any(blk.face_indices >= n_global_faces):
        raise ResourceReadError(
            "malformed", "NFACED element references out-of-range face index."
        )
    if coords.ndim == 2 and coords.shape[1] == 3 and _native_codecs.mesh_io_available():
        cell_face_offsets = np.empty((n_cells + 1,), dtype=np.int64)
        cell_face_offsets[0] = 0
        np.cumsum(blk.face_counts, out=cell_face_offsets[1:])
        total_faces = int(cell_face_offsets[-1])
        used_fids = blk.face_indices[:total_faces].tolist()
        face_loops_flat = [np.asarray(face_nodes[fi], dtype=np.int32) for fi in used_fids]
        face_vert_offsets = np.empty((total_faces + 1,), dtype=np.int64)
        face_vert_offsets[0] = 0
        pos = 0
        for idx, lp in enumerate(face_loops_flat):
            pos += lp.size
            face_vert_offsets[idx + 1] = pos
        flat_verts = (
            np.concatenate(face_loops_flat) if pos > 0 else np.empty((0,), dtype=np.int32)
        )
        native = _native_codecs.orient_polyhedra_batch(
            coords, cell_face_offsets, face_vert_offsets, flat_verts
        )
        if native is not None and native[1] is not None:
            oriented_flat = native[1]
            fvo = face_vert_offsets.tolist()
            cfo = cell_face_offsets.tolist()
            return [
                tuple(
                    oriented_flat[fvo[fi] : fvo[fi + 1]].copy()
                    for fi in range(cfo[ci], cfo[ci + 1])
                )
                for ci in range(n_cells)
            ]

    cells_loops: list[tuple[np.ndarray, ...]] = []
    cursor = 0
    for fc in counts:
        fids = blk.face_indices[cursor : cursor + fc]
        cursor += fc
        loops = [face_nodes[int(fi)] for fi in fids.tolist()]
        cells_loops.append(_orient_polyhedron_faces(loops, coords))
    return cells_loops


def _build_mesh_from_raw(
    raw: _RawExodusData,
) -> tuple[CellMesh, CellGeometrySpec, np.ndarray, dict[int, _BlockMetaEntry]]:
    """Construct CellMesh, CellGeometrySpec, corner map, and per-block global element map."""
    coords = raw.coordinates
    n_points = coords.shape[0]
    has_poly = any(b.elem_type == "NFACED" for b in raw.blocks)
    has_std = any(b.elem_type != "NFACED" for b in raw.blocks)
    std_specs: list[tuple[_RawBlock, _ExodusElementDescriptor]] = []
    dims: set[int] = set()
    for blk in raw.blocks:
        if blk.elem_type == "NFACED":
            dims.add(3)
            continue
        if blk.connectivity is None:
            raise ResourceReadError(
                "malformed", f"Block {blk.name!r} missing connectivity."
            )
        desc = _resolve_exodus_descriptor(blk.elem_type, blk.connectivity.shape[1])
        if np.any(blk.connectivity < 0) or np.any(blk.connectivity >= n_points):
            raise ResourceReadError(
                "malformed", f"Block {blk.name!r} indexes out-of-range nodes."
            )
        dims.add(desc.dimension)
        std_specs.append((blk, desc))
    if len(dims) != 1:
        raise ResourceReadError(
            "malformed", "Exodus mesh blocks must share one topological dimension."
        )
    top_dim = dims.pop()
    is_high_order = any(desc.order > 1 for _, desc in std_specs)
    if has_poly and is_high_order:
        raise ResourceReadError(
            "malformed", "Mixed NFACED and high-order blocks are not supported together."
        )
    if coords.shape[1] < top_dim:
        raise ResourceReadError(
            "malformed", "Exodus coordinate dimension is smaller than cell dimension."
        )
    corner_nodes = (
        np.unique(
            np.concatenate(
                [
                    blk.connectivity[:, : desc.corner_count].reshape((-1,))
                    for blk, desc in std_specs
                    if blk.connectivity is not None
                ]
            )
        )
        if is_high_order
        else np.arange(n_points, dtype=np.int64)
    )
    if has_poly:
        mesh, geometry, block_meta = _build_polyhedral_exodus_mesh(raw, has_std)
        return mesh, geometry, corner_nodes, block_meta
    point_to_vertex = np.full((n_points,), -1, dtype=np.int64)
    point_to_vertex[corner_nodes] = np.arange(corner_nodes.size, dtype=np.int64)
    mesh, geometry, block_meta = _build_standard_exodus_mesh(
        coords, std_specs, top_dim, corner_nodes, point_to_vertex
    )
    return mesh, geometry, corner_nodes, block_meta


def _extract_imported_nodesets(
    raw: _RawExodusData,
    mesh: CellMesh,
    corner_nodes: np.ndarray,
    losses: list[AdapterLoss],
) -> tuple[tuple[ExodusNodeSet, ...], tuple[MeshLabel, ...]]:
    corner_set = set(corner_nodes.tolist())
    n_points = raw.coordinates.shape[0]
    nodesets_list: list[ExodusNodeSet] = []
    labels_list: list[MeshLabel] = []
    for sid, name, node_idx, df in raw.nodesets:
        if node_idx.size == 0 or np.any(node_idx < 0) or np.any(node_idx >= n_points):
            raise ResourceReadError(
                "malformed", f"Exodus nodeset {name!r} has out-of-range node indices."
            )
        nodesets_list.append(ExodusNodeSet(sid, name, node_idx, distribution_factors=df))
        vertex_hits = np.asarray(
            [int(n) for n in np.unique(node_idx).tolist() if int(n) in corner_set],
            dtype=np.int64,
        )
        if vertex_hits.size < np.unique(node_idx).size:
            losses.append(
                _loss(
                    f"nodeset.{name}.nonvertex_nodes",
                    "import",
                    "Non-vertex high-order nodes remain in ExodusNodeSet but are omitted from vertex MeshLabel.",
                    changes_interpretation=False,
                )
            )
        if vertex_hits.size > 0:
            labels_list.append(MeshLabel(name, _mesh_scope(mesh, 0, vertex_hits)))
    return tuple(nodesets_list), validate_mesh_labels(tuple(labels_list))


def _resolve_sideset_facet(
    name: str,
    kind: str,
    data: np.ndarray | tuple[np.ndarray, ...],
    side_1b: int,
    facet_map: Mapping[tuple[int, ...], int],
) -> int:
    if kind == "polyhedron":
        if not isinstance(data, tuple) or not (1 <= side_1b <= len(data)):
            raise ResourceReadError(
                "malformed", f"Exodus sideset {name!r} side index out of range."
            )
        fverts = tuple(sorted(int(v) for v in data[side_1b - 1].tolist()))
    else:
        sides_table = _EXODUS_LOCAL_SIDES[kind]
        if not isinstance(data, np.ndarray) or not (1 <= side_1b <= len(sides_table)):
            raise ResourceReadError(
                "malformed", f"Exodus sideset {name!r} side index out of range."
            )
        fverts = tuple(sorted(int(data[loc]) for loc in sides_table[side_1b - 1]))
    fid = facet_map.get(fverts)
    if fid is None:
        raise ResourceReadError(
            "malformed",
            f"Exodus sideset {name!r} references a facet absent from mesh topology.",
        )
    return fid


def _extract_imported_sidesets(
    raw: _RawExodusData,
    mesh: CellMesh,
    block_meta: Mapping[int, _BlockMetaEntry],
) -> tuple[tuple[ExodusSideSet, ...], tuple[MeshPatch, ...]]:
    dim = mesh.topological_dimension
    elem_records: list[tuple[str, np.ndarray | tuple[np.ndarray, ...]]] = []
    for blk in raw.blocks:
        kind, _, count, corners, poly_loops = block_meta[blk.index]
        if poly_loops is not None:
            elem_records.extend((kind, loops) for loops in poly_loops)
        elif corners is not None:
            elem_records.extend((kind, corners[row]) for row in range(count))
    use_native = _native_codecs.mesh_io_available("phx_mc_facet_lookup_match")
    facet_map: Mapping[tuple[int, ...], int] | None = (
        None if use_native else _facet_lookup(mesh)
    )
    sidesets_list: list[ExodusSideSet] = []
    patches_list: list[MeshPatch] = []
    for sid, name, elem_idx, side_idx, df in raw.sidesets:
        if (
            elem_idx.size == 0
            or elem_idx.size != side_idx.size
            or np.any(elem_idx < 0)
            or np.any(elem_idx >= len(elem_records))
        ):
            raise ResourceReadError(
                "malformed", f"Exodus sideset {name!r} has invalid element/side indices."
            )
        sidesets_list.append(
            ExodusSideSet(sid, name, elem_idx, side_idx, distribution_factors=df)
        )
        if use_native:
            q_off_list = [0]
            q_vert_list: list[int] = []
            for e_i, s_i in zip(elem_idx.tolist(), side_idx.tolist(), strict=True):
                kind, data = elem_records[e_i]
                if kind == "polyhedron":
                    if not isinstance(data, tuple) or not (1 <= s_i <= len(data)):
                        raise ResourceReadError(
                            "malformed",
                            f"Exodus sideset {name!r} side index out of range.",
                        )
                    q_vert_list.extend(int(v) for v in data[s_i - 1].tolist())
                else:
                    sides_table = _EXODUS_LOCAL_SIDES[kind]
                    if not isinstance(data, np.ndarray) or not (
                        1 <= s_i <= len(sides_table)
                    ):
                        raise ResourceReadError(
                            "malformed",
                            f"Exodus sideset {name!r} side index out of range.",
                        )
                    q_vert_list.extend(int(data[loc]) for loc in sides_table[s_i - 1])
                q_off_list.append(len(q_vert_list))
            matched_arr = _match_mesh_facets(
                mesh,
                np.asarray(q_off_list, dtype=np.int64),
                np.asarray(q_vert_list, dtype=np.int32),
                mode=0,
                not_found_id=-1,
            )
            if np.any(matched_arr < 0):
                raise ResourceReadError(
                    "malformed",
                    f"Exodus sideset {name!r} references a facet absent from mesh topology.",
                )
        else:
            if facet_map is None:
                facet_map = _facet_lookup(mesh)
            matched_arr = np.asarray(
                [
                    _resolve_sideset_facet(
                        name, elem_records[e_i][0], elem_records[e_i][1], s_i, facet_map
                    )
                    for e_i, s_i in zip(elem_idx.tolist(), side_idx.tolist(), strict=True)
                ],
                dtype=np.int64,
            )
        patches_list.append(MeshPatch(name, _mesh_scope(mesh, dim - 1, matched_arr)))
    return tuple(sidesets_list), tuple(patches_list)


def _extract_imported_time_steps(
    raw: _RawExodusData, block_meta: Mapping[int, _BlockMetaEntry]
) -> tuple[ExodusTimeStep, ...]:
    n_points = raw.coordinates.shape[0]
    block_name_by_idx = {blk.index: blk.name for blk in raw.blocks}
    n_steps = raw.times.size
    steps_list: list[ExodusTimeStep] = []
    for step_idx in range(n_steps):
        nod_step: dict[str, np.ndarray] = {}
        for vname, arr in raw.nodal_vars.items():
            if arr.ndim != 2 or arr.shape != (n_steps, n_points):
                raise ResourceReadError(
                    "malformed",
                    f"Nodal variable {vname!r} has invalid shape {arr.shape}.",
                )
            nod_step[vname] = arr[step_idx]
        elem_step: dict[str, dict[str, np.ndarray]] = {}
        for (vname, bidx), arr in raw.elem_vars.items():
            if bidx not in block_meta:
                continue
            _, _, count, _, _ = block_meta[bidx]
            if arr.ndim != 2 or arr.shape != (n_steps, count):
                raise ResourceReadError(
                    "malformed",
                    f"Element variable {vname!r} on block {bidx} has invalid shape {arr.shape}.",
                )
            elem_step.setdefault(vname, {})[block_name_by_idx[bidx]] = arr[step_idx]
        glo_step = _extract_global_step(raw, step_idx, n_steps)
        steps_list.append(
            ExodusTimeStep(
                float(raw.times[step_idx]),
                nodal_variables=nod_step,
                element_variables=elem_step,
                global_variables=glo_step,
            )
        )
    return tuple(steps_list)


def _extract_global_step(
    raw: _RawExodusData, step_idx: int, n_steps: int
) -> dict[str, float]:
    if raw.global_vars is None or not raw.global_vars.size:
        return {}
    garr = raw.global_vars[:, None] if raw.global_vars.ndim == 1 else raw.global_vars
    if garr.shape[0] != n_steps:
        raise ResourceReadError(
            "malformed", "Global variable array does not match time_whole."
        )
    return {
        (
            raw.global_var_names[gi]
            if gi < len(raw.global_var_names) and raw.global_var_names[gi]
            else f"glo_var_{gi + 1}"
        ): float(garr[step_idx, gi])
        for gi in range(garr.shape[1])
    }


def _extract_latest_attributes(
    raw: _RawExodusData,
    mesh: CellMesh,
    corner_nodes: np.ndarray,
    block_meta: Mapping[int, _BlockMetaEntry],
    steps: tuple[ExodusTimeStep, ...],
) -> tuple[MeshAttribute, ...]:
    if not steps:
        return ()
    dim = mesh.topological_dimension
    latest = steps[-1]
    attrs: list[MeshAttribute] = [
        MeshAttribute(
            vname,
            MeshAttributeRole.USER,
            _mesh_scope(mesh, 0, corner_nodes),
            np.asarray(arr, dtype=np.float64)[corner_nodes],
        )
        for vname, arr in latest.nodal_variables
    ]
    for vname, per_block in latest.element_variables:
        bdict = dict(per_block)
        id_parts: list[np.ndarray] = []
        val_parts: list[np.ndarray] = []
        for blk in raw.blocks:
            if blk.name in bdict:
                _, start, count, _, _ = block_meta[blk.index]
                id_parts.append(np.arange(start, start + count, dtype=np.int64))
                val_parts.append(np.asarray(bdict[blk.name], dtype=np.float64))
        if id_parts:
            ids_all = np.concatenate(id_parts)
            vals_all = np.concatenate(val_parts)
            order = np.argsort(ids_all, kind="stable")
            attrs.append(
                MeshAttribute(
                    vname,
                    MeshAttributeRole.USER,
                    _mesh_scope(mesh, dim, ids_all[order]),
                    vals_all[order],
                )
            )
    return tuple(attrs)


def _extract_organization_and_steps(
    raw: _RawExodusData,
    mesh: CellMesh,
    corner_nodes: np.ndarray,
    block_meta: Mapping[int, _BlockMetaEntry],
    losses: list[AdapterLoss],
) -> tuple[
    tuple[MeshZone, ...],
    tuple[MeshLabel, ...],
    tuple[MeshPatch, ...],
    tuple[ExodusNodeSet, ...],
    tuple[ExodusSideSet, ...],
    tuple[ExodusTimeStep, ...],
    tuple[MeshAttribute, ...],
]:
    dim = mesh.topological_dimension
    zones = validate_mesh_zones(
        tuple(
            MeshZone(
                blk.name,
                MeshZoneRole.REGION,
                _mesh_scope(
                    mesh,
                    dim,
                    np.arange(
                        block_meta[blk.index][1],
                        block_meta[blk.index][1] + block_meta[blk.index][2],
                        dtype=np.int64,
                    ),
                ),
            )
            for blk in raw.blocks
        )
    )
    nodesets, labels = _extract_imported_nodesets(raw, mesh, corner_nodes, losses)
    sidesets, patches = _extract_imported_sidesets(raw, mesh, block_meta)
    time_steps = _extract_imported_time_steps(raw, block_meta)
    attributes = _extract_latest_attributes(
        raw, mesh, corner_nodes, block_meta, time_steps
    )
    return zones, labels, patches, nodesets, sidesets, time_steps, attributes


def read_exodus(
    path: str | os.PathLike[str],
    policy: ExodusInteropPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
) -> ExodusImportResult:
    """Read a NetCDF-4/HDF5 or Classic NetCDF-3 Exodus II mesh file natively."""
    if not isinstance(policy, ExodusInteropPolicy):
        raise TypeError("policy must be ExodusInteropPolicy.")
    source = Path(os.fspath(path)).expanduser().absolute()
    open_target: str | os.PathLike[str] = source.name if trusted_root is None else path
    open_root: str | os.PathLike[str] = (
        source.parent if trusted_root is None else trusted_root
    )
    res_limits = ResourceLimits(
        policy.maximum_file_bytes,
        64,
        policy.maximum_cells + policy.maximum_vertices,
        policy.maximum_cells,
        1024,
    )
    with open_bounded_resource(
        open_target, trusted_root=open_root, limits=res_limits
    ) as resource:
        flavor = _detect_flavor(resource.stream)
        source_id = content_source_identity(
            f"exodus-{flavor}", resource.manifest.content_sha256
        )
        match flavor:
            case "netcdf4":
                raw = _read_raw_netcdf4(resource, policy)
            case "netcdf3":
                raw = _read_raw_netcdf3(resource, policy)
            case _:
                assert_never(flavor)
    losses: list[AdapterLoss] = []
    mesh, geometry, corner_nodes, block_meta = _build_mesh_from_raw(raw)
    (
        zones,
        labels,
        patches,
        nodesets,
        sidesets,
        time_steps,
        attributes,
    ) = _extract_organization_and_steps(raw, mesh, corner_nodes, block_meta, losses)
    preserved = [
        "coordinates",
        "element_blocks",
        *(a.name for a in attributes),
    ]
    report = _build_report(
        "exodus-ii",
        "phydrax-cell-mesh",
        source_id,
        mesh.mesh_id,
        losses,
        policy,
        preserved=preserved,
        qualifiers={"flavor": flavor},
    )
    return ExodusImportResult(
        mesh,
        geometry,
        attributes,
        zones,
        labels,
        patches,
        nodesets,
        sidesets,
        time_steps,
        raw.title,
        flavor,
        report,
    )


# ---------------------------------------------------------------------------
# High-Level Writer (NetCDF-4 & NetCDF-3)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _PreparedExodusExport:
    title: str
    coordinates: np.ndarray
    blocks: list[_RawBlock]
    face_nodes: list[np.ndarray]
    nodesets: list[tuple[int, str, np.ndarray, np.ndarray | None]]
    sidesets: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray | None]]
    times: np.ndarray
    nodal_var_names: list[str]
    nodal_vars: dict[str, np.ndarray]
    elem_var_names: list[str]
    elem_vars: dict[tuple[str, int], np.ndarray]
    global_var_names: list[str]
    global_vars: np.ndarray | None


def _prepare_polyhedral_export_blocks(
    mesh: CellMesh,
    points: np.ndarray,
) -> tuple[
    np.ndarray,
    list[_RawBlock],
    list[np.ndarray],
    dict[int, tuple[int, int]],
    dict[int, tuple[int, int]],
    dict[str, tuple[int, int, int]],
    dict[int, int],
]:
    conn = mesh.connectivity
    if not isinstance(conn, PolyhedralConnectivity):
        raise TypeError("Polyhedral export requires PolyhedralConnectivity.")
    f_off = np.asarray(conn.face_vertex_offsets, dtype=np.int64)
    f_val = np.asarray(conn.face_vertex_values, dtype=np.int32)
    face_nodes = [
        f_val[int(f_off[fi]) : int(f_off[fi + 1])] for fi in range(conn.face_count)
    ]
    cf_off = np.asarray(conn.cell_face_offsets, dtype=np.int64)
    cf_val = np.asarray(conn.cell_face_values, dtype=np.int32)
    c_gids = np.asarray(conn.cell_global_ids, dtype=np.int64)
    f_gids = np.asarray(conn.face_global_ids, dtype=np.int64)
    cell_row_by_gid = {int(gid): row for row, gid in enumerate(c_gids.tolist())}
    vertex_gid_to_point = {
        int(gid): vi
        for vi, gid in enumerate(
            np.asarray(mesh.vertex_global_ids, dtype=np.int64).tolist()
        )
    }
    blocks: list[_RawBlock] = []
    cell_gid_to_elem: dict[int, tuple[int, int]] = {}
    facet_id_to_side: dict[int, tuple[int, int]] = {}
    block_lookup: dict[str, tuple[int, int, int]] = {}
    elem_offset = 0
    for bidx, block in enumerate(mesh.blocks, start=1):
        b_gids = np.asarray(block.global_ids, dtype=np.int64)
        if isinstance(block, PolyhedralBlock) or block.cell_kind == "polyhedron":
            counts: list[int] = []
            flat_faces: list[int] = []
            for local_i, gid in enumerate(b_gids.tolist()):
                crow = cell_row_by_gid[gid]
                fslice = cf_val[int(cf_off[crow]) : int(cf_off[crow + 1])]
                counts.append(fslice.size)
                flat_faces.extend(int(f) for f in fslice.tolist())
                ge = elem_offset + local_i
                cell_gid_to_elem[gid] = (ge, bidx)
                for side_1b, fi in enumerate(fslice.tolist(), start=1):
                    facet_id_to_side.setdefault(int(f_gids[fi]), (ge, side_1b))
            blocks.append(
                _RawBlock(
                    bidx,
                    bidx,
                    block.name,
                    "NFACED",
                    None,
                    np.asarray(counts, dtype=np.int64),
                    np.asarray(flat_faces, dtype=np.int64),
                )
            )
        else:
            family = _QUALIFIED_FAMILY.get(block.cell_kind, block.cell_kind)
            etype = _REVERSE_EXODUS_ELEMENT[(family, 1, False)]
            verts = np.asarray(block.vertices, dtype=np.int64)
            blocks.append(_RawBlock(bidx, bidx, block.name, etype, verts, None, None))
            for local_i, gid in enumerate(b_gids.tolist()):
                cell_gid_to_elem[gid] = (elem_offset + local_i, bidx)
        block_lookup[block.name] = (bidx, elem_offset, block.cell_count)
        elem_offset += block.cell_count
    return (
        points,
        blocks,
        face_nodes,
        cell_gid_to_elem,
        facet_id_to_side,
        block_lookup,
        vertex_gid_to_point,
    )


def _prepare_export_blocks(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    losses: list[AdapterLoss],
) -> tuple[
    np.ndarray,
    list[_RawBlock],
    list[np.ndarray],
    dict[int, tuple[int, int]],
    dict[int, tuple[int, int]],
    dict[str, tuple[int, int, int]],
    dict[int, int],
]:
    """Build Exodus blocks, polyhedral face tables, and entity-to-Exodus index maps."""
    elements, routes, geom_coords = geometry.resolve(mesh)
    points = np.asarray(geom_coords, dtype=np.float64)
    if points.shape[1] > 3:
        raise ValueError("Exodus II supports at most 3 coordinate dimensions.")
    if any(
        isinstance(b, PolyhedralBlock) or b.cell_kind == "polyhedron" for b in mesh.blocks
    ):
        return _prepare_polyhedral_export_blocks(mesh, points)

    facet_map = _facet_lookup(mesh)
    v_gids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    blocks: list[_RawBlock] = []
    cell_gid_to_elem: dict[int, tuple[int, int]] = {}
    facet_id_to_side: dict[int, tuple[int, int]] = {}
    block_lookup: dict[str, tuple[int, int, int]] = {}
    vertex_gid_to_point: dict[int, int] = {}
    elem_offset = 0
    for bidx, (block, elem, route) in enumerate(
        zip(mesh.blocks, elements, routes, strict=True), start=1
    ):
        if not isinstance(elem, FiniteElementSpec):
            raise TypeError(
                f"Block {block.name!r} geometry requires FiniteElementSpec for Exodus export."
            )
        family = _QUALIFIED_FAMILY.get(block.cell_kind, block.cell_kind)
        key = (family, elem.degree, _is_serendipity_element(elem))
        if key not in _REVERSE_EXODUS_ELEMENT:
            raise ValueError(
                f"Exodus II export does not support cell kind/order {key!r}."
            )
        etype = _REVERSE_EXODUS_ELEMENT[key]
        perm = _node_permutation(
            np.asarray(elem.reference_nodes, dtype=np.float64),
            _exodus_reference_nodes(etype),
        )
        exo_conn = np.asarray(route, dtype=np.int64)[:, perm]
        blocks.append(_RawBlock(bidx, bidx, block.name, etype, exo_conn, None, None))
        _record_standard_block_maps(
            block,
            bidx,
            elem_offset,
            family,
            exo_conn,
            v_gids,
            facet_map,
            cell_gid_to_elem,
            facet_id_to_side,
            vertex_gid_to_point,
        )
        block_lookup[block.name] = (bidx, elem_offset, block.cell_count)
        elem_offset += block.cell_count
    if len(vertex_gid_to_point) < v_gids.size and points.shape[0] == v_gids.size:
        for vi, gid in enumerate(v_gids.tolist()):
            vertex_gid_to_point.setdefault(gid, vi)
    if mesh.periodic_topology is not None:
        losses.append(
            _loss(
                "periodic_topology",
                "export",
                "Exodus II does not represent Phydrax periodic quotient topology.",
            )
        )
    return (
        points,
        blocks,
        [],
        cell_gid_to_elem,
        facet_id_to_side,
        block_lookup,
        vertex_gid_to_point,
    )


def _record_standard_block_maps(
    block: CellBlock | PolyhedralBlock,
    bidx: int,
    elem_offset: int,
    family: str,
    exo_conn: np.ndarray,
    v_gids: np.ndarray,
    facet_map: Mapping[tuple[int, ...], int],
    cell_gid_to_elem: dict[int, tuple[int, int]],
    facet_id_to_side: dict[int, tuple[int, int]],
    vertex_gid_to_point: dict[int, int],
) -> None:
    b_gids = np.asarray(block.global_ids, dtype=np.int64)
    b_verts = np.asarray(block.vertices, dtype=np.int32)
    sides_table = _EXODUS_LOCAL_SIDES[family]
    for local_i, gid in enumerate(b_gids.tolist()):
        ge = elem_offset + local_i
        cell_gid_to_elem[gid] = (ge, bidx)
        for c_pos in range(b_verts.shape[1]):
            vertex_gid_to_point[int(v_gids[int(b_verts[local_i, c_pos])])] = int(
                exo_conn[local_i, c_pos]
            )
        for side_1b, side_verts in enumerate(sides_table, start=1):
            fkey = tuple(sorted(int(b_verts[local_i, loc]) for loc in side_verts))
            fgid = facet_map.get(fkey)
            if fgid is not None:
                facet_id_to_side.setdefault(fgid, (ge, side_1b))


def _collect_export_nodesets(
    nodesets: Sequence[ExodusNodeSet],
    labels: Sequence[MeshLabel],
    vertex_gid_to_point: Mapping[int, int],
    losses: list[AdapterLoss],
) -> list[tuple[int, str, np.ndarray, np.ndarray | None]]:
    out_ns: list[tuple[int, str, np.ndarray, np.ndarray | None]] = []
    used: set[str] = set()
    next_id = 1
    for ns in nodesets:
        if not isinstance(ns, ExodusNodeSet):
            raise TypeError("nodesets must contain ExodusNodeSet values.")
        df = (
            None
            if ns.distribution_factors is None
            else np.asarray(ns.distribution_factors, dtype=np.float64)
        )
        out_ns.append(
            (ns.set_id, ns.name, np.asarray(ns.node_indices, dtype=np.int64), df)
        )
        used.add(ns.name)
        next_id = max(next_id, ns.set_id + 1)
    for lb in labels:
        if not isinstance(lb, MeshLabel):
            raise TypeError("labels must contain MeshLabel values.")
        if lb.name in used:
            continue
        if lb.scope.entity_dimension != 0:
            losses.append(
                _loss(
                    f"label.{lb.name}",
                    "export",
                    "Exodus nodesets only represent dimension-0 vertex labels.",
                )
            )
            continue
        p_idx = np.asarray(
            [
                vertex_gid_to_point[int(gid)]
                for gid in np.asarray(lb.scope.entity_ids, dtype=np.int64).tolist()
            ],
            dtype=np.int64,
        )
        out_ns.append((next_id, lb.name, p_idx, None))
        used.add(lb.name)
        next_id += 1
    return out_ns


def _collect_export_sidesets(
    mesh_dim: int,
    sidesets: Sequence[ExodusSideSet],
    patches: Sequence[MeshPatch],
    facet_id_to_side: Mapping[int, tuple[int, int]],
    losses: list[AdapterLoss],
) -> list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray | None]]:
    out_ss: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray | None]] = []
    used: set[str] = set()
    next_id = 1
    for ss in sidesets:
        if not isinstance(ss, ExodusSideSet):
            raise TypeError("sidesets must contain ExodusSideSet values.")
        df = (
            None
            if ss.distribution_factors is None
            else np.asarray(ss.distribution_factors, dtype=np.float64)
        )
        out_ss.append(
            (
                ss.set_id,
                ss.name,
                np.asarray(ss.element_indices, dtype=np.int64),
                np.asarray(ss.side_indices, dtype=np.int32),
                df,
            )
        )
        used.add(ss.name)
        next_id = max(next_id, ss.set_id + 1)
    for patch in patches:
        if not isinstance(patch, MeshPatch):
            raise TypeError("patches must contain MeshPatch values.")
        if patch.name in used:
            continue
        if patch.scope.entity_dimension != mesh_dim - 1:
            losses.append(
                _loss(
                    f"patch.{patch.name}",
                    "export",
                    "Exodus sidesets represent codimension-1 mesh patches only.",
                )
            )
            continue
        elems_p: list[int] = []
        sides_p: list[int] = []
        for fgid in np.asarray(patch.scope.entity_ids, dtype=np.int64).tolist():
            pair = facet_id_to_side.get(int(fgid))
            if pair is None:
                raise ValueError(
                    f"Patch {patch.name!r} references facet {fgid} not attached to any block."
                )
            elems_p.append(pair[0])
            sides_p.append(pair[1])
        out_ss.append(
            (
                next_id,
                patch.name,
                np.asarray(elems_p, dtype=np.int64),
                np.asarray(sides_p, dtype=np.int32),
                None,
            )
        )
        used.add(patch.name)
        next_id += 1
    return out_ss


def _attributes_to_initial_step(
    mesh_dim: int,
    n_points: int,
    blocks: Sequence[_RawBlock],
    attributes: Sequence[MeshAttribute],
    cell_gid_to_elem: Mapping[int, tuple[int, int]],
    block_lookup: Mapping[str, tuple[int, int, int]],
    vertex_gid_to_point: Mapping[int, int],
    losses: list[AdapterLoss],
) -> list[ExodusTimeStep]:
    nod_init: dict[str, np.ndarray] = {}
    elem_init: dict[str, dict[str, np.ndarray]] = {}
    bname_by_idx = {b.index: b.name for b in blocks}
    for attr in attributes:
        if not isinstance(attr, MeshAttribute):
            raise TypeError("attributes must contain MeshAttribute values.")
        vals = np.asarray(attr.values, dtype=np.float64)
        if vals.ndim != 1:
            losses.append(
                _loss(
                    f"attribute.{attr.name}",
                    "export",
                    "Exodus scalar variables require 1D per-entity attribute arrays.",
                )
            )
            continue
        eids = np.asarray(attr.scope.entity_ids, dtype=np.int64).tolist()
        if attr.scope.entity_dimension == 0 and vals.size == n_points:
            arr = np.zeros((n_points,), dtype=np.float64)
            for gid, v in zip(eids, vals.tolist(), strict=True):
                arr[vertex_gid_to_point[int(gid)]] = v
            nod_init[attr.name] = arr
        elif attr.scope.entity_dimension == mesh_dim:
            per_b = {
                b.name: np.zeros((block_lookup[b.name][2],), dtype=np.float64)
                for b in blocks
            }
            for gid, v in zip(eids, vals.tolist(), strict=True):
                ge, bidx = cell_gid_to_elem[int(gid)]
                bname = bname_by_idx[bidx]
                per_b[bname][ge - block_lookup[bname][1]] = v
            elem_init[attr.name] = per_b
        else:
            losses.append(
                _loss(
                    f"attribute.{attr.name}",
                    "export",
                    "Exodus variables only represent full nodal or cell attributes.",
                )
            )
    if not nod_init and not elem_init:
        return []
    return [ExodusTimeStep(0.0, nodal_variables=nod_init, element_variables=elem_init)]


def _pack_export_variables(
    n_points: int,
    blocks: Sequence[_RawBlock],
    block_lookup: Mapping[str, tuple[int, int, int]],
    steps_seq: Sequence[ExodusTimeStep],
) -> tuple[
    np.ndarray,
    list[str],
    dict[str, np.ndarray],
    list[str],
    dict[tuple[str, int], np.ndarray],
    list[str],
    np.ndarray | None,
]:
    n_steps = len(steps_seq)
    times = np.asarray([st.time for st in steps_seq], dtype=np.float64)
    nod_names = sorted({k for st in steps_seq for k, _ in st.nodal_variables})
    nod_vars: dict[str, np.ndarray] = {}
    for vname in nod_names:
        mat = np.zeros((n_steps, n_points), dtype=np.float64)
        for si, st in enumerate(steps_seq):
            smap = dict(st.nodal_variables)
            if vname not in smap:
                raise ValueError(f"Time step {si} omits nodal variable {vname!r}.")
            row = np.asarray(smap[vname], dtype=np.float64)
            if row.shape != (n_points,):
                raise ValueError(
                    f"Nodal variable {vname!r} length {row.size} != {n_points}."
                )
            mat[si] = row
        nod_vars[vname] = mat

    elem_names = sorted({k for st in steps_seq for k, _ in st.element_variables})
    elem_vars: dict[tuple[str, int], np.ndarray] = {}
    for vname in elem_names:
        for blk in blocks:
            if not any(
                blk.name in dict(dict(st.element_variables).get(vname, ()))
                for st in steps_seq
            ):
                continue
            count = block_lookup[blk.name][2]
            mat = np.zeros((n_steps, count), dtype=np.float64)
            for si, st in enumerate(steps_seq):
                bmap = dict(dict(st.element_variables).get(vname, ()))
                if blk.name not in bmap:
                    raise ValueError(
                        f"Time step {si} omits element variable {vname!r} on block {blk.name!r}."
                    )
                row = np.asarray(bmap[blk.name], dtype=np.float64)
                if row.shape != (count,):
                    raise ValueError(
                        f"Element variable {vname!r} on {blk.name!r} length {row.size} != {count}."
                    )
                mat[si] = row
            elem_vars[(vname, blk.index)] = mat

    glo_names = sorted({k for st in steps_seq for k, _ in st.global_variables})
    glo_vars: np.ndarray | None = None
    if glo_names:
        glo_vars = np.zeros((n_steps, len(glo_names)), dtype=np.float64)
        for si, st in enumerate(steps_seq):
            gmap = dict(st.global_variables)
            for gi, gname in enumerate(glo_names):
                if gname not in gmap:
                    raise ValueError(f"Time step {si} omits global variable {gname!r}.")
                glo_vars[si, gi] = gmap[gname]
    return times, nod_names, nod_vars, elem_names, elem_vars, glo_names, glo_vars


def _prepare_export_sets_and_vars(
    mesh: CellMesh,
    points: np.ndarray,
    blocks: Sequence[_RawBlock],
    attributes: Sequence[MeshAttribute],
    labels: Sequence[MeshLabel],
    patches: Sequence[MeshPatch],
    nodesets: Sequence[ExodusNodeSet],
    sidesets: Sequence[ExodusSideSet],
    time_steps: Sequence[ExodusTimeStep],
    cell_gid_to_elem: Mapping[int, tuple[int, int]],
    facet_id_to_side: Mapping[int, tuple[int, int]],
    block_lookup: Mapping[str, tuple[int, int, int]],
    vertex_gid_to_point: Mapping[int, int],
    losses: list[AdapterLoss],
) -> tuple[
    list[tuple[int, str, np.ndarray, np.ndarray | None]],
    list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray | None]],
    np.ndarray,
    list[str],
    dict[str, np.ndarray],
    list[str],
    dict[tuple[str, int], np.ndarray],
    list[str],
    np.ndarray | None,
]:
    out_ns = _collect_export_nodesets(nodesets, labels, vertex_gid_to_point, losses)
    out_ss = _collect_export_sidesets(
        mesh.topological_dimension, sidesets, patches, facet_id_to_side, losses
    )
    steps_seq = list(time_steps)
    if not all(isinstance(st, ExodusTimeStep) for st in steps_seq):
        raise TypeError("time_steps must contain ExodusTimeStep values.")
    if not steps_seq and attributes:
        steps_seq = _attributes_to_initial_step(
            mesh.topological_dimension,
            points.shape[0],
            blocks,
            attributes,
            cell_gid_to_elem,
            block_lookup,
            vertex_gid_to_point,
            losses,
        )
    times, nod_names, nod_vars, elem_names, elem_vars, glo_names, glo_vars = (
        _pack_export_variables(points.shape[0], blocks, block_lookup, steps_seq)
    )
    return (
        out_ns,
        out_ss,
        times,
        nod_names,
        nod_vars,
        elem_names,
        elem_vars,
        glo_names,
        glo_vars,
    )


def _write_h5_blocks(handle: h5py.File, prepared: _PreparedExodusExport) -> None:
    if prepared.face_nodes:
        handle.create_dataset("fb_prop1", data=np.asarray([1], dtype=np.int32))
        handle.create_dataset("fb_names", data=_encode_char_table(["faces"]))
        counts = np.asarray([f.size for f in prepared.face_nodes], dtype=np.int32)
        flat = np.concatenate(prepared.face_nodes).astype(np.int64) + 1
        handle.create_dataset("faccnt1", data=counts)
        handle.create_dataset("facconn1", data=flat)
    handle.create_dataset(
        "eb_prop1",
        data=np.asarray([b.block_id for b in prepared.blocks], dtype=np.int32),
    )
    handle.create_dataset(
        "eb_names", data=_encode_char_table([b.name for b in prepared.blocks])
    )
    for blk in prepared.blocks:
        if blk.elem_type == "NFACED":
            if blk.face_counts is None or blk.face_indices is None:
                raise ValueError("NFACED block missing face data.")
            ds = handle.create_dataset(
                f"fbeconn{blk.index}", data=(blk.face_indices + 1).astype(np.int64)
            )
            ds.attrs["elem_type"] = np.bytes_(b"NFACED")
            handle.create_dataset(
                f"fbecnt{blk.index}", data=blk.face_counts.astype(np.int32)
            )
        else:
            if blk.connectivity is None:
                raise ValueError("Standard block missing connectivity.")
            ds = handle.create_dataset(
                f"connect{blk.index}", data=(blk.connectivity + 1).astype(np.int64)
            )
            ds.attrs["elem_type"] = np.bytes_(blk.elem_type.encode("ascii"))


def _write_h5_sets(handle: h5py.File, prepared: _PreparedExodusExport) -> None:
    if prepared.nodesets:
        handle.create_dataset(
            "ns_prop1",
            data=np.asarray([ns[0] for ns in prepared.nodesets], dtype=np.int32),
        )
        handle.create_dataset(
            "ns_names", data=_encode_char_table([ns[1] for ns in prepared.nodesets])
        )
        for idx, (_, _, nodes, df) in enumerate(prepared.nodesets, start=1):
            handle.create_dataset(f"node_ns{idx}", data=(nodes + 1).astype(np.int64))
            if df is not None:
                handle.create_dataset(
                    f"dist_fact_ns{idx}", data=np.asarray(df, dtype=np.float64)
                )
    if prepared.sidesets:
        handle.create_dataset(
            "ss_prop1",
            data=np.asarray([ss[0] for ss in prepared.sidesets], dtype=np.int32),
        )
        handle.create_dataset(
            "ss_names", data=_encode_char_table([ss[1] for ss in prepared.sidesets])
        )
        for idx, (_, _, elems, sides, df) in enumerate(prepared.sidesets, start=1):
            handle.create_dataset(f"elem_ss{idx}", data=(elems + 1).astype(np.int64))
            handle.create_dataset(f"side_ss{idx}", data=sides.astype(np.int32))
            if df is not None:
                handle.create_dataset(
                    f"dist_fact_ss{idx}", data=np.asarray(df, dtype=np.float64)
                )


def _write_h5_variables(handle: h5py.File, prepared: _PreparedExodusExport) -> None:
    if prepared.times.size:
        handle.create_dataset("time_whole", data=prepared.times)
    if prepared.nodal_var_names:
        handle.create_dataset(
            "name_nod_var", data=_encode_char_table(prepared.nodal_var_names)
        )
        for vi, vname in enumerate(prepared.nodal_var_names, start=1):
            handle.create_dataset(f"vals_nod_var{vi}", data=prepared.nodal_vars[vname])
    if prepared.elem_var_names:
        handle.create_dataset(
            "name_elem_var", data=_encode_char_table(prepared.elem_var_names)
        )
        tab = np.zeros(
            (len(prepared.blocks), len(prepared.elem_var_names)), dtype=np.int32
        )
        for vi, vname in enumerate(prepared.elem_var_names, start=1):
            for bi, blk in enumerate(prepared.blocks):
                key = (vname, blk.index)
                if key in prepared.elem_vars:
                    tab[bi, vi - 1] = 1
                    handle.create_dataset(
                        f"vals_elem_var{vi}eb{blk.index}",
                        data=prepared.elem_vars[key],
                    )
        handle.create_dataset("elem_var_tab", data=tab)
    if prepared.global_var_names and prepared.global_vars is not None:
        handle.create_dataset(
            "name_glo_var", data=_encode_char_table(prepared.global_var_names)
        )
        handle.create_dataset("vals_glo_var", data=prepared.global_vars)


def _encode_netcdf4(prepared: _PreparedExodusExport) -> bytes:
    buf = io.BytesIO()
    with h5py.File(buf, "w") as handle:
        handle.attrs["title"] = np.bytes_(
            prepared.title.encode("ascii", errors="replace")
        )
        handle.attrs["api_version"] = np.float32(8.0)
        handle.attrs["version"] = np.float32(8.0)
        handle.attrs["floating_point_word_size"] = np.int32(8)
        handle.attrs["file_size"] = np.int32(1)
        axis_names = ("x", "y", "z")[: prepared.coordinates.shape[1]]
        for ax, aname in enumerate(axis_names):
            handle.create_dataset(
                f"coord{aname}",
                data=np.ascontiguousarray(prepared.coordinates[:, ax], dtype=np.float64),
            )
        handle.create_dataset("coor_names", data=_encode_char_table(axis_names))
        _write_h5_blocks(handle, prepared)
        _write_h5_sets(handle, prepared)
        _write_h5_variables(handle, prepared)
    return buf.getvalue()


def _narrow_nc3_int32(values: np.ndarray, owner: str) -> np.ndarray:
    info = np.iinfo(np.int32)
    if values.size and (np.any(values < info.min) or np.any(values > info.max)):
        raise ValueError(f"NetCDF-3 {owner} exceeds signed 32-bit integer range.")
    return values.astype(np.int32)


def _write_nc3_blocks(
    nc: netcdf_file, prepared: _PreparedExodusExport, str_len: int
) -> None:
    if prepared.face_nodes:
        counts = _narrow_nc3_int32(
            np.asarray([f.size for f in prepared.face_nodes], dtype=np.int64), "faccnt1"
        )
        flat = _narrow_nc3_int32(
            np.concatenate(prepared.face_nodes).astype(np.int64) + 1, "facconn1"
        )
        nc.createDimension("num_fa_blk", 1)
        nc.createDimension("num_faces_in_blk1", counts.size)
        nc.createDimension("num_nod_fa_blk1", flat.size)
        nc.createVariable("fb_prop1", "i", ("num_fa_blk",))[:] = np.asarray(
            [1], dtype=np.int32
        )
        nc.createVariable("fb_names", "c", ("num_fa_blk", "len_string"))[:] = (
            _encode_char_table(["faces"], min_width=str_len)
        )
        nc.createVariable("faccnt1", "i", ("num_faces_in_blk1",))[:] = counts
        nc.createVariable("facconn1", "i", ("num_nod_fa_blk1",))[:] = flat
    nc.createDimension("num_el_blk", len(prepared.blocks))
    nc.createVariable("eb_prop1", "i", ("num_el_blk",))[:] = _narrow_nc3_int32(
        np.asarray([b.block_id for b in prepared.blocks], dtype=np.int64), "eb_prop1"
    )
    nc.createVariable("eb_names", "c", ("num_el_blk", "len_string"))[:] = (
        _encode_char_table([b.name for b in prepared.blocks], min_width=str_len)
    )
    for blk in prepared.blocks:
        el_dim = f"num_el_in_blk{blk.index}"
        if blk.elem_type == "NFACED":
            if blk.face_counts is None or blk.face_indices is None:
                raise ValueError("NFACED block missing face data.")
            fa_dim = f"num_fa_in_blk{blk.index}"
            nc.createDimension(el_dim, blk.face_counts.size)
            nc.createDimension(fa_dim, blk.face_indices.size)
            vf = nc.createVariable(f"fbeconn{blk.index}", "i", (fa_dim,))
            vf.elem_type = b"NFACED"
            vf[:] = _narrow_nc3_int32(blk.face_indices + 1, f"fbeconn{blk.index}")
            nc.createVariable(f"fbecnt{blk.index}", "i", (el_dim,))[:] = (
                _narrow_nc3_int32(blk.face_counts, f"fbecnt{blk.index}")
            )
        else:
            if blk.connectivity is None:
                raise ValueError("Standard block missing connectivity.")
            nd_dim = f"num_nod_per_el{blk.index}"
            nc.createDimension(el_dim, blk.connectivity.shape[0])
            nc.createDimension(nd_dim, blk.connectivity.shape[1])
            v = nc.createVariable(f"connect{blk.index}", "i", (el_dim, nd_dim))
            v.elem_type = blk.elem_type.encode("ascii")
            v[:] = _narrow_nc3_int32(blk.connectivity + 1, f"connect{blk.index}")


def _write_nc3_sets(
    nc: netcdf_file, prepared: _PreparedExodusExport, str_len: int
) -> None:
    if prepared.nodesets:
        nc.createDimension("num_node_sets", len(prepared.nodesets))
        nc.createVariable("ns_prop1", "i", ("num_node_sets",))[:] = _narrow_nc3_int32(
            np.asarray([ns[0] for ns in prepared.nodesets], dtype=np.int64), "ns_prop1"
        )
        nc.createVariable("ns_names", "c", ("num_node_sets", "len_string"))[:] = (
            _encode_char_table([ns[1] for ns in prepared.nodesets], min_width=str_len)
        )
        for idx, (_, _, nodes, df) in enumerate(prepared.nodesets, start=1):
            dname = f"num_nod_ns{idx}"
            nc.createDimension(dname, nodes.size)
            nc.createVariable(f"node_ns{idx}", "i", (dname,))[:] = _narrow_nc3_int32(
                nodes + 1, f"node_ns{idx}"
            )
            if df is not None:
                nc.createVariable(f"dist_fact_ns{idx}", "d", (dname,))[:] = np.asarray(
                    df, dtype=np.float64
                )
    if prepared.sidesets:
        nc.createDimension("num_side_sets", len(prepared.sidesets))
        nc.createVariable("ss_prop1", "i", ("num_side_sets",))[:] = _narrow_nc3_int32(
            np.asarray([ss[0] for ss in prepared.sidesets], dtype=np.int64), "ss_prop1"
        )
        nc.createVariable("ss_names", "c", ("num_side_sets", "len_string"))[:] = (
            _encode_char_table([ss[1] for ss in prepared.sidesets], min_width=str_len)
        )
        for idx, (_, _, elems, sides, df) in enumerate(prepared.sidesets, start=1):
            dname = f"num_side_ss{idx}"
            nc.createDimension(dname, elems.size)
            nc.createVariable(f"elem_ss{idx}", "i", (dname,))[:] = _narrow_nc3_int32(
                elems + 1, f"elem_ss{idx}"
            )
            nc.createVariable(f"side_ss{idx}", "i", (dname,))[:] = _narrow_nc3_int32(
                sides, f"side_ss{idx}"
            )
            if df is not None:
                df_dim = f"num_df_ss{idx}"
                nc.createDimension(df_dim, df.size)
                nc.createVariable(f"dist_fact_ss{idx}", "d", (df_dim,))[:] = np.asarray(
                    df, dtype=np.float64
                )


def _write_nc3_variables(
    nc: netcdf_file, prepared: _PreparedExodusExport, str_len: int
) -> None:
    if prepared.times.size:
        nc.createDimension("time_step", prepared.times.size)
        nc.createVariable("time_whole", "d", ("time_step",))[:] = prepared.times
    if prepared.nodal_var_names:
        nc.createDimension("num_nod_var", len(prepared.nodal_var_names))
        nc.createVariable("name_nod_var", "c", ("num_nod_var", "len_string"))[:] = (
            _encode_char_table(prepared.nodal_var_names, min_width=str_len)
        )
        for vi, vname in enumerate(prepared.nodal_var_names, start=1):
            nc.createVariable(f"vals_nod_var{vi}", "d", ("time_step", "num_nodes"))[:] = (
                prepared.nodal_vars[vname]
            )
    if prepared.elem_var_names:
        nc.createDimension("num_elem_var", len(prepared.elem_var_names))
        nc.createVariable("name_elem_var", "c", ("num_elem_var", "len_string"))[:] = (
            _encode_char_table(prepared.elem_var_names, min_width=str_len)
        )
        tab = np.zeros(
            (len(prepared.blocks), len(prepared.elem_var_names)), dtype=np.int32
        )
        for vi, vname in enumerate(prepared.elem_var_names, start=1):
            for bi, blk in enumerate(prepared.blocks):
                key = (vname, blk.index)
                if key in prepared.elem_vars:
                    tab[bi, vi - 1] = 1
                    nc.createVariable(
                        f"vals_elem_var{vi}eb{blk.index}",
                        "d",
                        ("time_step", f"num_el_in_blk{blk.index}"),
                    )[:] = prepared.elem_vars[key]
        nc.createVariable("elem_var_tab", "i", ("num_el_blk", "num_elem_var"))[:] = tab
    if prepared.global_var_names and prepared.global_vars is not None:
        nc.createDimension("num_glo_var", len(prepared.global_var_names))
        nc.createVariable("name_glo_var", "c", ("num_glo_var", "len_string"))[:] = (
            _encode_char_table(prepared.global_var_names, min_width=str_len)
        )
        nc.createVariable("vals_glo_var", "d", ("time_step", "num_glo_var"))[:] = (
            prepared.global_vars
        )


def _encode_netcdf3(prepared: _PreparedExodusExport) -> bytes:
    buf = io.BytesIO()
    nc = netcdf_file(buf, mode="w", version=2)
    try:
        nc.title = prepared.title.encode("ascii", errors="replace")
        nc.api_version = np.float32(8.0)
        nc.version = np.float32(8.0)
        nc.floating_point_word_size = np.int32(8)
        nc.file_size = np.int32(1)
        all_names = [
            "x",
            "y",
            "z",
            "faces",
            *(b.name for b in prepared.blocks),
            *(ns[1] for ns in prepared.nodesets),
            *(ss[1] for ss in prepared.sidesets),
            *prepared.nodal_var_names,
            *prepared.elem_var_names,
            *prepared.global_var_names,
        ]
        str_len = max(
            33,
            max(
                (len(n.encode("ascii", errors="replace")) + 1 for n in all_names),
                default=1,
            ),
        )
        n_nodes, dim = prepared.coordinates.shape
        nc.createDimension("len_string", str_len)
        nc.createDimension("num_dim", dim)
        nc.createDimension("num_nodes", n_nodes)
        axis_names = ("x", "y", "z")[:dim]
        for ax, aname in enumerate(axis_names):
            nc.createVariable(f"coord{aname}", "d", ("num_nodes",))[:] = (
                np.ascontiguousarray(prepared.coordinates[:, ax], dtype=np.float64)
            )
        nc.createVariable("coor_names", "c", ("num_dim", "len_string"))[:] = (
            _encode_char_table(axis_names, min_width=str_len)
        )
        _write_nc3_blocks(nc, prepared, str_len)
        _write_nc3_sets(nc, prepared, str_len)
        _write_nc3_variables(nc, prepared, str_len)
        nc.flush()
        return buf.getvalue()
    finally:
        nc.close()


def write_exodus(
    path: str | os.PathLike[str],
    mesh: CellMesh,
    policy: ExodusInteropPolicy,
    /,
    *,
    geometry: CellGeometrySpec | None = None,
    attributes: Sequence[MeshAttribute] = (),
    zones: Sequence[MeshZone] = (),
    labels: Sequence[MeshLabel] = (),
    patches: Sequence[MeshPatch] = (),
    nodesets: Sequence[ExodusNodeSet] = (),
    sidesets: Sequence[ExodusSideSet] = (),
    time_steps: Sequence[ExodusTimeStep] = (),
    title: str = "phydrax-exodus",
    format_flavor: ExodusFormatFlavor = "netcdf4",
) -> ExodusExportResult:
    """Write a Phydrax CellMesh to NetCDF-4/HDF5 or Classic NetCDF-3 Exodus II."""
    if not isinstance(mesh, CellMesh):
        raise TypeError("mesh must be CellMesh.")
    if not isinstance(policy, ExodusInteropPolicy):
        raise TypeError("policy must be ExodusInteropPolicy.")
    flavor = parse(format_flavor, ExodusFormatFlavor, "format_flavor")
    geom = CellGeometrySpec.affine(mesh) if geometry is None else geometry
    if not isinstance(geom, CellGeometrySpec):
        raise TypeError("geometry must be CellGeometrySpec or None.")
    losses: list[AdapterLoss] = []
    if zones:
        validate_mesh_zones(tuple(zones))
    (
        points,
        blocks,
        face_nodes,
        cell_gid_to_elem,
        facet_id_to_side,
        block_lookup,
        vertex_gid_to_point,
    ) = _prepare_export_blocks(mesh, geom, losses)
    (
        out_ns,
        out_ss,
        times,
        nod_names,
        nod_vars,
        elem_names,
        elem_vars,
        glo_names,
        glo_vars,
    ) = _prepare_export_sets_and_vars(
        mesh,
        points,
        blocks,
        attributes,
        labels,
        patches,
        nodesets,
        sidesets,
        time_steps,
        cell_gid_to_elem,
        facet_id_to_side,
        block_lookup,
        vertex_gid_to_point,
        losses,
    )
    prepared = _PreparedExodusExport(
        title=str(title),
        coordinates=points,
        blocks=blocks,
        face_nodes=face_nodes,
        nodesets=out_ns,
        sidesets=out_ss,
        times=times,
        nodal_var_names=nod_names,
        nodal_vars=nod_vars,
        elem_var_names=elem_names,
        elem_vars=elem_vars,
        global_var_names=glo_names,
        global_vars=glo_vars,
    )
    # Enforce loss policy before publishing to disk.
    _build_report(
        "phydrax-cell-mesh",
        "exodus-ii",
        mesh.mesh_id,
        "staged",
        losses,
        policy,
        qualifiers={"flavor": flavor},
    )
    match flavor:
        case "netcdf4":
            payload = _encode_netcdf4(prepared)
        case "netcdf3":
            payload = _encode_netcdf3(prepared)
        case _:
            assert_never(flavor)
    destination = Path(os.fspath(path)).expanduser().absolute()
    receipt = publish_bytes(
        destination,
        payload,
        maximum_bytes=policy.maximum_file_bytes,
        mode="atomic_replace",
    )
    report = _build_report(
        "phydrax-cell-mesh",
        "exodus-ii",
        mesh.mesh_id,
        receipt.receipt_id,
        losses,
        policy,
        preserved=("coordinates", "element_blocks", *nod_names, *elem_names),
        qualifiers={"flavor": flavor},
    )
    return ExodusExportResult(destination, flavor, report)


# ---------------------------------------------------------------------------
# Native Byte-Level NativeMeshData Bridge (In-Memory NetCDF-4/HDF5 & NetCDF-3)
# ---------------------------------------------------------------------------

_EXODUS_CANONICAL_TO_CELL: Mapping[str, str] = MappingProxyType(
    {
        "SPHERE": "vertex",
        "BAR2": "line",
        "BAR3": "line3",
        "TRI3": "triangle",
        "TRI6": "triangle6",
        "TRI10": "triangle10",
        "QUAD4": "quad",
        "QUAD8": "quad8",
        "QUAD9": "quad9",
        "QUAD16": "quad16",
        "TETRA4": "tetra",
        "TETRA10": "tetra10",
        "TETRA20": "tetra20",
        "HEX8": "hexahedron",
        "HEX20": "hexahedron20",
        "HEX27": "hexahedron27",
        "HEX64": "hexahedron64",
        "WEDGE6": "wedge",
        "WEDGE15": "wedge15",
        "WEDGE18": "wedge18",
        "PYRAMID5": "pyramid",
        "PYRAMID13": "pyramid13",
        "PYRAMID14": "pyramid14",
    }
)

_CELL_TO_EXODUS_CANONICAL: Mapping[str, str] = MappingProxyType(
    {cell_type: name for name, cell_type in _EXODUS_CANONICAL_TO_CELL.items()}
)

_EXODUS_VTK_LAGRANGE_KIND: Mapping[str, str] = MappingProxyType(
    {
        "VTK_LAGRANGE_CURVE": "interval",
        "VTK_LAGRANGE_TRIANGLE": "triangle",
        "VTK_LAGRANGE_QUADRILATERAL": "quadrilateral",
        "VTK_LAGRANGE_TETRAHEDRON": "tetrahedron",
        "VTK_LAGRANGE_HEXAHEDRON": "hexahedron",
        "VTK_LAGRANGE_WEDGE": "prism",
        "VTK_LAGRANGE_PYRAMID": "pyramid",
    }
)

_EXODUS_FIELD_DATA_GROUP = "phydrax_field_data"


@lru_cache(maxsize=64)
def _exodus_to_table_permutation(canonical_name: str, /) -> np.ndarray:
    if canonical_name == "SPHERE":
        return np.asarray((0,), dtype=np.int32)
    cell_type = _EXODUS_CANONICAL_TO_CELL[canonical_name]
    return _node_permutation(
        _exodus_reference_nodes(canonical_name),
        meshio_reference_nodes(cell_type),
    )


def _table_to_exodus_spec(cell_type: str, width: int, /) -> tuple[str, np.ndarray]:
    if cell_type == "vertex":
        if width != 1:
            raise ValueError(f"Exodus vertex cell expects 1 node, got {width}.")
        return "SPHERE", np.asarray((0,), dtype=np.int32)
    if cell_type in _CELL_TO_EXODUS_CANONICAL:
        cname = _CELL_TO_EXODUS_CANONICAL[cell_type]
        expected = _EXODUS_ELEMENTS[cname].node_count
        if width != expected:
            raise ValueError(
                f"Exodus cell type {cell_type!r} expects {expected} nodes, got {width}."
            )
        return cname, np.argsort(_exodus_to_table_permutation(cname)).astype(np.int32)
    if cell_type in _EXODUS_VTK_LAGRANGE_KIND:
        kind = _EXODUS_VTK_LAGRANGE_KIND[cell_type]
        for cname, desc in _EXODUS_ELEMENTS.items():
            if (
                desc.cell_kind == kind
                and not desc.serendipity
                and desc.node_count == width
            ):
                src_nodes = vtk_lagrange_reference_nodes(kind, desc.order)
                return cname, _node_permutation(src_nodes, _exodus_reference_nodes(cname))
        raise ValueError(
            f"Unsupported Exodus Lagrange cell {cell_type!r} with {width} nodes."
        )
    raise ValueError(f"Unsupported Exodus cell type {cell_type!r}.")


def _read_exodus_in_memory_netcdf4(
    data: bytes, /
) -> tuple[
    str,
    dict[str, np.ndarray],
    dict[str, str],
    dict[str, str],
    dict[str, np.ndarray],
]:
    datasets: dict[str, np.ndarray] = {}
    elem_types: dict[str, str] = {}
    dtype_hints: dict[str, str] = {}
    field_data: dict[str, np.ndarray] = {}
    try:
        with h5py.File(io.BytesIO(data), mode="r") as handle:
            title = _decode_attr_text(handle.attrs.get("title", ""))
            for name in sorted(handle.keys()):
                item = handle[name]
                if name == _EXODUS_FIELD_DATA_GROUP and isinstance(item, h5py.Group):
                    for fname in sorted(item.keys()):
                        fds = item[fname]
                        if isinstance(fds, h5py.Dataset):
                            arr = np.asarray(fds[()])
                            if (
                                "phydrax_dtype" in fds.attrs
                                and _decode_attr_text(fds.attrs["phydrax_dtype"])
                                == "bool"
                            ):
                                arr = arr.astype(np.bool_)
                            field_data[fname] = arr
                    continue
                if not isinstance(item, h5py.Dataset):
                    continue
                if "elem_type" in item.attrs:
                    elem_types[name] = _decode_attr_text(item.attrs["elem_type"])
                if "phydrax_dtype" in item.attrs:
                    dtype_hints[name] = _decode_attr_text(item.attrs["phydrax_dtype"])
                datasets[name] = np.asarray(item[()])
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid NetCDF-4 Exodus payload: {exc}") from exc
    return title, datasets, elem_types, dtype_hints, field_data


def _read_exodus_in_memory_netcdf3(
    data: bytes, /
) -> tuple[
    str,
    dict[str, np.ndarray],
    dict[str, str],
    dict[str, str],
    dict[str, np.ndarray],
]:
    datasets: dict[str, np.ndarray] = {}
    elem_types: dict[str, str] = {}
    try:
        nc = netcdf_file(io.BytesIO(data), mode="r", mmap=False)
        try:
            nc_attrs: Mapping[str, Any] = vars(nc).get("_attributes", {})
            title = _decode_attr_text(nc_attrs.get("title", ""))
            for name in sorted(nc.variables.keys()):
                var = nc.variables[name]
                var_attrs: Mapping[str, Any] = vars(var).get("_attributes", {})
                if "elem_type" in var_attrs:
                    elem_types[name] = _decode_attr_text(var_attrs["elem_type"])
                datasets[name] = np.array(var.data, copy=True)
        finally:
            nc.close()
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid NetCDF-3 Exodus payload: {exc}") from exc
    return title, datasets, elem_types, {}, {}


def _decode_exodus_native_coords(datasets: Mapping[str, np.ndarray], /) -> np.ndarray:
    if "coordx" in datasets:
        cols = [np.asarray(datasets["coordx"]).reshape((-1,))]
        if "coordy" in datasets:
            cols.append(np.asarray(datasets["coordy"]).reshape((-1,)))
        if "coordz" in datasets:
            cols.append(np.asarray(datasets["coordz"]).reshape((-1,)))
        if any(col.shape != cols[0].shape for col in cols):
            raise ValueError("Exodus coordx/coordy/coordz shapes disagree.")
        coords = np.column_stack(cols)
    elif "coord" in datasets:
        raw = np.asarray(datasets["coord"])
        if raw.ndim != 2 or raw.shape[0] not in (1, 2, 3):
            raise ValueError("Exodus 2D coord array must have shape (dim, n_nodes).")
        coords = np.ascontiguousarray(raw.T)
    else:
        raise ValueError("Exodus payload is missing coordinate arrays.")
    if coords.dtype.kind not in "f":
        coords = coords.astype(np.float64)
    return coords


def _decode_exodus_nfaced_native_block(
    fconn: np.ndarray,
    fcnt: np.ndarray,
    face_nodes: Sequence[np.ndarray],
    /,
) -> NativeCellBlock:
    streams: list[np.ndarray] = []
    vert_lists: list[np.ndarray] = []
    cursor = 0
    for fc in fcnt.tolist():
        fids = fconn[cursor : cursor + int(fc)]
        cursor += int(fc)
        stream: list[int] = [fids.shape[0]]
        seen: set[int] = set()
        verts: list[int] = []
        for fi_raw in fids.tolist():
            fi = int(fi_raw)
            if fi < 0 or fi >= len(face_nodes):
                raise ValueError("Exodus NFACED references out-of-range face index.")
            loop = face_nodes[fi]
            stream.append(loop.shape[0])
            for v in loop.tolist():
                vi = int(v)
                stream.append(vi)
                if vi not in seen:
                    seen.add(vi)
                    verts.append(vi)
        streams.append(np.asarray(stream, dtype=np.int64))
        vert_lists.append(np.asarray(verts, dtype=np.int64))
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


def _decode_exodus_native_blocks(
    datasets: Mapping[str, np.ndarray],
    elem_types: Mapping[str, str],
    n_points: int,
    /,
) -> tuple[tuple[NativeCellBlock, ...], list[int]]:
    face_nodes = _parse_face_block(datasets)
    block_indices: set[int] = set()
    for key in datasets:
        m1 = _CONNECT_RE.match(key)
        if m1:
            block_indices.add(int(m1.group(1)))
        m2 = _FBECONN_RE.match(key)
        if m2:
            block_indices.add(int(m2.group(1)))
    sorted_indices = sorted(block_indices)
    blocks: list[NativeCellBlock] = []
    for bidx in sorted_indices:
        fbe_key = (
            f"fbeconn{bidx}"
            if f"fbeconn{bidx}" in datasets
            else (f"faconn{bidx}" if f"faconn{bidx}" in datasets else None)
        )
        cnt_key = (
            f"fbecnt{bidx}"
            if f"fbecnt{bidx}" in datasets
            else (f"ebepe{bidx}" if f"ebepe{bidx}" in datasets else None)
        )
        conn_key = f"connect{bidx}"
        if fbe_key is not None and cnt_key is not None:
            fconn = np.asarray(datasets[fbe_key], dtype=np.int64).reshape((-1,)) - 1
            fcnt = np.asarray(datasets[cnt_key], dtype=np.int64).reshape((-1,))
            blocks.append(_decode_exodus_nfaced_native_block(fconn, fcnt, face_nodes))
        elif conn_key in datasets:
            conn = np.asarray(datasets[conn_key], dtype=np.int64) - 1
            if conn.ndim != 2:
                raise ValueError(f"Exodus block {conn_key!r} must be a 2D array.")
            if conn.size and (np.any(conn < 0) or np.any(conn >= n_points)):
                raise ValueError(f"Exodus block {conn_key!r} indexes out-of-range nodes.")
            raw_type = elem_types.get(conn_key, "").upper()
            if raw_type in ("SPHERE", "CIRCLE") and conn.shape[1] == 1:
                blocks.append(NativeCellBlock("vertex", conn))
            else:
                desc = _resolve_exodus_descriptor(raw_type, conn.shape[1])
                perm = _exodus_to_table_permutation(desc.canonical_name)
                blocks.append(
                    NativeCellBlock(
                        _EXODUS_CANONICAL_TO_CELL[desc.canonical_name], conn[:, perm]
                    )
                )
        else:
            raise ValueError(f"Exodus element block {bidx} is incomplete.")
    return tuple(blocks), sorted_indices


def _restore_exodus_var_dtype(
    arr: np.ndarray, key: str, dtype_hints: Mapping[str, str], /
) -> np.ndarray:
    if dtype_hints.get(key) == "bool":
        return arr.astype(np.bool_)
    return arr


def _decode_exodus_native_variables(
    datasets: Mapping[str, np.ndarray],
    dtype_hints: Mapping[str, str],
    n_points: int,
    blocks: Sequence[NativeCellBlock],
    block_indices: Sequence[int],
    /,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, ...]]]:
    nod_names = (
        _decode_char_table(datasets["name_nod_var"]) if "name_nod_var" in datasets else []
    )
    point_data: dict[str, np.ndarray] = {}
    for key in sorted(datasets.keys()):
        m = _NOD_VAR_RE.match(key)
        if not m:
            continue
        vidx = int(m.group(1))
        vname = (
            nod_names[vidx - 1]
            if vidx - 1 < len(nod_names) and nod_names[vidx - 1]
            else f"nod_var_{vidx}"
        )
        raw = _restore_exodus_var_dtype(datasets[key], key, dtype_hints)
        if raw.ndim >= 2 and raw.shape[0] > 0 and raw.shape[1] == n_points:
            point_data[vname] = raw[-1]
        elif raw.ndim == 1 and raw.shape[0] == n_points:
            point_data[vname] = raw

    elem_names = (
        _decode_char_table(datasets["name_elem_var"])
        if "name_elem_var" in datasets
        else []
    )
    by_name: dict[str, dict[int, np.ndarray]] = {}
    for key in sorted(datasets.keys()):
        m = _ELEM_VAR_RE.match(key)
        if not m:
            continue
        vidx, bidx = int(m.group(1)), int(m.group(2))
        vname = (
            elem_names[vidx - 1]
            if vidx - 1 < len(elem_names) and elem_names[vidx - 1]
            else f"elem_var_{vidx}"
        )
        raw = _restore_exodus_var_dtype(datasets[key], key, dtype_hints)
        if raw.ndim >= 2 and raw.shape[0] > 0:
            by_name.setdefault(vname, {})[bidx] = raw[-1]
        elif raw.ndim == 1:
            by_name.setdefault(vname, {})[bidx] = raw

    cell_data: dict[str, tuple[np.ndarray, ...]] = {}
    for vname, per_bidx in by_name.items():
        sample = next(iter(per_bidx.values()))
        per_block: list[np.ndarray] = []
        for blk, bidx in zip(blocks, block_indices, strict=True):
            arr = per_bidx.get(bidx)
            if arr is None:
                per_block.append(
                    np.zeros((blk.cell_count, *sample.shape[1:]), dtype=sample.dtype)
                )
            else:
                per_block.append(arr)
        cell_data[vname] = tuple(per_block)
    return point_data, cell_data


def _decode_exodus_native_nodesets(
    datasets: Mapping[str, np.ndarray], /
) -> dict[str, np.ndarray]:
    ns_prop = (
        np.asarray(datasets["ns_prop1"], dtype=np.int64).reshape((-1,))
        if "ns_prop1" in datasets
        else np.empty((0,), dtype=np.int64)
    )
    ns_names = _decode_char_table(datasets["ns_names"]) if "ns_names" in datasets else []
    point_sets: dict[str, np.ndarray] = {}
    for idx in range(1, max(ns_prop.shape[0], len(ns_names)) + 1):
        key = f"node_ns{idx}"
        if key not in datasets:
            continue
        sid = int(ns_prop[idx - 1]) if idx - 1 < ns_prop.shape[0] else idx
        name = (
            ns_names[idx - 1]
            if idx - 1 < len(ns_names) and ns_names[idx - 1]
            else f"nodeset_{sid}"
        )
        point_sets[name] = np.asarray(datasets[key], dtype=np.int64).reshape((-1,)) - 1
    return point_sets


def decode_exodus_bytes(data: bytes, /) -> NativeMeshData:
    """Decode in-memory Exodus II (NetCDF-4/HDF5 or NetCDF-3) bytes into `NativeMeshData`."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Exodus payload must be bytes.")
    raw = bytes(data)
    if len(raw) >= 8 and raw[:8] == _HDF5_MAGIC:
        flavor: ExodusFormatFlavor = "netcdf4"
        title, datasets, elem_types, dtype_hints, field_data = (
            _read_exodus_in_memory_netcdf4(raw)
        )
    elif len(raw) >= 4 and raw[:4] in _NETCDF3_MAGICS:
        flavor = "netcdf3"
        title, datasets, elem_types, dtype_hints, field_data = (
            _read_exodus_in_memory_netcdf3(raw)
        )
    else:
        raise ValueError(
            "Unrecognized Exodus II payload header; expected NetCDF-4/HDF5 or NetCDF-3."
        )
    coords = _decode_exodus_native_coords(datasets)
    blocks, block_indices = _decode_exodus_native_blocks(
        datasets, elem_types, coords.shape[0]
    )
    point_data, cell_data = _decode_exodus_native_variables(
        datasets, dtype_hints, coords.shape[0], blocks, block_indices
    )
    point_sets = _decode_exodus_native_nodesets(datasets)
    info = {"format_flavor": flavor, **({"title": title} if title else {})}
    return NativeMeshData(
        points=coords,
        cells=blocks,
        point_data=point_data,
        cell_data=cell_data,
        field_data=field_data,
        point_sets=point_sets,
        info=info,
    )


def _write_exodus_native_blocks(
    handle: h5py.File, mesh: NativeMeshData, n_points: int, /
) -> None:
    face_nodes: list[np.ndarray] = []
    n_blocks = len(mesh.cells)
    if n_blocks == 0:
        return
    handle.create_dataset("eb_prop1", data=np.arange(1, n_blocks + 1, dtype=np.int32))
    handle.create_dataset(
        "eb_names",
        data=_encode_char_table([f"block_{idx}" for idx in range(1, n_blocks + 1)]),
    )
    for bidx, block in enumerate(mesh.cells, start=1):
        if block.cell_type == "polyhedron" or block.cell_type.startswith("polyhedron"):
            if block.faces is None or block.face_offsets is None:
                raise ValueError(
                    "Polyhedron NativeCellBlock requires faces and face_offsets for Exodus encoding."
                )
            counts: list[int] = []
            f_indices: list[int] = []
            start = 0
            for stop_raw in block.face_offsets.tolist():
                stop = int(stop_raw)
                stream = np.asarray(block.faces[start:stop], dtype=np.int64)
                n_faces = int(stream[0])
                counts.append(n_faces)
                cursor = 1
                for _ in range(n_faces):
                    k = int(stream[cursor])
                    cursor += 1
                    loop = stream[cursor : cursor + k]
                    if np.any(loop < 0) or np.any(loop >= n_points):
                        raise ValueError("Exodus NFACED face vertex index out of range.")
                    cursor += k
                    f_indices.append(len(face_nodes) + 1)
                    face_nodes.append(loop)
                start = stop
            ds = handle.create_dataset(
                f"fbeconn{bidx}", data=np.asarray(f_indices, dtype=np.int64)
            )
            ds.attrs["elem_type"] = np.bytes_(b"NFACED")
            handle.create_dataset(
                f"fbecnt{bidx}", data=np.asarray(counts, dtype=np.int32)
            )
        else:
            if block.offsets is not None or block.faces is not None:
                raise ValueError(
                    f"Exodus encoding does not support ragged block {block.cell_type!r}."
                )
            cname, perm = _table_to_exodus_spec(block.cell_type, block.data.shape[1])
            mat = np.asarray(block.data, dtype=np.int64)
            if mat.size and (np.any(mat < 0) or np.any(mat >= n_points)):
                raise ValueError("Exodus connectivity contains out-of-range point index.")
            ds = handle.create_dataset(f"connect{bidx}", data=mat[:, perm] + 1)
            ds.attrs["elem_type"] = np.bytes_(cname.encode("ascii"))
    if face_nodes:
        handle.create_dataset("fb_prop1", data=np.asarray([1], dtype=np.int32))
        handle.create_dataset("fb_names", data=_encode_char_table(["faces"]))
        handle.create_dataset(
            "faccnt1",
            data=np.asarray([f.shape[0] for f in face_nodes], dtype=np.int32),
        )
        handle.create_dataset(
            "facconn1", data=np.concatenate(face_nodes).astype(np.int64) + 1
        )


def _create_exodus_typed_dataset(
    parent: h5py.File | h5py.Group, name: str, arr: np.ndarray, /
) -> None:
    if arr.dtype == np.dtype(np.bool_):
        ds = parent.create_dataset(name, data=np.ascontiguousarray(arr, dtype=np.uint8))
        ds.attrs["phydrax_dtype"] = np.bytes_(b"bool")
    else:
        parent.create_dataset(name, data=np.ascontiguousarray(arr))


def _write_exodus_native_variables(handle: h5py.File, mesh: NativeMeshData, /) -> None:
    has_vars = bool(mesh.point_data) or any(bool(v) for v in mesh.cell_data.values())
    if has_vars:
        handle.create_dataset("time_whole", data=np.asarray([0.0], dtype=np.float64))
    if mesh.point_data:
        nod_names = list(mesh.point_data.keys())
        handle.create_dataset("name_nod_var", data=_encode_char_table(nod_names))
        for vi, name in enumerate(nod_names, start=1):
            arr = mesh.point_data[name]
            _create_exodus_typed_dataset(handle, f"vals_nod_var{vi}", arr[None, ...])
    elem_items = [(k, v) for k, v in mesh.cell_data.items() if v]
    if elem_items:
        elem_names = [k for k, _ in elem_items]
        handle.create_dataset("name_elem_var", data=_encode_char_table(elem_names))
        n_blocks = len(mesh.cells)
        tab = np.ones((n_blocks, len(elem_names)), dtype=np.int32)
        for vi, (_, block_arrs) in enumerate(elem_items, start=1):
            for bidx, arr in enumerate(block_arrs, start=1):
                _create_exodus_typed_dataset(
                    handle, f"vals_elem_var{vi}eb{bidx}", arr[None, ...]
                )
        handle.create_dataset("elem_var_tab", data=tab)


def encode_exodus_bytes(
    mesh: NativeMeshData,
    /,
    *,
    binary: bool | None = None,
) -> bytes:
    """Encode `NativeMeshData` into in-memory NetCDF-4/HDF5 Exodus II bytes."""
    if not isinstance(mesh, NativeMeshData):
        raise TypeError("mesh must be NativeMeshData.")
    if binary is False:
        raise ValueError("Exodus II only supports binary encoding.")
    if binary is not None and not isinstance(binary, bool):
        raise TypeError("binary must be a boolean or None.")

    raw_pts = np.asarray(mesh.points)
    if raw_pts.ndim != 2 or raw_pts.shape[1] not in (1, 2, 3):
        raise ValueError("Exodus points must have 1, 2, or 3 spatial dimensions.")
    pts_dtype = (
        raw_pts.dtype
        if raw_pts.dtype in (np.dtype(np.float32), np.dtype(np.float64))
        else np.dtype(np.float64)
    )
    coords = np.ascontiguousarray(raw_pts, dtype=pts_dtype)
    title = str(mesh.info.get("title", "phydrax-exodus"))
    buf = io.BytesIO()
    with h5py.File(buf, mode="w") as handle:
        handle.attrs["title"] = np.bytes_(title.encode("ascii", errors="replace"))
        handle.attrs["api_version"] = np.float32(8.0)
        handle.attrs["version"] = np.float32(8.0)
        handle.attrs["floating_point_word_size"] = np.int32(pts_dtype.itemsize)
        handle.attrs["file_size"] = np.int32(1)
        axis_names = ("x", "y", "z")[: coords.shape[1]]
        for ax, aname in enumerate(axis_names):
            handle.create_dataset(
                f"coord{aname}", data=np.ascontiguousarray(coords[:, ax])
            )
        handle.create_dataset("coor_names", data=_encode_char_table(axis_names))
        _write_exodus_native_blocks(handle, mesh, coords.shape[0])
        if mesh.point_sets:
            ns_names = list(mesh.point_sets.keys())
            handle.create_dataset(
                "ns_prop1", data=np.arange(1, len(ns_names) + 1, dtype=np.int32)
            )
            handle.create_dataset("ns_names", data=_encode_char_table(ns_names))
            for idx, name in enumerate(ns_names, start=1):
                nodes = np.asarray(mesh.point_sets[name], dtype=np.int64).reshape((-1,))
                handle.create_dataset(f"node_ns{idx}", data=nodes + 1)
        _write_exodus_native_variables(handle, mesh)
        if mesh.field_data:
            fgrp = handle.create_group(_EXODUS_FIELD_DATA_GROUP)
            for name, arr in mesh.field_data.items():
                _create_exodus_typed_dataset(fgrp, name, arr)
    return buf.getvalue()


__all__ = [
    "ExodusExportResult",
    "ExodusFormatFlavor",
    "ExodusImportResult",
    "ExodusInteropPolicy",
    "ExodusNodeSet",
    "ExodusSideSet",
    "ExodusTimeStep",
    "decode_exodus_bytes",
    "encode_exodus_bytes",
    "read_exodus",
    "write_exodus",
]
