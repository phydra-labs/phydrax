#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Native Gmsh MSH 4.1 and MSH 2.2 (ASCII and Binary) mesh codec.

Reads and writes Gmsh ``.msh`` files without meshio, supporting:
- MSH 4.1 (ASCII and little-endian IEEE 754 Binary) and MSH 2.2 (ASCII and Binary);
- ``$PhysicalNames``, ``$Entities``, ``$PartitionedEntities``, ``$Nodes`` (including
  parametric coordinates and exact global tags), ``$Elements`` (P1, P2 Lagrange &
  serendipity, P3, and P4 high-order elements with exact Gmsh node ordering),
  ``$Periodic`` (4x4 affine transform + node pairs), and ``$NodeData``/``$ElementData``.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import phydrax.ein as ein

from .._external_resource import (
    content_source_identity,
    read_bounded_resource,
    ResourceLimits,
    ResourceReadError,
)
from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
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
    PolyhedralBlock,
)
from ..discretization._cell_geometry import CellGeometryElement
from ..discretization._cell_ordering import (
    meshio_reference_nodes,
    vtk_lagrange_reference_nodes,
)
from ..discretization._reference_cell import reference_cell_topology
from ..discretization.fem import _reference as _fem_reference
from ..discretization.fem._high_order import ReferenceNodalFamily
from ..discretization.fem._spectral_hp_completion import (
    _pyramid_modal_tabulation,
    HybridReferenceFamily,
)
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
from ._mesh_exodus import (
    _equispaced_simplex_element,
    _facet_lookup,
    _geometry_element as _base_geometry_element,
    _is_serendipity_element,
    _match_mesh_facets,
    _node_permutation,
)
from ._mesh_table import NativeCellBlock, NativeMeshData, PeriodicEntry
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


GmshMeshVersion: TypeAlias = Literal["4.1", "2.2"]
GmshFieldAssociation: TypeAlias = Literal["node", "element"]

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
class _GmshElementDescriptor:
    type_id: int
    cell_kind: str
    dimension: int
    order: int
    corner_count: int
    node_count: int
    serendipity: bool


_GMSH_ELEMENTS: Mapping[int, _GmshElementDescriptor] = MappingProxyType(
    {
        15: _GmshElementDescriptor(15, "point", 0, 1, 1, 1, False),
        1: _GmshElementDescriptor(1, "interval", 1, 1, 2, 2, False),
        8: _GmshElementDescriptor(8, "interval", 1, 2, 2, 3, False),
        26: _GmshElementDescriptor(26, "interval", 1, 3, 2, 4, False),
        27: _GmshElementDescriptor(27, "interval", 1, 4, 2, 5, False),
        2: _GmshElementDescriptor(2, "triangle", 2, 1, 3, 3, False),
        9: _GmshElementDescriptor(9, "triangle", 2, 2, 3, 6, False),
        21: _GmshElementDescriptor(21, "triangle", 2, 3, 3, 10, False),
        23: _GmshElementDescriptor(23, "triangle", 2, 4, 3, 15, False),
        3: _GmshElementDescriptor(3, "quadrilateral", 2, 1, 4, 4, False),
        16: _GmshElementDescriptor(16, "quadrilateral", 2, 2, 4, 8, True),
        10: _GmshElementDescriptor(10, "quadrilateral", 2, 2, 4, 9, False),
        36: _GmshElementDescriptor(36, "quadrilateral", 2, 3, 4, 16, False),
        37: _GmshElementDescriptor(37, "quadrilateral", 2, 4, 4, 25, False),
        4: _GmshElementDescriptor(4, "tetrahedron", 3, 1, 4, 4, False),
        11: _GmshElementDescriptor(11, "tetrahedron", 3, 2, 4, 10, False),
        29: _GmshElementDescriptor(29, "tetrahedron", 3, 3, 4, 20, False),
        30: _GmshElementDescriptor(30, "tetrahedron", 3, 4, 4, 35, False),
        5: _GmshElementDescriptor(5, "hexahedron", 3, 1, 8, 8, False),
        17: _GmshElementDescriptor(17, "hexahedron", 3, 2, 8, 20, True),
        12: _GmshElementDescriptor(12, "hexahedron", 3, 2, 8, 27, False),
        92: _GmshElementDescriptor(92, "hexahedron", 3, 3, 8, 64, False),
        93: _GmshElementDescriptor(93, "hexahedron", 3, 4, 8, 125, False),
        6: _GmshElementDescriptor(6, "prism", 3, 1, 6, 6, False),
        18: _GmshElementDescriptor(18, "prism", 3, 2, 6, 15, True),
        13: _GmshElementDescriptor(13, "prism", 3, 2, 6, 18, False),
        90: _GmshElementDescriptor(90, "prism", 3, 3, 6, 40, False),
        7: _GmshElementDescriptor(7, "pyramid", 3, 1, 5, 5, False),
        19: _GmshElementDescriptor(19, "pyramid", 3, 2, 5, 13, True),
        14: _GmshElementDescriptor(14, "pyramid", 3, 2, 5, 14, False),
        118: _GmshElementDescriptor(118, "pyramid", 3, 3, 5, 30, False),
    }
)

_REVERSE_GMSH_ELEMENT: Mapping[tuple[str, int, bool], int] = MappingProxyType(
    {(d.cell_kind, d.order, d.serendipity): tid for tid, d in _GMSH_ELEMENTS.items()}
)


# ---------------------------------------------------------------------------
# Exact Gmsh Recursive Reference Node Coordinates (Section 9.2 of Gmsh Manual)
# ---------------------------------------------------------------------------


def _interp_edge(a: np.ndarray, b: np.ndarray, order: int) -> list[np.ndarray]:
    return [((order - s) * a + s * b) / float(order) for s in range(1, order)]


def _gmsh_tri_recursive(
    order: int, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray
) -> list[np.ndarray]:
    if order == 0:
        return [(v0 + v1 + v2) / 3.0]
    if order == 1:
        return [v0, v1, v2]
    pts: list[np.ndarray] = [v0, v1, v2]
    pts.extend(_interp_edge(v0, v1, order))
    pts.extend(_interp_edge(v1, v2, order))
    pts.extend(_interp_edge(v2, v0, order))
    if order >= 3:
        p = float(order)
        iv0 = ((p - 2.0) * v0 + v1 + v2) / p
        iv1 = (v0 + (p - 2.0) * v1 + v2) / p
        iv2 = (v0 + v1 + (p - 2.0) * v2) / p
        pts.extend(_gmsh_tri_recursive(order - 3, iv0, iv1, iv2))
    return pts


def _bilinear(
    v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, v3: np.ndarray, u: float, v: float
) -> np.ndarray:
    return (
        (1.0 - u) * (1.0 - v) * v0 + u * (1.0 - v) * v1 + u * v * v2 + (1.0 - u) * v * v3
    )


def _gmsh_quad_recursive(
    order: int,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
    *,
    serendipity: bool = False,
) -> list[np.ndarray]:
    if order == 0:
        return [0.25 * (v0 + v1 + v2 + v3)]
    if order == 1:
        return [v0, v1, v2, v3]
    pts: list[np.ndarray] = [v0, v1, v2, v3]
    pts.extend(_interp_edge(v0, v1, order))
    pts.extend(_interp_edge(v1, v2, order))
    pts.extend(_interp_edge(v2, v3, order))
    pts.extend(_interp_edge(v3, v0, order))
    if not serendipity:
        lo = 1.0 / float(order)
        hi = float(order - 1) / float(order)
        pts.extend(
            _gmsh_quad_recursive(
                order - 2,
                _bilinear(v0, v1, v2, v3, lo, lo),
                _bilinear(v0, v1, v2, v3, hi, lo),
                _bilinear(v0, v1, v2, v3, hi, hi),
                _bilinear(v0, v1, v2, v3, lo, hi),
            )
        )
    return pts


def _gmsh_tet_recursive(
    order: int,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    v3: np.ndarray,
) -> list[np.ndarray]:
    if order == 0:
        return [0.25 * (v0 + v1 + v2 + v3)]
    if order == 1:
        return [v0, v1, v2, v3]
    vs = (v0, v1, v2, v3)
    pts: list[np.ndarray] = [v0, v1, v2, v3]
    # Exact Gmsh tet edge order: (0,1), (1,2), (2,0), (3,0), (2,3), (3,1)
    for a, b in ((0, 1), (1, 2), (2, 0), (3, 0), (2, 3), (3, 1)):
        pts.extend(_interp_edge(vs[a], vs[b], order))
    if order >= 3:
        p = float(order)
        # Exact Gmsh tet face order: (0,2,1), (0,1,3), (0,3,2), (3,1,2)
        for a, b, c in ((0, 2, 1), (0, 1, 3), (0, 3, 2), (3, 1, 2)):
            va, vb, vc = vs[a], vs[b], vs[c]
            pts.extend(
                _gmsh_tri_recursive(
                    order - 3,
                    ((p - 2.0) * va + vb + vc) / p,
                    (va + (p - 2.0) * vb + vc) / p,
                    (va + vb + (p - 2.0) * vc) / p,
                )
            )
    if order >= 4:
        p = float(order)
        pts.extend(
            _gmsh_tet_recursive(
                order - 4,
                ((p - 3.0) * v0 + v1 + v2 + v3) / p,
                (v0 + (p - 3.0) * v1 + v2 + v3) / p,
                (v0 + v1 + (p - 3.0) * v2 + v3) / p,
                (v0 + v1 + v2 + (p - 3.0) * v3) / p,
            )
        )
    return pts


def _trilinear_hex(
    verts: Sequence[np.ndarray], u: float, v: float, w: float
) -> np.ndarray:
    c = (
        (1.0 - u) * (1.0 - v) * (1.0 - w),
        u * (1.0 - v) * (1.0 - w),
        u * v * (1.0 - w),
        (1.0 - u) * v * (1.0 - w),
        (1.0 - u) * (1.0 - v) * w,
        u * (1.0 - v) * w,
        u * v * w,
        (1.0 - u) * v * w,
    )
    out = np.zeros_like(verts[0])
    for weight, pt in zip(c, verts, strict=True):
        out = out + weight * pt
    return out


def _gmsh_hex_recursive(
    order: int, verts: Sequence[np.ndarray], *, serendipity: bool = False
) -> list[np.ndarray]:
    if order == 0:
        return [np.mean(np.stack(verts, axis=0), axis=0)]
    if order == 1:
        return list(verts)
    pts: list[np.ndarray] = list(verts)
    # Exact Gmsh hex edge order (Section 9.2.3)
    gmsh_hex_edges = (
        (0, 1),
        (0, 3),
        (0, 4),
        (1, 2),
        (1, 5),
        (2, 3),
        (2, 6),
        (3, 7),
        (4, 5),
        (4, 7),
        (5, 6),
        (6, 7),
    )
    for a, b in gmsh_hex_edges:
        pts.extend(_interp_edge(verts[a], verts[b], order))
    if not serendipity:
        lo = 1.0 / float(order)
        hi = float(order - 1) / float(order)
        # Exact Gmsh hex face order
        gmsh_hex_faces = (
            (0, 3, 2, 1),
            (0, 1, 5, 4),
            (0, 4, 7, 3),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (4, 5, 6, 7),
        )
        for a, b, c, d in gmsh_hex_faces:
            va, vb, vc, vd = verts[a], verts[b], verts[c], verts[d]
            pts.extend(
                _gmsh_quad_recursive(
                    order - 2,
                    _bilinear(va, vb, vc, vd, lo, lo),
                    _bilinear(va, vb, vc, vd, hi, lo),
                    _bilinear(va, vb, vc, vd, hi, hi),
                    _bilinear(va, vb, vc, vd, lo, hi),
                )
            )
        inner = [
            _trilinear_hex(verts, u, v, w)
            for w in (lo, hi)
            for u, v in ((lo, lo), (hi, lo), (hi, hi), (lo, hi))
        ]
        pts.extend(_gmsh_hex_recursive(order - 2, inner))
    return pts


def _gmsh_prism_nodes(order: int, *, serendipity: bool = False) -> list[np.ndarray]:
    verts = [
        np.asarray(p, dtype=np.float64) for p in reference_cell_topology("prism").vertices
    ]
    if order == 1:
        return verts
    pts: list[np.ndarray] = list(verts)
    gmsh_edges = (
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 4),
        (2, 5),
        (3, 4),
        (3, 5),
        (4, 5),
    )
    for a, b in gmsh_edges:
        pts.extend(_interp_edge(verts[a], verts[b], order))
    if not serendipity:
        p = float(order)
        lo, hi = 1.0 / p, (p - 1.0) / p
        if order >= 3:
            for a, b, c in ((0, 2, 1), (3, 4, 5)):
                va, vb, vc = verts[a], verts[b], verts[c]
                pts.extend(
                    _gmsh_tri_recursive(
                        order - 3,
                        ((p - 2.0) * va + vb + vc) / p,
                        (va + (p - 2.0) * vb + vc) / p,
                        (va + vb + (p - 2.0) * vc) / p,
                    )
                )
        for a, b, c, d in ((0, 1, 4, 3), (0, 3, 5, 2), (1, 2, 5, 4)):
            va, vb, vc, vd = verts[a], verts[b], verts[c], verts[d]
            pts.extend(
                _gmsh_quad_recursive(
                    order - 2,
                    _bilinear(va, vb, vc, vd, lo, lo),
                    _bilinear(va, vb, vc, vd, hi, lo),
                    _bilinear(va, vb, vc, vd, hi, hi),
                    _bilinear(va, vb, vc, vd, lo, hi),
                )
            )
        if order >= 3:
            tri_in = _gmsh_tri_recursive(
                order - 3,
                np.asarray((1.0 / p, 1.0 / p)),
                np.asarray(((p - 2.0) / p, 1.0 / p)),
                np.asarray((1.0 / p, (p - 2.0) / p)),
            )
            for step in range(1, order):
                z = step / p
                for xy in tri_in:
                    pts.append(
                        np.asarray((float(xy[0]), float(xy[1]), z), dtype=np.float64)
                    )
    return pts


def _gmsh_pyramid_nodes(order: int, *, serendipity: bool = False) -> list[np.ndarray]:
    verts = [
        np.asarray(p, dtype=np.float64)
        for p in reference_cell_topology("pyramid").vertices
    ]
    if order == 1:
        return verts
    pts: list[np.ndarray] = list(verts)
    gmsh_edges = ((0, 1), (0, 3), (0, 4), (1, 2), (1, 4), (2, 3), (2, 4), (3, 4))
    for a, b in gmsh_edges:
        pts.extend(_interp_edge(verts[a], verts[b], order))
    if not serendipity:
        p = float(order)
        lo, hi = 1.0 / p, (p - 1.0) / p
        va, vb, vc, vd = verts[0], verts[3], verts[2], verts[1]
        pts.extend(
            _gmsh_quad_recursive(
                order - 2,
                _bilinear(va, vb, vc, vd, lo, lo),
                _bilinear(va, vb, vc, vd, hi, lo),
                _bilinear(va, vb, vc, vd, hi, hi),
                _bilinear(va, vb, vc, vd, lo, hi),
            )
        )
        if order >= 3:
            for a, b, c in ((0, 1, 4), (0, 4, 3), (1, 2, 4), (2, 3, 4)):
                p0, p1, p2 = verts[a], verts[b], verts[c]
                pts.extend(
                    _gmsh_tri_recursive(
                        order - 3,
                        ((p - 2.0) * p0 + p1 + p2) / p,
                        (p0 + (p - 2.0) * p1 + p2) / p,
                        (p0 + p1 + (p - 2.0) * p2) / p,
                    )
                )
            if order == 3:
                pts.append(np.asarray((0.5, 0.5, 1.0 / 3.0), dtype=np.float64))
    return pts


@lru_cache(maxsize=64)
def _gmsh_reference_nodes(type_id: int, /) -> np.ndarray:
    desc = _GMSH_ELEMENTS[type_id]
    if desc.cell_kind == "interval":
        pts = [np.asarray((0.0,)), np.asarray((1.0,))]
        pts.extend(_interp_edge(pts[0], pts[1], desc.order))
        return np.asarray(pts, dtype=np.float64)
    if desc.cell_kind == "triangle":
        c = [
            np.asarray(p, dtype=np.float64)
            for p in reference_cell_topology("triangle").vertices
        ]
        return np.asarray(
            _gmsh_tri_recursive(desc.order, c[0], c[1], c[2]), dtype=np.float64
        )
    if desc.cell_kind == "quadrilateral":
        c = [
            np.asarray(p, dtype=np.float64)
            for p in reference_cell_topology("quadrilateral").vertices
        ]
        return np.asarray(
            _gmsh_quad_recursive(
                desc.order, c[0], c[1], c[2], c[3], serendipity=desc.serendipity
            ),
            dtype=np.float64,
        )
    if desc.cell_kind == "tetrahedron":
        c = [
            np.asarray(p, dtype=np.float64)
            for p in reference_cell_topology("tetrahedron").vertices
        ]
        return np.asarray(
            _gmsh_tet_recursive(desc.order, c[0], c[1], c[2], c[3]), dtype=np.float64
        )
    if desc.cell_kind == "hexahedron":
        c = [
            np.asarray(p, dtype=np.float64)
            for p in reference_cell_topology("hexahedron").vertices
        ]
        return np.asarray(
            _gmsh_hex_recursive(desc.order, c, serendipity=desc.serendipity),
            dtype=np.float64,
        )
    if desc.cell_kind == "prism":
        return np.asarray(
            _gmsh_prism_nodes(desc.order, serendipity=desc.serendipity), dtype=np.float64
        )
    if desc.cell_kind == "pyramid":
        return np.asarray(
            _gmsh_pyramid_nodes(desc.order, serendipity=desc.serendipity),
            dtype=np.float64,
        )
    raise ValueError(f"Unsupported Gmsh element type {type_id}.")


@lru_cache(maxsize=16)
def _equispaced_prism_p3_element() -> FiniteElementSpec:
    with jax.ensure_compile_time_eval():
        tri = _equispaced_simplex_element("triangle", 3)
        line = ReferenceNodalFamily("interval", 3, node_set="equispaced")
        tri_nodes = np.asarray(tri.reference_nodes, dtype=np.float64)
        z_nodes = np.asarray(line.nodes_by_axis[0], dtype=np.float64)
        nodes = np.asarray(
            [(float(p[0]), float(p[1]), float(z)) for p in tri_nodes for z in z_nodes],
            dtype=np.float64,
        )

        def tabulate(points: Array) -> tuple[Array, Array]:
            pts = jnp.asarray(points, dtype=jnp.float64)
            tv, tg = tri.tabulate(pts[:, :2])
            lv, lg = line.tabulate(pts[:, 2:3])
            vals = ein.contract("qi,qj->qij", tv, lv, backend="jax").reshape(
                (pts.shape[0], -1)
            )
            horiz = ein.contract("qid,qj->qijd", tg, lv, backend="jax")
            vert = ein.contract("qi,qj->qij", tv, lg[:, :, 0], backend="jax")[..., None]
            grads = jnp.concatenate((horiz, vert), axis=-1).reshape((pts.shape[0], -1, 3))
            return vals, grads

        topo = reference_cell_topology("prism")
        entity_dofs: list[list[list[int]]] = [[[] for _ in lvl] for lvl in topo.entities]
        entity_sets = [tuple(frozenset(e) for e in lvl) for lvl in topo.entities]
        tol = 1.0e-10
        for dof, pt in enumerate(nodes):
            x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
            bary = (1.0 - x - y, x, y)
            tsup = [i for i, v in enumerate(bary) if v > tol]
            if z <= tol:
                sup = frozenset(tsup)
            elif z >= 1.0 - tol:
                sup = frozenset(i + 3 for i in tsup)
            else:
                sup = frozenset(v for i in tsup for v in (i, i + 3))
            edim = (
                0
                if len(sup) == 1
                else 1
                if len(sup) == 2
                else 2
                if len(sup) in (3, 4)
                else 3
            )
            entity_dofs[edim][entity_sets[edim].index(sup)].append(dof)
        dofs_tuple = tuple(tuple(tuple(items) for items in lvl) for lvl in entity_dofs)
        return FiniteElementSpec(
            "EquispacedHybridLagrange",
            "prism",
            3,
            nodes,
            dofs_tuple,
            value_spec=FormValueSpec(FormType(3, 0, twist="untwisted"), proxy="scalar"),
            tabulator=tabulate,
            tabulator_id="phydrax-equispaced-prism-p3",
        )


def _pyramid_point_support(pt: np.ndarray) -> frozenset[int]:
    tol = 1.0e-10
    x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
    if z >= 1.0 - tol:
        return frozenset((4,))
    s = 1.0 - z
    u = (x - 0.5 * z) / s
    v = (y - 0.5 * z) / s
    u_lo, u_hi = u <= tol, u >= 1.0 - tol
    v_lo, v_hi = v <= tol, v >= 1.0 - tol
    corners = (u_lo and v_lo, u_hi and v_lo, u_hi and v_hi, u_lo and v_hi)
    if any(corners):
        base_sup = {corners.index(True)}
    elif v_lo:
        base_sup = {0, 1}
    elif u_hi:
        base_sup = {1, 2}
    elif v_hi:
        base_sup = {2, 3}
    elif u_lo:
        base_sup = {3, 0}
    else:
        base_sup = {0, 1, 2, 3}
    if z > tol:
        base_sup.add(4)
    return frozenset(base_sup)


@lru_cache(maxsize=16)
def _equispaced_pyramid_p3_element() -> FiniteElementSpec:
    with jax.ensure_compile_time_eval():
        base_family = HybridReferenceFamily("pyramid", 3)
        pts: list[tuple[float, float, float]] = []
        for layer in range(4):
            z = layer / 3.0
            cross = 3 - layer
            scale = 1.0 - z
            vals = (
                (0.5,)
                if cross == 0
                else tuple(i / float(cross) for i in range(cross + 1))
            )
            pts.extend(
                (scale * u + 0.5 * z, scale * v + 0.5 * z, z) for u in vals for v in vals
            )
        nodes = np.asarray(pts, dtype=np.float64)
        modal_at_eq, _ = _pyramid_modal_tabulation(nodes, base_family.modal_indices)
        modal_at_gll, _ = _pyramid_modal_tabulation(
            np.asarray(base_family.nodes, dtype=np.float64), base_family.modal_indices
        )
        eq_in_gll = np.asarray(modal_at_eq) @ np.linalg.solve(
            np.asarray(modal_at_gll), np.eye(30, dtype=np.float64)
        )
        change = jnp.asarray(
            np.linalg.solve(eq_in_gll, np.eye(30, dtype=np.float64)), dtype=jnp.float64
        )

        def tabulate(points: Array) -> tuple[Array, Array]:
            v, g = base_family.tabulate_with_gradients(points)
            return v @ change, jnp.stack(
                tuple(g[..., ax] @ change for ax in range(3)), axis=-1
            )

        topo = reference_cell_topology("pyramid")
        entity_dofs: list[list[list[int]]] = [[[] for _ in lvl] for lvl in topo.entities]
        entity_sets = [tuple(frozenset(e) for e in lvl) for lvl in topo.entities]
        for dof, pt in enumerate(nodes):
            sup = _pyramid_point_support(pt)
            edim = (
                0
                if len(sup) == 1
                else 1
                if len(sup) == 2
                else 2
                if sup in entity_sets[2]
                else 3
            )
            entity_dofs[edim][entity_sets[edim].index(sup)].append(dof)
        dofs_tuple = tuple(tuple(tuple(items) for items in lvl) for lvl in entity_dofs)
        return FiniteElementSpec(
            "EquispacedHybridLagrange",
            "pyramid",
            3,
            nodes,
            dofs_tuple,
            value_spec=FormValueSpec(FormType(3, 0, twist="untwisted"), proxy="scalar"),
            tabulator=tabulate,
            tabulator_id="phydrax-equispaced-pyramid-p3",
        )


def _gmsh_geometry_element(
    cell_kind: str, order: int, /, *, serendipity: bool = False
) -> FiniteElementSpec:
    if not serendipity and order >= 3:
        factory = vars(_fem_reference).get("equispaced_lagrange_element")
        if callable(factory):
            candidate = factory(cell_kind, order)
            if isinstance(candidate, FiniteElementSpec):
                return candidate
        if cell_kind == "prism" and order == 3:
            return _equispaced_prism_p3_element()
        if cell_kind == "pyramid" and order == 3:
            return _equispaced_pyramid_p3_element()
    return _base_geometry_element(cell_kind, order, serendipity=serendipity)


# ---------------------------------------------------------------------------
# Public StrictModule Records
# ---------------------------------------------------------------------------


@final
class GmshInteropPolicy(StrictModule, NonTrainableState):
    """Finite bounds and semantic policy for native Gmsh MSH 4.1 / 2.2 interchange."""

    coordinate_contract: SpatialCoordinateContract = eqx.field(static=True)
    allow_lossy: bool = eqx.field(static=True)
    maximum_file_bytes: int = eqx.field(static=True)
    maximum_data_bytes: int = eqx.field(static=True)
    maximum_vertices: int = eqx.field(static=True)
    maximum_cells: int = eqx.field(static=True)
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
        )
        if any(type(v) is not int or v <= 0 for v in bounds):
            raise ValueError("Gmsh interchange limits must be positive integers.")
        self.coordinate_contract = contract
        self.allow_lossy = allow_lossy
        self.maximum_file_bytes = maximum_file_bytes
        self.maximum_data_bytes = maximum_data_bytes
        self.maximum_vertices = maximum_vertices
        self.maximum_cells = maximum_cells
        self.policy_id = canonical_fingerprint(
            {
                "kind": "gmsh-interop-policy",
                "coordinate_contract": contract.spatial_id,
                "allow_lossy": allow_lossy,
                "maximum_file_bytes": maximum_file_bytes,
                "maximum_data_bytes": maximum_data_bytes,
                "maximum_vertices": maximum_vertices,
                "maximum_cells": maximum_cells,
            }
        )


def _validate_bounds_3(values: Sequence[float], owner: str) -> tuple[float, float, float]:
    arr = tuple(float(v) for v in values)
    if len(arr) != 3 or not all(np.isfinite(v) for v in arr):
        raise ValueError(f"{owner} must be a finite 3-tuple.")
    return (arr[0], arr[1], arr[2])


@final
class GmshEntityClassification(StrictModule, NonTrainableState):
    """One MSH 4.1 ``$Entities`` CAD entity classification record."""

    dimension: int = eqx.field(static=True)
    tag: int = eqx.field(static=True)
    bounds_min: tuple[float, float, float] = eqx.field(static=True)
    bounds_max: tuple[float, float, float] = eqx.field(static=True)
    physical_tags: tuple[int, ...] = eqx.field(static=True)
    boundary_tags: tuple[int, ...] = eqx.field(static=True)
    entity_id: str = eqx.field(static=True)

    def __init__(
        self,
        dimension: int,
        tag: int,
        bounds_min: Sequence[float],
        bounds_max: Sequence[float],
        /,
        *,
        physical_tags: Sequence[int] = (),
        boundary_tags: Sequence[int] = (),
    ) -> None:
        if type(dimension) is not int or dimension not in (0, 1, 2, 3):
            raise ValueError("Gmsh entity dimension must be 0, 1, 2, or 3.")
        if type(tag) is not int or tag <= 0:
            raise ValueError("Gmsh entity tag must be a positive integer.")
        bmin = _validate_bounds_3(bounds_min, "bounds_min")
        bmax = _validate_bounds_3(bounds_max, "bounds_max")
        ptags = tuple(int(v) for v in physical_tags)
        btags = tuple(int(v) for v in boundary_tags)
        if dimension == 0 and btags:
            raise ValueError("Point entities cannot declare boundary entity tags.")
        self.dimension = dimension
        self.tag = tag
        self.bounds_min = bmin
        self.bounds_max = bmax
        self.physical_tags = ptags
        self.boundary_tags = btags
        self.entity_id = canonical_fingerprint(
            {
                "kind": "gmsh-entity-classification",
                "dimension": dimension,
                "tag": tag,
                "bounds_min": list(bmin),
                "bounds_max": list(bmax),
                "physical_tags": list(ptags),
                "boundary_tags": list(btags),
            }
        )


@final
class GmshPartitionedEntity(StrictModule, NonTrainableState):
    """One MSH 4.1 ``$PartitionedEntities`` record (partitioned entity or ghost)."""

    dimension: int = eqx.field(static=True)
    tag: int = eqx.field(static=True)
    parent_dimension: int = eqx.field(static=True)
    parent_tag: int = eqx.field(static=True)
    partitions: tuple[int, ...] = eqx.field(static=True)
    bounds_min: tuple[float, float, float] = eqx.field(static=True)
    bounds_max: tuple[float, float, float] = eqx.field(static=True)
    physical_tags: tuple[int, ...] = eqx.field(static=True)
    boundary_tags: tuple[int, ...] = eqx.field(static=True)
    ghost: bool = eqx.field(static=True)
    partitioned_entity_id: str = eqx.field(static=True)

    def __init__(
        self,
        dimension: int,
        tag: int,
        parent_dimension: int,
        parent_tag: int,
        partitions: Sequence[int],
        bounds_min: Sequence[float] = (0.0, 0.0, 0.0),
        bounds_max: Sequence[float] = (0.0, 0.0, 0.0),
        /,
        *,
        physical_tags: Sequence[int] = (),
        boundary_tags: Sequence[int] = (),
        ghost: bool = False,
    ) -> None:
        if type(dimension) is not int or dimension not in (0, 1, 2, 3):
            raise ValueError("Partitioned entity dimension must be 0, 1, 2, or 3.")
        if type(tag) is not int or tag <= 0:
            raise ValueError("Partitioned entity tag must be positive.")
        if (
            type(parent_dimension) is not int
            or parent_dimension < -1
            or parent_dimension > 3
        ):
            raise ValueError("parent_dimension must be in -1..3.")
        if type(parent_tag) is not int:
            raise TypeError("parent_tag must be an integer.")
        parts = tuple(int(v) for v in partitions)
        if not parts or any(p <= 0 for p in parts):
            raise ValueError("partitions must contain positive partition IDs.")
        bmin = _validate_bounds_3(bounds_min, "bounds_min")
        bmax = _validate_bounds_3(bounds_max, "bounds_max")
        ptags = tuple(int(v) for v in physical_tags)
        btags = tuple(int(v) for v in boundary_tags)
        self.dimension = dimension
        self.tag = tag
        self.parent_dimension = parent_dimension
        self.parent_tag = parent_tag
        self.partitions = parts
        self.bounds_min = bmin
        self.bounds_max = bmax
        self.physical_tags = ptags
        self.boundary_tags = btags
        self.ghost = bool(ghost)
        self.partitioned_entity_id = canonical_fingerprint(
            {
                "kind": "gmsh-partitioned-entity",
                "dimension": dimension,
                "tag": tag,
                "parent_dimension": parent_dimension,
                "parent_tag": parent_tag,
                "partitions": list(parts),
                "bounds_min": list(bmin),
                "bounds_max": list(bmax),
                "physical_tags": list(ptags),
                "boundary_tags": list(btags),
                "ghost": self.ghost,
            }
        )


@final
class GmshPeriodicLink(StrictModule, NonTrainableState):
    """One Gmsh ``$Periodic`` entity link with optional 4x4 affine transform and node pairs."""

    entity_dimension: int = eqx.field(static=True)
    entity_tag: int = eqx.field(static=True)
    master_entity_tag: int = eqx.field(static=True)
    affine_transform: Array | None
    node_pairs: Array
    link_id: str = eqx.field(static=True)

    def __init__(
        self,
        entity_dimension: int,
        entity_tag: int,
        master_entity_tag: int,
        node_pairs: ConvertibleToArray,
        /,
        *,
        affine_transform: ConvertibleToArray | None = None,
    ) -> None:
        if type(entity_dimension) is not int or entity_dimension not in (0, 1, 2, 3):
            raise ValueError("Periodic link entity_dimension must be 0..3.")
        if type(entity_tag) is not int or type(master_entity_tag) is not int:
            raise TypeError("Periodic entity tags must be integers.")
        pairs = np.asarray(node_pairs)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
            raise ValueError("node_pairs must be an (n, 2) integer array.")
        pairs_i64 = pairs.astype(np.int64, copy=False)
        if pairs_i64.size and np.any(pairs_i64 <= 0):
            raise ValueError("Gmsh periodic node tags must be positive integers.")
        affine_arr: np.ndarray | None = None
        if affine_transform is not None:
            raw_aff = np.asarray(affine_transform, dtype=np.float64)
            if raw_aff.shape == (16,):
                affine_arr = raw_aff.reshape((4, 4))
            elif raw_aff.shape == (4, 4):
                affine_arr = raw_aff
            else:
                raise ValueError("affine_transform must have shape (4, 4) or (16,).")
            if not np.all(np.isfinite(affine_arr)):
                raise ValueError("affine_transform must be finite.")
        self.entity_dimension = entity_dimension
        self.entity_tag = entity_tag
        self.master_entity_tag = master_entity_tag
        self.affine_transform = (
            None if affine_arr is None else jnp.asarray(affine_arr, dtype=jnp.float64)
        )
        self.node_pairs = jnp.asarray(pairs_i64, dtype=jnp.int64)
        self.link_id = canonical_fingerprint(
            {
                "kind": "gmsh-periodic-link",
                "entity_dimension": entity_dimension,
                "entity_tag": entity_tag,
                "master_entity_tag": master_entity_tag,
                "affine_transform": (
                    None if affine_arr is None else array_tree_fingerprint(affine_arr)
                ),
                "node_pairs": array_tree_fingerprint(pairs_i64),
            }
        )


@final
class GmshFieldStep(StrictModule, NonTrainableState):
    """One Gmsh ``$NodeData`` or ``$ElementData`` time step field record."""

    name: str = eqx.field(static=True)
    association: GmshFieldAssociation = eqx.field(static=True)
    time: float = eqx.field(static=True)
    step_index: int = eqx.field(static=True)
    component_count: int = eqx.field(static=True)
    entity_tags: Array
    values: Array
    partition_index: int = eqx.field(static=True)
    field_step_id: str = eqx.field(static=True)

    def __init__(
        self,
        name: str,
        association: GmshFieldAssociation,
        time: float,
        step_index: int,
        entity_tags: ConvertibleToArray,
        values: ConvertibleToArray,
        /,
        *,
        partition_index: int = 0,
    ) -> None:
        clean_name = str(name).strip()
        if not clean_name:
            raise ValueError("GmshFieldStep name must be non-empty.")
        assoc = parse(association, GmshFieldAssociation, "association")
        t_val = float(time)
        if not np.isfinite(t_val):
            raise ValueError("GmshFieldStep time must be finite.")
        if type(step_index) is not int or step_index < 0:
            raise ValueError("GmshFieldStep step_index must be a nonnegative integer.")
        if type(partition_index) is not int or partition_index < 0:
            raise ValueError("partition_index must be a nonnegative integer.")
        tags = np.asarray(entity_tags)
        if tags.ndim != 1 or tags.dtype.kind not in "iu" or tags.size == 0:
            raise ValueError("entity_tags must be a non-empty 1D integer vector.")
        tags_i64 = tags.astype(np.int64, copy=False)
        vals = np.asarray(values, dtype=np.float64)
        if vals.ndim not in (1, 2) or vals.shape[0] != tags_i64.size:
            raise ValueError(
                "values must have shape (n,) or (n, c) matching entity_tags."
            )
        if not np.all(np.isfinite(vals)):
            raise ValueError("GmshFieldStep values must be finite.")
        comp = 1 if vals.ndim == 1 else int(vals.shape[1])
        if comp not in (1, 3, 9):
            raise ValueError(
                "Gmsh fields support 1 (scalar), 3 (vector), or 9 (tensor) components."
            )
        self.name = clean_name
        self.association = assoc
        self.time = t_val
        self.step_index = step_index
        self.component_count = comp
        self.entity_tags = jnp.asarray(tags_i64, dtype=jnp.int64)
        self.values = jnp.asarray(vals, dtype=jnp.float64)
        self.partition_index = partition_index
        self.field_step_id = canonical_fingerprint(
            {
                "kind": "gmsh-field-step",
                "name": clean_name,
                "association": assoc,
                "time": t_val,
                "step_index": step_index,
                "component_count": comp,
                "entity_tags": array_tree_fingerprint(tags_i64),
                "values": array_tree_fingerprint(vals),
                "partition_index": partition_index,
            }
        )


@final
class GmshImportResult(StrictModule, NonTrainableState):
    """Complete native Gmsh MSH 4.1 / 2.2 import result and conversion report."""

    mesh: CellMesh
    geometry: CellGeometrySpec
    attributes: tuple[MeshAttribute, ...]
    zones: tuple[MeshZone, ...]
    labels: tuple[MeshLabel, ...]
    patches: tuple[MeshPatch, ...]
    entities: tuple[GmshEntityClassification, ...] = eqx.field(static=True)
    partitioned_entities: tuple[GmshPartitionedEntity, ...] = eqx.field(static=True)
    periodic_links: tuple[GmshPeriodicLink, ...]
    field_steps: tuple[GmshFieldStep, ...]
    parametric_coordinates: tuple[tuple[int, int, Array, Array], ...]
    mesh_version: GmshMeshVersion = eqx.field(static=True)
    binary: bool = eqx.field(static=True)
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
        entities: Sequence[GmshEntityClassification],
        partitioned_entities: Sequence[GmshPartitionedEntity],
        periodic_links: Sequence[GmshPeriodicLink],
        field_steps: Sequence[GmshFieldStep],
        parametric_coordinates: Sequence[tuple[int, int, Array, Array]],
        mesh_version: GmshMeshVersion,
        binary: bool,
        report: AdapterReport,
        /,
    ) -> None:
        version = parse(mesh_version, GmshMeshVersion, "mesh_version")
        if not isinstance(mesh, CellMesh):
            raise TypeError("mesh must be CellMesh.")
        if not isinstance(geometry, CellGeometrySpec):
            raise TypeError("geometry must be CellGeometrySpec.")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be AdapterReport.")
        self.mesh = mesh
        self.geometry = geometry
        self.attributes = tuple(attributes)
        self.zones = tuple(zones)
        self.labels = tuple(labels)
        self.patches = tuple(patches)
        self.entities = tuple(entities)
        self.partitioned_entities = tuple(partitioned_entities)
        self.periodic_links = tuple(periodic_links)
        self.field_steps = tuple(field_steps)
        self.parametric_coordinates = tuple(parametric_coordinates)
        self.mesh_version = version
        self.binary = bool(binary)
        self.report = report
        self.result_id = canonical_fingerprint(
            {
                "kind": "gmsh-import-result",
                "mesh": mesh.mesh_id,
                "geometry": geometry.geometry_layout_id,
                "attributes": [a.attribute_id for a in self.attributes],
                "zones": [z.zone_id for z in self.zones],
                "labels": [lb.label_id for lb in self.labels],
                "patches": [p.patch_id for p in self.patches],
                "entities": [e.entity_id for e in self.entities],
                "partitioned_entities": [
                    pe.partitioned_entity_id for pe in self.partitioned_entities
                ],
                "periodic_links": [pl.link_id for pl in self.periodic_links],
                "field_steps": [fs.field_step_id for fs in self.field_steps],
                "mesh_version": version,
                "binary": self.binary,
                "report": report.report_id,
            }
        )


@final
class GmshExportResult(StrictModule, NonTrainableState):
    """Published Gmsh MSH file path, format metadata, and conversion report."""

    path: Path = eqx.field(static=True)
    mesh_version: GmshMeshVersion = eqx.field(static=True)
    binary: bool = eqx.field(static=True)
    report: AdapterReport = eqx.field(static=True)
    result_id: str = eqx.field(static=True)

    def __init__(
        self,
        path: Path,
        mesh_version: GmshMeshVersion,
        binary: bool,
        report: AdapterReport,
        /,
    ) -> None:
        version = parse(mesh_version, GmshMeshVersion, "mesh_version")
        if not isinstance(path, Path):
            raise TypeError("path must be Path.")
        if not isinstance(report, AdapterReport):
            raise TypeError("report must be AdapterReport.")
        self.path = path
        self.mesh_version = version
        self.binary = bool(binary)
        self.report = report
        self.result_id = canonical_fingerprint(
            {
                "kind": "gmsh-export-result",
                "path": str(path),
                "mesh_version": version,
                "binary": self.binary,
                "report": report.report_id,
            }
        )


# ---------------------------------------------------------------------------
# Low-Level Section Scanner & Decoders (MSH 4.1 + MSH 2.2, ASCII + Binary)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _ParsedGmshFile:
    version: GmshMeshVersion
    binary: bool
    endian: Literal["<", ">"]
    physical_names: dict[tuple[int, int], str]
    entities: list[GmshEntityClassification]
    partitioned_entities: list[GmshPartitionedEntity]
    node_tags: np.ndarray
    node_coords: np.ndarray
    parametric_blocks: list[tuple[int, int, np.ndarray, np.ndarray]]
    element_blocks: list[_RawGmshElementBlock]
    periodic_links: list[GmshPeriodicLink]
    field_steps: list[GmshFieldStep]


@dataclass(slots=True)
class _RawGmshElementBlock:
    entity_dim: int
    entity_tag: int
    physical_tags: tuple[int, ...]
    type_id: int
    element_tags: np.ndarray
    node_tags: np.ndarray  # (n_elems, n_nodes)


class _BinaryCursor:
    __slots__ = ("data", "pos", "endian")

    def __init__(self, data: bytes, endian: Literal["<", ">"] = "<") -> None:
        self.data = data
        self.pos = 0
        self.endian = endian

    def unpack(self, fmt: str) -> tuple[Any, ...]:
        full = self.endian + fmt
        size = struct.calcsize(full)
        if self.pos + size > len(self.data):
            raise ResourceReadError("malformed", "Unexpected EOF in binary Gmsh section.")
        vals = struct.unpack_from(full, self.data, self.pos)
        self.pos += size
        return vals

    def read_array(self, dtype_code: str, count: int) -> np.ndarray:
        dt = np.dtype(self.endian + dtype_code)
        nbytes = count * dt.itemsize
        if count < 0 or self.pos + nbytes > len(self.data):
            raise ResourceReadError(
                "malformed", "Unexpected EOF reading Gmsh binary array."
            )
        arr = np.frombuffer(self.data, dtype=dt, count=count, offset=self.pos).copy()
        self.pos += nbytes
        return arr

    def read_line(self) -> str:
        nl = self.data.find(b"\n", self.pos)
        if nl < 0:
            raw = self.data[self.pos :]
            self.pos = len(self.data)
        else:
            raw = self.data[self.pos : nl]
            self.pos = nl + 1
        return raw.decode("ascii", errors="strict").strip()


def _extract_sections(payload: bytes) -> list[tuple[str, bytes]]:
    """Split a Gmsh ASCII/binary file into exact (section_name, body_bytes) pairs."""
    sections: list[tuple[str, bytes]] = []
    pos = 0
    total = len(payload)
    while pos < total:
        # Skip whitespace / blank lines between sections
        while pos < total and payload[pos] in (9, 10, 13, 32):
            pos += 1
        if pos >= total:
            break
        nl = payload.find(b"\n", pos)
        if nl < 0:
            raise ResourceReadError("malformed", "Unterminated Gmsh section header.")
        header = payload[pos:nl].strip().decode("ascii", errors="strict")
        if not header.startswith("$") or len(header) < 2:
            raise ResourceReadError(
                "malformed", f"Expected Gmsh $Section header, got {header!r}."
            )
        name = header[1:]
        end_marker = f"$End{name}".encode("ascii")
        body_start = nl + 1
        end_pos = payload.find(end_marker, body_start)
        if end_pos < 0:
            raise ResourceReadError(
                "malformed", f"Missing {end_marker.decode('ascii')} marker."
            )
        sections.append((name, payload[body_start:end_pos]))
        after_end = payload.find(b"\n", end_pos + len(end_marker))
        pos = total if after_end < 0 else after_end + 1
    return sections


def _parse_mesh_format(body: bytes) -> tuple[GmshMeshVersion, bool, Literal["<", ">"]]:
    cur = _BinaryCursor(body)
    line = cur.read_line()
    parts = line.split()
    if len(parts) != 3:
        raise ResourceReadError("malformed", f"Invalid $MeshFormat line: {line!r}.")
    ver_str, ft_str, ds_str = parts
    if ver_str.startswith("4."):
        version: GmshMeshVersion = "4.1"
    elif ver_str.startswith("2."):
        version = "2.2"
    else:
        raise ResourceReadError(
            "malformed", f"Unsupported Gmsh MSH version {ver_str!r}; expected 4.1 or 2.2."
        )
    if ft_str not in ("0", "1"):
        raise ResourceReadError("malformed", f"Invalid Gmsh file_type {ft_str!r}.")
    binary = ft_str == "1"
    if ds_str != "8":
        raise ResourceReadError(
            "malformed", f"Unsupported Gmsh data_size {ds_str!r}; expected 8."
        )
    endian: Literal["<", ">"] = "<"
    if binary:
        if cur.pos + 4 > len(body):
            raise ResourceReadError(
                "malformed", "Binary $MeshFormat missing endianness int32."
            )
        le_one = struct.unpack_from("<i", body, cur.pos)[0]
        be_one = struct.unpack_from(">i", body, cur.pos)[0]
        if le_one == 1:
            endian = "<"
        elif be_one == 1:
            endian = ">"
        else:
            raise ResourceReadError(
                "malformed", "Invalid Gmsh binary endianness sentinel."
            )
    return version, binary, endian


def _parse_physical_names(body: bytes) -> dict[tuple[int, int], str]:
    lines = [ln.strip() for ln in body.decode("utf-8").splitlines() if ln.strip()]
    if not lines:
        return {}
    count = int(lines[0])
    if len(lines) - 1 != count:
        raise ResourceReadError("malformed", "$PhysicalNames count does not match lines.")
    result: dict[tuple[int, int], str] = {}
    for line in lines[1:]:
        parts = line.split(None, 2)
        if len(parts) != 3:
            raise ResourceReadError(
                "malformed", f"Malformed $PhysicalNames entry: {line!r}."
            )
        dim, tag = int(parts[0]), int(parts[1])
        name = parts[2].strip()
        if len(name) >= 2 and name[0] == '"' and name[-1] == '"':
            name = name[1:-1]
        result[(dim, tag)] = name
    return result


def _raise_gmsh_native_error(
    error_kind: _native_codecs.MeshIoErrorKind, message: str
) -> None:
    if error_kind is _native_codecs.MeshIoErrorKind.NONE:
        return
    if error_kind is _native_codecs.MeshIoErrorKind.LIMIT:
        raise ResourceReadError("limit", message or "Gmsh count exceeds policy limit.")
    raise ResourceReadError("malformed", message or "Malformed Gmsh section.")


def _parse_entities_msh4(
    body: bytes, binary: bool, endian: Literal["<", ">"]
) -> list[GmshEntityClassification]:
    native = _native_codecs.gmsh_parse_entities_msh4(
        body, binary=binary, big_endian=(endian == ">")
    )
    if native is not None:
        _raise_gmsh_native_error(native.error_kind, native.error_message)
        phys_list = native.phys_tags.tolist()
        bnd_list = native.bnd_tags.tolist()
        out: list[GmshEntityClassification] = []
        for row in native.entities:
            p_off = int(row["phys_offset"])
            p_cnt = int(row["phys_count"])
            b_off = int(row["bnd_offset"])
            b_cnt = int(row["bnd_count"])
            bmin = row["bounds_min"]
            bmax = row["bounds_max"]
            out.append(
                GmshEntityClassification(
                    int(row["dimension"]),
                    int(row["tag"]),
                    (float(bmin[0]), float(bmin[1]), float(bmin[2])),
                    (float(bmax[0]), float(bmax[1]), float(bmax[2])),
                    physical_tags=tuple(phys_list[p_off : p_off + p_cnt]),
                    boundary_tags=tuple(bnd_list[b_off : b_off + b_cnt]),
                )
            )
        return out

    entities: list[GmshEntityClassification] = []
    if binary:
        cur = _BinaryCursor(body, endian)
        n_pts, n_curv, n_surf, n_vol = cur.unpack("4Q")
        for _ in range(n_pts):
            tag, x, y, z, n_phys = cur.unpack("i3dQ")
            ptags = tuple(int(v) for v in cur.unpack(f"{n_phys}i")) if n_phys else ()
            entities.append(
                GmshEntityClassification(
                    0, int(tag), (x, y, z), (x, y, z), physical_tags=ptags
                )
            )
        for dim, count in ((1, n_curv), (2, n_surf), (3, n_vol)):
            for _ in range(count):
                tag, x0, y0, z0, x1, y1, z1, n_phys = cur.unpack("i6dQ")
                ptags = tuple(int(v) for v in cur.unpack(f"{n_phys}i")) if n_phys else ()
                (n_bnd,) = cur.unpack("Q")
                btags = tuple(int(v) for v in cur.unpack(f"{n_bnd}i")) if n_bnd else ()
                entities.append(
                    GmshEntityClassification(
                        dim,
                        int(tag),
                        (x0, y0, z0),
                        (x1, y1, z1),
                        physical_tags=ptags,
                        boundary_tags=btags,
                    )
                )
        return entities

    tokens = body.decode("ascii").split()
    idx = 0
    if len(tokens) < 4:
        raise ResourceReadError("malformed", "$Entities header is incomplete.")
    n_pts, n_curv, n_surf, n_vol = (int(tokens[i]) for i in range(4))
    idx = 4
    for _ in range(n_pts):
        tag = int(tokens[idx])
        x, y, z = float(tokens[idx + 1]), float(tokens[idx + 2]), float(tokens[idx + 3])
        n_phys = int(tokens[idx + 4])
        idx += 5
        ptags = tuple(int(tokens[idx + k]) for k in range(n_phys))
        idx += n_phys
        entities.append(
            GmshEntityClassification(0, tag, (x, y, z), (x, y, z), physical_tags=ptags)
        )
    for dim, count in ((1, n_curv), (2, n_surf), (3, n_vol)):
        for _ in range(count):
            tag = int(tokens[idx])
            bmin = (
                float(tokens[idx + 1]),
                float(tokens[idx + 2]),
                float(tokens[idx + 3]),
            )
            bmax = (
                float(tokens[idx + 4]),
                float(tokens[idx + 5]),
                float(tokens[idx + 6]),
            )
            n_phys = int(tokens[idx + 7])
            idx += 8
            ptags = tuple(int(tokens[idx + k]) for k in range(n_phys))
            idx += n_phys
            n_bnd = int(tokens[idx])
            idx += 1
            btags = tuple(int(tokens[idx + k]) for k in range(n_bnd))
            idx += n_bnd
            entities.append(
                GmshEntityClassification(
                    dim, tag, bmin, bmax, physical_tags=ptags, boundary_tags=btags
                )
            )
    return entities


def _parse_partitioned_entities_msh4(
    body: bytes, binary: bool, endian: Literal["<", ">"]
) -> list[GmshPartitionedEntity]:
    result: list[GmshPartitionedEntity] = []
    if binary:
        cur = _BinaryCursor(body, endian)
        _n_parts, n_ghosts = cur.unpack("2Q")
        for _ in range(n_ghosts):
            gtag, gpart = cur.unpack("2i")
            result.append(
                GmshPartitionedEntity(0, int(gtag), -1, 0, (int(gpart),), ghost=True)
            )
        n_pts, n_curv, n_surf, n_vol = cur.unpack("4Q")
        for _ in range(n_pts):
            tag, pdim, ptag, n_p = cur.unpack("3iQ")
            parts = tuple(int(v) for v in cur.unpack(f"{n_p}i"))
            x, y, z, n_phys = cur.unpack("3dQ")
            ptags = tuple(int(v) for v in cur.unpack(f"{n_phys}i")) if n_phys else ()
            result.append(
                GmshPartitionedEntity(
                    0,
                    int(tag),
                    int(pdim),
                    int(ptag),
                    parts,
                    (x, y, z),
                    (x, y, z),
                    physical_tags=ptags,
                )
            )
        for dim, count in ((1, n_curv), (2, n_surf), (3, n_vol)):
            for _ in range(count):
                tag, pdim, ptag, n_p = cur.unpack("3iQ")
                parts = tuple(int(v) for v in cur.unpack(f"{n_p}i"))
                x0, y0, z0, x1, y1, z1, n_phys = cur.unpack("6dQ")
                ptags = tuple(int(v) for v in cur.unpack(f"{n_phys}i")) if n_phys else ()
                (n_bnd,) = cur.unpack("Q")
                btags = tuple(int(v) for v in cur.unpack(f"{n_bnd}i")) if n_bnd else ()
                result.append(
                    GmshPartitionedEntity(
                        dim,
                        int(tag),
                        int(pdim),
                        int(ptag),
                        parts,
                        (x0, y0, z0),
                        (x1, y1, z1),
                        physical_tags=ptags,
                        boundary_tags=btags,
                    )
                )
        return result

    tokens = body.decode("ascii").split()
    idx = 0
    _n_parts = int(tokens[idx])
    n_ghosts = int(tokens[idx + 1])
    idx += 2
    for _ in range(n_ghosts):
        gtag, gpart = int(tokens[idx]), int(tokens[idx + 1])
        idx += 2
        result.append(GmshPartitionedEntity(0, gtag, -1, 0, (gpart,), ghost=True))
    n_pts, n_curv, n_surf, n_vol = (int(tokens[idx + k]) for k in range(4))
    idx += 4
    for _ in range(n_pts):
        tag, pdim, ptag, n_p = (
            int(tokens[idx]),
            int(tokens[idx + 1]),
            int(tokens[idx + 2]),
            int(tokens[idx + 3]),
        )
        idx += 4
        parts = tuple(int(tokens[idx + k]) for k in range(n_p))
        idx += n_p
        xyz = (float(tokens[idx]), float(tokens[idx + 1]), float(tokens[idx + 2]))
        n_phys = int(tokens[idx + 3])
        idx += 4
        ptags = tuple(int(tokens[idx + k]) for k in range(n_phys))
        idx += n_phys
        result.append(
            GmshPartitionedEntity(
                0, tag, pdim, ptag, parts, xyz, xyz, physical_tags=ptags
            )
        )
    for dim, count in ((1, n_curv), (2, n_surf), (3, n_vol)):
        for _ in range(count):
            tag, pdim, ptag, n_p = (
                int(tokens[idx]),
                int(tokens[idx + 1]),
                int(tokens[idx + 2]),
                int(tokens[idx + 3]),
            )
            idx += 4
            parts = tuple(int(tokens[idx + k]) for k in range(n_p))
            idx += n_p
            bmin = (float(tokens[idx]), float(tokens[idx + 1]), float(tokens[idx + 2]))
            bmax = (
                float(tokens[idx + 3]),
                float(tokens[idx + 4]),
                float(tokens[idx + 5]),
            )
            n_phys = int(tokens[idx + 6])
            idx += 7
            ptags = tuple(int(tokens[idx + k]) for k in range(n_phys))
            idx += n_phys
            n_bnd = int(tokens[idx])
            idx += 1
            btags = tuple(int(tokens[idx + k]) for k in range(n_bnd))
            idx += n_bnd
            result.append(
                GmshPartitionedEntity(
                    dim,
                    tag,
                    pdim,
                    ptag,
                    parts,
                    bmin,
                    bmax,
                    physical_tags=ptags,
                    boundary_tags=btags,
                )
            )
    return result


def _parse_nodes_msh4(
    body: bytes, binary: bool, endian: Literal["<", ">"], policy: GmshInteropPolicy
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, np.ndarray, np.ndarray]]]:
    native = _native_codecs.gmsh_parse_nodes_msh4(
        body,
        binary=binary,
        big_endian=(endian == ">"),
        max_vertices=policy.maximum_vertices,
    )
    if native is not None:
        _raise_gmsh_native_error(native.error_kind, native.error_message)
        pblocks_out: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for row in native.param_blocks:
            n_off = int(row["node_offset"])
            n_cnt = int(row["node_count"])
            p_dim = int(row["param_dim"])
            v_off = int(row["value_offset"])
            pblocks_out.append(
                (
                    int(row["entity_dim"]),
                    int(row["entity_tag"]),
                    native.param_node_tags[n_off : n_off + n_cnt].copy(),
                    native.param_values[v_off : v_off + n_cnt * p_dim]
                    .reshape((n_cnt, p_dim))
                    .copy(),
                )
            )
        return native.node_tags, native.coords, pblocks_out

    tag_chunks: list[np.ndarray] = []
    coord_chunks: list[np.ndarray] = []
    param_blocks: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    if binary:
        cur = _BinaryCursor(body, endian)
        n_blocks, n_nodes, _min_tag, _max_tag = cur.unpack("4Q")
        if n_nodes > policy.maximum_vertices:
            raise ResourceReadError("limit", "Gmsh node count exceeds maximum_vertices.")
        for _ in range(n_blocks):
            edim, etag, parametric, n_in = cur.unpack("3iQ")
            if n_in == 0:
                continue
            tags = cur.read_array("u8", int(n_in)).astype(np.int64)
            p_dim = int(edim) if parametric else 0
            stride = 3 + p_dim
            raw = cur.read_array("f8", int(n_in) * stride).reshape((int(n_in), stride))
            tag_chunks.append(tags)
            coord_chunks.append(raw[:, :3].copy())
            if parametric and p_dim > 0:
                param_blocks.append((int(edim), int(etag), tags, raw[:, 3:].copy()))
    else:
        tokens = body.decode("ascii").split()
        if len(tokens) < 4:
            raise ResourceReadError("malformed", "$Nodes header is incomplete.")
        n_blocks, n_nodes = int(tokens[0]), int(tokens[1])
        if n_nodes > policy.maximum_vertices:
            raise ResourceReadError("limit", "Gmsh node count exceeds maximum_vertices.")
        idx = 4
        for _ in range(n_blocks):
            edim = int(tokens[idx])
            etag = int(tokens[idx + 1])
            parametric = int(tokens[idx + 2])
            n_in = int(tokens[idx + 3])
            idx += 4
            if n_in == 0:
                continue
            tags = np.asarray([int(tokens[idx + k]) for k in range(n_in)], dtype=np.int64)
            idx += n_in
            p_dim = edim if parametric else 0
            stride = 3 + p_dim
            raw = np.asarray(
                [float(tokens[idx + k]) for k in range(n_in * stride)], dtype=np.float64
            ).reshape((n_in, stride))
            idx += n_in * stride
            tag_chunks.append(tags)
            coord_chunks.append(raw[:, :3].copy())
            if parametric and p_dim > 0:
                param_blocks.append((edim, etag, tags, raw[:, 3:].copy()))
    if not tag_chunks:
        raise ResourceReadError("malformed", "Gmsh $Nodes section contains no nodes.")
    all_tags = np.concatenate(tag_chunks)
    all_coords = np.concatenate(coord_chunks, axis=0)
    if np.unique(all_tags).size != all_tags.size or np.any(all_tags <= 0):
        raise ResourceReadError(
            "malformed", "Gmsh node tags must be unique positive integers."
        )
    return all_tags, all_coords, param_blocks


def _parse_nodes_msh2(
    body: bytes, binary: bool, endian: Literal["<", ">"], policy: GmshInteropPolicy
) -> tuple[np.ndarray, np.ndarray]:
    native = _native_codecs.gmsh_parse_nodes_msh2(
        body,
        binary=binary,
        big_endian=(endian == ">"),
        max_vertices=policy.maximum_vertices,
    )
    if native is not None:
        _raise_gmsh_native_error(native.error_kind, native.error_message)
        return native.node_tags, native.coords

    if binary:
        cur = _BinaryCursor(body, endian)
        n_nodes = int(cur.read_line())
        if n_nodes <= 0 or n_nodes > policy.maximum_vertices:
            raise ResourceReadError("limit", "Gmsh MSH 2.2 node count out of bounds.")
        rec_dt = np.dtype(
            [("tag", endian + "i4"), ("xyz", endian + "f8", (3,))], align=False
        )
        nbytes = n_nodes * rec_dt.itemsize
        if cur.pos + nbytes > len(body):
            raise ResourceReadError(
                "malformed", "Truncated binary MSH 2.2 $Nodes section."
            )
        arr = np.frombuffer(body, dtype=rec_dt, count=n_nodes, offset=cur.pos)
        tags = arr["tag"].astype(np.int64)
        coords = arr["xyz"].astype(np.float64, copy=True)
    else:
        lines = [ln.strip() for ln in body.decode("ascii").splitlines() if ln.strip()]
        if not lines:
            raise ResourceReadError("malformed", "Empty MSH 2.2 $Nodes section.")
        n_nodes = int(lines[0])
        if n_nodes <= 0 or n_nodes > policy.maximum_vertices:
            raise ResourceReadError("limit", "Gmsh MSH 2.2 node count out of bounds.")
        if len(lines) - 1 != n_nodes:
            raise ResourceReadError("malformed", "MSH 2.2 $Nodes line count mismatch.")
        tags = np.empty((n_nodes,), dtype=np.int64)
        coords = np.empty((n_nodes, 3), dtype=np.float64)
        for i, line in enumerate(lines[1:]):
            parts = line.split()
            if len(parts) != 4:
                raise ResourceReadError(
                    "malformed", f"Malformed MSH 2.2 node line: {line!r}."
                )
            tags[i] = int(parts[0])
            coords[i, 0] = float(parts[1])
            coords[i, 1] = float(parts[2])
            coords[i, 2] = float(parts[3])
    if np.unique(tags).size != tags.size or np.any(tags <= 0):
        raise ResourceReadError(
            "malformed", "Gmsh node tags must be unique positive integers."
        )
    return tags, coords


def _parse_elements_msh4(
    body: bytes,
    binary: bool,
    endian: Literal["<", ">"],
    entities: Sequence[GmshEntityClassification],
    partitioned: Sequence[GmshPartitionedEntity],
    policy: GmshInteropPolicy,
) -> list[_RawGmshElementBlock]:
    phys_by_entity: dict[tuple[int, int], tuple[int, ...]] = {
        (e.dimension, e.tag): e.physical_tags for e in entities
    }
    for pe in partitioned:
        if not pe.ghost:
            phys_by_entity[(pe.dimension, pe.tag)] = pe.physical_tags
    native = _native_codecs.gmsh_parse_elements_msh4(
        body,
        binary=binary,
        big_endian=(endian == ">"),
        max_elems=policy.maximum_cells * 4 + 1024,
    )
    if native is not None:
        _raise_gmsh_native_error(native.error_kind, native.error_message)
        blocks_native: list[_RawGmshElementBlock] = []
        for row in native.blocks:
            edim = int(row["entity_dim"])
            etag = int(row["entity_tag"])
            etype = int(row["elem_type"])
            npe = int(row["node_count_per_elem"])
            e_off = int(row["elem_offset"])
            e_cnt = int(row["elem_count"])
            n_off = int(row["node_offset"])
            blocks_native.append(
                _RawGmshElementBlock(
                    edim,
                    etag,
                    phys_by_entity.get((edim, etag), ()),
                    etype,
                    native.elem_tags[e_off : e_off + e_cnt].copy(),
                    native.elem_nodes[n_off : n_off + e_cnt * npe]
                    .reshape((e_cnt, npe))
                    .copy(),
                )
            )
        return blocks_native

    blocks: list[_RawGmshElementBlock] = []
    if binary:
        cur = _BinaryCursor(body, endian)
        n_blocks, n_elems, _min_tag, _max_tag = cur.unpack("4Q")
        if n_elems > policy.maximum_cells * 4 + 1024:
            raise ResourceReadError("limit", "Gmsh element count exceeds maximum_cells.")
        for _ in range(n_blocks):
            edim, etag, etype, n_in = cur.unpack("3iQ")
            if etype not in _GMSH_ELEMENTS:
                raise ResourceReadError(
                    "malformed", f"Unsupported Gmsh element type ID {etype}."
                )
            desc = _GMSH_ELEMENTS[etype]
            if n_in == 0:
                continue
            stride = 1 + desc.node_count
            raw = cur.read_array("u8", int(n_in) * stride).reshape((int(n_in), stride))
            blocks.append(
                _RawGmshElementBlock(
                    int(edim),
                    int(etag),
                    phys_by_entity.get((int(edim), int(etag)), ()),
                    int(etype),
                    raw[:, 0].astype(np.int64),
                    raw[:, 1:].astype(np.int64),
                )
            )
        return blocks

    tokens = body.decode("ascii").split()
    if len(tokens) < 4:
        raise ResourceReadError("malformed", "$Elements header is incomplete.")
    n_blocks, n_elems = int(tokens[0]), int(tokens[1])
    if n_elems > policy.maximum_cells * 4 + 1024:
        raise ResourceReadError("limit", "Gmsh element count exceeds maximum_cells.")
    idx = 4
    for _ in range(n_blocks):
        edim, etag, etype, n_in = (
            int(tokens[idx]),
            int(tokens[idx + 1]),
            int(tokens[idx + 2]),
            int(tokens[idx + 3]),
        )
        idx += 4
        if etype not in _GMSH_ELEMENTS:
            raise ResourceReadError(
                "malformed", f"Unsupported Gmsh element type ID {etype}."
            )
        desc = _GMSH_ELEMENTS[etype]
        if n_in == 0:
            continue
        stride = 1 + desc.node_count
        raw = np.asarray(
            [int(tokens[idx + k]) for k in range(n_in * stride)], dtype=np.int64
        ).reshape((n_in, stride))
        idx += n_in * stride
        blocks.append(
            _RawGmshElementBlock(
                edim,
                etag,
                phys_by_entity.get((edim, etag), ()),
                etype,
                raw[:, 0],
                raw[:, 1:],
            )
        )
    return blocks


def _parse_elements_msh2(
    body: bytes, binary: bool, endian: Literal["<", ">"], policy: GmshInteropPolicy
) -> list[_RawGmshElementBlock]:
    native = _native_codecs.gmsh_parse_elements_msh2(
        body,
        binary=binary,
        big_endian=(endian == ">"),
        max_elems=policy.maximum_cells * 4 + 1024,
    )
    if native is not None:
        _raise_gmsh_native_error(native.error_kind, native.error_message)
        out_blocks: list[_RawGmshElementBlock] = []
        for row in native.blocks:
            ptag = int(row["phys_tag"])
            npe = int(row["node_count_per_elem"])
            e_off = int(row["elem_offset"])
            e_cnt = int(row["elem_count"])
            n_off = int(row["node_offset"])
            out_blocks.append(
                _RawGmshElementBlock(
                    int(row["entity_dim"]),
                    int(row["entity_tag"]),
                    (ptag,) if ptag > 0 else (),
                    int(row["elem_type"]),
                    native.elem_tags[e_off : e_off + e_cnt].copy(),
                    native.elem_nodes[n_off : n_off + e_cnt * npe]
                    .reshape((e_cnt, npe))
                    .copy(),
                )
            )
        return out_blocks

    grouped: dict[
        tuple[int, int, tuple[int, ...], int], tuple[list[int], list[list[int]]]
    ] = {}
    if binary:
        cur = _BinaryCursor(body, endian)
        n_elems = int(cur.read_line())
        if n_elems > policy.maximum_cells * 4 + 1024:
            raise ResourceReadError("limit", "Gmsh MSH 2.2 element count exceeds limit.")
        read_so_far = 0
        while read_so_far < n_elems:
            etype, n_in, n_tags = cur.unpack("3i")
            if etype not in _GMSH_ELEMENTS:
                raise ResourceReadError(
                    "malformed", f"Unsupported Gmsh element type ID {etype}."
                )
            desc = _GMSH_ELEMENTS[etype]
            stride = 1 + n_tags + desc.node_count
            raw = cur.read_array("i4", n_in * stride).reshape((n_in, stride))
            for row in raw:
                el_tag = int(row[0])
                ptag = int(row[1]) if n_tags >= 1 else 0
                etag = int(row[2]) if n_tags >= 2 else 1
                ptags = (ptag,) if ptag > 0 else ()
                key = (desc.dimension, etag, ptags, etype)
                entry = grouped.setdefault(key, ([], []))
                entry[0].append(el_tag)
                entry[1].append([int(v) for v in row[1 + n_tags :].tolist()])
            read_so_far += n_in
    else:
        lines = [ln.strip() for ln in body.decode("ascii").splitlines() if ln.strip()]
        if not lines:
            raise ResourceReadError("malformed", "Empty MSH 2.2 $Elements section.")
        n_elems = int(lines[0])
        if n_elems > policy.maximum_cells * 4 + 1024:
            raise ResourceReadError("limit", "Gmsh MSH 2.2 element count exceeds limit.")
        if len(lines) - 1 != n_elems:
            raise ResourceReadError("malformed", "MSH 2.2 $Elements line count mismatch.")
        for line in lines[1:]:
            ints = [int(v) for v in line.split()]
            el_tag, etype, n_tags = ints[0], ints[1], ints[2]
            if etype not in _GMSH_ELEMENTS:
                raise ResourceReadError(
                    "malformed", f"Unsupported Gmsh element type ID {etype}."
                )
            desc = _GMSH_ELEMENTS[etype]
            ptag = ints[3] if n_tags >= 1 else 0
            etag = ints[4] if n_tags >= 2 else 1
            nodes = ints[3 + n_tags :]
            if len(nodes) != desc.node_count:
                raise ResourceReadError(
                    "malformed", "MSH 2.2 element node count mismatch."
                )
            ptags = (ptag,) if ptag > 0 else ()
            key = (desc.dimension, etag, ptags, etype)
            entry = grouped.setdefault(key, ([], []))
            entry[0].append(el_tag)
            entry[1].append(nodes)
    return [
        _RawGmshElementBlock(
            dim,
            etag,
            ptags,
            etype,
            np.asarray(el_tags, dtype=np.int64),
            np.asarray(node_rows, dtype=np.int64),
        )
        for (dim, etag, ptags, etype), (el_tags, node_rows) in grouped.items()
    ]


def _parse_periodic(
    body: bytes, version: GmshMeshVersion, binary: bool, endian: Literal["<", ">"]
) -> list[GmshPeriodicLink]:
    links: list[GmshPeriodicLink] = []
    if version == "4.1" and binary:
        cur = _BinaryCursor(body, endian)
        (n_links,) = cur.unpack("Q")
        for _ in range(n_links):
            edim, etag, mtag, n_aff = cur.unpack("3iQ")
            aff = (
                cur.read_array("f8", int(n_aff)).reshape((4, 4)) if n_aff == 16 else None
            )
            if n_aff not in (0, 16):
                raise ResourceReadError(
                    "malformed", "Gmsh $Periodic affine count must be 0 or 16."
                )
            (n_pairs,) = cur.unpack("Q")
            pairs = (
                cur.read_array("u8", int(n_pairs) * 2)
                .reshape((int(n_pairs), 2))
                .astype(np.int64)
                if n_pairs
                else np.empty((0, 2), dtype=np.int64)
            )
            links.append(
                GmshPeriodicLink(
                    int(edim), int(etag), int(mtag), pairs, affine_transform=aff
                )
            )
        return links

    tokens = body.decode("ascii").split()
    if not tokens:
        return []
    n_links = int(tokens[0])
    idx = 1
    for _ in range(n_links):
        edim, etag, mtag = int(tokens[idx]), int(tokens[idx + 1]), int(tokens[idx + 2])
        idx += 3
        aff: np.ndarray | None = None
        if version == "2.2":
            if idx < len(tokens) and tokens[idx] == "Affine":
                idx += 1
                aff = np.asarray(
                    [float(tokens[idx + k]) for k in range(16)], dtype=np.float64
                ).reshape((4, 4))
                idx += 16
        else:
            n_aff = int(tokens[idx])
            idx += 1
            if n_aff == 16:
                aff = np.asarray(
                    [float(tokens[idx + k]) for k in range(16)], dtype=np.float64
                ).reshape((4, 4))
                idx += 16
            elif n_aff != 0:
                raise ResourceReadError(
                    "malformed", "Gmsh $Periodic affine count must be 0 or 16."
                )
        n_pairs = int(tokens[idx])
        idx += 1
        pairs = np.asarray(
            [int(tokens[idx + k]) for k in range(2 * n_pairs)], dtype=np.int64
        ).reshape((n_pairs, 2))
        idx += 2 * n_pairs
        links.append(GmshPeriodicLink(edim, etag, mtag, pairs, affine_transform=aff))
    return links


def _parse_field_section(
    body: bytes,
    association: GmshFieldAssociation,
    binary: bool,
    endian: Literal["<", ">"],
) -> GmshFieldStep:
    cur = _BinaryCursor(body, endian)
    n_str = int(cur.read_line())
    str_tags = [cur.read_line().strip('"') for _ in range(n_str)]
    name = str_tags[0] if str_tags and str_tags[0] else f"{association}_field"
    n_real = int(cur.read_line())
    real_tags = [float(cur.read_line()) for _ in range(n_real)]
    time_val = real_tags[0] if real_tags else 0.0
    n_int = int(cur.read_line())
    int_tags = [int(cur.read_line()) for _ in range(n_int)]
    if len(int_tags) < 3:
        raise ResourceReadError(
            "malformed", "Gmsh field data requires at least 3 integer tags."
        )
    step_index, n_comp, n_ents = int_tags[0], int_tags[1], int_tags[2]
    part_index = int_tags[3] if len(int_tags) >= 4 else 0
    if binary:
        remaining = body[cur.pos :]
        if remaining.endswith(b"\r\n"):
            remaining = remaining[:-2]
        elif remaining.endswith(b"\n"):
            remaining = remaining[:-1]
        rec8 = 8 + 8 * n_comp
        rec4 = 4 + 8 * n_comp
        if len(remaining) == n_ents * rec8:
            dt = np.dtype(
                [("tag", endian + "u8"), ("vals", endian + "f8", (n_comp,))], align=False
            )
        elif len(remaining) == n_ents * rec4:
            dt = np.dtype(
                [("tag", endian + "i4"), ("vals", endian + "f8", (n_comp,))], align=False
            )
        else:
            raise ResourceReadError(
                "malformed", "Binary Gmsh field data byte length does not match header."
            )
        arr = np.frombuffer(remaining, dtype=dt, count=n_ents)
        tags = arr["tag"].astype(np.int64)
        vals = arr["vals"].astype(np.float64, copy=True)
    else:
        tags = np.empty((n_ents,), dtype=np.int64)
        vals = np.empty((n_ents, n_comp), dtype=np.float64)
        for i in range(n_ents):
            parts = cur.read_line().split()
            if len(parts) != 1 + n_comp:
                raise ResourceReadError(
                    "malformed", "Gmsh ASCII field row length mismatch."
                )
            tags[i] = int(parts[0])
            for c in range(n_comp):
                vals[i, c] = float(parts[1 + c])
    if n_comp == 1:
        vals = vals.reshape((n_ents,))
    return GmshFieldStep(
        name,
        association,
        time_val,
        step_index,
        tags,
        vals,
        partition_index=part_index,
    )


def _decode_gmsh_bytes(payload: bytes, policy: GmshInteropPolicy) -> _ParsedGmshFile:
    sections = _extract_sections(payload)
    if not sections or sections[0][0] != "MeshFormat":
        raise ResourceReadError("malformed", "Gmsh file must begin with $MeshFormat.")
    version, binary, endian = _parse_mesh_format(sections[0][1])
    physical_names: dict[tuple[int, int], str] = {}
    entities: list[GmshEntityClassification] = []
    partitioned: list[GmshPartitionedEntity] = []
    node_tags: np.ndarray | None = None
    node_coords: np.ndarray | None = None
    param_blocks: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    elem_blocks: list[_RawGmshElementBlock] = []
    periodic_links: list[GmshPeriodicLink] = []
    field_steps: list[GmshFieldStep] = []

    for name, body in sections[1:]:
        if name == "PhysicalNames":
            physical_names.update(_parse_physical_names(body))
        elif name == "Entities" and version == "4.1":
            entities.extend(_parse_entities_msh4(body, binary, endian))
        elif name == "PartitionedEntities" and version == "4.1":
            partitioned.extend(_parse_partitioned_entities_msh4(body, binary, endian))
        elif name == "Nodes":
            if version == "4.1":
                node_tags, node_coords, param_blocks = _parse_nodes_msh4(
                    body, binary, endian, policy
                )
            else:
                node_tags, node_coords = _parse_nodes_msh2(body, binary, endian, policy)
        elif name == "Elements":
            if version == "4.1":
                elem_blocks.extend(
                    _parse_elements_msh4(
                        body, binary, endian, entities, partitioned, policy
                    )
                )
            else:
                elem_blocks.extend(_parse_elements_msh2(body, binary, endian, policy))
        elif name == "Periodic":
            periodic_links.extend(_parse_periodic(body, version, binary, endian))
        elif name == "NodeData":
            field_steps.append(_parse_field_section(body, "node", binary, endian))
        elif name == "ElementData":
            field_steps.append(_parse_field_section(body, "element", binary, endian))

    if node_tags is None or node_coords is None:
        raise ResourceReadError("malformed", "Gmsh file is missing $Nodes section.")
    if not elem_blocks:
        raise ResourceReadError("malformed", "Gmsh file is missing $Elements section.")
    return _ParsedGmshFile(
        version=version,
        binary=binary,
        endian=endian,
        physical_names=physical_names,
        entities=entities,
        partitioned_entities=partitioned,
        node_tags=node_tags,
        node_coords=node_coords,
        parametric_blocks=param_blocks,
        element_blocks=elem_blocks,
        periodic_links=periodic_links,
        field_steps=field_steps,
    )


# ---------------------------------------------------------------------------
# Report & Mesh Assembly Helpers
# ---------------------------------------------------------------------------


def _gmsh_loss(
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


def _gmsh_report(
    source_format: str,
    target_format: str,
    source_id: str,
    target_id: str,
    losses: Sequence[AdapterLoss],
    policy: GmshInteropPolicy,
    *,
    preserved: Sequence[str] = (),
    qualifiers: Mapping[str, str] | Sequence[tuple[str, str]] = (),
) -> AdapterReport:
    changing = tuple(item for item in losses if item.changes_interpretation)
    if changing and not policy.allow_lossy:
        raise AdapterError(
            AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
            "Gmsh interchange requires allow_lossy=True for: "
            + ", ".join(item.path for item in changing)
            + ".",
        )
    waivers = tuple(
        AdapterWaiver(item, "Explicit GmshInteropPolicy.allow_lossy") for item in changing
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
            source_format, qualifiers=qualifiers if source_format == "gmsh-msh" else ()
        ),
        target_profile=AdapterFormatProfile(
            target_format, qualifiers=qualifiers if target_format == "gmsh-msh" else ()
        ),
        capabilities=(
            AdapterCapability("cell_connectivity"),
            AdapterCapability("high_order_geometry"),
            AdapterCapability("cad_entity_classification"),
            AdapterCapability("partitioned_entities"),
            AdapterCapability("periodic_links"),
            AdapterCapability("field_data"),
        ),
    )


def _gmsh_scope(mesh: CellMesh, dimension: int, ids: np.ndarray) -> MeshingScope:
    entity_set = mesh.entity_set(dimension)
    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind.MESH,
        dimension,
        entity_set.entity_set_id,
        np.unique(np.asarray(ids, dtype=np.int64)),
    )


def _assemble_gmsh_mesh_and_zones(
    parsed: _ParsedGmshFile, policy: GmshInteropPolicy
) -> tuple[
    CellMesh,
    CellGeometrySpec,
    int,
    dict[int, int],
    np.ndarray,
    list[MeshZone],
    list[MeshLabel],
]:
    tag_to_point = {int(t): i for i, t in enumerate(parsed.node_tags.tolist())}
    top_dims = [
        _GMSH_ELEMENTS[b.type_id].dimension
        for b in parsed.element_blocks
        if _GMSH_ELEMENTS[b.type_id].dimension > 0
    ]
    if not top_dims:
        raise ResourceReadError(
            "malformed", "Gmsh file contains no positive-dimensional elements."
        )
    top_dim = max(top_dims)
    top_blocks = [
        b for b in parsed.element_blocks if _GMSH_ELEMENTS[b.type_id].dimension == top_dim
    ]
    if sum(b.element_tags.size for b in top_blocks) > policy.maximum_cells:
        raise ResourceReadError("limit", "Gmsh top-dimensional cell count exceeds limit.")

    by_type: dict[
        int, list[tuple[_RawGmshElementBlock, _GmshElementDescriptor, np.ndarray]]
    ] = {}
    is_high_order = False
    corner_chunks: list[np.ndarray] = []
    for blk in top_blocks:
        desc = _GMSH_ELEMENTS[blk.type_id]
        is_high_order = is_high_order or desc.order > 1
        flat = blk.node_tags.reshape((-1,))
        try:
            mapped = np.asarray(
                [tag_to_point[int(t)] for t in flat.tolist()], dtype=np.int64
            ).reshape(blk.node_tags.shape)
        except KeyError as exc:
            raise ResourceReadError(
                "malformed", f"Gmsh element references undeclared node tag {exc}."
            ) from exc
        by_type.setdefault(blk.type_id, []).append((blk, desc, mapped))
        corner_chunks.append(mapped[:, : desc.corner_count].reshape((-1,)))

    corner_points = (
        np.asarray(np.unique(np.concatenate(corner_chunks)), dtype=np.int64)
        if is_high_order
        else np.arange(parsed.node_coords.shape[0], dtype=np.int64)
    )
    point_to_vertex = np.full((parsed.node_coords.shape[0],), -1, dtype=np.int64)
    point_to_vertex[corner_points] = np.arange(corner_points.size, dtype=np.int64)

    coords = parsed.node_coords
    cell_blocks: list[CellBlock] = []
    elements: dict[str, CellGeometryElement] = {}
    routes: dict[str, np.ndarray] = {}
    zone_cells_by_ptag: dict[int, list[np.ndarray]] = {}
    for tid, group in by_type.items():
        desc = group[0][1]
        bname = f"{desc.cell_kind}_type{tid}"
        conn_all = np.concatenate([g[2] for g in group], axis=0)
        etags_all = np.concatenate([g[0].element_tags for g in group], axis=0)
        corners = point_to_vertex[conn_all[:, : desc.corner_count]]
        cell_blocks.append(
            CellBlock(bname, desc.cell_kind, corners, global_ids=etags_all)
        )
        elem_spec = _gmsh_geometry_element(
            desc.cell_kind, desc.order, serendipity=desc.serendipity
        )
        perm = _node_permutation(
            _gmsh_reference_nodes(tid),
            np.asarray(elem_spec.reference_nodes, dtype=np.float64),
        )
        elements[bname] = elem_spec
        routes[bname] = conn_all[:, perm].astype(np.int32)
        for blk, _, _ in group:
            for ptag in blk.physical_tags:
                zone_cells_by_ptag.setdefault(ptag, []).append(blk.element_tags)
    if top_dim == 2:
        cell_blocks.sort(key=lambda b: b.arity)
    mesh = CellMesh(
        coords[corner_points],
        tuple(cell_blocks),
        vertex_global_ids=parsed.node_tags[corner_points],
    )
    geometry = CellGeometrySpec(elements, routes, coords)

    zones_list: list[MeshZone] = []
    labels_list: list[MeshLabel] = []
    used_zone_cells: set[int] = set()
    for ptag in sorted(zone_cells_by_ptag):
        cids = np.unique(np.concatenate(zone_cells_by_ptag[ptag]))
        zname = parsed.physical_names.get((top_dim, ptag), f"physical_{top_dim}_{ptag}")
        scope = _gmsh_scope(mesh, top_dim, cids)
        cid_set = set(cids.tolist())
        if used_zone_cells.isdisjoint(cid_set):
            used_zone_cells.update(cid_set)
            zones_list.append(MeshZone(zname, MeshZoneRole.REGION, scope))
        else:
            labels_list.append(MeshLabel(zname, scope))
    return mesh, geometry, top_dim, tag_to_point, point_to_vertex, zones_list, labels_list


def _assemble_gmsh_lower_dim_sets(
    parsed: _ParsedGmshFile,
    mesh: CellMesh,
    top_dim: int,
    tag_to_point: Mapping[int, int],
    point_to_vertex: np.ndarray,
    labels_list: list[MeshLabel],
) -> list[MeshPatch]:
    use_native = _native_codecs.mesh_io_available("phx_mc_facet_lookup_match")
    facet_map: Mapping[tuple[int, ...], int] | None = (
        None if use_native else _facet_lookup(mesh)
    )
    patch_facets_by_ptag: dict[int, list[int]] = {}
    label_verts_by_ptag: dict[int, list[int]] = {}
    for blk in parsed.element_blocks:
        desc = _GMSH_ELEMENTS[blk.type_id]
        if desc.dimension == top_dim or not blk.physical_tags:
            continue
        if desc.dimension == top_dim - 1:
            if use_native:
                q_off_list = [0]
                q_vert_list: list[int] = []
                for row in blk.node_tags[:, : desc.corner_count]:
                    v_rows = [
                        int(point_to_vertex[tag_to_point[int(t)]]) for t in row.tolist()
                    ]
                    if all(v >= 0 for v in v_rows):
                        q_vert_list.extend(v_rows)
                        q_off_list.append(len(q_vert_list))
                if len(q_off_list) > 1:
                    matched_fids = _match_mesh_facets(
                        mesh,
                        np.asarray(q_off_list, dtype=np.int64),
                        np.asarray(q_vert_list, dtype=np.int32),
                        mode=0,
                        not_found_id=-1,
                    )
                    valid_fids = [int(f) for f in matched_fids.tolist() if f >= 0]
                    if valid_fids:
                        for ptag in blk.physical_tags:
                            patch_facets_by_ptag.setdefault(ptag, []).extend(valid_fids)
            else:
                if facet_map is None:
                    facet_map = _facet_lookup(mesh)
                for row in blk.node_tags[:, : desc.corner_count]:
                    v_rows = [
                        int(point_to_vertex[tag_to_point[int(t)]]) for t in row.tolist()
                    ]
                    fid = (
                        None
                        if any(v < 0 for v in v_rows)
                        else facet_map.get(tuple(sorted(v_rows)))
                    )
                    if fid is not None:
                        for ptag in blk.physical_tags:
                            patch_facets_by_ptag.setdefault(ptag, []).append(fid)
        elif desc.dimension == 0:
            for row in blk.node_tags:
                v_tag = int(row[0])
                if point_to_vertex[tag_to_point[v_tag]] >= 0:
                    for ptag in blk.physical_tags:
                        label_verts_by_ptag.setdefault(ptag, []).append(v_tag)

    patches_list: list[MeshPatch] = []
    for ptag in sorted(patch_facets_by_ptag):
        fids = np.unique(np.asarray(patch_facets_by_ptag[ptag], dtype=np.int64))
        pname = parsed.physical_names.get(
            (top_dim - 1, ptag), f"physical_{top_dim - 1}_{ptag}"
        )
        patches_list.append(MeshPatch(pname, _gmsh_scope(mesh, top_dim - 1, fids)))
    for ptag in sorted(label_verts_by_ptag):
        vids = np.unique(np.asarray(label_verts_by_ptag[ptag], dtype=np.int64))
        lname = parsed.physical_names.get((0, ptag), f"physical_0_{ptag}")
        labels_list.append(MeshLabel(lname, _gmsh_scope(mesh, 0, vids)))
    return patches_list


def _assemble_gmsh_attributes(
    parsed: _ParsedGmshFile,
    mesh: CellMesh,
    top_dim: int,
    losses: list[AdapterLoss],
) -> tuple[MeshAttribute, ...]:
    latest_fields: dict[tuple[str, GmshFieldAssociation], GmshFieldStep] = {}
    for fstep in parsed.field_steps:
        key = (fstep.name, fstep.association)
        prev = latest_fields.get(key)
        if prev is None or fstep.step_index >= prev.step_index:
            latest_fields[key] = fstep
    vertex_id_set = set(np.asarray(mesh.vertex_global_ids, dtype=np.int64).tolist())
    cell_id_set = set(
        np.asarray(mesh.entity_set(top_dim).entity_ids, dtype=np.int64).tolist()
    )
    attributes_list: list[MeshAttribute] = []
    for (_, assoc), fstep in sorted(latest_fields.items()):
        etags = np.asarray(fstep.entity_tags, dtype=np.int64)
        vals = np.asarray(fstep.values, dtype=np.float64)
        target_set = vertex_id_set if assoc == "node" else cell_id_set
        target_dim = 0 if assoc == "node" else top_dim
        keep = np.asarray([int(t) in target_set for t in etags.tolist()], dtype=np.bool_)
        if assoc == "node" and not np.all(keep):
            losses.append(
                _gmsh_loss(
                    f"node_data.{fstep.name}.nonvertex",
                    "import",
                    "Non-vertex node data remains in GmshFieldStep.",
                    changes_interpretation=False,
                )
            )
        if np.any(keep):
            k_tags = etags[keep]
            k_vals = vals[keep]
            order = np.argsort(k_tags, kind="stable")
            attributes_list.append(
                MeshAttribute(
                    fstep.name,
                    MeshAttributeRole.USER,
                    _gmsh_scope(mesh, target_dim, k_tags[order]),
                    k_vals[order],
                )
            )
    return tuple(attributes_list)


def _assemble_gmsh_import(
    parsed: _ParsedGmshFile, policy: GmshInteropPolicy, losses: list[AdapterLoss]
) -> tuple[
    CellMesh,
    CellGeometrySpec,
    tuple[MeshAttribute, ...],
    tuple[MeshZone, ...],
    tuple[MeshLabel, ...],
    tuple[MeshPatch, ...],
]:
    (
        mesh,
        geometry,
        top_dim,
        tag_to_point,
        point_to_vertex,
        zones_list,
        labels_list,
    ) = _assemble_gmsh_mesh_and_zones(parsed, policy)
    patches_list = _assemble_gmsh_lower_dim_sets(
        parsed, mesh, top_dim, tag_to_point, point_to_vertex, labels_list
    )
    zones = validate_mesh_zones(tuple(zones_list))
    labels = validate_mesh_labels(tuple(labels_list))
    attributes = _assemble_gmsh_attributes(parsed, mesh, top_dim, losses)
    return mesh, geometry, attributes, zones, labels, tuple(patches_list)


def read_gmsh_msh4(
    path: str | os.PathLike[str],
    policy: GmshInteropPolicy,
    /,
    *,
    trusted_root: str | os.PathLike[str] | None = None,
) -> GmshImportResult:
    """Read a Gmsh MSH 4.1 or MSH 2.2 (ASCII or Binary) file natively."""
    if not isinstance(policy, GmshInteropPolicy):
        raise TypeError("policy must be GmshInteropPolicy.")
    source = Path(os.fspath(path)).expanduser().absolute()
    open_target: str | os.PathLike[str] = source.name if trusted_root is None else path
    open_root: str | os.PathLike[str] = (
        source.parent if trusted_root is None else trusted_root
    )
    limits = ResourceLimits(
        policy.maximum_file_bytes,
        64,
        policy.maximum_cells + policy.maximum_vertices,
        policy.maximum_cells,
        1024,
    )
    resource = read_bounded_resource(open_target, trusted_root=open_root, limits=limits)
    source_id = content_source_identity("gmsh-msh", resource.manifest.content_sha256)
    parsed = _decode_gmsh_bytes(resource.data, policy)
    losses: list[AdapterLoss] = []
    mesh, geometry, attributes, zones, labels, patches = _assemble_gmsh_import(
        parsed, policy, losses
    )
    param_out = tuple(
        (
            edim,
            etag,
            jnp.asarray(tags, dtype=jnp.int64),
            jnp.asarray(uv, dtype=jnp.float64),
        )
        for edim, etag, tags, uv in parsed.parametric_blocks
    )
    report = _gmsh_report(
        "gmsh-msh",
        "phydrax-cell-mesh",
        source_id,
        mesh.mesh_id,
        losses,
        policy,
        preserved=("nodes", "elements", *(a.name for a in attributes)),
        qualifiers={
            "version": parsed.version,
            "encoding": "binary" if parsed.binary else "ascii",
        },
    )
    return GmshImportResult(
        mesh,
        geometry,
        attributes,
        zones,
        labels,
        patches,
        parsed.entities,
        parsed.partitioned_entities,
        parsed.periodic_links,
        parsed.field_steps,
        param_out,
        parsed.version,
        parsed.binary,
        report,
    )


# ---------------------------------------------------------------------------
# High-Level Writer (MSH 4.1 + MSH 2.2, ASCII + Binary)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _PreparedGmshExport:
    version: GmshMeshVersion
    binary: bool
    physical_names: list[tuple[int, int, str]]
    entities: list[GmshEntityClassification]
    partitioned_entities: list[GmshPartitionedEntity]
    node_tags: np.ndarray
    node_coords: np.ndarray
    element_blocks: list[_RawGmshElementBlock]
    periodic_links: list[GmshPeriodicLink]
    field_steps: list[GmshFieldStep]


def _append_msh4_entities_binary(
    out: bytearray,
    groups: tuple[
        list[GmshEntityClassification],
        list[GmshEntityClassification],
        list[GmshEntityClassification],
        list[GmshEntityClassification],
    ],
) -> None:
    pts, crv, srf, vol = groups
    out.extend(struct.pack("<4Q", len(pts), len(crv), len(srf), len(vol)))
    for e in pts:
        out.extend(struct.pack("<i3dQ", e.tag, *e.bounds_min, len(e.physical_tags)))
        if e.physical_tags:
            out.extend(struct.pack(f"<{len(e.physical_tags)}i", *e.physical_tags))
    for group in (crv, srf, vol):
        for e in group:
            out.extend(
                struct.pack(
                    "<i6dQ", e.tag, *e.bounds_min, *e.bounds_max, len(e.physical_tags)
                )
            )
            if e.physical_tags:
                out.extend(struct.pack(f"<{len(e.physical_tags)}i", *e.physical_tags))
            out.extend(struct.pack("<Q", len(e.boundary_tags)))
            if e.boundary_tags:
                out.extend(struct.pack(f"<{len(e.boundary_tags)}i", *e.boundary_tags))
    out.extend(b"\n")


def _append_msh4_entities_ascii(
    out: bytearray,
    groups: tuple[
        list[GmshEntityClassification],
        list[GmshEntityClassification],
        list[GmshEntityClassification],
        list[GmshEntityClassification],
    ],
) -> None:
    pts, crv, srf, vol = groups
    out.extend(f"{len(pts)} {len(crv)} {len(srf)} {len(vol)}\n".encode("ascii"))
    for e in pts:
        p_str = " ".join(str(p) for p in e.physical_tags)
        tail = f" {p_str}" if p_str else ""
        out.extend(
            f"{e.tag} {e.bounds_min[0]:.17g} {e.bounds_min[1]:.17g} {e.bounds_min[2]:.17g} "
            f"{len(e.physical_tags)}{tail}\n".encode("ascii")
        )
    for group in (crv, srf, vol):
        for e in group:
            p_str = " ".join(str(p) for p in e.physical_tags)
            b_str = " ".join(str(b) for b in e.boundary_tags)
            ptail = f" {p_str}" if p_str else ""
            btail = f" {b_str}" if b_str else ""
            out.extend(
                f"{e.tag} {e.bounds_min[0]:.17g} {e.bounds_min[1]:.17g} {e.bounds_min[2]:.17g} "
                f"{e.bounds_max[0]:.17g} {e.bounds_max[1]:.17g} {e.bounds_max[2]:.17g} "
                f"{len(e.physical_tags)}{ptail} {len(e.boundary_tags)}{btail}\n".encode(
                    "ascii"
                )
            )


def _append_msh4_entities(
    out: bytearray, entities: Sequence[GmshEntityClassification], binary: bool
) -> None:
    if not entities:
        return
    groups = (
        [e for e in entities if e.dimension == 0],
        [e for e in entities if e.dimension == 1],
        [e for e in entities if e.dimension == 2],
        [e for e in entities if e.dimension == 3],
    )
    out.extend(b"$Entities\n")
    if binary:
        _append_msh4_entities_binary(out, groups)
    else:
        _append_msh4_entities_ascii(out, groups)
    out.extend(b"$EndEntities\n")


def _append_msh4_partitioned_binary(
    out: bytearray,
    n_parts: int,
    ghosts: Sequence[GmshPartitionedEntity],
    groups: tuple[
        list[GmshPartitionedEntity],
        list[GmshPartitionedEntity],
        list[GmshPartitionedEntity],
        list[GmshPartitionedEntity],
    ],
) -> None:
    p_pts, p_crv, p_srf, p_vol = groups
    out.extend(struct.pack("<2Q", n_parts, len(ghosts)))
    for g in ghosts:
        out.extend(struct.pack("<2i", g.tag, g.partitions[0]))
    out.extend(struct.pack("<4Q", len(p_pts), len(p_crv), len(p_srf), len(p_vol)))
    for pe in p_pts:
        out.extend(
            struct.pack(
                "<3iQ", pe.tag, pe.parent_dimension, pe.parent_tag, len(pe.partitions)
            )
        )
        out.extend(struct.pack(f"<{len(pe.partitions)}i", *pe.partitions))
        out.extend(struct.pack("<3dQ", *pe.bounds_min, len(pe.physical_tags)))
        if pe.physical_tags:
            out.extend(struct.pack(f"<{len(pe.physical_tags)}i", *pe.physical_tags))
    for group in (p_crv, p_srf, p_vol):
        for pe in group:
            out.extend(
                struct.pack(
                    "<3iQ", pe.tag, pe.parent_dimension, pe.parent_tag, len(pe.partitions)
                )
            )
            out.extend(struct.pack(f"<{len(pe.partitions)}i", *pe.partitions))
            out.extend(
                struct.pack("<6dQ", *pe.bounds_min, *pe.bounds_max, len(pe.physical_tags))
            )
            if pe.physical_tags:
                out.extend(struct.pack(f"<{len(pe.physical_tags)}i", *pe.physical_tags))
            out.extend(struct.pack("<Q", len(pe.boundary_tags)))
            if pe.boundary_tags:
                out.extend(struct.pack(f"<{len(pe.boundary_tags)}i", *pe.boundary_tags))
    out.extend(b"\n")


def _append_msh4_partitioned_ascii(
    out: bytearray,
    n_parts: int,
    ghosts: Sequence[GmshPartitionedEntity],
    groups: tuple[
        list[GmshPartitionedEntity],
        list[GmshPartitionedEntity],
        list[GmshPartitionedEntity],
        list[GmshPartitionedEntity],
    ],
) -> None:
    p_pts, p_crv, p_srf, p_vol = groups
    out.extend(f"{n_parts}\n{len(ghosts)}\n".encode("ascii"))
    for g in ghosts:
        out.extend(f"{g.tag} {g.partitions[0]}\n".encode("ascii"))
    out.extend(f"{len(p_pts)} {len(p_crv)} {len(p_srf)} {len(p_vol)}\n".encode("ascii"))
    for pe in p_pts:
        parts_s = " ".join(str(p) for p in pe.partitions)
        phys_s = " ".join(str(p) for p in pe.physical_tags)
        ptail = f" {phys_s}" if phys_s else ""
        out.extend(
            f"{pe.tag} {pe.parent_dimension} {pe.parent_tag} {len(pe.partitions)} {parts_s} "
            f"{pe.bounds_min[0]:.17g} {pe.bounds_min[1]:.17g} {pe.bounds_min[2]:.17g} "
            f"{len(pe.physical_tags)}{ptail}\n".encode("ascii")
        )
    for group in (p_crv, p_srf, p_vol):
        for pe in group:
            parts_s = " ".join(str(p) for p in pe.partitions)
            phys_s = " ".join(str(p) for p in pe.physical_tags)
            bnd_s = " ".join(str(b) for b in pe.boundary_tags)
            ptail = f" {phys_s}" if phys_s else ""
            btail = f" {bnd_s}" if bnd_s else ""
            out.extend(
                f"{pe.tag} {pe.parent_dimension} {pe.parent_tag} {len(pe.partitions)} {parts_s} "
                f"{pe.bounds_min[0]:.17g} {pe.bounds_min[1]:.17g} {pe.bounds_min[2]:.17g} "
                f"{pe.bounds_max[0]:.17g} {pe.bounds_max[1]:.17g} {pe.bounds_max[2]:.17g} "
                f"{len(pe.physical_tags)}{ptail} {len(pe.boundary_tags)}{btail}\n".encode(
                    "ascii"
                )
            )


def _append_msh4_partitioned(
    out: bytearray, partitioned: Sequence[GmshPartitionedEntity], binary: bool
) -> None:
    if not partitioned:
        return
    ghosts = [pe for pe in partitioned if pe.ghost]
    regular = [pe for pe in partitioned if not pe.ghost]
    n_parts = max((p for pe in partitioned for p in pe.partitions), default=1)
    groups = (
        [pe for pe in regular if pe.dimension == 0],
        [pe for pe in regular if pe.dimension == 1],
        [pe for pe in regular if pe.dimension == 2],
        [pe for pe in regular if pe.dimension == 3],
    )
    out.extend(b"$PartitionedEntities\n")
    if binary:
        _append_msh4_partitioned_binary(out, n_parts, ghosts, groups)
    else:
        _append_msh4_partitioned_ascii(out, n_parts, ghosts, groups)
    out.extend(b"$EndPartitionedEntities\n")


def _append_msh4_nodes(out: bytearray, prep: _PreparedGmshExport) -> None:
    n_nodes = prep.node_tags.size
    min_ntag = int(np.min(prep.node_tags))
    max_ntag = int(np.max(prep.node_tags))
    top_dim = max((b.entity_dim for b in prep.element_blocks), default=3)
    node_etag = prep.element_blocks[0].entity_tag if prep.element_blocks else 1
    out.extend(b"$Nodes\n")
    if prep.binary:
        out.extend(struct.pack("<4Q", 1, n_nodes, min_ntag, max_ntag))
        out.extend(struct.pack("<3iQ", top_dim, node_etag, 0, n_nodes))
        out.extend(np.ascontiguousarray(prep.node_tags, dtype="<u8").tobytes())
        out.extend(np.ascontiguousarray(prep.node_coords, dtype="<f8").tobytes())
        out.extend(b"\n")
    else:
        out.extend(f"1 {n_nodes} {min_ntag} {max_ntag}\n".encode("ascii"))
        out.extend(f"{top_dim} {node_etag} 0 {n_nodes}\n".encode("ascii"))
        for t in prep.node_tags.tolist():
            out.extend(f"{t}\n".encode("ascii"))
        for row in prep.node_coords:
            out.extend(f"{row[0]:.17g} {row[1]:.17g} {row[2]:.17g}\n".encode("ascii"))
    out.extend(b"$EndNodes\n")


def _append_msh4_elements(out: bytearray, prep: _PreparedGmshExport) -> None:
    total_elems = sum(b.element_tags.size for b in prep.element_blocks)
    all_etags = np.concatenate([b.element_tags for b in prep.element_blocks])
    min_etag = int(np.min(all_etags))
    max_etag = int(np.max(all_etags))
    out.extend(b"$Elements\n")
    if prep.binary:
        out.extend(
            struct.pack("<4Q", len(prep.element_blocks), total_elems, min_etag, max_etag)
        )
        for blk in prep.element_blocks:
            out.extend(
                struct.pack(
                    "<3iQ",
                    blk.entity_dim,
                    blk.entity_tag,
                    blk.type_id,
                    blk.element_tags.size,
                )
            )
            combined = np.column_stack((blk.element_tags, blk.node_tags))
            out.extend(np.ascontiguousarray(combined, dtype="<u8").tobytes())
        out.extend(b"\n")
    else:
        out.extend(
            f"{len(prep.element_blocks)} {total_elems} {min_etag} {max_etag}\n".encode(
                "ascii"
            )
        )
        for blk in prep.element_blocks:
            out.extend(
                f"{blk.entity_dim} {blk.entity_tag} {blk.type_id} {blk.element_tags.size}\n".encode(
                    "ascii"
                )
            )
            for et, row in zip(
                blk.element_tags.tolist(), blk.node_tags.tolist(), strict=True
            ):
                nodes_s = " ".join(str(v) for v in row)
                out.extend(f"{et} {nodes_s}\n".encode("ascii"))
    out.extend(b"$EndElements\n")


def _append_msh4_periodic(
    out: bytearray, links: Sequence[GmshPeriodicLink], binary: bool
) -> None:
    if not links:
        return
    out.extend(b"$Periodic\n")
    if binary:
        out.extend(struct.pack("<Q", len(links)))
        for lk in links:
            aff_arr = (
                None
                if lk.affine_transform is None
                else np.asarray(lk.affine_transform, dtype="<f8").reshape((16,))
            )
            out.extend(
                struct.pack(
                    "<3iQ",
                    lk.entity_dimension,
                    lk.entity_tag,
                    lk.master_entity_tag,
                    0 if aff_arr is None else 16,
                )
            )
            if aff_arr is not None:
                out.extend(aff_arr.tobytes())
            pairs = np.asarray(lk.node_pairs, dtype="<u8")
            out.extend(struct.pack("<Q", pairs.shape[0]))
            if pairs.size:
                out.extend(np.ascontiguousarray(pairs).tobytes())
        out.extend(b"\n")
    else:
        out.extend(f"{len(links)}\n".encode("ascii"))
        for lk in links:
            out.extend(
                f"{lk.entity_dimension} {lk.entity_tag} {lk.master_entity_tag}\n".encode(
                    "ascii"
                )
            )
            if lk.affine_transform is None:
                out.extend(b"0\n")
            else:
                flat = np.asarray(lk.affine_transform, dtype=np.float64).reshape((16,))
                out.extend(
                    ("16 " + " ".join(f"{v:.17g}" for v in flat.tolist()) + "\n").encode(
                        "ascii"
                    )
                )
            pairs = np.asarray(lk.node_pairs, dtype=np.int64)
            out.extend(f"{pairs.shape[0]}\n".encode("ascii"))
            for a, b in pairs.tolist():
                out.extend(f"{a} {b}\n".encode("ascii"))
    out.extend(b"$EndPeriodic\n")


def _encode_msh4(prep: _PreparedGmshExport) -> bytes:
    out = bytearray()
    binary = prep.binary
    out.extend(f"$MeshFormat\n4.1 {1 if binary else 0} 8\n".encode("ascii"))
    if binary:
        out.extend(struct.pack("<i", 1))
        out.extend(b"\n")
    out.extend(b"$EndMeshFormat\n")
    if prep.physical_names:
        out.extend(f"$PhysicalNames\n{len(prep.physical_names)}\n".encode("ascii"))
        for dim, tag, name in prep.physical_names:
            out.extend(f'{dim} {tag} "{name}"\n'.encode("utf-8"))
        out.extend(b"$EndPhysicalNames\n")
    _append_msh4_entities(out, prep.entities, binary)
    _append_msh4_partitioned(out, prep.partitioned_entities, binary)
    _append_msh4_nodes(out, prep)
    _append_msh4_elements(out, prep)
    _append_msh4_periodic(out, prep.periodic_links, binary)
    _append_field_sections(out, prep.field_steps, binary)
    return bytes(out)


def _encode_msh2(prep: _PreparedGmshExport) -> bytes:
    out = bytearray()
    binary = prep.binary
    out.extend(f"$MeshFormat\n2.2 {1 if binary else 0} 8\n".encode("ascii"))
    if binary:
        out.extend(struct.pack("<i", 1))
        out.extend(b"\n")
    out.extend(b"$EndMeshFormat\n")
    if prep.physical_names:
        out.extend(f"$PhysicalNames\n{len(prep.physical_names)}\n".encode("ascii"))
        for dim, tag, name in prep.physical_names:
            out.extend(f'{dim} {tag} "{name}"\n'.encode("utf-8"))
        out.extend(b"$EndPhysicalNames\n")

    n_nodes = prep.node_tags.size
    out.extend(f"$Nodes\n{n_nodes}\n".encode("ascii"))
    if binary:
        dt = np.dtype([("tag", "<i4"), ("xyz", "<f8", (3,))], align=False)
        rec = np.empty((n_nodes,), dtype=dt)
        rec["tag"] = prep.node_tags.astype(np.int32)
        rec["xyz"] = prep.node_coords.astype(np.float64)
        out.extend(rec.tobytes())
        out.extend(b"\n")
    else:
        for t, row in zip(prep.node_tags.tolist(), prep.node_coords, strict=True):
            out.extend(f"{t} {row[0]:.17g} {row[1]:.17g} {row[2]:.17g}\n".encode("ascii"))
    out.extend(b"$EndNodes\n")

    total_elems = sum(b.element_tags.size for b in prep.element_blocks)
    out.extend(f"$Elements\n{total_elems}\n".encode("ascii"))
    if binary:
        for blk in prep.element_blocks:
            n_in = blk.element_tags.size
            ptag = blk.physical_tags[0] if blk.physical_tags else 0
            out.extend(struct.pack("<3i", blk.type_id, n_in, 2))
            cols = np.column_stack(
                (
                    blk.element_tags.astype(np.int32),
                    np.full((n_in,), ptag, dtype=np.int32),
                    np.full((n_in,), blk.entity_tag, dtype=np.int32),
                    blk.node_tags.astype(np.int32),
                )
            )
            out.extend(np.ascontiguousarray(cols, dtype="<i4").tobytes())
        out.extend(b"\n")
    else:
        for blk in prep.element_blocks:
            ptag = blk.physical_tags[0] if blk.physical_tags else 0
            for et, row in zip(
                blk.element_tags.tolist(), blk.node_tags.tolist(), strict=True
            ):
                nodes_s = " ".join(str(v) for v in row)
                out.extend(
                    f"{et} {blk.type_id} 2 {ptag} {blk.entity_tag} {nodes_s}\n".encode(
                        "ascii"
                    )
                )
    out.extend(b"$EndElements\n")

    if prep.periodic_links:
        out.extend(f"$Periodic\n{len(prep.periodic_links)}\n".encode("ascii"))
        for lk in prep.periodic_links:
            out.extend(
                f"{lk.entity_dimension} {lk.entity_tag} {lk.master_entity_tag}\n".encode(
                    "ascii"
                )
            )
            if lk.affine_transform is not None:
                flat = np.asarray(lk.affine_transform, dtype=np.float64).reshape((16,))
                out.extend(
                    (
                        "Affine " + " ".join(f"{v:.17g}" for v in flat.tolist()) + "\n"
                    ).encode("ascii")
                )
            pairs = np.asarray(lk.node_pairs, dtype=np.int64)
            out.extend(f"{pairs.shape[0]}\n".encode("ascii"))
            for a, b in pairs.tolist():
                out.extend(f"{a} {b}\n".encode("ascii"))
        out.extend(b"$EndPeriodic\n")

    _append_field_sections(out, prep.field_steps, binary)
    return bytes(out)


def _append_field_sections(
    out: bytearray, field_steps: Sequence[GmshFieldStep], binary: bool
) -> None:
    for fstep in field_steps:
        sec = "NodeData" if fstep.association == "node" else "ElementData"
        tags = np.asarray(fstep.entity_tags, dtype=np.int64)
        vals = np.asarray(fstep.values, dtype=np.float64)
        if vals.ndim == 1:
            vals = vals[:, None]
        n_ents, n_comp = vals.shape
        out.extend(
            f'${sec}\n1\n"{fstep.name}"\n1\n{fstep.time:.17g}\n4\n'
            f"{fstep.step_index}\n{n_comp}\n{n_ents}\n{fstep.partition_index}\n".encode(
                "utf-8"
            )
        )
        if binary:
            dt = np.dtype([("tag", "<u8"), ("vals", "<f8", (n_comp,))], align=False)
            rec = np.empty((n_ents,), dtype=dt)
            rec["tag"] = tags.astype(np.uint64)
            rec["vals"] = vals
            out.extend(rec.tobytes())
            out.extend(b"\n")
        else:
            for t, row in zip(tags.tolist(), vals.tolist(), strict=True):
                v_str = " ".join(f"{v:.17g}" for v in row)
                out.extend(f"{t} {v_str}\n".encode("ascii"))
        out.extend(f"$End{sec}\n".encode("ascii"))


def _prepare_gmsh_nodes_and_conns(
    mesh: CellMesh, geometry: CellGeometrySpec
) -> tuple[
    np.ndarray,
    np.ndarray,
    dict[int, int],
    dict[int, int],
    list[tuple[CellBlock, int, np.ndarray]],
]:
    if any(
        isinstance(b, PolyhedralBlock) or b.cell_kind == "polyhedron" for b in mesh.blocks
    ):
        raise ValueError("Gmsh MSH format does not support arbitrary polyhedral blocks.")
    elements, routes, geom_coords = geometry.resolve(mesh)
    raw_coords = np.asarray(geom_coords, dtype=np.float64)
    if raw_coords.shape[1] > 3:
        raise ValueError("Gmsh MSH supports at most 3 coordinate dimensions.")
    coords3 = np.zeros((raw_coords.shape[0], 3), dtype=np.float64)
    coords3[:, : raw_coords.shape[1]] = raw_coords

    v_gids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    point_tags = np.full((coords3.shape[0],), -1, dtype=np.int64)
    vertex_to_point: dict[int, int] = {}
    gmsh_conns: list[tuple[CellBlock, int, np.ndarray]] = []
    for block, elem, route in zip(mesh.blocks, elements, routes, strict=True):
        if not isinstance(block, CellBlock):
            raise ValueError(
                "Gmsh MSH format does not support arbitrary polyhedral blocks."
            )
        if not isinstance(elem, FiniteElementSpec):
            raise TypeError("Gmsh export requires FiniteElementSpec geometry elements.")
        family = _QUALIFIED_FAMILY.get(block.cell_kind, block.cell_kind)
        key = (family, elem.degree, _is_serendipity_element(elem))
        if key not in _REVERSE_GMSH_ELEMENT:
            raise ValueError(f"Gmsh MSH export does not support cell/order {key!r}.")
        tid = _REVERSE_GMSH_ELEMENT[key]
        perm = _node_permutation(
            np.asarray(elem.reference_nodes, dtype=np.float64), _gmsh_reference_nodes(tid)
        )
        gconn = np.asarray(route, dtype=np.int64)[:, perm]
        gmsh_conns.append((block, tid, gconn))
        bverts = np.asarray(block.vertices, dtype=np.int32)
        for row_i in range(bverts.shape[0]):
            for col_i in range(bverts.shape[1]):
                vertex_to_point[int(bverts[row_i, col_i])] = int(gconn[row_i, col_i])
    if len(vertex_to_point) < v_gids.size and coords3.shape[0] == v_gids.size:
        for vi in range(v_gids.size):
            vertex_to_point.setdefault(vi, vi)
    positive_vids = bool(np.all(v_gids > 0))
    for vi, p_idx in vertex_to_point.items():
        point_tags[p_idx] = int(v_gids[vi]) if positive_vids else int(v_gids[vi]) + 1
    next_ntag = int(np.max(point_tags, initial=0)) + 1
    for pi in range(coords3.shape[0]):
        if point_tags[pi] <= 0:
            point_tags[pi] = next_ntag
            next_ntag += 1
    vertex_gid_to_ntag = {
        int(v_gids[vi]): int(point_tags[p_idx]) for vi, p_idx in vertex_to_point.items()
    }
    return coords3, point_tags, vertex_to_point, vertex_gid_to_ntag, gmsh_conns


def _prepare_gmsh_physical_names(
    zones: Sequence[MeshZone],
    labels: Sequence[MeshLabel],
    patches: Sequence[MeshPatch],
    entities: Sequence[GmshEntityClassification],
    partitioned_entities: Sequence[GmshPartitionedEntity],
) -> tuple[list[tuple[int, int, str]], dict[str, int], dict[str, int], dict[str, int]]:
    phys_names: list[tuple[int, int, str]] = []
    phys_tag_for_zone: dict[str, int] = {}
    phys_tag_for_patch: dict[str, int] = {}
    phys_tag_for_label: dict[str, int] = {}
    existing_ptags = {pt for e in entities for pt in e.physical_tags} | {
        pt for pe in partitioned_entities for pt in pe.physical_tags
    }
    next_ptag = (max(existing_ptags) + 1) if existing_ptags else 1
    for z in zones:
        if not isinstance(z, MeshZone):
            raise TypeError("zones must contain MeshZone values.")
        phys_tag_for_zone[z.name] = next_ptag
        phys_names.append((z.scope.entity_dimension, next_ptag, z.name))
        next_ptag += 1
    for p in patches:
        if not isinstance(p, MeshPatch):
            raise TypeError("patches must contain MeshPatch values.")
        phys_tag_for_patch[p.name] = next_ptag
        phys_names.append((p.scope.entity_dimension, next_ptag, p.name))
        next_ptag += 1
    for lb in labels:
        if not isinstance(lb, MeshLabel):
            raise TypeError("labels must contain MeshLabel values.")
        phys_tag_for_label[lb.name] = next_ptag
        phys_names.append((lb.scope.entity_dimension, next_ptag, lb.name))
        next_ptag += 1
    return phys_names, phys_tag_for_zone, phys_tag_for_patch, phys_tag_for_label


def _prepare_gmsh_top_blocks(
    mesh: CellMesh,
    coords3: np.ndarray,
    point_tags: np.ndarray,
    gmsh_conns: Sequence[tuple[CellBlock, int, np.ndarray]],
    zones: Sequence[MeshZone],
    phys_tag_for_zone: Mapping[str, int],
    out_entities: list[GmshEntityClassification],
    has_supplied_entities: bool,
    next_etag_by_dim: dict[int, int],
) -> tuple[list[_RawGmshElementBlock], dict[int, int], int]:
    top_dim = mesh.topological_dimension
    cell_to_zptag: dict[int, int] = {}
    for z in zones:
        if z.scope.entity_dimension == top_dim:
            pt = phys_tag_for_zone[z.name]
            for cid in np.asarray(z.scope.entity_ids, dtype=np.int64).tolist():
                cell_to_zptag[int(cid)] = pt
    all_cell_gids = np.concatenate(
        [np.asarray(b.global_ids, dtype=np.int64) for b, _, _ in gmsh_conns]
    )
    positive_cids = bool(np.all(all_cell_gids > 0))
    cell_gid_to_etag = {
        int(cid): (int(cid) if positive_cids else int(cid) + 1)
        for cid in all_cell_gids.tolist()
    }
    next_el_tag = max(cell_gid_to_etag.values(), default=0) + 1
    entity_for_top_ptag: dict[int, int] = {}
    for e in out_entities:
        if e.dimension == top_dim:
            for pt in e.physical_tags:
                entity_for_top_ptag.setdefault(pt, e.tag)

    out_elem_blocks: list[_RawGmshElementBlock] = []
    for block, tid, gconn in gmsh_conns:
        bgids = np.asarray(block.global_ids, dtype=np.int64)
        subgroups: dict[int, list[int]] = {}
        for row_i, cid in enumerate(bgids.tolist()):
            subgroups.setdefault(cell_to_zptag.get(int(cid), 0), []).append(row_i)
        for ptag, rows in subgroups.items():
            row_arr = np.asarray(rows, dtype=np.int64)
            sel_conn = point_tags[gconn[row_arr]]
            sel_etags = np.asarray(
                [cell_gid_to_etag[int(bgids[r])] for r in rows], dtype=np.int64
            )
            etag = entity_for_top_ptag.get(ptag)
            if etag is None:
                etag = next_etag_by_dim[top_dim]
                next_etag_by_dim[top_dim] += 1
                entity_for_top_ptag[ptag] = etag
                if not has_supplied_entities:
                    pts_used = coords3[gconn[row_arr].reshape((-1,))]
                    out_entities.append(
                        GmshEntityClassification(
                            top_dim,
                            etag,
                            tuple(float(v) for v in np.min(pts_used, axis=0)),
                            tuple(float(v) for v in np.max(pts_used, axis=0)),
                            physical_tags=(ptag,) if ptag > 0 else (),
                        )
                    )
            out_elem_blocks.append(
                _RawGmshElementBlock(
                    top_dim, etag, (ptag,) if ptag > 0 else (), tid, sel_etags, sel_conn
                )
            )
    return out_elem_blocks, cell_gid_to_etag, next_el_tag


def _append_gmsh_patch_blocks(
    mesh: CellMesh,
    coords3: np.ndarray,
    point_tags: np.ndarray,
    vertex_to_point: Mapping[int, int],
    patches: Sequence[MeshPatch],
    phys_tag_for_patch: Mapping[str, int],
    out_elem_blocks: list[_RawGmshElementBlock],
    out_entities: list[GmshEntityClassification],
    has_supplied_entities: bool,
    next_etag_by_dim: dict[int, int],
    next_el_tag: int,
    losses: list[AdapterLoss],
) -> int:
    top_dim = mesh.topological_dimension
    facet_verts_by_id: dict[int, tuple[int, ...]] = {
        fid: fverts for fverts, fid in _facet_lookup(mesh).items()
    }
    arity_to_tid = {1: 15, 2: 1, 3: 2, 4: 3}
    for patch in patches:
        if patch.scope.entity_dimension != top_dim - 1:
            losses.append(
                _gmsh_loss(
                    f"patch.{patch.name}",
                    "export",
                    "Gmsh boundary patches must have codimension 1.",
                )
            )
            continue
        ptag = phys_tag_for_patch[patch.name]
        fids = np.asarray(patch.scope.entity_ids, dtype=np.int64).tolist()
        by_arity: dict[int, list[list[int]]] = {}
        all_p_pts: list[int] = []
        for fid in fids:
            v_tuple = facet_verts_by_id[int(fid)]
            all_p_pts.extend(v_tuple)
            by_arity.setdefault(len(v_tuple), []).append(
                [int(point_tags[vertex_to_point[v]]) for v in v_tuple]
            )
        etag = next_etag_by_dim[top_dim - 1]
        next_etag_by_dim[top_dim - 1] += 1
        for arity, rows_ntags in by_arity.items():
            arr_n = np.asarray(rows_ntags, dtype=np.int64)
            etags_f = np.arange(next_el_tag, next_el_tag + arr_n.shape[0], dtype=np.int64)
            next_el_tag += arr_n.shape[0]
            out_elem_blocks.append(
                _RawGmshElementBlock(
                    top_dim - 1, etag, (ptag,), arity_to_tid.get(arity, 3), etags_f, arr_n
                )
            )
        if not has_supplied_entities and all_p_pts:
            pts_used = coords3[[vertex_to_point[v] for v in set(all_p_pts)]]
            out_entities.append(
                GmshEntityClassification(
                    top_dim - 1,
                    etag,
                    tuple(float(v) for v in np.min(pts_used, axis=0)),
                    tuple(float(v) for v in np.max(pts_used, axis=0)),
                    physical_tags=(ptag,),
                )
            )
    return next_el_tag


def _append_gmsh_label_blocks(
    mesh: CellMesh,
    coords3: np.ndarray,
    vertex_to_point: Mapping[int, int],
    vertex_gid_to_ntag: Mapping[int, int],
    labels: Sequence[MeshLabel],
    phys_tag_for_label: Mapping[str, int],
    out_elem_blocks: list[_RawGmshElementBlock],
    out_entities: list[GmshEntityClassification],
    has_supplied_entities: bool,
    next_etag_by_dim: dict[int, int],
    next_el_tag: int,
    losses: list[AdapterLoss],
) -> None:
    v_gids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    for lb in labels:
        if lb.scope.entity_dimension != 0:
            losses.append(
                _gmsh_loss(
                    f"label.{lb.name}",
                    "export",
                    "Gmsh label export supports dimension-0 vertex labels.",
                )
            )
            continue
        ptag = phys_tag_for_label[lb.name]
        vids = np.asarray(lb.scope.entity_ids, dtype=np.int64).tolist()
        ntags = np.asarray([[vertex_gid_to_ntag[int(v)]] for v in vids], dtype=np.int64)
        etag = next_etag_by_dim[0]
        next_etag_by_dim[0] += 1
        etags_p = np.arange(next_el_tag, next_el_tag + ntags.shape[0], dtype=np.int64)
        next_el_tag += ntags.shape[0]
        out_elem_blocks.append(_RawGmshElementBlock(0, etag, (ptag,), 15, etags_p, ntags))
        if not has_supplied_entities:
            p0 = coords3[vertex_to_point[int(np.flatnonzero(v_gids == vids[0])[0])]]
            xyz = (float(p0[0]), float(p0[1]), float(p0[2]))
            out_entities.append(
                GmshEntityClassification(0, etag, xyz, xyz, physical_tags=(ptag,))
            )


def _prepare_gmsh_field_steps(
    attributes: Sequence[MeshAttribute],
    field_steps: Sequence[GmshFieldStep],
    top_dim: int,
    vertex_gid_to_ntag: Mapping[int, int],
    cell_gid_to_etag: Mapping[int, int],
    losses: list[AdapterLoss],
) -> list[GmshFieldStep]:
    out_fields: list[GmshFieldStep] = list(field_steps)
    existing_fnames = {(fs.name, fs.association) for fs in out_fields}
    for attr in attributes:
        if not isinstance(attr, MeshAttribute):
            raise TypeError("attributes must contain MeshAttribute values.")
        edim = attr.scope.entity_dimension
        if edim == 0:
            assoc: GmshFieldAssociation = "node"
            id_map = vertex_gid_to_ntag
        elif edim == top_dim:
            assoc = "element"
            id_map = cell_gid_to_etag
        else:
            losses.append(
                _gmsh_loss(
                    f"attribute.{attr.name}",
                    "export",
                    "Gmsh field sections support nodal and top-cell attributes only.",
                )
            )
            continue
        if (attr.name, assoc) in existing_fnames:
            continue
        etags = np.asarray(
            [
                id_map[int(gid)]
                for gid in np.asarray(attr.scope.entity_ids, dtype=np.int64).tolist()
            ],
            dtype=np.int64,
        )
        vals = np.asarray(attr.values, dtype=np.float64)
        if vals.ndim == 2 and vals.shape[1] not in (1, 3, 9):
            if vals.shape[1] == 2:
                padded = np.zeros((vals.shape[0], 3), dtype=np.float64)
                padded[:, :2] = vals
                vals = padded
            else:
                losses.append(
                    _gmsh_loss(
                        f"attribute.{attr.name}",
                        "export",
                        f"Gmsh fields support 1, 3, or 9 components; got {vals.shape[1]}.",
                    )
                )
                continue
        out_fields.append(GmshFieldStep(attr.name, assoc, 0.0, 0, etags, vals))
    return out_fields


def _prepare_gmsh_export(
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    attributes: Sequence[MeshAttribute],
    zones: Sequence[MeshZone],
    labels: Sequence[MeshLabel],
    patches: Sequence[MeshPatch],
    entities: Sequence[GmshEntityClassification],
    partitioned_entities: Sequence[GmshPartitionedEntity],
    periodic_links: Sequence[GmshPeriodicLink],
    field_steps: Sequence[GmshFieldStep],
    binary: bool,
    version: GmshMeshVersion,
    losses: list[AdapterLoss],
) -> _PreparedGmshExport:
    (
        coords3,
        point_tags,
        vertex_to_point,
        vertex_gid_to_ntag,
        gmsh_conns,
    ) = _prepare_gmsh_nodes_and_conns(mesh, geometry)
    (
        phys_names,
        phys_tag_for_zone,
        phys_tag_for_patch,
        phys_tag_for_label,
    ) = _prepare_gmsh_physical_names(
        zones, labels, patches, entities, partitioned_entities
    )
    out_entities: list[GmshEntityClassification] = list(entities)
    has_supplied_entities = bool(out_entities)
    next_etag_by_dim = {
        d: max((e.tag for e in out_entities if e.dimension == d), default=0) + 1
        for d in range(4)
    }
    out_elem_blocks, cell_gid_to_etag, next_el_tag = _prepare_gmsh_top_blocks(
        mesh,
        coords3,
        point_tags,
        gmsh_conns,
        zones,
        phys_tag_for_zone,
        out_entities,
        has_supplied_entities,
        next_etag_by_dim,
    )
    next_el_tag = _append_gmsh_patch_blocks(
        mesh,
        coords3,
        point_tags,
        vertex_to_point,
        patches,
        phys_tag_for_patch,
        out_elem_blocks,
        out_entities,
        has_supplied_entities,
        next_etag_by_dim,
        next_el_tag,
        losses,
    )
    _append_gmsh_label_blocks(
        mesh,
        coords3,
        vertex_to_point,
        vertex_gid_to_ntag,
        labels,
        phys_tag_for_label,
        out_elem_blocks,
        out_entities,
        has_supplied_entities,
        next_etag_by_dim,
        next_el_tag,
        losses,
    )
    out_fields = _prepare_gmsh_field_steps(
        attributes,
        field_steps,
        mesh.topological_dimension,
        vertex_gid_to_ntag,
        cell_gid_to_etag,
        losses,
    )
    if version == "2.2":
        if entities:
            losses.append(
                _gmsh_loss(
                    "entities",
                    "export",
                    "MSH 2.2 does not support $Entities CAD classification.",
                )
            )
        if partitioned_entities:
            losses.append(
                _gmsh_loss(
                    "partitioned_entities",
                    "export",
                    "MSH 2.2 does not support $PartitionedEntities.",
                )
            )
    return _PreparedGmshExport(
        version=version,
        binary=bool(binary),
        physical_names=phys_names,
        entities=out_entities,
        partitioned_entities=list(partitioned_entities),
        node_tags=point_tags,
        node_coords=coords3,
        element_blocks=out_elem_blocks,
        periodic_links=list(periodic_links),
        field_steps=out_fields,
    )


def write_gmsh_msh4(
    path: str | os.PathLike[str],
    mesh: CellMesh,
    policy: GmshInteropPolicy,
    /,
    *,
    geometry: CellGeometrySpec | None = None,
    attributes: Sequence[MeshAttribute] = (),
    zones: Sequence[MeshZone] = (),
    labels: Sequence[MeshLabel] = (),
    patches: Sequence[MeshPatch] = (),
    entities: Sequence[GmshEntityClassification] = (),
    partitioned_entities: Sequence[GmshPartitionedEntity] = (),
    periodic_links: Sequence[GmshPeriodicLink] = (),
    binary: bool = False,
    mesh_version: GmshMeshVersion = "4.1",
    field_steps: Sequence[GmshFieldStep] = (),
) -> GmshExportResult:
    """Write a Phydrax CellMesh to Gmsh MSH 4.1 or MSH 2.2 (ASCII or Binary)."""
    if not isinstance(mesh, CellMesh):
        raise TypeError("mesh must be CellMesh.")
    if not isinstance(policy, GmshInteropPolicy):
        raise TypeError("policy must be GmshInteropPolicy.")
    version = parse(mesh_version, GmshMeshVersion, "mesh_version")
    geom = CellGeometrySpec.affine(mesh) if geometry is None else geometry
    if not isinstance(geom, CellGeometrySpec):
        raise TypeError("geometry must be CellGeometrySpec or None.")
    losses: list[AdapterLoss] = []
    prep = _prepare_gmsh_export(
        mesh,
        geom,
        attributes,
        zones,
        labels,
        patches,
        entities,
        partitioned_entities,
        periodic_links,
        field_steps,
        bool(binary),
        version,
        losses,
    )
    qualifiers = {
        "version": version,
        "encoding": "binary" if binary else "ascii",
    }
    _gmsh_report(
        "phydrax-cell-mesh",
        "gmsh-msh",
        mesh.mesh_id,
        "staged",
        losses,
        policy,
        qualifiers=qualifiers,
    )
    match version:
        case "4.1":
            payload = _encode_msh4(prep)
        case "2.2":
            payload = _encode_msh2(prep)
        case _:
            assert_never(version)
    destination = Path(os.fspath(path)).expanduser().absolute()
    receipt = publish_bytes(
        destination,
        payload,
        maximum_bytes=policy.maximum_file_bytes,
        mode="atomic_replace",
    )
    report = _gmsh_report(
        "phydrax-cell-mesh",
        "gmsh-msh",
        mesh.mesh_id,
        receipt.receipt_id,
        losses,
        policy,
        preserved=("nodes", "elements", *(fs.name for fs in prep.field_steps)),
        qualifiers=qualifiers,
    )
    return GmshExportResult(destination, version, bool(binary), report)


# ---------------------------------------------------------------------------
# Native Byte-Level NativeMeshData Bridge (MSH 4.1 & MSH 2.2, ASCII & Binary)
# ---------------------------------------------------------------------------

_GMSH_TYPE_TO_CELL: Mapping[int, str] = MappingProxyType(
    {
        15: "vertex",
        1: "line",
        8: "line3",
        26: "line4",
        27: "line5",
        2: "triangle",
        9: "triangle6",
        21: "triangle10",
        23: "triangle15",
        3: "quad",
        16: "quad8",
        10: "quad9",
        36: "quad16",
        37: "quad25",
        4: "tetra",
        11: "tetra10",
        29: "tetra20",
        30: "tetra35",
        5: "hexahedron",
        17: "hexahedron20",
        12: "hexahedron27",
        92: "hexahedron64",
        93: "hexahedron125",
        6: "wedge",
        18: "wedge15",
        13: "wedge18",
        90: "wedge40",
        7: "pyramid",
        19: "pyramid13",
        14: "pyramid14",
        118: "pyramid30",
    }
)

_CELL_TO_GMSH_TYPE: Mapping[str, int] = MappingProxyType(
    {cell_type: tid for tid, cell_type in _GMSH_TYPE_TO_CELL.items()}
)

_VTK_LAGRANGE_TO_GMSH_KIND: Mapping[str, str] = MappingProxyType(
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

_GMSH_DTYPE_TAG_PREFIX = "phydrax:dtype:"
_GMSH_SHAPE_TAG_PREFIX = "phydrax:shape:"
_GMSH_RESERVED_CELL_DATA = frozenset(("gmsh:physical", "gmsh:geometrical"))


@dataclass(slots=True)
class _RawGmshFieldSection:
    name: str
    association: GmshFieldAssociation
    time: float
    step_index: int
    partition_index: int
    entity_tags: np.ndarray
    values: np.ndarray
    string_tags: tuple[str, ...]


@lru_cache(maxsize=64)
def _gmsh_to_table_permutation(type_id: int, /) -> np.ndarray:
    if type_id == 15:
        return np.asarray((0,), dtype=np.int32)
    cell_type = _GMSH_TYPE_TO_CELL[type_id]
    return _node_permutation(
        _gmsh_reference_nodes(type_id),
        meshio_reference_nodes(cell_type),
    )


def _table_to_gmsh_type_and_perm(cell_type: str, width: int, /) -> tuple[int, np.ndarray]:
    if cell_type in _CELL_TO_GMSH_TYPE:
        tid = _CELL_TO_GMSH_TYPE[cell_type]
        expected = _GMSH_ELEMENTS[tid].node_count
        if width != expected:
            raise ValueError(
                f"Gmsh cell type {cell_type!r} expects {expected} nodes, got {width}."
            )
        inv = np.argsort(_gmsh_to_table_permutation(tid)).astype(np.int32)
        return tid, inv
    if cell_type in _VTK_LAGRANGE_TO_GMSH_KIND:
        kind = _VTK_LAGRANGE_TO_GMSH_KIND[cell_type]
        for (k, order, ser), tid in _REVERSE_GMSH_ELEMENT.items():
            if k == kind and not ser and _GMSH_ELEMENTS[tid].node_count == width:
                src_nodes = vtk_lagrange_reference_nodes(kind, order)
                return tid, _node_permutation(src_nodes, _gmsh_reference_nodes(tid))
        raise ValueError(
            f"Unsupported Gmsh Lagrange cell {cell_type!r} with {width} nodes."
        )
    raise ValueError(f"Unsupported Gmsh cell type {cell_type!r}.")


def _strip_gmsh_quotes(value: str, /) -> str:
    if len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        return value[1:-1]
    return value


def _parse_field_section_raw(
    body: bytes,
    association: GmshFieldAssociation,
    binary: bool,
    endian: Literal["<", ">"],
    /,
) -> _RawGmshFieldSection:
    cur = _BinaryCursor(body, endian)
    n_str = int(cur.read_line())
    str_tags = tuple(_strip_gmsh_quotes(cur.read_line()) for _ in range(n_str))
    name = str_tags[0] if str_tags and str_tags[0] else f"{association}_field"
    n_real = int(cur.read_line())
    real_tags = [float(cur.read_line()) for _ in range(n_real)]
    time_val = real_tags[0] if real_tags else 0.0
    n_int = int(cur.read_line())
    int_tags = [int(cur.read_line()) for _ in range(n_int)]
    if len(int_tags) < 3:
        raise ResourceReadError(
            "malformed", "Gmsh field data requires at least 3 integer tags."
        )
    step_index, n_comp, n_ents = int_tags[0], int_tags[1], int_tags[2]
    part_index = int_tags[3] if len(int_tags) >= 4 else 0
    if n_ents == 0:
        return _RawGmshFieldSection(
            name,
            association,
            time_val,
            step_index,
            part_index,
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, n_comp), dtype=np.float64),
            str_tags,
        )
    if binary:
        tags, vals = _parse_binary_field_rows(body[cur.pos :], n_ents, n_comp, endian)
    else:
        tags, vals = _parse_ascii_field_rows(cur, n_ents, n_comp)
    return _RawGmshFieldSection(
        name, association, time_val, step_index, part_index, tags, vals, str_tags
    )


def _parse_binary_field_rows(
    remaining: bytes,
    n_ents: int,
    n_comp: int,
    endian: Literal["<", ">"],
    /,
) -> tuple[np.ndarray, np.ndarray]:
    if remaining.endswith(b"\r\n"):
        remaining = remaining[:-2]
    elif remaining.endswith(b"\n"):
        remaining = remaining[:-1]
    rec8 = 8 + 8 * n_comp
    rec4 = 4 + 8 * n_comp
    if len(remaining) == n_ents * rec8:
        dt = np.dtype(
            [("tag", endian + "u8"), ("vals", endian + "f8", (n_comp,))], align=False
        )
    elif len(remaining) == n_ents * rec4:
        dt = np.dtype(
            [("tag", endian + "i4"), ("vals", endian + "f8", (n_comp,))], align=False
        )
    else:
        raise ResourceReadError(
            "malformed", "Binary Gmsh field data byte length does not match header."
        )
    arr = np.frombuffer(remaining, dtype=dt, count=n_ents)
    tags = arr["tag"].astype(np.int64)
    vals = np.asarray(arr["vals"], dtype=np.float64).reshape((n_ents, n_comp)).copy()
    return tags, vals


def _parse_ascii_field_rows(
    cur: _BinaryCursor, n_ents: int, n_comp: int, /
) -> tuple[np.ndarray, np.ndarray]:
    tags = np.empty((n_ents,), dtype=np.int64)
    vals = np.empty((n_ents, n_comp), dtype=np.float64)
    for idx in range(n_ents):
        parts = cur.read_line().split()
        if len(parts) != 1 + n_comp:
            raise ResourceReadError("malformed", "Gmsh ASCII field row length mismatch.")
        tags[idx] = int(parts[0])
        for comp in range(n_comp):
            vals[idx, comp] = float(parts[1 + comp])
    return tags, vals


def _decode_gmsh_field_hints(
    string_tags: Sequence[str], /
) -> tuple[np.dtype[Any] | None, tuple[int, ...] | None]:
    dtype_hint: np.dtype[Any] | None = None
    shape_hint: tuple[int, ...] | None = None
    for tag in string_tags[1:]:
        if tag.startswith(_GMSH_DTYPE_TAG_PREFIX):
            spec = tag[len(_GMSH_DTYPE_TAG_PREFIX) :].strip()
            if spec:
                dtype_hint = np.dtype(spec)
        elif tag.startswith(_GMSH_SHAPE_TAG_PREFIX):
            spec = tag[len(_GMSH_SHAPE_TAG_PREFIX) :].strip()
            shape_hint = tuple(int(tok) for tok in spec.split(",") if tok)
    return dtype_hint, shape_hint


def _restore_gmsh_field_array(
    vals_2d: np.ndarray,
    dtype_hint: np.dtype[Any] | None,
    shape_hint: tuple[int, ...] | None,
    /,
) -> np.ndarray:
    n_ents = vals_2d.shape[0]
    if shape_hint is not None:
        raw_comp = int(np.prod(shape_hint)) if shape_hint else 1
        if raw_comp > vals_2d.shape[1]:
            raise ValueError("Gmsh field shape tag exceeds stored component count.")
        shaped = vals_2d[:, :raw_comp].reshape((n_ents, *shape_hint))
    elif vals_2d.shape[1] == 1:
        shaped = vals_2d.reshape((n_ents,))
    else:
        shaped = vals_2d
    if dtype_hint is None or dtype_hint == np.dtype(np.float64):
        return np.asarray(shaped, dtype=np.float64)
    if dtype_hint == np.dtype(np.bool_):
        if np.all(np.isfinite(shaped)) and np.all((shaped == 0.0) | (shaped == 1.0)):
            return shaped.astype(np.bool_)
        return np.asarray(shaped, dtype=np.float64)
    if dtype_hint.kind in "iu":
        if np.all(np.isfinite(shaped)) and np.array_equal(shaped, np.trunc(shaped)):
            return shaped.astype(dtype_hint)
        return np.asarray(shaped, dtype=np.float64)
    if dtype_hint.kind == "f":
        return shaped.astype(dtype_hint)
    return np.asarray(shaped, dtype=np.float64)


def _msh2_has_geometrical_tags(
    body: bytes, binary: bool, endian: Literal["<", ">"], /
) -> bool:
    if binary:
        cur = _BinaryCursor(body, endian)
        n_elems = int(cur.read_line())
        if n_elems <= 0:
            return False
        _, _, n_tags = cur.unpack("3i")
        return int(n_tags) >= 2
    lines = [ln.strip() for ln in body.decode("ascii").splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    parts = lines[1].split()
    return len(parts) >= 3 and int(parts[2]) >= 2


def _parse_native_gmsh_nodes(
    body: bytes,
    version: GmshMeshVersion,
    binary: bool,
    endian: Literal["<", ">"],
    policy: GmshInteropPolicy,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    if version == "4.1":
        if binary:
            cur = _BinaryCursor(body, endian)
            _, n_nodes, _, _ = cur.unpack("4Q")
            if int(n_nodes) == 0:
                return np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
        else:
            tokens = body.decode("ascii").split()
            if len(tokens) >= 2 and int(tokens[1]) == 0:
                return np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
        tags, coords, _ = _parse_nodes_msh4(body, binary, endian, policy)
        return tags, coords
    if binary:
        cur = _BinaryCursor(body, endian)
        if int(cur.read_line()) == 0:
            return np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
    else:
        lines = [ln.strip() for ln in body.decode("ascii").splitlines() if ln.strip()]
        if lines and int(lines[0]) == 0:
            return np.zeros((0,), dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
    return _parse_nodes_msh2(body, binary, endian, policy)


def _parse_native_gmsh_elements(
    body: bytes,
    version: GmshMeshVersion,
    binary: bool,
    endian: Literal["<", ">"],
    entities: Sequence[GmshEntityClassification],
    partitioned: Sequence[GmshPartitionedEntity],
    policy: GmshInteropPolicy,
    /,
) -> tuple[list[_RawGmshElementBlock], bool]:
    if version == "4.1":
        if binary:
            cur = _BinaryCursor(body, endian)
            _, n_elems, _, _ = cur.unpack("4Q")
            if int(n_elems) == 0:
                return [], bool(entities)
        else:
            tokens = body.decode("ascii").split()
            if len(tokens) >= 2 and int(tokens[1]) == 0:
                return [], bool(entities)
        return (
            _parse_elements_msh4(body, binary, endian, entities, partitioned, policy),
            True,
        )
    has_geom = _msh2_has_geometrical_tags(body, binary, endian)
    if binary:
        cur = _BinaryCursor(body, endian)
        if int(cur.read_line()) == 0:
            return [], has_geom
    else:
        lines = [ln.strip() for ln in body.decode("ascii").splitlines() if ln.strip()]
        if lines and int(lines[0]) == 0:
            return [], has_geom
    return _parse_elements_msh2(body, binary, endian, policy), has_geom


def _assemble_native_gmsh_blocks(
    elem_blocks: Sequence[_RawGmshElementBlock],
    tag_to_point: Mapping[int, int],
    physical_names: Mapping[tuple[int, int], str],
    /,
) -> tuple[
    tuple[NativeCellBlock, ...],
    dict[int, tuple[int, int]],
    list[np.ndarray],
    list[np.ndarray],
    dict[str, tuple[np.ndarray, ...]],
    bool,
]:
    if not elem_blocks:
        empty_sets: dict[str, tuple[np.ndarray, ...]] = {
            name: () for name in physical_names.values()
        }
        return (), {}, [], [], empty_sets, False
    mapped_nodes: list[np.ndarray] = []
    etag_parts: list[np.ndarray] = []
    type_parts: list[np.ndarray] = []
    blk_idx_parts: list[np.ndarray] = []
    row_idx_parts: list[np.ndarray] = []
    for b_idx, blk in enumerate(elem_blocks):
        flat = blk.node_tags.reshape((-1,))
        try:
            mapped = np.asarray(
                [tag_to_point[int(t)] for t in flat.tolist()], dtype=np.int64
            ).reshape(blk.node_tags.shape)
        except KeyError as exc:
            raise ValueError(
                f"Gmsh element references undeclared node tag {exc}."
            ) from exc
        mapped_nodes.append(mapped)
        count = blk.element_tags.shape[0]
        etag_parts.append(blk.element_tags)
        type_parts.append(np.full((count,), blk.type_id, dtype=np.int64))
        blk_idx_parts.append(np.full((count,), b_idx, dtype=np.int64))
        row_idx_parts.append(np.arange(count, dtype=np.int64))

    all_etags = np.concatenate(etag_parts)
    all_types = np.concatenate(type_parts)
    all_bidx = np.concatenate(blk_idx_parts)
    all_ridx = np.concatenate(row_idx_parts)
    order = np.argsort(all_etags, kind="stable")
    s_etags = all_etags[order]
    s_types = all_types[order]
    s_bidx = all_bidx[order]
    s_ridx = all_ridx[order]

    blocks_out: list[NativeCellBlock] = []
    phys_arrays: list[np.ndarray] = []
    geom_arrays: list[np.ndarray] = []
    elem_tag_to_loc: dict[int, tuple[int, int]] = {}
    set_hits: dict[tuple[int, int], list[list[int]]] = {key: [] for key in physical_names}
    has_physical = bool(physical_names)
    total = s_types.shape[0]
    start = 0
    while start < total:
        tid = int(s_types[start])
        stop = start + 1
        while stop < total and int(s_types[stop]) == tid:
            stop += 1
        block_out_idx = len(blocks_out)
        for key in set_hits:
            set_hits[key].append([])
        run_len = stop - start
        width = _GMSH_ELEMENTS[tid].node_count
        dim = _GMSH_ELEMENTS[tid].dimension
        run_conn = np.empty((run_len, width), dtype=np.int64)
        run_phys = np.zeros((run_len,), dtype=np.int32)
        run_geom = np.zeros((run_len,), dtype=np.int32)
        for local_i in range(run_len):
            pos = start + local_i
            bi = int(s_bidx[pos])
            ri = int(s_ridx[pos])
            blk = elem_blocks[bi]
            run_conn[local_i] = mapped_nodes[bi][ri]
            run_geom[local_i] = blk.entity_tag
            if blk.physical_tags:
                has_physical = True
                run_phys[local_i] = blk.physical_tags[0]
                for pt in blk.physical_tags:
                    key = (dim, pt)
                    if key in set_hits:
                        set_hits[key][block_out_idx].append(local_i)
            elem_tag_to_loc[int(s_etags[pos])] = (block_out_idx, local_i)
        perm = _gmsh_to_table_permutation(tid)
        blocks_out.append(NativeCellBlock(_GMSH_TYPE_TO_CELL[tid], run_conn[:, perm]))
        phys_arrays.append(run_phys)
        geom_arrays.append(run_geom)
        start = stop

    cell_sets = {
        name: tuple(np.asarray(hits, dtype=np.int64) for hits in set_hits[key])
        for key, name in sorted(physical_names.items())
    }
    return (
        tuple(blocks_out),
        elem_tag_to_loc,
        phys_arrays,
        geom_arrays,
        cell_sets,
        has_physical,
    )


def _decode_native_gmsh_fields(
    raw_fields: Sequence[_RawGmshFieldSection],
    tag_to_point: Mapping[int, int],
    n_points: int,
    blocks: Sequence[NativeCellBlock],
    elem_tag_to_loc: Mapping[int, tuple[int, int]],
    /,
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, ...]]]:
    latest: dict[tuple[str, GmshFieldAssociation], _RawGmshFieldSection] = {}
    for sec in raw_fields:
        key = (sec.name, sec.association)
        prev = latest.get(key)
        if prev is None or sec.step_index >= prev.step_index:
            latest[key] = sec
    point_data: dict[str, np.ndarray] = {}
    cell_data: dict[str, tuple[np.ndarray, ...]] = {}
    for (_, assoc), sec in latest.items():
        dtype_hint, shape_hint = _decode_gmsh_field_hints(sec.string_tags)
        restored = _restore_gmsh_field_array(sec.values, dtype_hint, shape_hint)
        trailing = restored.shape[1:]
        if assoc == "node":
            out = np.zeros((n_points, *trailing), dtype=restored.dtype)
            for row_i, ntag in enumerate(sec.entity_tags.tolist()):
                p_idx = tag_to_point.get(int(ntag))
                if p_idx is not None:
                    out[p_idx] = restored[row_i]
            point_data[sec.name] = out
        else:
            per_block = [
                np.zeros((blk.cell_count, *trailing), dtype=restored.dtype)
                for blk in blocks
            ]
            for row_i, etag in enumerate(sec.entity_tags.tolist()):
                loc = elem_tag_to_loc.get(int(etag))
                if loc is not None:
                    per_block[loc[0]][loc[1]] = restored[row_i]
            cell_data[sec.name] = tuple(per_block)
    return point_data, cell_data


def _decode_native_gmsh_periodic(
    links: Sequence[GmshPeriodicLink], tag_to_point: Mapping[int, int], /
) -> tuple[PeriodicEntry, ...]:
    out: list[PeriodicEntry] = []
    for lk in links:
        raw_pairs = np.asarray(lk.node_pairs, dtype=np.int64)
        if raw_pairs.size == 0:
            mapped = np.zeros((0, 2), dtype=np.int64)
        else:
            try:
                mapped = np.asarray(
                    [
                        (tag_to_point[int(a)], tag_to_point[int(b)])
                        for a, b in raw_pairs.tolist()
                    ],
                    dtype=np.int64,
                )
            except KeyError as exc:
                raise ValueError(
                    f"Gmsh $Periodic references undeclared node tag {exc}."
                ) from exc
        aff = (
            None
            if lk.affine_transform is None
            else np.asarray(lk.affine_transform, dtype=np.float64)
        )
        out.append(
            (lk.entity_dimension, (lk.entity_tag, lk.master_entity_tag), aff, mapped)
        )
    return tuple(out)


def decode_gmsh_bytes(data: bytes, /) -> NativeMeshData:
    """Decode Gmsh MSH 4.1 or MSH 2.2 (ASCII or Binary) bytes into `NativeMeshData`."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Gmsh payload must be bytes.")
    sections = _extract_sections(bytes(data))
    if not sections or sections[0][0] != "MeshFormat":
        raise ValueError("Gmsh file must begin with $MeshFormat.")
    version, binary, endian = _parse_mesh_format(sections[0][1])
    policy = GmshInteropPolicy(maximum_vertices=100_000_000, maximum_cells=100_000_000)
    physical_names: dict[tuple[int, int], str] = {}
    entities: list[GmshEntityClassification] = []
    partitioned: list[GmshPartitionedEntity] = []
    node_tags: np.ndarray | None = None
    node_coords: np.ndarray | None = None
    elem_blocks: list[_RawGmshElementBlock] = []
    has_geom_tags = False
    periodic_links: list[GmshPeriodicLink] = []
    raw_fields: list[_RawGmshFieldSection] = []

    for name, body in sections[1:]:
        if name == "PhysicalNames":
            physical_names.update(_parse_physical_names(body))
        elif name == "Entities" and version == "4.1":
            entities.extend(_parse_entities_msh4(body, binary, endian))
        elif name == "PartitionedEntities" and version == "4.1":
            partitioned.extend(_parse_partitioned_entities_msh4(body, binary, endian))
        elif name == "Nodes":
            node_tags, node_coords = _parse_native_gmsh_nodes(
                body, version, binary, endian, policy
            )
        elif name == "Elements":
            parsed_blocks, has_geom = _parse_native_gmsh_elements(
                body, version, binary, endian, entities, partitioned, policy
            )
            elem_blocks.extend(parsed_blocks)
            has_geom_tags = has_geom_tags or has_geom
        elif name == "Periodic":
            periodic_links.extend(_parse_periodic(body, version, binary, endian))
        elif name == "NodeData":
            raw_fields.append(_parse_field_section_raw(body, "node", binary, endian))
        elif name == "ElementData":
            raw_fields.append(_parse_field_section_raw(body, "element", binary, endian))

    if node_tags is None or node_coords is None:
        raise ValueError("Gmsh file is missing $Nodes section.")
    tag_to_point = {int(t): idx for idx, t in enumerate(node_tags.tolist())}
    blocks, elem_tag_to_loc, phys_arrays, geom_arrays, cell_sets, has_physical = (
        _assemble_native_gmsh_blocks(elem_blocks, tag_to_point, physical_names)
    )
    point_data, cell_data = _decode_native_gmsh_fields(
        raw_fields, tag_to_point, node_coords.shape[0], blocks, elem_tag_to_loc
    )
    if blocks and has_physical:
        cell_data["gmsh:physical"] = tuple(phys_arrays)
    if blocks and (has_physical or has_geom_tags):
        cell_data["gmsh:geometrical"] = tuple(geom_arrays)
    field_data = {
        name: np.asarray((ptag, dim), dtype=np.int32)
        for (dim, ptag), name in sorted(physical_names.items())
    }
    periodic = _decode_native_gmsh_periodic(periodic_links, tag_to_point)
    return NativeMeshData(
        points=node_coords,
        cells=blocks,
        point_data=point_data,
        cell_data=cell_data,
        field_data=field_data,
        cell_sets=cell_sets,
        periodic=periodic,
    )


def _native_points_3d(points: np.ndarray, /) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (1, 2, 3):
        raise ValueError(
            "Gmsh point coordinates must have 1, 2, or 3 spatial dimensions."
        )
    if arr.shape[1] == 3:
        return np.ascontiguousarray(arr)
    padded = np.zeros((arr.shape[0], 3), dtype=np.float64)
    padded[:, : arr.shape[1]] = arr
    return padded


def _populate_gmsh_ptags_from_cell_sets(
    mesh: NativeMeshData,
    block_dims: Sequence[int],
    phys_names_map: dict[tuple[int, int], str],
    name_to_tag: dict[tuple[int, str], int],
    per_block_ptags: list[list[list[int]]],
    next_ptag: int,
    /,
) -> None:
    for set_name, selections in mesh.cell_sets.items():
        for b_idx, sel in enumerate(selections):
            indices = np.asarray(sel, dtype=np.int64).reshape((-1,))
            if indices.size == 0:
                continue
            dim = block_dims[b_idx]
            ptag = name_to_tag.get((dim, set_name))
            if ptag is None:
                ptag = next_ptag
                next_ptag += 1
                name_to_tag[(dim, set_name)] = ptag
                phys_names_map[(dim, ptag)] = str(set_name)
            for c_idx in indices.tolist():
                if ptag not in per_block_ptags[b_idx][int(c_idx)]:
                    per_block_ptags[b_idx][int(c_idx)].append(ptag)


def _collect_native_gmsh_physical_setup(
    mesh: NativeMeshData,
    block_dims: Sequence[int],
    /,
) -> tuple[
    list[tuple[int, int, str]],
    list[list[tuple[int, ...]]],
    list[np.ndarray],
]:
    phys_names_map: dict[tuple[int, int], str] = {}
    name_to_tag: dict[tuple[int, str], int] = {}
    next_ptag = 1
    for name, arr in mesh.field_data.items():
        flat = np.asarray(arr).reshape((-1,))
        if flat.size >= 2 and flat.dtype.kind in "iu":
            ptag, dim = int(flat[0]), int(flat[1])
            if 0 <= dim <= 3 and ptag > 0:
                phys_names_map[(dim, ptag)] = str(name)
                name_to_tag[(dim, str(name))] = ptag
                next_ptag = max(next_ptag, ptag + 1)

    phys_data = mesh.cell_data.get("gmsh:physical")
    geom_data = mesh.cell_data.get("gmsh:geometrical")
    per_block_ptags: list[list[list[int]]] = [
        [[] for _ in range(blk.cell_count)] for blk in mesh.cells
    ]
    if phys_data is not None:
        for b_idx, arr in enumerate(phys_data):
            vals = np.asarray(arr).reshape((-1,))
            for c_idx, val in enumerate(vals.tolist()):
                if int(val) > 0:
                    per_block_ptags[b_idx][c_idx].append(int(val))
    elif mesh.cell_sets:
        _populate_gmsh_ptags_from_cell_sets(
            mesh, block_dims, phys_names_map, name_to_tag, per_block_ptags, next_ptag
        )

    per_block_geom: list[np.ndarray] = []
    for b_idx, blk in enumerate(mesh.cells):
        if geom_data is not None:
            per_block_geom.append(
                np.asarray(geom_data[b_idx], dtype=np.int64).reshape((blk.cell_count,))
            )
        else:
            default_g = np.asarray(
                [ptags[0] if ptags else (b_idx + 1) for ptags in per_block_ptags[b_idx]],
                dtype=np.int64,
            )
            per_block_geom.append(default_g)

    phys_names = [
        (dim, ptag, name) for (dim, ptag), name in sorted(phys_names_map.items())
    ]
    frozen_ptags = [[tuple(tags) for tags in rows] for rows in per_block_ptags]
    return phys_names, frozen_ptags, per_block_geom


def _build_native_gmsh_element_blocks(
    mesh: NativeMeshData,
    coords3: np.ndarray,
    /,
) -> tuple[
    list[tuple[int, int, str]],
    list[GmshEntityClassification],
    list[_RawGmshElementBlock],
    int,
]:
    n_points = coords3.shape[0]
    resolved_types: list[tuple[int, np.ndarray]] = []
    block_dims: list[int] = []
    for blk in mesh.cells:
        if blk.offsets is not None or blk.faces is not None:
            raise ValueError(
                f"Gmsh encoding does not support ragged or polyhedral block {blk.cell_type!r}."
            )
        tid, perm = _table_to_gmsh_type_and_perm(blk.cell_type, blk.data.shape[1])
        resolved_types.append((tid, perm))
        block_dims.append(_GMSH_ELEMENTS[tid].dimension)

    phys_names, per_block_ptags, per_block_geom = _collect_native_gmsh_physical_setup(
        mesh, block_dims
    )
    entity_ptags: dict[tuple[int, int], tuple[int, ...]] = {}
    entity_pts: dict[tuple[int, int], list[np.ndarray]] = {}
    next_etag_by_dim = {0: 1, 1: 1, 2: 1, 3: 1}
    for dim, g_arr in zip(block_dims, per_block_geom, strict=True):
        if g_arr.size:
            next_etag_by_dim[dim] = max(next_etag_by_dim[dim], int(np.max(g_arr)) + 1)

    out_blocks: list[_RawGmshElementBlock] = []
    next_el_tag = 1
    for b_idx, (blk, (tid, perm)) in enumerate(
        zip(mesh.cells, resolved_types, strict=True)
    ):
        dim = block_dims[b_idx]
        conn = np.asarray(blk.data, dtype=np.int64)
        if conn.size and (np.any(conn < 0) or np.any(conn >= n_points)):
            raise ValueError(
                "Gmsh element connectivity contains out-of-range point index."
            )
        gconn = conn[:, perm]
        ptags_list = per_block_ptags[b_idx]
        geoms = per_block_geom[b_idx]
        groups: dict[tuple[int, tuple[int, ...]], list[int]] = {}
        for row_i in range(blk.cell_count):
            req_etag = int(geoms[row_i])
            if req_etag <= 0:
                req_etag = b_idx + 1
            groups.setdefault((req_etag, ptags_list[row_i]), []).append(row_i)
        remapped_entity: dict[tuple[int, tuple[int, ...]], int] = {}
        for (req_etag, ptags), rows in groups.items():
            key = (dim, req_etag)
            if key in entity_ptags and entity_ptags[key] != ptags:
                actual_etag = remapped_entity.get((req_etag, ptags))
                if actual_etag is None:
                    actual_etag = next_etag_by_dim[dim]
                    next_etag_by_dim[dim] += 1
                    remapped_entity[(req_etag, ptags)] = actual_etag
            else:
                actual_etag = req_etag
            ekey = (dim, actual_etag)
            entity_ptags[ekey] = ptags
            row_arr = np.asarray(rows, dtype=np.int64)
            sel_etags = next_el_tag + row_arr
            sel_nodes = gconn[row_arr] + 1
            entity_pts.setdefault(ekey, []).append(gconn[row_arr].reshape((-1,)))
            out_blocks.append(
                _RawGmshElementBlock(dim, actual_etag, ptags, tid, sel_etags, sel_nodes)
            )
        next_el_tag += blk.cell_count

    entities: list[GmshEntityClassification] = []
    for (dim, etag), ptags in sorted(entity_ptags.items()):
        used_idx = np.asarray(
            np.unique(np.concatenate(entity_pts[(dim, etag)])), dtype=np.int64
        )
        pts_used = coords3[used_idx]
        bmin = tuple(float(v) for v in np.min(pts_used, axis=0))
        bmax = tuple(float(v) for v in np.max(pts_used, axis=0))
        if dim == 0:
            bmax = bmin
        entities.append(
            GmshEntityClassification(dim, etag, bmin, bmax, physical_tags=ptags)
        )
    return phys_names, entities, out_blocks, next_el_tag - 1


def _pack_native_gmsh_field(
    name: str,
    association: GmshFieldAssociation,
    entity_tags: np.ndarray,
    values: np.ndarray,
    /,
) -> _RawGmshFieldSection:
    arr = np.asarray(values)
    if arr.dtype.kind not in "biuf":
        raise TypeError(f"Gmsh field {name!r} must be numeric or boolean.")
    vals_f64 = arr.astype(np.float64, copy=False)
    if not np.all(np.isfinite(vals_f64)):
        raise ValueError(f"Gmsh field {name!r} must contain only finite values.")
    n_ents = arr.shape[0]
    comp_shape = arr.shape[1:]
    raw_comp = int(np.prod(comp_shape)) if comp_shape else 1
    if raw_comp <= 1:
        gmsh_comp = 1
    elif raw_comp <= 3:
        gmsh_comp = 3
    elif raw_comp <= 9:
        gmsh_comp = 9
    else:
        raise ValueError(
            f"Gmsh field {name!r} has {raw_comp} components; Gmsh supports at most 9."
        )
    flat = vals_f64.reshape((n_ents, raw_comp))
    if raw_comp == gmsh_comp:
        padded = np.ascontiguousarray(flat, dtype=np.float64)
    else:
        padded = np.zeros((n_ents, gmsh_comp), dtype=np.float64)
        padded[:, :raw_comp] = flat
    str_tags: list[str] = [name]
    if arr.dtype != np.dtype(np.float64):
        str_tags.append(f"{_GMSH_DTYPE_TAG_PREFIX}{arr.dtype.name}")
    natural_shape = () if gmsh_comp == 1 else (gmsh_comp,)
    if comp_shape != natural_shape:
        shape_str = ",".join(str(d) for d in comp_shape)
        str_tags.append(f"{_GMSH_SHAPE_TAG_PREFIX}{shape_str}")
    return _RawGmshFieldSection(
        name, association, 0.0, 0, 0, entity_tags, padded, tuple(str_tags)
    )


def _append_native_gmsh_fields(
    out: bytearray,
    fields: Sequence[_RawGmshFieldSection],
    binary: bool,
    version: GmshMeshVersion,
    /,
) -> None:
    for sec in fields:
        sec_name = "NodeData" if sec.association == "node" else "ElementData"
        tags = sec.entity_tags
        vals = sec.values
        n_ents, n_comp = vals.shape
        out.extend(f"${sec_name}\n{len(sec.string_tags)}\n".encode("ascii"))
        for st in sec.string_tags:
            out.extend(f'"{st}"\n'.encode("utf-8"))
        out.extend(
            f"1\n{sec.time:.17g}\n4\n{sec.step_index}\n{n_comp}\n{n_ents}\n"
            f"{sec.partition_index}\n".encode("ascii")
        )
        if binary:
            use_i4 = (
                version == "2.2"
                and tags.size > 0
                and int(np.max(tags)) <= np.iinfo(np.int32).max
            )
            tag_code = "<i4" if use_i4 else "<u8"
            dt = np.dtype([("tag", tag_code), ("vals", "<f8", (n_comp,))], align=False)
            rec = np.empty((n_ents,), dtype=dt)
            rec["tag"] = tags.astype(np.int32 if use_i4 else np.uint64)
            rec["vals"] = vals
            out.extend(rec.tobytes())
            out.extend(b"\n")
        else:
            for t, row in zip(tags.tolist(), vals.tolist(), strict=True):
                v_str = " ".join(f"{v:.17g}" for v in row)
                out.extend(f"{t} {v_str}\n".encode("ascii"))
        out.extend(f"$End{sec_name}\n".encode("ascii"))


def _build_native_gmsh_periodic_links(
    mesh: NativeMeshData, n_points: int, /
) -> list[GmshPeriodicLink]:
    links: list[GmshPeriodicLink] = []
    for dim, (slave_tag, master_tag), affine, node_pairs in mesh.periodic:
        pairs = np.asarray(node_pairs, dtype=np.int64)
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError("Periodic node_pairs must have shape (n, 2).")
        if pairs.size and (np.any(pairs < 0) or np.any(pairs >= n_points)):
            raise ValueError("Periodic node_pairs contain out-of-range point indices.")
        links.append(
            GmshPeriodicLink(
                dim, slave_tag, master_tag, pairs + 1, affine_transform=affine
            )
        )
    return links


def _append_native_msh4_body(
    out: bytearray,
    coords3: np.ndarray,
    node_tags: np.ndarray,
    elem_blocks: Sequence[_RawGmshElementBlock],
    entities: Sequence[GmshEntityClassification],
    periodic_links: Sequence[GmshPeriodicLink],
    binary: bool,
    /,
) -> None:
    _append_msh4_entities(out, entities, binary)
    n_nodes = node_tags.shape[0]
    if n_nodes == 0:
        out.extend(b"$Nodes\n")
        out.extend(struct.pack("<4Q", 0, 0, 0, 0) + b"\n" if binary else b"0 0 0 0\n")
        out.extend(b"$EndNodes\n")
    else:
        dummy = _PreparedGmshExport(
            "4.1",
            binary,
            [],
            list(entities),
            [],
            node_tags,
            coords3,
            list(elem_blocks),
            [],
            [],
        )
        _append_msh4_nodes(out, dummy)
    if not elem_blocks:
        out.extend(b"$Elements\n")
        out.extend(struct.pack("<4Q", 0, 0, 0, 0) + b"\n" if binary else b"0 0 0 0\n")
        out.extend(b"$EndElements\n")
    else:
        dummy_el = _PreparedGmshExport(
            "4.1",
            binary,
            [],
            list(entities),
            [],
            node_tags,
            coords3,
            list(elem_blocks),
            [],
            [],
        )
        _append_msh4_elements(out, dummy_el)
    _append_msh4_periodic(out, periodic_links, binary)


def encode_gmsh_bytes(
    mesh: NativeMeshData,
    /,
    *,
    binary: bool = False,
    mesh_version: GmshMeshVersion = "4.1",
) -> bytes:
    """Encode `NativeMeshData` into Gmsh MSH 4.1 or MSH 2.2 (ASCII or Binary) bytes."""
    if not isinstance(mesh, NativeMeshData):
        raise TypeError("mesh must be NativeMeshData.")
    if not isinstance(binary, bool):
        raise TypeError("binary must be a boolean.")
    version = parse(mesh_version, GmshMeshVersion, "mesh_version")
    coords3 = _native_points_3d(mesh.points)
    n_points = coords3.shape[0]
    node_tags = np.arange(1, n_points + 1, dtype=np.int64)
    phys_names, entities, elem_blocks, total_elems = _build_native_gmsh_element_blocks(
        mesh, coords3
    )
    periodic_links = _build_native_gmsh_periodic_links(mesh, n_points)

    native_fields: list[_RawGmshFieldSection] = []
    if n_points > 0:
        for name, arr in mesh.point_data.items():
            native_fields.append(_pack_native_gmsh_field(name, "node", node_tags, arr))
    if total_elems > 0:
        elem_tags = np.arange(1, total_elems + 1, dtype=np.int64)
        for name, block_arrs in mesh.cell_data.items():
            if name in _GMSH_RESERVED_CELL_DATA or not block_arrs:
                continue
            combined = np.concatenate(block_arrs, axis=0)
            native_fields.append(
                _pack_native_gmsh_field(name, "element", elem_tags, combined)
            )

    if version == "4.1":
        out = bytearray()
        out.extend(f"$MeshFormat\n4.1 {1 if binary else 0} 8\n".encode("ascii"))
        if binary:
            out.extend(struct.pack("<i", 1))
            out.extend(b"\n")
        out.extend(b"$EndMeshFormat\n")
        if phys_names:
            out.extend(f"$PhysicalNames\n{len(phys_names)}\n".encode("ascii"))
            for dim, tag, name in phys_names:
                out.extend(f'{dim} {tag} "{name}"\n'.encode("utf-8"))
            out.extend(b"$EndPhysicalNames\n")
        _append_native_msh4_body(
            out, coords3, node_tags, elem_blocks, entities, periodic_links, binary
        )
        _append_native_gmsh_fields(out, native_fields, binary, "4.1")
        return bytes(out)

    prep2 = _PreparedGmshExport(
        version="2.2",
        binary=binary,
        physical_names=phys_names,
        entities=[],
        partitioned_entities=[],
        node_tags=node_tags,
        node_coords=coords3,
        element_blocks=elem_blocks,
        periodic_links=periodic_links,
        field_steps=[],
    )
    out2 = bytearray(_encode_msh2(prep2))
    _append_native_gmsh_fields(out2, native_fields, binary, "2.2")
    return bytes(out2)


__all__ = [
    "GmshEntityClassification",
    "GmshExportResult",
    "GmshFieldAssociation",
    "GmshFieldStep",
    "GmshImportResult",
    "GmshInteropPolicy",
    "GmshMeshVersion",
    "GmshPartitionedEntity",
    "GmshPeriodicLink",
    "decode_gmsh_bytes",
    "encode_gmsh_bytes",
    "read_gmsh_msh4",
    "write_gmsh_msh4",
]
