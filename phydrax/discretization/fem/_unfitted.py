#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unfitted finite-element preparation: sharp CutFEM, diffuse domains, and trimming.

Provides two explicit unfitted discretization routes with truthful measure
fidelity:

- Route 1 (``"sharp_cut"``): exact piecewise-linear simplex clipping via
  ``phydrax.discretization._simplex_clipping`` producing static-bucketed
  per-cell volume and interface quadratures plus a cut-adjacent ghost-facet
  integration domain.
- Route 2 (``"diffuse_domain"``): pure-JAX regularized Heaviside/Dirac and
  renormalized outward-normal evaluation, explicitly carrying
  ``SharpMeasureFidelity.UNQUALIFIED``.

Also provides exterior cell compaction (``trim_inactive_cells``) and
fail-closed hanging-node pruning (``prune_phantom_hp_slaves``).
"""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from typing import assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

import phydrax.ein as ein

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._sharp_measures import SharpMeasureFidelity
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import (
    finite_real_scalar,
    nonnegative_integer,
    positive_finite_float,
    positive_integer,
    real_number_array,
)
from ...geometry._interface import (
    regularized_delta_values,
    regularized_heaviside_values,
)
from ...integration._rules import (
    GaussLegendreRule,
    ReferenceIntervalRule,
    ReferenceTetrahedronRule,
    ReferenceTriangleRule,
)
from ...typing import checked, parse
from .._cell_geometry import (
    PerCellRestrictedCellGeometryElement,
    ScalarCoordinateElement,
)
from .._cell_mesh import CellBlock, CellMesh
from .._integration_domain import IntegrationDomain
from .._reference_cell import reference_cell_topology
from .._simplex_clipping import clip_cell_simplices, ClipCellKind
from ._embedded import (
    bucket_embedded_quadrature,
    bucket_embedded_surface_quadrature,
    EmbeddedQuadrature,
    EmbeddedSurfaceQuadrature,
)
from ._generic import FiniteElementDiscretization
from ._hp_runtime import FiniteElementHPTraceConstraintPlan


type UnfittedFormulationKind = Literal["sharp_cut", "diffuse_domain"]
type LevelSetSignConvention = Literal["negative_inside", "positive_inside"]
type DiffuseProfileKind = Literal["tanh", "cosine"]


class CutCellStatus(IntEnum):
    """Per-cell sharp unfitted classification code."""

    EXTERIOR = 0
    CUT = 1
    INTERIOR = 2


def _int32_1d_array(
    value: ArrayLike, name: str, /, *, allow_empty: bool = False
) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional integer array.")
    if not np.issubdtype(raw.dtype, np.integer):
        raise TypeError(f"{name} must contain integer indices.")
    if not allow_empty and raw.size == 0:
        raise ValueError(f"{name} must be non-empty.")
    return raw.astype(np.int32, copy=False)


@final
class TrimmedMeshPlan(StrictModule, NonTrainableState):
    """Compacted active cell mesh with source-to-trimmed index lineage."""

    source_mesh_id: str = eqx.field(static=True)
    trimmed_mesh: CellMesh
    active_cell_indices: Array
    active_vertex_indices: Array
    vertex_remap: Array
    pruned_cell_count: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        source_mesh_id: str,
        trimmed_mesh: CellMesh,
        active_cell_indices: ArrayLike,
        active_vertex_indices: ArrayLike,
        vertex_remap: ArrayLike,
        pruned_cell_count: int,
        /,
    ) -> None:
        source_id = str(source_mesh_id)
        if not source_id:
            raise ValueError("source_mesh_id must be non-empty.")
        cells = _int32_1d_array(active_cell_indices, "active_cell_indices")
        verts = _int32_1d_array(active_vertex_indices, "active_vertex_indices")
        remap = _int32_1d_array(vertex_remap, "vertex_remap", allow_empty=True)
        pruned = nonnegative_integer(pruned_cell_count, "pruned_cell_count")
        self.source_mesh_id = source_id
        self.trimmed_mesh = trimmed_mesh
        self.active_cell_indices = jnp.asarray(cells, dtype=jnp.int32)
        self.active_vertex_indices = jnp.asarray(verts, dtype=jnp.int32)
        self.vertex_remap = jnp.asarray(remap, dtype=jnp.int32)
        self.pruned_cell_count = pruned
        self.plan_id = canonical_fingerprint(
            {
                "kind": "trimmed-mesh-plan",
                "source_mesh": source_id,
                "trimmed_mesh": trimmed_mesh.mesh_id,
                "active_cells": array_tree_fingerprint(cells),
                "active_vertices": array_tree_fingerprint(verts),
                "vertex_remap": array_tree_fingerprint(remap),
                "pruned_cell_count": pruned,
            }
        )


def _validate_boolean_mask(
    mask: ArrayLike, expected_size: int, name: str, /
) -> np.ndarray:
    values = np.asarray(mask)
    if values.dtype != np.bool_:
        raise TypeError(f"{name} must be a boolean array.")
    if values.shape != (expected_size,):
        raise ValueError(
            f"{name} must have shape ({expected_size},), got {values.shape}."
        )
    return values


@checked
def trim_inactive_cells(
    mesh: CellMesh,
    active_cell_mask: ArrayLike,
    /,
    *,
    numeric_version: str = "trimmed",
) -> TrimmedMeshPlan:
    """Compact active cells and referenced vertices into a valid ``CellMesh``."""
    version = str(numeric_version)
    if not version:
        raise ValueError("numeric_version must be non-empty.")
    if mesh.periodic_topology is not None:
        raise ValueError("trim_inactive_cells does not support periodic meshes.")
    cell_blocks: list[CellBlock] = []
    for block in mesh.blocks:
        if not isinstance(block, CellBlock):
            raise ValueError("trim_inactive_cells requires CellBlock blocks.")
        cell_blocks.append(block)
    total_cells = sum(block.cell_count for block in cell_blocks)
    mask = _validate_boolean_mask(active_cell_mask, total_cells, "active_cell_mask")
    active_cells = np.flatnonzero(mask).astype(np.int32)
    if active_cells.size == 0:
        raise ValueError("Cannot trim mesh: zero active cells remain.")

    selected_blocks: list[tuple[CellBlock, np.ndarray, np.ndarray, np.ndarray]] = []
    referenced_chunks: list[np.ndarray] = []
    offset = 0
    for block in cell_blocks:
        block_mask = mask[offset : offset + block.cell_count]
        offset += block.cell_count
        local_active = np.flatnonzero(block_mask)
        if local_active.size == 0:
            continue
        verts = np.asarray(block.vertices, dtype=np.int32)[local_active]
        valid = np.asarray(block.vertex_valid, dtype=np.bool_)[local_active]
        referenced_chunks.append(verts[valid])
        selected_blocks.append((block, local_active, verts, valid))

    active_vertices = np.unique(np.concatenate(referenced_chunks, axis=0)).astype(
        np.int32
    )
    source_vertex_count = mesh.coordinates.shape[0]
    vertex_remap = np.full((source_vertex_count,), -1, dtype=np.int32)
    vertex_remap[active_vertices] = np.arange(active_vertices.size, dtype=np.int32)

    trimmed_blocks: list[CellBlock] = []
    for block, local_active, verts, valid in selected_blocks:
        safe_verts = np.where(valid, verts, 0)
        remapped = np.where(valid, vertex_remap[safe_verts], -1).astype(np.int32)
        global_ids = np.asarray(block.global_ids, dtype=np.int64)[local_active]
        trimmed_blocks.append(
            CellBlock(
                block.name,
                block.cell_kind,
                remapped,
                vertex_valid=None if np.all(valid) else valid,
                global_ids=global_ids,
            )
        )

    source_coords = np.asarray(mesh.coordinates, dtype=np.float64)
    source_vids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    trimmed_mesh = CellMesh(
        source_coords[active_vertices],
        trimmed_blocks,
        vertex_global_ids=source_vids[active_vertices],
        numeric_version=version,
    )
    pruned_count = total_cells - active_cells.size
    return TrimmedMeshPlan(
        mesh.mesh_id,
        trimmed_mesh,
        active_cells,
        active_vertices,
        vertex_remap,
        pruned_count,
    )


def _unit_rows_by_column(
    columns: np.ndarray,
    weights: np.ndarray,
    valid: np.ndarray,
    reduced_count: int,
    /,
) -> list[list[int]]:
    unit_rows: list[list[int]] = [[] for _ in range(reduced_count)]
    for row_idx in range(columns.shape[0]):
        terms: dict[int, float] = {}
        for slot in range(columns.shape[1]):
            if not valid[row_idx, slot]:
                continue
            weight = float(weights[row_idx, slot])
            if weight == 0.0:
                continue
            col = int(columns[row_idx, slot])
            terms[col] = terms.get(col, 0.0) + weight
        nonzero = {col: val for col, val in terms.items() if val != 0.0}
        if len(nonzero) == 1:
            ((col, val),) = nonzero.items()
            if val == 1.0:
                unit_rows[col].append(row_idx)
    return unit_rows


def _resolve_hp_master_dofs(
    columns: np.ndarray,
    weights: np.ndarray,
    valid: np.ndarray,
    reduced_count: int,
    /,
) -> np.ndarray:
    unit_rows = _unit_rows_by_column(columns, weights, valid, reduced_count)
    if any(not candidates for candidates in unit_rows):
        raise ValueError(
            "hp trace constraint plan has a reduced column with no independent master DOF."
        )
    # Canonical plans order independent master DOFs strictly ascending across columns.
    masters = np.full((reduced_count,), -1, dtype=np.int32)
    previous = -1
    ascending_ok = True
    for col, candidates in enumerate(unit_rows):
        chosen = next((row for row in candidates if row > previous), -1)
        if chosen < 0:
            ascending_ok = False
            break
        masters[col] = chosen
        previous = chosen
    if ascending_ok:
        return masters

    # Fallback for hand-constructed plans with permuted independent columns.
    masters.fill(-1)
    claimed: set[int] = set()
    for col, candidates in enumerate(unit_rows):
        if len(candidates) == 1:
            row = candidates[0]
            masters[col] = row
            claimed.add(row)
    for col, candidates in enumerate(unit_rows):
        if masters[col] >= 0:
            continue
        chosen = next((row for row in candidates if row not in claimed), -1)
        if chosen < 0:
            raise ValueError(
                "hp trace constraint plan has conflicting master DOF assignments."
            )
        masters[col] = chosen
        claimed.add(chosen)
    return masters


def _compact_hp_trace_rows(
    active_dofs: np.ndarray,
    columns: np.ndarray,
    weights: np.ndarray,
    valid: np.ndarray,
    col_remap: np.ndarray,
    master_dofs: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: list[tuple[list[int], list[float]]] = []
    width = 1
    for old_dof in active_dofs.tolist():
        row_cols: list[int] = []
        row_wts: list[float] = []
        for slot in range(columns.shape[1]):
            if not valid[old_dof, slot]:
                continue
            weight = float(weights[old_dof, slot])
            if weight == 0.0:
                continue
            old_col = int(columns[old_dof, slot])
            new_col = int(col_remap[old_col])
            if new_col < 0:
                raise ValueError(
                    f"Surviving active DOF {old_dof} has a nonzero-weight dependency "
                    f"on inactive master DOF {int(master_dofs[old_col])} "
                    f"(reduced column {old_col})."
                )
            row_cols.append(new_col)
            row_wts.append(weight)
        if not row_cols:
            raise ValueError(
                f"Surviving active DOF {old_dof} has no nonzero master weights."
            )
        width = max(width, len(row_cols))
        rows.append((row_cols, row_wts))

    new_count = active_dofs.size
    new_cols = np.zeros((new_count, width), dtype=np.int32)
    new_weights = np.zeros((new_count, width), dtype=weights.dtype)
    new_valid = np.zeros((new_count, width), dtype=np.bool_)
    for row_idx, (row_cols, row_wts) in enumerate(rows):
        nnz = len(row_cols)
        new_cols[row_idx, :nnz] = np.asarray(row_cols, dtype=np.int32)
        new_weights[row_idx, :nnz] = np.asarray(row_wts, dtype=weights.dtype)
        new_valid[row_idx, :nnz] = True
    return new_cols, new_weights, new_valid


@checked
def prune_phantom_hp_slaves(
    hp_plan: FiniteElementHPTraceConstraintPlan,
    active_dof_mask: ArrayLike,
    /,
) -> FiniteElementHPTraceConstraintPlan:
    """Prune inactive exterior DOFs from an hp trace plan, failing closed on dangling masters."""
    mask = _validate_boolean_mask(
        active_dof_mask, hp_plan.full_dof_count, "active_dof_mask"
    )
    active_dofs = np.flatnonzero(mask).astype(np.int32)
    if active_dofs.size == 0:
        raise ValueError("Cannot prune hp trace constraints: zero active DOFs remain.")
    columns = np.asarray(hp_plan.row_columns, dtype=np.int32)
    weights = np.asarray(hp_plan.row_weights)
    valid = np.asarray(hp_plan.row_valid, dtype=np.bool_)
    master_dofs = _resolve_hp_master_dofs(
        columns, weights, valid, hp_plan.reduced_dof_count
    )
    active_col_mask = mask[master_dofs]
    active_cols = np.flatnonzero(active_col_mask).astype(np.int32)
    col_remap = np.full((hp_plan.reduced_dof_count,), -1, dtype=np.int32)
    col_remap[active_cols] = np.arange(active_cols.size, dtype=np.int32)
    new_cols, new_weights, new_valid = _compact_hp_trace_rows(
        active_dofs, columns, weights, valid, col_remap, master_dofs
    )
    if active_cols.size == 0:
        raise ValueError("Cannot prune hp trace constraints: zero active masters remain.")
    return FiniteElementHPTraceConstraintPlan(
        new_cols,
        new_weights,
        new_valid,
        reduced_dof_count=active_cols.size,
    )


def _sign_multiplier(sign_convention: LevelSetSignConvention, /) -> float:
    """Return multiplier ``s`` such that ``s * level_set > 0`` is the active interior."""
    match sign_convention:
        case "negative_inside":
            return -1.0
        case "positive_inside":
            return 1.0
        case _:
            assert_never(sign_convention)


def _cell_shape_gradients(cell_kind: ClipCellKind, coords: np.ndarray, /) -> np.ndarray:
    """Evaluate canonical P1/Q1 reference shape gradients at ``(q, d)`` coordinates."""
    q_count = coords.shape[0]
    match cell_kind:
        case "triangle":
            base = np.asarray(((-1.0, -1.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
            return np.broadcast_to(base[None, :, :], (q_count, 3, 2)).copy()
        case "quadrilateral":
            u, v = coords[:, 0], coords[:, 1]
            du = np.stack((-(1.0 - v), 1.0 - v, v, -v), axis=-1)
            dv = np.stack((-(1.0 - u), -u, u, 1.0 - u), axis=-1)
            return np.stack((du, dv), axis=-1)
        case "tetrahedron":
            base = np.asarray(
                (
                    (-1.0, -1.0, -1.0),
                    (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0),
                ),
                dtype=np.float64,
            )
            return np.broadcast_to(base[None, :, :], (q_count, 4, 3)).copy()
        case "hexahedron":
            u, v, w = coords[:, 0], coords[:, 1], coords[:, 2]
            ou, ov, ow = 1.0 - u, 1.0 - v, 1.0 - w
            du = np.stack(
                (-ov * ow, ov * ow, v * ow, -v * ow, -ov * w, ov * w, v * w, -v * w),
                axis=-1,
            )
            dv = np.stack(
                (-ou * ow, -u * ow, u * ow, ou * ow, -ou * w, -u * w, u * w, ou * w),
                axis=-1,
            )
            dw = np.stack(
                (-ou * ov, -u * ov, -u * v, -ou * v, ou * ov, u * ov, u * v, ou * v),
                axis=-1,
            )
            return np.stack((du, dv, dw), axis=-1)
        case _:
            assert_never(cell_kind)


def _cell_jacobians(
    cell_kind: ClipCellKind,
    ref_coords: np.ndarray,
    phys_verts: np.ndarray,
    /,
) -> np.ndarray:
    """Compute ``(q, d, d)`` physical-to-reference Jacobians ``dx / dxi``."""
    d_n = _cell_shape_gradients(cell_kind, ref_coords)
    return phys_verts.T @ d_n


def _simplex_quadrature_rules(
    dimension: int,
    quadrature_order: int,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return barycentric nodes and weights for ``d``-simplex volume and ``(d-1)``-simplex surface."""
    gl = GaussLegendreRule(quadrature_order)
    if dimension == 2:
        vol_data = ReferenceTriangleRule(gl).materialize()
        surf_data = ReferenceIntervalRule(gl).materialize()
    elif dimension == 3:
        vol_data = ReferenceTetrahedronRule(gl).materialize()
        surf_data = ReferenceTriangleRule(gl).materialize()
    else:
        raise ValueError("Sharp CutFEM supports 2D and 3D cells.")
    vol_pts = np.asarray(vol_data.points, dtype=np.float64)
    vol_wts = np.asarray(vol_data.weights, dtype=np.float64)
    surf_pts = np.asarray(surf_data.points, dtype=np.float64)
    surf_wts = np.asarray(surf_data.weights, dtype=np.float64)
    bary_vol = np.concatenate(
        (1.0 - np.sum(vol_pts, axis=-1, keepdims=True), vol_pts), axis=-1
    )
    bary_surf = np.concatenate(
        (1.0 - np.sum(surf_pts, axis=-1, keepdims=True), surf_pts), axis=-1
    )
    return bary_vol, vol_wts, bary_surf, surf_wts


def _map_volume_quadrature(
    cell_kind: ClipCellKind,
    phys_verts: np.ndarray,
    volume_simplices: np.ndarray,
    bary_vol: np.ndarray,
    vol_wts: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, float]:
    points_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    physical_volume = 0.0
    for simplex_ref in volume_simplices:
        xi = bary_vol @ simplex_ref
        det_ref = abs(float(np.linalg.det(simplex_ref[1:] - simplex_ref[0])))
        if det_ref <= 0.0:
            raise ValueError("Clipped reference sub-simplex has non-positive measure.")
        w_ref = det_ref * vol_wts
        jacobians = _cell_jacobians(cell_kind, xi, phys_verts)
        measures = np.abs(np.linalg.det(jacobians))
        physical_volume += float(np.sum(measures * w_ref))
        points_list.append(xi)
        weights_list.append(w_ref)
    return (
        np.concatenate(points_list, axis=0),
        np.concatenate(weights_list, axis=0),
        physical_volume,
    )


def _map_surface_quadrature(
    cell_kind: ClipCellKind,
    dimension: int,
    phys_verts: np.ndarray,
    surface_simplices: np.ndarray,
    surface_normals: np.ndarray,
    bary_surf: np.ndarray,
    surf_wts: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if surface_simplices.shape[0] == 0:
        return (
            np.empty((0, dimension), dtype=np.float64),
            np.empty((0,), dtype=np.float64),
            np.empty((0, dimension), dtype=np.float64),
        )
    points_list: list[np.ndarray] = []
    weights_list: list[np.ndarray] = []
    normals_list: list[np.ndarray] = []
    for simplex_ref, frag_normal in zip(surface_simplices, surface_normals, strict=True):
        xi = bary_surf @ simplex_ref
        jacobians = _cell_jacobians(cell_kind, xi, phys_verts)
        if dimension == 2:
            tangent = jacobians @ (simplex_ref[1] - simplex_ref[0])
            scale = np.linalg.norm(tangent, axis=-1)
            if np.any(scale <= 0.0):
                raise ValueError(
                    "Clipped 2D surface segment has degenerate physical length."
                )
            candidate = (
                np.stack((tangent[:, 1], -tangent[:, 0]), axis=-1) / scale[:, None]
            )
        else:
            edge1 = jacobians @ (simplex_ref[1] - simplex_ref[0])
            edge2 = jacobians @ (simplex_ref[2] - simplex_ref[0])
            cross = np.cross(edge1, edge2)
            scale = np.linalg.norm(cross, axis=-1)
            if np.any(scale <= 0.0):
                raise ValueError(
                    "Clipped 3D surface triangle has degenerate physical area."
                )
            candidate = cross / scale[:, None]
        orient = np.where((candidate @ frag_normal) >= 0.0, 1.0, -1.0)[:, None]
        points_list.append(xi)
        weights_list.append(scale * surf_wts)
        normals_list.append(orient * candidate)
    return (
        np.concatenate(points_list, axis=0),
        np.concatenate(weights_list, axis=0),
        np.concatenate(normals_list, axis=0),
    )


def _validate_cut_discretization(
    discretization: FiniteElementDiscretization, /
) -> tuple[int, tuple[ClipCellKind, ...]]:
    mesh = discretization.mesh
    dim = mesh.topological_dimension
    if mesh.ambient_dimension != dim or dim not in (2, 3):
        raise ValueError(
            "Sharp CutFEM requires a 2D or 3D volumetric FiniteElementDiscretization."
        )
    if (
        discretization.coordinate_measure is not None
        and discretization.coordinate_measure.kind != "cartesian"
    ):
        raise ValueError(
            "Sharp CutFEM requires a Cartesian coordinate measure; "
            f"got {discretization.coordinate_measure.kind!r}."
        )
    kinds: list[ClipCellKind] = []
    for block_idx, block in enumerate(mesh.blocks):
        if not isinstance(block, CellBlock):
            raise ValueError("Sharp CutFEM requires CellBlock mesh blocks.")
        coord_elem = discretization.coordinate_elements[block_idx]
        if (
            not isinstance(coord_elem, ScalarCoordinateElement)
            or isinstance(coord_elem, PerCellRestrictedCellGeometryElement)
            or coord_elem.degree != 1
        ):
            raise ValueError(
                "Sharp CutFEM simplex clipping requires linear P1/Q1 cell geometry."
            )
        family = reference_cell_topology(block.cell_kind).family
        kinds.append(parse(family, ClipCellKind, "cell_kind"))
    return dim, tuple(kinds)


def _nodal_level_set_is_affine(
    discretization: FiniteElementDiscretization,
    block_kinds: tuple[ClipCellKind, ...],
    nodal_phi: np.ndarray,
    /,
) -> bool:
    """Return True iff the nodal field is affine on every mesh cell to roundoff."""
    tol_factor = 64.0 * float(np.finfo(np.float64).eps)
    for block, kind in zip(discretization.mesh.blocks, block_kinds, strict=True):
        match kind:
            case "triangle" | "tetrahedron":
                continue
            case "quadrilateral":
                cell_phi = nodal_phi[np.asarray(block.vertices, dtype=np.int32)]
                tol = tol_factor * np.max(np.abs(cell_phi), axis=-1)
                cross = cell_phi[:, 0] - cell_phi[:, 1] + cell_phi[:, 2] - cell_phi[:, 3]
                if not bool(np.all(np.abs(cross) <= tol)):
                    return False
            case "hexahedron":
                cell_phi = nodal_phi[np.asarray(block.vertices, dtype=np.int32)]
                tol = tol_factor * np.max(np.abs(cell_phi), axis=-1)
                xy_z0 = cell_phi[:, 0] - cell_phi[:, 1] + cell_phi[:, 2] - cell_phi[:, 3]
                xy_z1 = cell_phi[:, 4] - cell_phi[:, 5] + cell_phi[:, 6] - cell_phi[:, 7]
                xz_y0 = cell_phi[:, 0] - cell_phi[:, 1] + cell_phi[:, 5] - cell_phi[:, 4]
                yz_x0 = cell_phi[:, 0] - cell_phi[:, 3] + cell_phi[:, 7] - cell_phi[:, 4]
                xyz = xy_z1 - xy_z0
                if not all(
                    bool(np.all(np.abs(term) <= tol))
                    for term in (xy_z0, xy_z1, xz_y0, yz_x0, xyz)
                ):
                    return False
            case _:
                assert_never(kind)
    return True


def _prepare_level_set_source(
    discretization: FiniteElementDiscretization,
    block_kinds: tuple[ClipCellKind, ...],
    level_set: Callable[[Array], Array] | ArrayLike,
    sign_mult: float,
    enclosure_bound: float | None,
    /,
) -> tuple[
    np.ndarray | None,
    Callable[[np.ndarray], np.ndarray] | None,
    SharpMeasureFidelity,
]:
    if enclosure_bound is not None:
        bound = finite_real_scalar(enclosure_bound, "enclosure_bound")
        if bound < 0.0:
            raise ValueError("enclosure_bound must be non-negative.")

    if callable(level_set):
        fidelity = (
            SharpMeasureFidelity.CERTIFIED_BOUNDED_ERROR
            if enclosure_bound is not None
            else SharpMeasureFidelity.UNQUALIFIED
        )

        def clip_callable(points: np.ndarray) -> np.ndarray:
            values = np.asarray(
                level_set(jnp.asarray(points, dtype=jnp.float64)), dtype=np.float64
            )
            return sign_mult * values

        return None, clip_callable, fidelity

    nodal = real_number_array(level_set, "level_set")
    expected_vertices = discretization.mesh.coordinates.shape[0]
    if nodal.shape != (expected_vertices,) or not np.all(np.isfinite(nodal)):
        raise ValueError(
            f"Nodal level_set must be finite with shape ({expected_vertices},)."
        )
    signed_nodal = sign_mult * nodal
    if _nodal_level_set_is_affine(discretization, block_kinds, signed_nodal):
        if enclosure_bound is not None:
            raise ValueError(
                "enclosure_bound applies only to non-exact level-set sources."
            )
        fidelity = SharpMeasureFidelity.EXACT
    else:
        fidelity = (
            SharpMeasureFidelity.CERTIFIED_BOUNDED_ERROR
            if enclosure_bound is not None
            else SharpMeasureFidelity.UNQUALIFIED
        )
    return signed_nodal, None, fidelity


def _build_ghost_facet_domain(
    discretization: FiniteElementDiscretization,
    cell_status: np.ndarray,
    classification_version: str,
    /,
) -> IntegrationDomain | None:
    base = discretization.interior_facet_domain
    if base.entity_indices.size == 0:
        return None
    owner = np.asarray(base.owner_cells, dtype=np.int32)
    neighbor = np.asarray(base.neighbor_cells, dtype=np.int32)
    is_active = cell_status != int(CutCellStatus.EXTERIOR)
    is_cut = cell_status == int(CutCellStatus.CUT)
    selected_rows = np.flatnonzero(
        is_active[owner] & is_active[neighbor] & (is_cut[owner] | is_cut[neighbor])
    ).astype(np.int32)
    if selected_rows.size == 0:
        return None
    return IntegrationDomain(
        "interior_facet",
        np.asarray(base.entity_indices, dtype=np.int32)[selected_rows],
        base.support_id,
        base.entity_set_id,
        owner_cells=owner[selected_rows],
        neighbor_cells=neighbor[selected_rows],
        owner_local_entities=np.asarray(base.owner_local_entities, dtype=np.int32)[
            selected_rows
        ],
        neighbor_local_entities=np.asarray(base.neighbor_local_entities, dtype=np.int32)[
            selected_rows
        ],
        neighbor_trace_permutations=np.asarray(
            base.neighbor_trace_permutations, dtype=np.int32
        )[selected_rows],
        periodic_face_mask=np.asarray(base.periodic_face_mask, dtype=np.bool_)[
            selected_rows
        ],
        selection_id=canonical_fingerprint(
            {
                "kind": "cut-fem-ghost-facets",
                "base_domain": base.domain_id,
                "classification_version": classification_version,
                "selected_rows": array_tree_fingerprint(selected_rows),
            }
        ),
    )


@final
class CutFiniteElementPlan(StrictModule, NonTrainableState):
    """Prepared sharp CutFEM classification, volume/surface quadratures, and ghost facets."""

    formulation: UnfittedFormulationKind = eqx.field(static=True)
    discretization_id: str = eqx.field(static=True)
    sign_convention: LevelSetSignConvention = eqx.field(static=True)
    cell_status: Array
    active_cells: Array
    cut_cells: Array
    volume_fractions: Array
    volume_quadrature: EmbeddedQuadrature
    surface_quadrature: EmbeddedSurfaceQuadrature
    ghost_facet_domain: IntegrationDomain | None
    fidelity: SharpMeasureFidelity = eqx.field(static=True)
    classification_version: str = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)


def _clip_discretization_cells(
    discretization: FiniteElementDiscretization,
    block_kinds: tuple[ClipCellKind, ...],
    dimension: int,
    nodal_phi: np.ndarray | None,
    callable_phi: Callable[[np.ndarray], np.ndarray] | None,
    quadrature_order: int,
    subdivision: int,
    predicate_tolerance: float,
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
]:
    bary_vol, vol_wts, bary_surf, surf_wts = _simplex_quadrature_rules(
        dimension, quadrature_order
    )
    coords = np.asarray(discretization.mesh.coordinates, dtype=np.float64)
    cell_measures = np.asarray(discretization.measures[0].weights, dtype=np.float64)
    total_cells = cell_measures.shape[0]

    cell_status = np.full((total_cells,), int(CutCellStatus.EXTERIOR), dtype=np.int32)
    volume_fractions = np.zeros((total_cells,), dtype=np.float64)
    vol_points_per_cell: list[np.ndarray] = []
    vol_weights_per_cell: list[np.ndarray] = []
    surf_points_per_cell: list[np.ndarray] = []
    surf_weights_per_cell: list[np.ndarray] = []
    surf_normals_per_cell: list[np.ndarray] = []
    empty_pts = np.empty((0, dimension), dtype=np.float64)
    empty_wts = np.empty((0,), dtype=np.float64)

    global_cell = 0
    for block, kind in zip(discretization.mesh.blocks, block_kinds, strict=True):
        ref_verts = np.asarray(reference_cell_topology(kind).vertices, dtype=np.float64)
        block_verts = np.asarray(block.vertices, dtype=np.int32)
        for local_idx in range(block.cell_count):
            verts = block_verts[local_idx]
            phys_verts = coords[verts]
            phi_source: np.ndarray | Callable[[np.ndarray], np.ndarray]
            if nodal_phi is not None:
                phi_source = nodal_phi[verts]
            elif callable_phi is not None:
                phi_source = callable_phi
            else:
                raise RuntimeError("Internal invariant failed: missing level-set source.")
            fragment = clip_cell_simplices(
                kind,
                ref_verts,
                phys_verts,
                phi_source,
                subdivision=subdivision,
                predicate_tolerance=predicate_tolerance,
            )
            if fragment is None:
                vol_points_per_cell.append(empty_pts)
                vol_weights_per_cell.append(empty_wts)
                surf_points_per_cell.append(empty_pts)
                surf_weights_per_cell.append(empty_wts)
                surf_normals_per_cell.append(empty_pts)
            else:
                v_pts, v_wts, active_vol = _map_volume_quadrature(
                    kind, phys_verts, fragment.volume_simplices, bary_vol, vol_wts
                )
                s_pts, s_wts, s_nrm = _map_surface_quadrature(
                    kind,
                    dimension,
                    phys_verts,
                    fragment.surface_simplices,
                    fragment.surface_normals,
                    bary_surf,
                    surf_wts,
                )
                if fragment.fully_inside:
                    volume_fractions[global_cell] = 1.0
                    cell_status[global_cell] = int(CutCellStatus.INTERIOR)
                else:
                    full_vol = float(cell_measures[global_cell])
                    fraction = float(np.clip(active_vol / full_vol, 0.0, 1.0))
                    volume_fractions[global_cell] = fraction
                    cell_status[global_cell] = int(CutCellStatus.CUT)
                vol_points_per_cell.append(v_pts)
                vol_weights_per_cell.append(v_wts)
                surf_points_per_cell.append(s_pts)
                surf_weights_per_cell.append(s_wts)
                surf_normals_per_cell.append(s_nrm)
            global_cell += 1
    return (
        cell_status,
        volume_fractions,
        vol_points_per_cell,
        vol_weights_per_cell,
        surf_points_per_cell,
        surf_weights_per_cell,
        surf_normals_per_cell,
    )


@checked
def prepare_cut_finite_element_plan(
    discretization: FiniteElementDiscretization,
    level_set: Callable[[Array], Array] | ArrayLike,
    /,
    *,
    sign_convention: LevelSetSignConvention = "negative_inside",
    quadrature_order: int = 2,
    subdivision: int = 1,
    predicate_tolerance: float = 1e-12,
    volume_capacity: int | None = None,
    surface_capacity: int | None = None,
    classification_version: str = "cut-fem",
    enclosure_bound: float | None = None,
) -> CutFiniteElementPlan:
    """Prepare a sharp CutFEM plan with clipped volume/surface quadratures and ghost facets."""
    sign_ = parse(sign_convention, LevelSetSignConvention, "sign_convention")
    order = positive_integer(quadrature_order, "quadrature_order")
    sub = positive_integer(subdivision, "subdivision")
    tol = finite_real_scalar(predicate_tolerance, "predicate_tolerance")
    if tol < 0.0:
        raise ValueError("predicate_tolerance must be non-negative.")
    version = str(classification_version)
    if not version:
        raise ValueError("classification_version must be non-empty.")

    dim, block_kinds = _validate_cut_discretization(discretization)
    sign_mult = _sign_multiplier(sign_)
    nodal_phi, callable_phi, fidelity = _prepare_level_set_source(
        discretization, block_kinds, level_set, sign_mult, enclosure_bound
    )
    (
        cell_status_host,
        fractions_host,
        vol_pts,
        vol_wts,
        surf_pts,
        surf_wts,
        surf_nrm,
    ) = _clip_discretization_cells(
        discretization,
        block_kinds,
        dim,
        nodal_phi,
        callable_phi,
        order,
        sub,
        tol,
    )

    volume_quad = bucket_embedded_quadrature(
        discretization.cell_domain,
        vol_pts,
        vol_wts,
        classification_version=version,
        capacity=volume_capacity,
    )
    surface_quad = bucket_embedded_surface_quadrature(
        discretization.cell_domain,
        surf_pts,
        surf_wts,
        surf_nrm,
        fidelity=fidelity,
        classification_version=version,
        capacity=surface_capacity,
    )
    ghost_domain = _build_ghost_facet_domain(discretization, cell_status_host, version)
    active_cells_host = np.flatnonzero(
        cell_status_host != int(CutCellStatus.EXTERIOR)
    ).astype(np.int32)
    cut_cells_host = np.flatnonzero(cell_status_host == int(CutCellStatus.CUT)).astype(
        np.int32
    )

    plan_id = canonical_fingerprint(
        {
            "kind": "cut-finite-element-plan",
            "formulation": "sharp_cut",
            "discretization": discretization.prepared_id,
            "sign_convention": sign_,
            "fidelity": fidelity.value,
            "classification_version": version,
            "cell_status": array_tree_fingerprint(cell_status_host),
            "volume_fractions": array_tree_fingerprint(fractions_host),
            "volume_quadrature": volume_quad.quadrature_id,
            "surface_quadrature": surface_quad.quadrature_id,
            "ghost_facet_domain": (
                None if ghost_domain is None else ghost_domain.domain_id
            ),
        }
    )
    return CutFiniteElementPlan(
        formulation="sharp_cut",
        discretization_id=discretization.prepared_id,
        sign_convention=sign_,
        cell_status=jnp.asarray(cell_status_host, dtype=jnp.int32),
        active_cells=jnp.asarray(active_cells_host, dtype=jnp.int32),
        cut_cells=jnp.asarray(cut_cells_host, dtype=jnp.int32),
        volume_fractions=jnp.asarray(fractions_host, dtype=jnp.float64),
        volume_quadrature=volume_quad,
        surface_quadrature=surface_quad,
        ghost_facet_domain=ghost_domain,
        fidelity=fidelity,
        classification_version=version,
        plan_id=plan_id,
    )


@final
class DiffuseDomainPlan(StrictModule, NonTrainableState):
    """Static regularized diffuse-domain formulation policy (always UNQUALIFIED)."""

    bandwidth: float = eqx.field(static=True)
    minimum_density: float = eqx.field(static=True)
    normal_epsilon: float = eqx.field(static=True)
    sign_convention: LevelSetSignConvention = eqx.field(static=True)
    profile: DiffuseProfileKind = eqx.field(static=True)
    fidelity: SharpMeasureFidelity = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        bandwidth: float,
        /,
        *,
        minimum_density: float = 0.0,
        normal_epsilon: float = 1.0e-12,
        sign_convention: LevelSetSignConvention = "negative_inside",
        profile: DiffuseProfileKind = "tanh",
        fidelity: SharpMeasureFidelity = SharpMeasureFidelity.UNQUALIFIED,
    ) -> None:
        eps = positive_finite_float(bandwidth, "bandwidth")
        min_rho = finite_real_scalar(minimum_density, "minimum_density")
        if not 0.0 <= min_rho < 1.0:
            raise ValueError("minimum_density must lie in [0, 1).")
        n_eps = positive_finite_float(normal_epsilon, "normal_epsilon")
        sign_ = parse(sign_convention, LevelSetSignConvention, "sign_convention")
        profile_ = parse(profile, DiffuseProfileKind, "profile")
        fidelity_ = parse(fidelity, SharpMeasureFidelity, "fidelity")
        if fidelity_ is not SharpMeasureFidelity.UNQUALIFIED:
            raise ValueError(
                "DiffuseDomainPlan must carry SharpMeasureFidelity.UNQUALIFIED; "
                "diffuse formulations cannot claim sharp measure fidelity."
            )
        self.bandwidth = eps
        self.minimum_density = min_rho
        self.normal_epsilon = n_eps
        self.sign_convention = sign_
        self.profile = profile_
        self.fidelity = fidelity_
        self.plan_id = canonical_fingerprint(
            {
                "kind": "diffuse-domain-plan",
                "bandwidth": eps,
                "minimum_density": min_rho,
                "normal_epsilon": n_eps,
                "sign_convention": sign_,
                "profile": profile_,
                "fidelity": fidelity_.value,
            }
        )

    @property
    def formulation(self) -> UnfittedFormulationKind:
        return "diffuse_domain"


@final
class DiffuseQuadratureFields(StrictModule):
    """Pure-JAX diffuse level-set values, gradients, indicators, and outward normals."""

    sdf_values: Array
    sdf_gradients: Array
    heaviside: Array
    dirac: Array
    outward_normals: Array
    normal_defined: Array


def _evaluate_diffuse_profile(
    signed_positive_inside: Array,
    plan: DiffuseDomainPlan,
    /,
) -> tuple[Array, Array]:
    dtype = signed_positive_inside.dtype
    bandwidth = jnp.asarray(plan.bandwidth, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    half = jnp.asarray(0.5, dtype=dtype)
    two = jnp.asarray(2.0, dtype=dtype)
    match plan.profile:
        case "tanh":
            scaled = signed_positive_inside / bandwidth
            raw_heaviside = half * (one + jnp.tanh(scaled))
            # Clamp argument to keep cosh^2 strictly finite in float32/float64
            # and keep reverse-mode AD NaN-free far outside the transition band.
            limit = jnp.asarray(350.0 if dtype == jnp.float64 else 40.0, dtype=dtype)
            safe_scaled = jnp.clip(scaled, -limit, limit)
            in_band = jnp.abs(scaled) <= limit
            cosh_val = jnp.cosh(safe_scaled)
            sech2 = jnp.where(in_band, one / (cosh_val * cosh_val), zero)
            dirac = sech2 / (two * bandwidth)
        case "cosine":
            raw_heaviside = regularized_heaviside_values(
                signed_positive_inside, width=plan.bandwidth
            )
            dirac = regularized_delta_values(signed_positive_inside, width=plan.bandwidth)
        case _:
            assert_never(plan.profile)
    min_density = jnp.asarray(plan.minimum_density, dtype=dtype)
    heaviside = jnp.maximum(raw_heaviside, min_density)
    return heaviside, dirac


@checked
def evaluate_diffuse_fields_at_points(
    plan: DiffuseDomainPlan,
    sdf_values: ArrayLike,
    sdf_gradients: ArrayLike,
    /,
) -> DiffuseQuadratureFields:
    """Evaluate diffuse Heaviside, Dirac, and unit outward normals from quadrature SDF data."""
    sdf = jnp.asarray(sdf_values, dtype=jnp.float64)
    grad = jnp.asarray(sdf_gradients, dtype=jnp.float64)
    if grad.ndim != sdf.ndim + 1 or grad.shape[:-1] != sdf.shape or grad.shape[-1] == 0:
        raise ValueError(
            "sdf_gradients must have shape sdf_values.shape + (dim,) with dim > 0."
        )
    dtype = sdf.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    sign_mult = jnp.asarray(_sign_multiplier(plan.sign_convention), dtype=dtype)
    normal_eps = jnp.asarray(plan.normal_epsilon, dtype=dtype)
    signed_pos = sign_mult * sdf
    heaviside, dirac = _evaluate_diffuse_profile(signed_pos, plan)
    # Outward normal points from active interior (signed_pos > 0) to exterior (signed_pos < 0).
    outward_grad = -sign_mult * grad
    grad_sq = jnp.sum(outward_grad * outward_grad, axis=-1)
    safe_sq = jnp.where(grad_sq > zero, grad_sq, one)
    grad_norm = jnp.where(grad_sq > zero, jnp.sqrt(safe_sq), zero)
    normal_defined = grad_norm > normal_eps
    outward_normals = outward_grad / jnp.maximum(grad_norm, normal_eps)[..., None]
    return DiffuseQuadratureFields(
        sdf_values=sdf,
        sdf_gradients=grad,
        heaviside=heaviside,
        dirac=dirac,
        outward_normals=outward_normals,
        normal_defined=normal_defined,
    )


def _interpolate_single_nodal_sdf(
    nodal: Array, basis: Array, grads: Array, /
) -> tuple[Array, Array]:
    if (
        basis.ndim != 2
        or grads.ndim != 3
        or basis.shape[1] != nodal.shape[0]
        or grads.shape[:2] != basis.shape
    ):
        raise ValueError(
            "Single-cell diffuse evaluation requires nodal_sdf (i,), basis (q, i), "
            "and physical_basis_gradients (q, i, d)."
        )
    return ein.contract("qi,i->q", basis, nodal), ein.contract("qid,i->qd", grads, nodal)


def _interpolate_batched_nodal_sdf(
    nodal: Array, basis: Array, grads: Array, /
) -> tuple[Array, Array]:
    n_cells, n_local = nodal.shape
    if basis.ndim == 2 and basis.shape[1] == n_local:
        q_count = basis.shape[0]
        sdf_vals = ein.contract("qi,ci->cq", basis, nodal)
    elif basis.ndim == 3 and basis.shape[0] == n_cells and basis.shape[2] == n_local:
        q_count = basis.shape[1]
        sdf_vals = ein.contract("cqi,ci->cq", basis, nodal)
    else:
        raise ValueError(
            "Batched diffuse evaluation requires basis_values of shape (q, i) or (c, q, i)."
        )
    if grads.ndim == 4 and grads.shape[:3] == (n_cells, q_count, n_local):
        sdf_grads = ein.contract("cqid,ci->cqd", grads, nodal)
    elif grads.ndim == 3 and grads.shape[:2] == (q_count, n_local):
        sdf_grads = ein.contract("qid,ci->cqd", grads, nodal)
    else:
        raise ValueError(
            "Batched diffuse evaluation requires physical_basis_gradients of shape "
            "(c, q, i, d) or (q, i, d)."
        )
    return sdf_vals, sdf_grads


@checked
def evaluate_diffuse_fields(
    plan: DiffuseDomainPlan,
    nodal_sdf: ArrayLike,
    basis_values: ArrayLike,
    physical_basis_gradients: ArrayLike,
    /,
) -> DiffuseQuadratureFields:
    """Interpolate a nodal SDF and evaluate diffuse indicators and outward normals in pure JAX."""
    nodal = jnp.asarray(nodal_sdf, dtype=jnp.float64)
    basis = jnp.asarray(basis_values, dtype=jnp.float64)
    grads = jnp.asarray(physical_basis_gradients, dtype=jnp.float64)

    if nodal.ndim == 1:
        sdf_vals, sdf_grads = _interpolate_single_nodal_sdf(nodal, basis, grads)
    elif nodal.ndim == 2:
        sdf_vals, sdf_grads = _interpolate_batched_nodal_sdf(nodal, basis, grads)
    else:
        raise ValueError("nodal_sdf must have rank 1 (i,) or rank 2 (cells, i).")

    return evaluate_diffuse_fields_at_points(plan, sdf_vals, sdf_grads)


__all__ = [
    "CutCellStatus",
    "CutFiniteElementPlan",
    "DiffuseDomainPlan",
    "DiffuseProfileKind",
    "DiffuseQuadratureFields",
    "LevelSetSignConvention",
    "TrimmedMeshPlan",
    "UnfittedFormulationKind",
    "evaluate_diffuse_fields",
    "evaluate_diffuse_fields_at_points",
    "prepare_cut_finite_element_plan",
    "prune_phantom_hp_slaves",
    "trim_inactive_cells",
]
