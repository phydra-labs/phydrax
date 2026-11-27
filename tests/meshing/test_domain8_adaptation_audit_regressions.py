#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Discriminating regression tests for Domain 8 adaptation, motion, curving,
proposals, quality, sizing, and metric audit findings (5.1-5.14 + Audit A)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import numpy as np
import pytest

import phydrax as phx
from phydrax._execution_resources import ExecutionGroupSpec
from phydrax._execution_runtime import ExecutionGroup
from phydrax._physical import SpatialCoordinateContract
from phydrax.discretization import (
    CellBlock,
    CellGeometrySpec,
    CellMesh,
    PolyhedralConnectivity,
)
from phydrax.discretization._view_support import OwnerLocalCellGeometry
from phydrax.discretization.fem import (
    FiniteElementHPEpoch,
    initial_finite_element_hp_topology,
    lagrange_element,
    prepare_finite_element_hp_epoch,
)
from phydrax.geometry._planar_embedding import PlanarEmbedding
from phydrax.geometry.brep import brep_box, brep_cylinder, prepare_brep_projection
from phydrax.geometry.brep._assembly import (
    BRepAffinePlacement,
    BRepAssemblyDefinition,
    BRepAssemblyGraph,
    BRepAssemblyUse,
)
from phydrax.geometry.brep._model import BRepGeometry, BRepModel
from phydrax.meshing import (
    advance_mesh_motion,
    associate_mesh_vertices,
    AssociationPropagationPolicy,
    CellFamilyPolicy,
    CellMeshAuditPolicy,
    CellMeshingResult,
    CellMeshingTarget,
    certify_cell_mesh,
    curve_cell_mesh,
    evaluate_cell_quality,
    evaluate_finite_volume_quality,
    execute_mesh_adaptation,
    HighOrderCurvingPolicy,
    HighOrderCurvingStatus,
    MarkedMeshAdaptation,
    mesh_proposal_scope,
    MeshAdaptationPolicy,
    MeshAdaptationRoute,
    MeshAdaptationStatus,
    MeshCoordinateProposal,
    MeshingEntityKind,
    MeshingScope,
    MeshLabel,
    MeshMarkingProposal,
    MeshMetricField,
    MeshMetricProposal,
    MeshMetricSamples,
    MeshMotionDecision,
    MeshMotionMonitor,
    MeshPart,
    MeshProposalSafetyPolicy,
    MeshSizeProposal,
    MetricComplexityStatus,
    MetricNormalizationPolicy,
    normalize_mesh_metric,
    PeriodicCoupling,
    prepare_mesh_adaptation,
    prepare_mesh_proposal,
    RegionRole,
    RegionSeed,
    resolve_size_controls,
    SizeCombinationPolicy,
    SizeFieldDomain,
    summarize_cell_quality,
    UniformSizeControl,
    verify_curved_geometry,
    VolumeFillStrategy,
    VolumeMeshingSpec,
)
from phydrax.meshing._association import GeometryAssociation, GeometryAssociationKind
from phydrax.meshing._curving import (
    _apply_periodic,
    _periodic_nodes,
    _straight_geometry,
)
from phydrax.meshing._distribution import (
    MeshDistribution,
    OwnerLocalCellShardRows,
    prepare_owner_local_cell_shard,
)
from phydrax.meshing._motion import advance_owner_local_mesh_motion
from phydrax.meshing._plc_source import PiecewiseLinearComplex
from phydrax.meshing._polyhedral_adaptation import (
    adapt_polyhedral_mesh,
    PolyhedralAdaptationOperation,
    PolyhedralAdaptationRequest,
)
from phydrax.meshing._polyhedral_adaptation_shared import PolyhedralAdaptationError
from phydrax.meshing.providers import (
    NativeMeshingOptions,
    NativeMeshingProvider,
    NativePolyhedralSource,
)


_CONTRACT = SpatialCoordinateContract.si()
_CUBE_FACES = (
    (0, 3, 2, 1),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (3, 7, 6, 2),
    (0, 4, 7, 3),
    (1, 2, 6, 5),
)
_CUBE_VERTICES = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)


def _polyhedral_box_mesh(
    offsets: tuple[tuple[int, int, int], ...],
    /,
    *,
    cell_ids: tuple[int, ...],
    vertex_start: int = 100,
) -> CellMesh:
    points: list[tuple[int, int, int]] = []
    point_rows: dict[tuple[int, int, int], int] = {}

    def vertex(point: tuple[int, int, int], /) -> int:
        row = point_rows.get(point)
        if row is None:
            row = len(points)
            point_rows[point] = row
            points.append(point)
        return row

    cells: list[tuple[np.ndarray, ...]] = []
    for ox, oy, oz in offsets:
        local = tuple(vertex((x + ox, y + oy, z + oz)) for x, y, z in _CUBE_VERTICES)
        cells.append(
            tuple(
                np.asarray([local[index] for index in face], dtype=np.int32)
                for face in _CUBE_FACES
            )
        )
    return CellMesh.from_polyhedra(
        np.asarray(points, dtype=np.float64),
        cells,
        vertex_global_ids=np.arange(
            vertex_start, vertex_start + len(points), dtype=np.int64
        ),
        cell_global_ids=np.asarray(cell_ids, dtype=np.int64),
    )


def _mesh_scope(mesh: CellMesh, dimension: int, ids: tuple[int, ...], /) -> MeshingScope:
    return MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        MeshingEntityKind.MESH,
        dimension,
        mesh.entity_set(dimension).entity_set_id,
        np.asarray(ids, dtype=np.int64),
    )


def _two_occurrence_model(
    source: BRepModel,
    shift: tuple[Fraction, Fraction, Fraction],
    /,
) -> BRepModel:
    placement = BRepAffinePlacement.from_matrix(
        (
            (1, 0, 0, shift[0]),
            (0, 1, 0, shift[1]),
            (0, 0, 1, shift[2]),
            (0, 0, 0, 1),
        )
    )
    assembly = BRepAssemblyGraph(
        roots=(BRepAssemblyUse("pair", definition_id="copies"),),
        definitions=(
            BRepAssemblyDefinition(
                "copies",
                (
                    BRepAssemblyUse("left", solid_index=0),
                    BRepAssemblyUse("right", placement=placement, solid_index=0),
                ),
            ),
        ),
        solid_count=1,
    )
    original = source.geometry
    geometry = BRepGeometry(
        vertex_points=original.vertex_points,
        vertex_exact_points=original.vertex_exact_points,
        vertex_roots=original.vertex_roots,
        curves=original.curves,
        edge_curves=original.edge_curves,
        edge_ranges=original.edge_ranges,
        edge_vertices=original.edge_vertices,
        edge_endpoint_roots=original.edge_endpoint_roots,
        pcurves=original.pcurves,
        coedge_edges=original.coedge_edges,
        coedge_senses=original.coedge_senses,
        coedge_endpoint_roots=original.coedge_endpoint_roots,
        face_loops=original.face_loops,
        shell_faces=original.shell_faces,
        shell_orientations=original.shell_orientations,
        solid_shells=original.solid_shells,
        assembly_graph=assembly,
    )
    return BRepModel(
        geometry=geometry,
        patches=source.patches,
        parameter_bounds=source.parameter_bounds,
        orientation=source.orientation,
        trim_domains=source.trim_domains,
        physical_tags=source.physical_tags,
        coordinate_contract=source.coordinate_contract,
        report=source.report,
    )


def _plc_material_l() -> PiecewiseLinearComplex:
    points: list[tuple[int, int, int]] = []
    point_rows: dict[tuple[int, int, int], int] = {}

    def vertex(point: tuple[int, int, int], /) -> int:
        row = point_rows.get(point)
        if row is None:
            row = len(points)
            point_rows[point] = row
            points.append(point)
        return row

    face_owner: dict[tuple[int, ...], tuple[tuple[int, ...], int]] = {}
    interfaces: list[tuple[tuple[int, ...], tuple[int, int]]] = []
    for ox, oy, region in ((0, 0, 0), (1, 0, 0), (0, 1, 1)):
        local = tuple(vertex((x + ox, y + oy, z)) for x, y, z in _CUBE_VERTICES)
        for face in _CUBE_FACES:
            loop = tuple(local[index] for index in face)
            key = tuple(sorted(loop))
            previous = face_owner.pop(key, None)
            if previous is None:
                face_owner[key] = (loop, region)
            elif previous[1] != region:
                previous_loop, previous_region = previous
                oriented = (
                    tuple(reversed(previous_loop))
                    if previous_region == 0
                    else previous_loop
                )
                interfaces.append((oriented, (0, 1)))
    polygons = [loop for loop, _ in face_owner.values()] + [
        loop for loop, _ in interfaces
    ]
    region_sides = [(-1, region) for _, region in face_owner.values()] + [
        sides for _, sides in interfaces
    ]
    return PiecewiseLinearComplex(
        np.asarray(points, dtype=np.float64),
        tuple(np.asarray(loop, dtype=np.int64) for loop in polygons),
        np.arange(len(polygons), dtype=np.int64),
        np.asarray(region_sides, dtype=np.int64),
        ("base", "upper"),
        segments=np.empty((0, 2), dtype=np.int64),
        vertex_ids=tuple(f"l-vertex-{row}" for row in range(len(points))),
        vertex_occurrence_paths=((),) * len(points),
        facet_ids=tuple(f"l-facet-{row}" for row in range(len(polygons))),
        facet_occurrence_paths=((),) * len(polygons),
        segment_ids=(),
        segment_occurrence_paths=(),
        region_occurrence_paths=((), ()),
    )


# 5.1 ---------------------------------------------------------------------------


@pytest.mark.meshcore
def test_5_1_polyhedral_route_honors_protected_cells_and_edges() -> None:
    mesh = _polyhedral_box_mesh(((0, 0, 0), (1, 0, 0), (0, 1, 0)), cell_ids=(10, 20, 30))
    source = certify_cell_mesh(mesh, _CONTRACT, geometry=CellGeometrySpec.affine(mesh))
    plane_request = PolyhedralAdaptationRequest(
        PolyhedralAdaptationOperation.PLANE_SPLIT,
        planes=np.asarray(((0.0, 1.0, 0.0, 0.5),), dtype=np.float64),
    )

    # Protecting crossed cell 10 must refuse the plane split.
    protected_cell_policy = MeshAdaptationPolicy(
        MeshAdaptationRoute.NATIVE_POLYHEDRAL,
        protected_scopes=(_mesh_scope(mesh, 3, (10,)),),
    )
    with pytest.raises(PolyhedralAdaptationError, match="protected polyhedral cell"):
        execute_mesh_adaptation(
            prepare_mesh_adaptation(source, plane_request, policy=protected_cell_policy)
        )

    # Protecting a crossed edge (y=0 to y=1 at x=0, z=0) must refuse the split.
    connectivity = mesh.connectivity
    assert isinstance(connectivity, PolyhedralConnectivity)
    coords = np.asarray(mesh.coordinates, dtype=np.float64)
    edges = np.asarray(connectivity.edges, dtype=np.int64)
    edge_ids = np.asarray(connectivity.edge_global_ids, dtype=np.int64)
    crossed_edges = [
        int(edge_ids[row])
        for row, (u, v) in enumerate(edges.tolist())
        if min(coords[u, 1], coords[v, 1]) < 0.5 < max(coords[u, 1], coords[v, 1])
    ]
    assert crossed_edges
    protected_edge_policy = MeshAdaptationPolicy(
        MeshAdaptationRoute.NATIVE_POLYHEDRAL,
        protected_scopes=(_mesh_scope(mesh, 1, (crossed_edges[0],)),),
    )
    with pytest.raises(PolyhedralAdaptationError, match="protected polyhedral edge"):
        execute_mesh_adaptation(
            prepare_mesh_adaptation(source, plane_request, policy=protected_edge_policy)
        )

    # Protecting cell 10 during agglomeration of (10, 20) must also refuse.
    agglom_request = PolyhedralAdaptationRequest(
        PolyhedralAdaptationOperation.AGGLOMERATE,
        agglomerations=((10, 20),),
    )
    with pytest.raises(PolyhedralAdaptationError, match="protected polyhedral cell"):
        execute_mesh_adaptation(
            prepare_mesh_adaptation(source, agglom_request, policy=protected_cell_policy)
        )


# 5.2 ---------------------------------------------------------------------------


@pytest.mark.meshcore
def test_5_2_polyhedral_plane_split_keeps_protected_face_across_multiple_cuts() -> None:
    base = _polyhedral_box_mesh(((0, 0, 0),), cell_ids=(10,), vertex_start=0)
    connectivity = base.connectivity
    assert isinstance(connectivity, PolyhedralConnectivity)
    coords = np.asarray(base.coordinates, dtype=np.float64)
    face_offsets = np.asarray(connectivity.face_vertex_offsets, dtype=np.int64)
    face_values = np.asarray(connectivity.face_vertex_values, dtype=np.int64)
    authored_face_ids = np.arange(connectivity.face_count, dtype=np.int64)
    bottom_face_row = next(
        row
        for row in range(connectivity.face_count)
        if np.all(
            coords[face_values[face_offsets[row] : face_offsets[row + 1]], 2] == 0.0
        )
    )
    authored_face_ids[bottom_face_row] = 100
    rebuilt_connectivity = eqx.tree_at(
        lambda value: value.face_global_ids,
        connectivity,
        phx.discretization._cell_mesh.jnp.asarray(authored_face_ids, dtype=np.int64),
    )
    cube = CellMesh(
        base.coordinates,
        base.blocks,
        vertex_global_ids=base.vertex_global_ids,
        entity_global_ids={
            1: connectivity.edge_global_ids,
            2: authored_face_ids,
        },
        polyhedral_connectivity=rebuilt_connectivity,
    )

    # First plane z = 0.5 is parallel to face 100 (leaves it intact);
    # second plane x = 0.5 crosses face 100 and must still be refused!
    two_cuts = PolyhedralAdaptationRequest(
        PolyhedralAdaptationOperation.PLANE_SPLIT,
        planes=np.asarray(
            ((0.0, 0.0, 1.0, 0.5), (1.0, 0.0, 0.0, 0.5)), dtype=np.float64
        ),
    )
    with pytest.raises(PolyhedralAdaptationError, match="protected polyhedral face"):
        adapt_polyhedral_mesh(
            cube,
            two_cuts,
            protected_face_ids=np.asarray((100,), dtype=np.int64),
        )

    # Positive control: two planes parallel to face 100 leave face 100 intact.
    parallel_cuts = PolyhedralAdaptationRequest(
        PolyhedralAdaptationOperation.PLANE_SPLIT,
        planes=np.asarray(
            ((0.0, 0.0, 1.0, 0.25), (0.0, 0.0, 1.0, 0.75)), dtype=np.float64
        ),
    )
    outcome = adapt_polyhedral_mesh(
        cube,
        parallel_cuts,
        protected_face_ids=np.asarray((100,), dtype=np.int64),
    )
    assert outcome.target_mesh.blocks[0].cell_count == 3


# 5.3 ---------------------------------------------------------------------------


def test_5_3_audit_only_motion_refuses_stale_cad_edge_parameters() -> None:
    box = brep_box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), coordinate_contract=_CONTRACT)
    projection = prepare_brep_projection(box)
    # 3D mesh on the unit cube split at midpoint (0.5, 0.0, 0.0) of bottom front edge.
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    cells = np.asarray(((0, 1, 3, 4), (1, 2, 3, 4)), dtype=np.int32)
    mesh = CellMesh.from_tetrahedra(points, cells)
    association = associate_mesh_vertices(
        mesh,
        projection,
        policy=AssociationPropagationPolicy(classification_tolerance=1.0e-8),
    )
    # Vertex 1 lies on a CAD edge (dim=1) with finite edge parameter.
    assert int(np.asarray(association.source_dimensions)[1]) == 1
    assert np.isfinite(float(np.asarray(association.parameters)[1, 0]))

    source = certify_cell_mesh(mesh, _CONTRACT, associations=(association,))
    assert source.certification is None

    # Slide vertex 1 along the SAME CAD edge to (0.55, 0.0, 0.0) with zero residual.
    moved = points.copy()
    moved[1, 0] = 0.55
    monitor = MeshMotionMonitor(source.mesh)
    advance = advance_mesh_motion(monitor, source, moved, boundary_residual=0.0)

    assert advance.decision is MeshMotionDecision.REJECT
    assert not advance.accepted
    assert advance.result is None
    detail = advance.assessments[-1].failure_detail or ""
    assert "stale coordinate-dependent" in detail


# 5.4 ---------------------------------------------------------------------------


def test_5_4_audit_only_motion_keeps_source_audit_policy() -> None:
    points = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    cells = np.asarray(((0, 1, 2),), dtype=np.int32)
    mesh = CellMesh.from_triangles(points, cells)
    strict_policy = CellMeshAuditPolicy(minimum_measure=0.45)
    source = certify_cell_mesh(mesh, _CONTRACT, audit_policy=strict_policy)
    assert source.certification is None
    assert source.audit.policy.policy_id == strict_policy.policy_id

    # Scale both axes by 7/8: Jacobian ratio 49/64 > 0.5, shape ratio = 1,
    # area = 49/128 = 0.3828125 < 0.45 -> must be rejected under source.audit.policy.
    monitor = MeshMotionMonitor(source.mesh)
    shrunk = points * (7.0 / 8.0)
    rejected = advance_mesh_motion(monitor, source, shrunk, boundary_residual=0.0)
    assert rejected.decision is MeshMotionDecision.REJECT
    assert not rejected.accepted
    assert rejected.result is None

    # Positive control: scaling by 0.97 gives area 0.47045 > 0.45 and preserves policy.
    accepted = advance_mesh_motion(
        monitor, source, points * 0.97, boundary_residual=0.0
    )
    assert accepted.accepted
    assert accepted.result is not None
    assert accepted.result.audit.policy.policy_id == strict_policy.policy_id


# 5.5 ---------------------------------------------------------------------------


@pytest.mark.meshcore
def test_5_5_curving_and_verify_preserve_occurrence_paths() -> None:
    cylinder = brep_cylinder(1.0, 1.0, coordinate_contract=_CONTRACT)
    # Two occurrences of the same cylinder: "left" centered at (0, 0, 0),
    # "right" shifted by (-1/5, +1/5, 0) so chord midpoint (0.5, -0.5, 0) of "left"
    # lies ~29x closer to "right"'s rim than to "left"'s rim!
    shifted_model = _two_occurrence_model(
        cylinder, (Fraction(-1, 5), Fraction(1, 5), Fraction(0))
    )
    shifted_projection = prepare_brep_projection(shifted_model)
    left_path = ("pair", "left")

    # Closed 8-triangle cylindrical side tube on the "left" cylinder:
    # bottom/top mesh boundary edges lie on CAD circular rims; interior edges
    # and faces lie on the cylindrical side face.
    points = np.asarray(
        (
            (0.0, 1.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, 1.0, 1.0),
            (1.0, 0.0, 1.0),
            (0.0, -1.0, 1.0),
            (-1.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    triangles = []
    for index in range(4):
        next_index = (index + 1) % 4
        triangles.append((index, next_index, next_index + 4))
        triangles.append((index, next_index + 4, index + 4))
    mesh = CellMesh(
        points,
        (CellBlock("side", "triangle", np.asarray(triangles, dtype=np.int32)),),
    )
    base_projection = prepare_brep_projection(cylinder)
    base_assoc = associate_mesh_vertices(
        mesh,
        base_projection,
        policy=AssociationPropagationPolicy(classification_tolerance=1.0e-8),
    )
    dims = np.asarray(base_assoc.source_dimensions, dtype=np.int8)
    indices = np.asarray(base_assoc.source_indices, dtype=np.int64)
    left_source_ids = tuple(
        phx.geometry.brep.brep_entity_id(
            shifted_projection.source_id,
            shifted_projection.source_revision,
            int(dim),
            int(index),
            occurrence_path=left_path,
        )
        for dim, index in zip(dims.tolist(), indices.tolist(), strict=True)
    )
    left_assoc = GeometryAssociation(
        GeometryAssociationKind.BREP,
        shifted_projection.source_id,
        shifted_projection.source_revision,
        mesh.entity_set(0).entity_set_id,
        mesh.vertex_global_ids,
        left_source_ids,
        np.zeros((8,), dtype=np.float64),
        source_dimensions=dims,
        source_indices=indices,
        source_occurrence_paths=(left_path,) * 8,
    )

    curving_policy = HighOrderCurvingPolicy(degree=2, relaxation_rounds=1)
    curved = curve_cell_mesh(mesh, left_assoc, shifted_projection, policy=curving_policy)
    assert curved.status is HighOrderCurvingStatus.CURVED
    assert curved.evidence.accepted

    # Every curved node must lie on "left"'s unit cylinder (center (0, 0), radius 1),
    # including the chord midpoint between (1, 0, 0) and (0, -1, 0) whose straight
    # position (0.5, -0.5, 0) is ~29x closer to "right"'s rim!
    curved_coords = np.asarray(curved.geometry.coordinates, dtype=np.float64)
    np.testing.assert_allclose(
        np.linalg.norm(curved_coords[:, :2], axis=1), 1.0, atol=1.0e-6
    )
    arc_matches = np.flatnonzero(
        (curved_coords[:, 0] > 0.5)
        & (curved_coords[:, 1] < -0.5)
        & np.isclose(curved_coords[:, 2], 0.0, atol=1.0e-6)
    )
    assert arc_matches.size == 1
    arc_node = int(arc_matches[0])
    np.testing.assert_allclose(
        curved_coords[arc_node],
        (np.sqrt(0.5), -np.sqrt(0.5), 0.0),
        atol=1.0e-6,
    )

    verified = verify_curved_geometry(
        curved.geometry, mesh, left_assoc, shifted_projection, policy=curving_policy
    )
    assert verified.accepted

    # Perturb the arc midpoint onto "right"'s rim (center (-0.2, +0.2), radius 1):
    # verify_curved_geometry MUST reject it against left_assoc!
    wrong_coords = curved_coords.copy()
    direction = np.asarray((0.7, -0.7), dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    wrong_coords[arc_node, :2] = np.asarray((-0.2, 0.2)) + direction
    wrong_geom = CellGeometrySpec(
        dict(
            zip(
                curved.geometry.block_names,
                curved.geometry.elements,
                strict=True,
            )
        ),
        dict(
            zip(
                curved.geometry.block_names,
                curved.geometry.geometry_dofs,
                strict=True,
            )
        ),
        wrong_coords,
    )
    wrong_verified = verify_curved_geometry(
        wrong_geom, mesh, left_assoc, shifted_projection, policy=curving_policy
    )
    assert not wrong_verified.accepted
    assert wrong_verified.maximum_residual > 0.2

    # Coincident occurrences (zero shift): unambiguous left_path must NOT tie/fail!
    coincident_model = _two_occurrence_model(
        cylinder, (Fraction(0), Fraction(0), Fraction(0))
    )
    coincident_projection = prepare_brep_projection(coincident_model)
    coincident_ids = tuple(
        phx.geometry.brep.brep_entity_id(
            coincident_projection.source_id,
            coincident_projection.source_revision,
            int(dim),
            int(index),
            occurrence_path=left_path,
        )
        for dim, index in zip(dims.tolist(), indices.tolist(), strict=True)
    )
    coincident_assoc = GeometryAssociation(
        GeometryAssociationKind.BREP,
        coincident_projection.source_id,
        coincident_projection.source_revision,
        mesh.entity_set(0).entity_set_id,
        mesh.vertex_global_ids,
        coincident_ids,
        np.zeros((8,), dtype=np.float64),
        source_dimensions=dims,
        source_indices=indices,
        source_occurrence_paths=(left_path,) * 8,
    )
    coincident_curved = curve_cell_mesh(
        mesh, coincident_assoc, coincident_projection, policy=curving_policy
    )
    assert coincident_curved.status is HighOrderCurvingStatus.CURVED
    assert coincident_curved.evidence.accepted


# Audit A (_curving.py multi-axis periodic) -------------------------------------


def test_audit_a_curving_multi_axis_periodic_shared_edge_invariance() -> None:
    # Single unit hexahedron [0, 1]^3 with P2 Lagrange geometry (12 edge midpoints).
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.0),
            (1.0, 1.0, 1.0),
            (0.0, 1.0, 1.0),
        ),
        dtype=np.float64,
    )
    mesh = CellMesh(
        points,
        (
            CellBlock(
                "hex",
                "hexahedron",
                np.asarray(((0, 1, 2, 3, 4, 5, 6, 7),), dtype=np.int32),
            ),
        ),
    )
    straight = _straight_geometry(mesh, 2)
    coords = np.asarray(straight.coordinates, dtype=np.float64)
    vids = np.asarray(mesh.vertex_global_ids, dtype=np.int64)
    part = MeshPart("box", certify_cell_mesh(mesh, _CONTRACT))

    def vscope(mask: np.ndarray, /) -> MeshingScope:
        return part.scope(0, np.asarray(vids[mask], dtype=np.int64))

    # Case 1 (Disjoint-target chain):
    # Coupling 1 (X): edge (0,0,z) -> edge (1,0,z)
    # Coupling 2 (Y): edge (1,0,z) -> edge (1,1,z)
    x_chain = PeriodicCoupling(
        part,
        part,
        vscope((points[:, 0] == 0.0) & (points[:, 1] == 0.0)),
        vscope((points[:, 0] == 1.0) & (points[:, 1] == 0.0)),
        np.eye(3, dtype=np.float64),
        np.asarray((1.0, 0.0, 0.0), dtype=np.float64),
    )
    y_chain = PeriodicCoupling(
        part,
        part,
        vscope((points[:, 0] == 1.0) & (points[:, 1] == 0.0)),
        vscope((points[:, 0] == 1.0) & (points[:, 1] == 1.0)),
        np.eye(3, dtype=np.float64),
        np.asarray((0.0, 1.0, 0.0), dtype=np.float64),
    )
    chain_pairs = _periodic_nodes(mesh, straight, (x_chain, y_chain))
    node_00 = int(
        np.flatnonzero(np.all(np.isclose(coords, (0.0, 0.0, 0.5)), axis=1))[0]
    )
    node_10 = int(
        np.flatnonzero(np.all(np.isclose(coords, (1.0, 0.0, 0.5)), axis=1))[0]
    )
    node_11 = int(
        np.flatnonzero(np.all(np.isclose(coords, (1.0, 1.0, 0.5)), axis=1))[0]
    )
    moved = coords.copy()
    delta = np.asarray((0.03, -0.04, 0.05), dtype=np.float64)
    moved[node_00] += delta
    propagated = _apply_periodic(moved, chain_pairs)
    np.testing.assert_allclose(
        propagated[node_10], propagated[node_00] + (1.0, 0.0, 0.0), atol=1.0e-14
    )
    np.testing.assert_allclose(
        propagated[node_11], propagated[node_10] + (0.0, 1.0, 0.0), atol=1.0e-14
    )
    np.testing.assert_allclose(
        propagated[node_11], propagated[node_00] + (1.0, 1.0, 0.0), atol=1.0e-14
    )

    # Case 2 (Full 2-axis periodic box faces sharing target edge (1,1,z)):
    x_full = PeriodicCoupling(
        part,
        part,
        vscope(points[:, 0] == 0.0),
        vscope(points[:, 0] == 1.0),
        np.eye(3, dtype=np.float64),
        np.asarray((1.0, 0.0, 0.0), dtype=np.float64),
    )
    y_full = PeriodicCoupling(
        part,
        part,
        vscope(points[:, 1] == 0.0),
        vscope(points[:, 1] == 1.0),
        np.eye(3, dtype=np.float64),
        np.asarray((0.0, 1.0, 0.0), dtype=np.float64),
        source_ids=np.asarray((1, 0, 5, 4), dtype=np.int64),
    )
    full_pairs = _periodic_nodes(mesh, straight, (x_full, y_full))
    node_01 = int(
        np.flatnonzero(np.all(np.isclose(coords, (0.0, 1.0, 0.5)), axis=1))[0]
    )
    propagated_full = _apply_periodic(moved, full_pairs)
    np.testing.assert_allclose(
        propagated_full[node_10],
        propagated_full[node_00] + (1.0, 0.0, 0.0),
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        propagated_full[node_01],
        propagated_full[node_00] + (0.0, 1.0, 0.0),
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        propagated_full[node_11],
        propagated_full[node_00] + (1.0, 1.0, 0.0),
        atol=1.0e-14,
    )

    # Case 3 (Cycle): x -> y -> x must be rejected.
    x_rev = PeriodicCoupling(
        part,
        part,
        vscope((points[:, 0] == 1.0) & (points[:, 1] == 0.0)),
        vscope((points[:, 0] == 0.0) & (points[:, 1] == 0.0)),
        np.eye(3, dtype=np.float64),
        np.asarray((-1.0, 0.0, 0.0), dtype=np.float64),
    )
    with pytest.raises(ValueError, match="cycle"):
        _periodic_nodes(mesh, straight, (x_chain, x_rev))


# 5.6 ---------------------------------------------------------------------------


def test_5_6_proposal_reports_unmet_metric_and_size_adaptation_status() -> None:
    points = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    cells = np.asarray(((0, 1, 2),), dtype=np.int32)
    mesh = CellMesh.from_triangles(points, cells)
    source = certify_cell_mesh(mesh, _CONTRACT)
    policy = MeshProposalSafetyPolicy(
        source,
        protected_scopes=(mesh_proposal_scope(source, 2),),
        minimum_size=0.05,
        maximum_size=2.0,
        maximum_displacement=0.1,
    )

    # Size proposal requesting h = 0.25 on a fully protected unit triangle stalls.
    size_proposal = MeshSizeProposal(
        source,
        mesh_proposal_scope(source, 0),
        np.full((3,), 0.25, dtype=np.float64),
        proposer_id="test",
    )
    size_tx = prepare_mesh_proposal(source, size_proposal, policy)
    assert size_tx.adaptation is not None
    assert not size_tx.adaptation.status.converged
    assert not size_tx.compliance.passed
    assert not size_tx.admissible
    with pytest.raises(ValueError, match="admissible"):
        size_tx.commit(source)

    # Metric proposal requesting M = 16 I on the same protected triangle also refuses commit.
    metric_proposal = MeshMetricProposal(
        source,
        mesh_proposal_scope(source, 0),
        np.broadcast_to(16.0 * np.eye(2, dtype=np.float64), (3, 2, 2)),
        proposer_id="test",
    )
    metric_tx = prepare_mesh_proposal(source, metric_proposal, policy)
    assert metric_tx.adaptation is not None
    assert not metric_tx.adaptation.status.converged
    assert not metric_tx.compliance.passed
    assert not metric_tx.admissible
    with pytest.raises(ValueError, match="admissible"):
        metric_tx.commit(source)

    # Separate from partial marking, which remains committable when valid.
    four_points = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5)),
        dtype=np.float64,
    )
    four_mesh = CellMesh.from_triangles(
        four_points,
        np.asarray(((0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)), dtype=np.int32),
        cell_global_ids=np.asarray((10, 20, 30, 40), dtype=np.int64),
    )
    four_source = certify_cell_mesh(four_mesh, _CONTRACT)
    partial_policy = MeshProposalSafetyPolicy(
        four_source,
        protected_scopes=(mesh_proposal_scope(four_source, 2, np.asarray((10,))),),
        minimum_size=0.05,
        maximum_size=2.0,
        maximum_displacement=0.1,
    )
    mark_proposal = MeshMarkingProposal(
        four_source,
        mesh_proposal_scope(four_source, 2),
        np.ones((4,), dtype=np.float64),
        proposer_id="test",
    )
    mark_tx = prepare_mesh_proposal(four_source, mark_proposal, partial_policy)
    assert mark_tx.adaptation is not None
    assert mark_tx.adaptation.status is MeshAdaptationStatus.PARTIAL
    assert mark_tx.admissible
    committed_partial = mark_tx.commit(four_source)
    assert committed_partial.mesh.topology_id != four_source.mesh.topology_id


# 5.7 ---------------------------------------------------------------------------


def test_5_7_coordinate_proposal_preserves_planar_embedding() -> None:
    points = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5)),
        dtype=np.float64,
    )
    cells = np.asarray(((0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)), dtype=np.int32)
    mesh = CellMesh.from_triangles(points, cells)
    embedding = PlanarEmbedding(
        (1.0, -2.0, 3.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
    )
    source = certify_cell_mesh(mesh, _CONTRACT, planar_embedding=embedding)
    assert source.planar_embedding is not None
    proposal = MeshCoordinateProposal(
        source,
        mesh_proposal_scope(source, 0, np.asarray((4,), dtype=np.int64)),
        np.asarray(((0.56, 0.44),), dtype=np.float64),
        source.coordinate_contract,
        proposer_id="test",
    )
    policy = MeshProposalSafetyPolicy(
        source,
        minimum_size=0.05,
        maximum_size=2.0,
        maximum_displacement=0.1,
        coordinate_bounds=np.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=np.float64),
        maximum_optimization_iterations=10,
    )
    tx = prepare_mesh_proposal(source, proposal, policy)
    assert tx.admissible
    committed = tx.commit(source)
    assert committed.planar_embedding is not None
    assert committed.planar_embedding.embedding_id == embedding.embedding_id


# 5.8 ---------------------------------------------------------------------------


@pytest.mark.meshcore
def test_5_8_restricted_power_regeneration_retains_user_labels() -> None:
    complex_ = _plc_material_l()
    initial = NativePolyhedralSource(
        complex_,
        "polyhedral-label-retention",
        "initial-sites",
        sites=np.asarray(
            ((0.5, 0.5, 0.5), (1.5, 0.5, 0.5), (0.5, 1.5, 0.5)), dtype=np.float64
        ),
        weights=np.zeros((3,), dtype=np.float64),
        site_ids=("old-west", "old-east", "old-upper"),
    )
    successor = NativePolyhedralSource(
        complex_,
        "polyhedral-label-retention",
        "successor-sites",
        sites=np.asarray(
            ((0.4, 0.5, 0.5), (1.4, 0.5, 0.5), (0.5, 1.5, 0.5)), dtype=np.float64
        ),
        weights=np.zeros((3,), dtype=np.float64),
        site_ids=("new-west", "new-east", "new-upper"),
    )
    seeds = (
        RegionSeed(
            np.asarray((0.5, 0.5, 0.5), dtype=np.float64),
            "base",
            "steel",
            RegionRole.SOLID,
        ),
        RegionSeed(
            np.asarray((0.5, 1.5, 0.5), dtype=np.float64),
            "upper",
            "copper",
            RegionRole.SOLID,
        ),
    )
    initial_spec = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        MeshingScope.whole(initial, 2),
        VolumeFillStrategy.POLYHEDRAL,
        size_controls=(),
        region_seeds=seeds,
    )
    successor_spec = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        MeshingScope.whole(successor, 2),
        VolumeFillStrategy.POLYHEDRAL,
        size_controls=(),
        region_seeds=seeds,
    )
    base_source = (
        NativeMeshingProvider(NativeMeshingOptions("plc_restricted_power"))
        .plan(initial, initial_spec, coordinate_contract=_CONTRACT)
        .execute(prove=True)
    )
    all_cell_ids = tuple(
        int(v)
        for v in np.asarray(base_source.mesh.entity_set(3).entity_ids, dtype=np.int64)
    )
    user_label = MeshLabel("user_all_cells", _mesh_scope(base_source.mesh, 3, all_cell_ids))
    assert base_source.certification is not None
    labels_with_user = (*base_source.labels, user_label)
    audited = certify_cell_mesh(
        base_source.mesh,
        base_source.coordinate_contract,
        geometry=base_source.geometry,
        certification_inputs=base_source.certification.inputs,
        patches=base_source.patches,
        zones=base_source.zones,
        labels=labels_with_user,
        attributes=base_source.attributes,
        associations=base_source.associations,
        region_boundary_evidence=base_source.region_boundary_evidence,
    )
    source = CellMeshingResult(
        base_source.mesh,
        base_source.geometry,
        base_source.coordinate_contract,
        audited.audit,
        base_source.quality,
        base_source.compliance,
        base_source.trace,
        base_source.provider,
        base_source.runtime,
        base_source.derivative_mode,
        base_source.provenance,
        patches=base_source.patches,
        zones=base_source.zones,
        labels=labels_with_user,
        attributes=base_source.attributes,
        associations=base_source.associations,
        region_boundary_evidence=base_source.region_boundary_evidence,
        certification=audited.certification,
    )
    request = PolyhedralAdaptationRequest(
        PolyhedralAdaptationOperation.REGENERATE,
        regeneration_source=successor,
        volume_specification=successor_spec,
    )
    adapted = execute_mesh_adaptation(
        prepare_mesh_adaptation(
            source,
            request,
            policy=MeshAdaptationPolicy(MeshAdaptationRoute.NATIVE_POLYHEDRAL),
        )
    )
    assert adapted.status is MeshAdaptationStatus.COMPLETE
    target_labels = {label.name: label for label in adapted.target.labels}
    assert "user_all_cells" in target_labels
    np.testing.assert_array_equal(
        np.asarray(target_labels["user_all_cells"].scope.entity_ids, dtype=np.int64),
        np.sort(
            np.asarray(adapted.target.mesh.entity_set(3).entity_ids, dtype=np.int64)
        ),
    )
    assert {f"power-site:{site}" for site in successor.site_ids} <= set(target_labels)


# 5.9 ---------------------------------------------------------------------------


def test_5_9_summarize_cell_quality_rejects_stale_coordinate_epoch() -> None:
    points = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    mesh1 = CellMesh.from_triangles(points, np.asarray(((0, 1, 2),), dtype=np.int32))
    p2_element = lagrange_element("triangle", 2)
    p2_coords = np.asarray(
        (
            (0.0, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (0.5, 0.0),
            (0.5, 0.5),
            (0.0, 0.5),
        ),
        dtype=np.float64,
    )
    p2_geom = CellGeometrySpec(
        {mesh1.blocks[0].name: p2_element},
        {mesh1.blocks[0].name: np.asarray(((0, 1, 2, 3, 4, 5),), dtype=np.int32)},
        p2_coords,
    )
    result1 = certify_cell_mesh(mesh1, _CONTRACT, geometry=p2_geom)
    mapped_eval = result1.quality.evaluation
    assert mapped_eval.measure_absolute_errors is not None

    # Same epoch succeeds with threshold below 0.5.
    same_report = summarize_cell_quality(mesh1, mapped_eval, minimum_measure=0.4)
    assert not same_report.measure_failure_ids

    # Shrinking coordinates preserves topology/block names/cell IDs but changes area to 0.125.
    mesh2 = mesh1.with_coordinates(0.5 * points, numeric_version="shrunk")
    assert mesh2.topology_id == mesh1.topology_id
    with pytest.raises(ValueError, match="not bound"):
        summarize_cell_quality(mesh2, mapped_eval, minimum_measure=0.4)

    # Unmapped evaluation from mesh1 must also be rejected for mesh2.
    unmapped_eval = evaluate_cell_quality(mesh1)
    with pytest.raises(ValueError, match="not bound"):
        summarize_cell_quality(mesh2, unmapped_eval, minimum_measure=0.4)


# 5.10 --------------------------------------------------------------------------


def test_5_10_quality_metric_validates_revision_and_aligns_by_vertex_id() -> None:
    points = np.asarray(((0.0, 0.0), (2.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    # Non-ascending vertex IDs: row 0 -> ID 30, row 1 -> ID 10, row 2 -> ID 20.
    permuted = CellMesh.from_triangles(
        points,
        np.asarray(((0, 1, 2),), dtype=np.int32),
        vertex_global_ids=np.asarray((30, 10, 20), dtype=np.int64),
    )
    # Distinct per-vertex tensors ordered by sorted scope IDs (10, 20, 30):
    tensor_10 = np.diag((4.0, 1.0))
    tensor_20 = np.diag((1.0, 9.0))
    tensor_30 = np.diag((2.0, 3.0))
    scope = MeshingScope(
        permuted.mesh_id,
        permuted.numeric_version,
        MeshingEntityKind.MESH,
        0,
        permuted.entity_set(0).entity_set_id,
        np.asarray((10, 20, 30), dtype=np.int64),
    )
    metric = MeshMetricField(
        scope,
        np.stack((tensor_10, tensor_20, tensor_30), axis=0),
        minimum_size=0.01,
        maximum_size=100.0,
        maximum_anisotropy=100.0,
    )
    permuted_eval = evaluate_cell_quality(permuted, metric=metric)

    # Build the exact same geometric triangle with vertices stored in ascending ID order (10, 20, 30):
    # vertex 10=(2,0), vertex 20=(0,1), vertex 30=(0,0) -> CCW cell (2, 0, 1).
    ascending = CellMesh.from_triangles(
        np.asarray(((2.0, 0.0), (0.0, 1.0), (0.0, 0.0)), dtype=np.float64),
        np.asarray(((2, 0, 1),), dtype=np.int32),
        vertex_global_ids=np.asarray((10, 20, 30), dtype=np.int64),
    )
    asc_scope = MeshingScope(
        ascending.mesh_id,
        ascending.numeric_version,
        MeshingEntityKind.MESH,
        0,
        ascending.entity_set(0).entity_set_id,
        np.asarray((10, 20, 30), dtype=np.int64),
    )
    asc_metric = MeshMetricField(
        asc_scope,
        np.stack((tensor_10, tensor_20, tensor_30), axis=0),
        minimum_size=0.01,
        maximum_size=100.0,
        maximum_anisotropy=100.0,
    )
    ascending_eval = evaluate_cell_quality(ascending, metric=asc_metric)
    np.testing.assert_allclose(
        np.asarray(permuted_eval.metric_quality),
        np.asarray(ascending_eval.metric_quality),
        atol=1.0e-12,
    )

    # Refresh coordinates (new coordinate epoch): stale metric must be rejected!
    refreshed = permuted.with_coordinates(points + 0.1, numeric_version="r2")
    with pytest.raises(ValueError, match="bound to the mesh vertices"):
        evaluate_cell_quality(refreshed, metric=metric)


# 5.11 --------------------------------------------------------------------------


def test_5_11_resolve_size_controls_rejects_mixed_namespaces() -> None:
    points = np.asarray(((0.0, 0.0),), dtype=np.float64)
    sample_ids = np.asarray((7,), dtype=np.int64)

    scope_rev1 = MeshingScope(
        "cad",
        "r1",
        MeshingEntityKind.GEOMETRY,
        2,
        "faces",
        np.asarray((7,), dtype=np.int64),
    )
    scope_rev2 = MeshingScope(
        "cad",
        "r2",
        MeshingEntityKind.GEOMETRY,
        2,
        "faces",
        np.asarray((7,), dtype=np.int64),
    )
    scope_dim1 = MeshingScope(
        "cad",
        "r1",
        MeshingEntityKind.GEOMETRY,
        1,
        "edges",
        np.asarray((7,), dtype=np.int64),
    )
    scope_mesh = MeshingScope(
        "cad",
        "r1",
        MeshingEntityKind.MESH,
        2,
        "faces",
        np.asarray((7,), dtype=np.int64),
    )

    c1 = UniformSizeControl(scope_rev1, 0.5, priority=1)
    for foreign in (
        UniformSizeControl(scope_rev2, 0.1, priority=10),
        UniformSizeControl(scope_dim1, 0.1, priority=10),
        UniformSizeControl(scope_mesh, 0.1, priority=10),
    ):
        for policy in (
            SizeCombinationPolicy.EXPLICIT_PRIORITY,
            SizeCombinationPolicy.REJECT_HARD_CONFLICTS,
        ):
            with pytest.raises(ValueError, match="exact entity binding"):
                resolve_size_controls(
                    (c1, foreign),
                    points,
                    sample_ids,
                    SizeFieldDomain.SAMPLE_CLOUD,
                    combination=policy,
                )


# 5.12 --------------------------------------------------------------------------


def test_5_12_incomplete_hp_coarsening_returns_partial() -> None:
    mesh = CellMesh(
        np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), dtype=np.float64),
        (
            CellBlock(
                "q",
                "quadrilateral",
                np.asarray(((0, 1, 2, 3),), dtype=np.int32),
                global_ids=np.asarray((10,), dtype=np.int64),
            ),
        ),
    )
    topology, geometry = initial_finite_element_hp_topology(mesh, 2, 16)
    epoch = prepare_finite_element_hp_epoch(topology, geometry, "u", conformity="L2")
    source = certify_cell_mesh(epoch.mesh, _CONTRACT)
    policy = MeshAdaptationPolicy(MeshAdaptationRoute.HP, relocation=False)

    # First refine cell 10 into 4 active children.
    refined = execute_mesh_adaptation(
        prepare_mesh_adaptation(
            source,
            MarkedMeshAdaptation(np.asarray((10,), dtype=np.int64), hierarchy=epoch),
            policy=policy,
        )
    )
    assert refined.status is MeshAdaptationStatus.COMPLETE
    refined_epoch = refined.hierarchy
    assert isinstance(refined_epoch, FiniteElementHPEpoch)
    active_children = np.asarray(
        refined.target.mesh.blocks[0].global_ids, dtype=np.int64
    )
    assert active_children.size == 4

    # Mark ONLY ONE child (incomplete sibling family) for coarsening:
    # must report PARTIAL (converged=False), NOT UNCHANGED (converged=True)!
    incomplete = execute_mesh_adaptation(
        prepare_mesh_adaptation(
            refined.target,
            MarkedMeshAdaptation((), active_children[:1], hierarchy=refined_epoch),
            policy=policy,
        )
    )
    assert incomplete.status is MeshAdaptationStatus.PARTIAL
    assert not incomplete.status.converged

    # Empty coarsening request remains UNCHANGED (converged=True).
    empty = execute_mesh_adaptation(
        prepare_mesh_adaptation(
            refined.target,
            MarkedMeshAdaptation(hierarchy=refined_epoch),
            policy=policy,
        )
    )
    assert empty.status is MeshAdaptationStatus.UNCHANGED
    assert empty.status.converged


# 5.13 --------------------------------------------------------------------------


def test_5_13_complexity_scale_accepts_attainable_clipping_endpoints() -> None:
    scope = MeshingScope(
        "mesh",
        "r1",
        MeshingEntityKind.MESH,
        0,
        "vertices",
        np.asarray((0,), dtype=np.int64),
    )
    samples = MeshMetricSamples(scope, np.eye(2, dtype=np.float64)[None, :, :])
    volumes = np.asarray((1.0,), dtype=np.float64)

    # Lower clipping endpoint: maximum_size=1.0 -> lambda_min=1.0 -> C_min=1.0.
    lower_field, lower_evidence = normalize_mesh_metric(
        samples,
        policy=MetricNormalizationPolicy(
            minimum_size=0.5,
            maximum_size=1.0,
            maximum_anisotropy=4.0,
            target_complexity=1.0,
        ),
        vertex_volumes=volumes,
    )
    assert lower_evidence.complexity_status is MetricComplexityStatus.MET
    assert lower_evidence.passed
    assert lower_evidence.scaled_complexity == pytest.approx(1.0, abs=1.0e-12)
    np.testing.assert_allclose(
        np.asarray(lower_field.values)[0], np.eye(2, dtype=np.float64), atol=1.0e-12
    )

    # Upper clipping endpoint: minimum_size=0.5 -> lambda_max=4.0 -> C_max=4.0.
    upper_field, upper_evidence = normalize_mesh_metric(
        samples,
        policy=MetricNormalizationPolicy(
            minimum_size=0.5,
            maximum_size=1.0,
            maximum_anisotropy=4.0,
            target_complexity=4.0,
        ),
        vertex_volumes=volumes,
    )
    assert upper_evidence.complexity_status is MetricComplexityStatus.MET
    assert upper_evidence.passed
    assert upper_evidence.scaled_complexity == pytest.approx(4.0, abs=1.0e-12)
    np.testing.assert_allclose(
        np.asarray(upper_field.values)[0],
        4.0 * np.eye(2, dtype=np.float64),
        atol=1.0e-12,
    )

    # Strictly below minimum / above maximum remain out-of-range.
    _, below = normalize_mesh_metric(
        samples,
        policy=MetricNormalizationPolicy(
            minimum_size=0.5,
            maximum_size=1.0,
            maximum_anisotropy=4.0,
            target_complexity=0.5,
        ),
        vertex_volumes=volumes,
    )
    assert below.complexity_status is MetricComplexityStatus.TARGET_BELOW_MINIMUM
    assert not below.passed

    _, above = normalize_mesh_metric(
        samples,
        policy=MetricNormalizationPolicy(
            minimum_size=0.5,
            maximum_size=1.0,
            maximum_anisotropy=4.0,
            target_complexity=8.0,
        ),
        vertex_volumes=volumes,
    )
    assert above.complexity_status is MetricComplexityStatus.TARGET_ABOVE_MAXIMUM
    assert not above.passed


# 5.14 --------------------------------------------------------------------------


def test_5_14_finite_volume_quality_orients_concave_cell_normals_by_incidence() -> None:
    # Concave L-shape (4x1 + 1x4 arms), centroid = (19/14, 19/14), sharing its
    # re-entrant vertical face (1,1)-(1,4) (outward normal +x) with neighbor square [1,4]x[1,4]
    # (centroid (2.5, 2.5)).
    points = np.asarray(
        (
            (0.0, 0.0),  # 0
            (4.0, 0.0),  # 1
            (4.0, 1.0),  # 2
            (1.0, 1.0),  # 3
            (1.0, 4.0),  # 4
            (0.0, 4.0),  # 5
            (4.0, 4.0),  # 6
        ),
        dtype=np.float64,
    )
    mesh = CellMesh.from_polygons(
        points,
        (
            np.asarray((0, 1, 2, 3, 4, 5), dtype=np.int32),
            np.asarray((3, 2, 6, 4), dtype=np.int32),
        ),
    )
    fv = evaluate_finite_volume_quality(mesh)
    # Two interior faces: horizontal (2,3) and vertical (3,4).
    # Both have owner=L (centroid 19/14, 19/14) and neighbor=square (centroid 2.5, 2.5),
    # delta = (16/14, 16/14). Outward normals are (+y) on (2,3) and (+x) on (3,4),
    # so BOTH make an exact acute pi/4 angle with delta (not obtuse 3*pi/4!).
    angles = np.asarray(fv.non_orthogonality, dtype=np.float64)
    assert angles.size == 2
    np.testing.assert_allclose(angles, np.full((2,), np.pi / 4.0), atol=1.0e-12)


# W11 bonus catch: owner-local motion collective sync with zero-resident rank ----


def _worker_owner_local_motion_zero_resident() -> dict[str, Any]:
    devices = tuple(sorted(jax.devices(), key=lambda d: d.process_index))
    ranks = tuple(d.process_index for d in devices)
    group = ExecutionGroup(
        ExecutionGroupSpec(
            "d8-w11-zero-resident",
            ranks,
            tuple((d.process_index, d.id) for d in devices),
            mesh_axes=(("domain", len(ranks)),),
        ),
        devices,
    )
    rank = ranks.index(jax.process_index())
    points = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5)),
        dtype=np.float64,
    )
    tris = np.asarray(
        ((0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)), dtype=np.int32
    )
    mesh = CellMesh(points, (CellBlock("t", "triangle", tris),))
    part = MeshPart("square", certify_cell_mesh(mesh, _CONTRACT))
    block = mesh.blocks[0]
    if rank == 0:
        distribution = MeshDistribution(
            part,
            phx.discretization.CellPartition(
                np.zeros((tris.shape[0],), dtype=np.int32), 1
            ),
            halo_width=1,
        )
        rows = distribution.owner_local_cell_shard_rows(0)
    else:
        rows = OwnerLocalCellShardRows(
            np.empty((0,), dtype=np.int64),
            np.empty((0, 3), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0, 2), dtype=np.float64),
            (np.empty((0, 2), dtype=np.int64),),
            (np.empty((0,), dtype=np.int64),),
        )
    assembly = prepare_owner_local_cell_shard(
        "square",
        "square",
        part.part_id,
        part.coordinate_contract,
        block.name,
        block.cell_kind,
        rows,
        group,
        axis_name="d8_w11_shard",
    )
    local_part = assembly.part("square")
    view = local_part.carrier
    assert isinstance(view, OwnerLocalCellGeometry)

    # 1) Accepted motion: rank 0 owns all cells, rank 1 has 0 cells.
    coords = np.asarray(view.coordinates, dtype=np.float64).copy()
    moved = (
        np.all(np.isclose(coords, (0.5, 0.5), atol=1.0e-12), axis=1)
        if coords.size
        else np.zeros((0,), dtype=np.bool_)
    )
    coords[moved] += np.asarray((0.05, -0.05), dtype=np.float64)
    accepted = advance_owner_local_mesh_motion(
        view,
        coords,
        group,
        boundary_residual=0.0,
        fixed_vertices=~moved,
        driver_id="d8-w11-accept",
        axis_name="d8_w11_accept",
    )

    # 2) Rejected motion (rank 0 inverts cells with all vertices fixed so relocation
    #    cannot recover, while rank 1 has 0 cells): must reject collectively without
    #    entering a mismatched sync collective!
    bad_coords = np.asarray(view.coordinates, dtype=np.float64).copy()
    bad_coords[moved] = np.asarray((2.0, 2.0), dtype=np.float64)
    rejected = advance_owner_local_mesh_motion(
        view,
        bad_coords,
        group,
        boundary_residual=0.0,
        fixed_vertices=np.ones(moved.shape, dtype=np.bool_),
        driver_id="d8-w11-reject",
        axis_name="d8_w11_reject",
    )
    assert accepted.local_result is not None
    return {
        "rank": rank,
        "cell_count": int(np.asarray(view.cell_ids).size),
        "accepted": bool(accepted.accepted),
        "accepted_revision": accepted.local_result.candidate_revision_id,
        "rejected": bool(rejected.accepted),
    }


def test_w11_owner_local_motion_zero_resident_rank_syncs_collectively(
    tmp_path: Path,
) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    coordinator = f"127.0.0.1:{port}"
    module_path = Path(__file__).resolve()
    launcher = (
        "import importlib.util, json, os, sys\n"
        "from pathlib import Path\n"
        "import jax\n"
        "jax.distributed.initialize(\n"
        "    coordinator_address=os.environ['PHYDRAX_COORDINATOR_ADDRESS'],\n"
        "    num_processes=2,\n"
        "    process_id=int(os.environ['PHYDRAX_PROCESS_ID']),\n"
        ")\n"
        "try:\n"
        "    spec = importlib.util.spec_from_file_location('_d8_w11', sys.argv[1])\n"
        "    assert spec is not None and spec.loader is not None\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    spec.loader.exec_module(mod)\n"
        "    result = mod._worker_owner_local_motion_zero_resident()\n"
        "    Path(sys.argv[2]).write_text(json.dumps(result), encoding='utf-8')\n"
        "finally:\n"
        "    jax.distributed.shutdown()\n"
    )
    procs: list[tuple[int, subprocess.Popen[str], Path]] = []
    for rank in range(2):
        out_path = tmp_path / f"rank_{rank}.json"
        env = os.environ.copy()
        env["JAX_PLATFORMS"] = "cpu"
        env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=1"
        env["PHYDRAX_COORDINATOR_ADDRESS"] = coordinator
        env["PHYDRAX_NUM_PROCESSES"] = "2"
        env["PHYDRAX_PROCESS_ID"] = str(rank)
        proc = subprocess.Popen(
            [sys.executable, "-c", launcher, str(module_path), str(out_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        procs.append((rank, proc, out_path))
    outputs: list[dict[str, Any]] = []
    errors: list[str] = []
    for rank, proc, out_path in procs:
        try:
            stdout, stderr = proc.communicate(timeout=90.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
            errors.append(f"rank {rank} timed out:\n{stdout}\n{stderr}")
            continue
        if proc.returncode != 0:
            errors.append(
                f"rank {rank} exited with {proc.returncode}:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
            )
            continue
        outputs.append(json.loads(out_path.read_text(encoding="utf-8")))
    assert not errors, "\n\n".join(errors)
    assert len(outputs) == 2
    by_rank = {entry["rank"]: entry for entry in outputs}
    assert by_rank[0]["cell_count"] == 4
    assert by_rank[1]["cell_count"] == 0
    assert by_rank[0]["accepted"] is True
    assert by_rank[1]["accepted"] is True
    assert by_rank[0]["accepted_revision"] == by_rank[1]["accepted_revision"]
    assert by_rank[0]["rejected"] is False
    assert by_rank[1]["rejected"] is False
