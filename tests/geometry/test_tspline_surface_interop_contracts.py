#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Contract tests for T-spline routing, mesh auditing, result restoration, surface repair, and interchange."""

from __future__ import annotations

import dataclasses
import zipfile
from fractions import Fraction
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._interpolation._tspline import (
    ExtractedBernstein,
    LocalExtractedBernsteinRealization,
    LocalKnotVector2D,
    TAnchor2D,
    TMesh2D,
)
from phydrax._meshcore import (
    ArrangementFailure,
    meshcore_available,
    MeshcoreError,
    MeshcoreStatus,
    SurfaceFindingKind,
)
from phydrax._physical import SpatialCoordinateContract
from phydrax._strict import reconstruct_strict, register_strict_reconstruction
from phydrax.discretization import (
    CellBlock,
    CellGeometrySpec,
    CellMesh,
    PolyhedralBlock,
)
from phydrax.discretization._periodic_cell import PeriodicCell
from phydrax.discretization._periodic_exact import apply_periodic
from phydrax.discretization._periodic_topology import PeriodicMeshTopology
from phydrax.discretization.iga._tspline import (
    IsogeometricQuadraturePolicy,
    TSplineGeometryState,
    TSplineH1FieldSpec,
    TSplineIsogeometricPlan,
    UVTrimLoop,
    UVTrimmedSurface,
)
from phydrax.geometry.brep._tspline import TSplineSurfacePatch
from phydrax.geometry.multiregion_surface._contracts import (
    MultiRegionSurfaceCapacityPlan,
)
from phydrax.geometry.multiregion_surface._topology import MultiRegionSurfaceTopology
from phydrax.geometry.simplicial._mesh import TriangleMesh
from phydrax.geometry.surface._boolean import SurfaceClosureEvidence
from phydrax.geometry.surface._contracts import (
    SurfaceAuditPolicy,
    SurfaceMetadata,
    SurfacePreparationError,
)
from phydrax.geometry.surface._interop import (
    _repair_changed_orientation,
    export_surface,
    import_surface,
    PortableSurfaceField,
    SurfaceExportPolicy,
    SurfaceFieldAssociation,
    SurfaceImportPolicy,
    SurfaceLossyOperationError,
)
from phydrax.geometry.surface._model import SurfaceModel
from phydrax.geometry.surface._repair import (
    _repair_surface_core,
    _RepairCounters,
    _run_arrangement_stage,
    _verify_repaired_surface,
    repair_surface_arrays,
    SurfaceRepairArrays,
    SurfaceRepairError,
    SurfaceRepairEvidence,
    SurfaceRepairPolicy,
)
from phydrax.interchange import AdapterStatus
from phydrax.meshing._audit import audit_cell_mesh
from phydrax.meshing._canonical import certify_cell_mesh
from phydrax.meshing._contracts import (
    CellFamilyPolicy,
    CellMeshingTarget,
    MeshingSourceDescriptor,
    MeshingSourceKind,
)
from phydrax.meshing._interop import (
    export_cell_mesh,
    export_mesh_array_artifact,
    import_cell_mesh,
    MeshInteropPolicy,
)
from phydrax.meshing._organization import MeshPatch, MeshZone, MeshZoneRole
from phydrax.meshing._result import (
    _restore_mesh_and_geometry,
    _restore_multiregion_surface,
    CellMeshingResult,
)
from phydrax.meshing._scope import MeshingEntityKind, MeshingScope
from phydrax.units import METER
from tools.meshing_qualification import _runtime as qual_runtime


# ---------------------------------------------------------------------------
# T-spline routing, ASTS content binding, and binary64 collapse
# ---------------------------------------------------------------------------


def _bicubic_surface_patch(mesh: TMesh2D) -> TSplineSurfacePatch:
    greville = tuple(anchor.local_knots.greville_parameter for anchor in mesh.anchors)
    exact_points = tuple((u, v, u * v) for u, v in greville)
    control_points = np.asarray(
        [[float(value) for value in point] for point in exact_points], dtype=np.float64
    )
    weights = np.ones((mesh.coefficient_count,), dtype=np.float64)
    exact_weights = tuple(Fraction(1) for _ in range(mesh.coefficient_count))
    return TSplineSurfacePatch(
        mesh,
        control_points,
        weights,
        exact_control_points=exact_points,
        exact_weights=exact_weights,
    )


def test_tspline_route_cells_rejects_unmatched_and_wrong_cell_ids() -> None:
    mesh = TMesh2D.tensor_product((0, Fraction(1, 2), 1), (0, 1))
    realization = mesh.realize()
    coefficients = jnp.arange(mesh.coefficient_count, dtype=jnp.float64)
    first_cell = mesh.cells[0].cell_id
    second_cell = mesh.cells[1].cell_id

    # Point strictly inside second cell evaluates cleanly with its own cell ID.
    good = realization.evaluate_cell(
        second_cell, jnp.asarray(((0.75, 0.5),)), coefficients
    )
    assert np.all(np.isfinite(np.asarray(good)))

    # Point outside domain must fail closed rather than silently evaluating on piece 0.
    with pytest.raises(
        eqx.EquinoxRuntimeError, match="outside its fixed T-mesh cell route"
    ):
        realization.evaluate(jnp.asarray(((1.5, 0.5),)), coefficients)

    # Interior point routed to wrong cell or unknown cell ID must fail closed.
    with pytest.raises(
        eqx.EquinoxRuntimeError, match="outside its fixed T-mesh cell route"
    ):
        realization.evaluate_cell(first_cell, jnp.asarray(((0.75, 0.5),)), coefficients)
    with pytest.raises(
        eqx.EquinoxRuntimeError, match="outside its fixed T-mesh cell route"
    ):
        realization.evaluate_cell(999_999, jnp.asarray(((0.75, 0.5),)), coefficients)


def test_iga_prepare_query_route_rejects_unknown_or_mismatched_cell_id() -> None:
    mesh = TMesh2D.tensor_product((0, Fraction(1, 2), 1), (0, 1))
    patch = _bicubic_surface_patch(mesh)
    trim = UVTrimmedSurface(UVTrimLoop(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))))
    prepared = TSplineIsogeometricPlan(
        TSplineGeometryState(patch),
        TSplineH1FieldSpec(
            "u", weights_from_geometry=True, anchor_count=mesh.coefficient_count
        ),
        trim=trim,
        quadrature_policy=IsogeometricQuadraturePolicy(5),
    ).prepare()

    point_in_second = np.asarray(((0.75, 0.5),), dtype=np.float64)
    valid_route = prepared.prepare_query_route(point_in_second)
    assert int(valid_route.cell_ids[0]) == mesh.cells[1].cell_id

    # Unknown integer cell ID for an interior trimmed point must be refused.
    with pytest.raises(ValueError, match="outside its fixed T-mesh cell route"):
        prepared.prepare_query_route(
            point_in_second, cell_ids=np.asarray((999_999,), dtype=np.int64)
        )
    # Wrong cell ID (cell 0 instead of cell 1) must also be refused.
    with pytest.raises(ValueError, match="outside its fixed T-mesh cell route"):
        prepared.prepare_query_route(
            point_in_second,
            cell_ids=np.asarray((mesh.cells[0].cell_id,), dtype=np.int64),
        )


def test_asts_certificate_is_bound_to_content_not_caller_mesh_id() -> None:
    shared_label = "caller-supplied-shared-label"
    full = TMesh2D.tensor_product((0, 1), (0, 1), mesh_id=shared_label)
    full_cert = full.certify()
    assert full_cert.passed
    # Reuse on the exact same mesh succeeds.
    assert full.realize(certificate=full_cert).global_coefficient_count == 16

    # One-anchor sub-mesh over the exact same cell with the exact same caller label.
    knots = LocalKnotVector2D(
        (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)),
        (Fraction(0), Fraction(0), Fraction(0), Fraction(0), Fraction(1)),
    )
    anchor = TAnchor2D(0, (Fraction(0), Fraction(0)), knots)
    incomplete = TMesh2D(
        ((Fraction(0), Fraction(1), Fraction(0), Fraction(1)),),
        (anchor,),
        mesh_id=shared_label,
    )
    assert incomplete.mesh_id == full.mesh_id
    assert not incomplete.certify().passed

    with pytest.raises(ValueError, match="recomputed evidence"):
        incomplete.realize(certificate=full_cert)

    with pytest.raises(ValueError, match="recomputed evidence"):
        TSplineSurfacePatch(
            incomplete,
            np.asarray(((0.0, 0.0, 0.0),), dtype=np.float64),
            np.asarray((1.0,), dtype=np.float64),
            basis_certificate=full_cert,
        )

    extraction = ExtractedBernstein(
        0,
        (Fraction(0), Fraction(1), Fraction(0), Fraction(1)),
        (0,),
        (0,),
        ((Fraction(1), *(Fraction(0),) * 15),),
    )
    with pytest.raises(ValueError, match="recomputed evidence"):
        LocalExtractedBernsteinRealization(incomplete, (extraction,), full_cert)


def test_tspline_collapsed_binary64_interval_refuses_realization_and_eval() -> None:
    narrow_u = (Fraction(1), Fraction(1) + Fraction(1, 2**54))
    mesh = TMesh2D.tensor_product(narrow_u, (Fraction(0), Fraction(1)))
    # Exact mathematical certification succeeds independently of binary64 realization.
    certificate = mesh.certify()
    assert certificate.passed

    with pytest.raises(ValueError, match="collapse or overflow in binary64"):
        mesh.realize(certificate=certificate)

    extraction = ExtractedBernstein(
        0,
        (narrow_u[0], narrow_u[1], Fraction(0), Fraction(1)),
        (0,),
        (0,),
        ((Fraction(1), *(Fraction(0),) * 15),),
    )
    with pytest.raises(ValueError, match="collapse or overflow in binary64"):
        extraction.evaluate(np.asarray(((1.0, 0.5),), dtype=np.float64))


# ---------------------------------------------------------------------------
# Audit self-intersection uses routed physical P1 corner images
# ---------------------------------------------------------------------------


def test_direct_audit_detects_physical_p1_overlap_when_carrier_is_separated() -> None:
    eps_gap = 2.0**-48
    carrier_coords = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.25, 0.25, eps_gap),
            (1.25, 0.25, eps_gap),
            (0.25, 1.25, eps_gap),
        ),
        dtype=np.float64,
    )
    cells = np.asarray(((0, 1, 2), (3, 4, 5)), dtype=np.int32)
    mesh = CellMesh(carrier_coords, (CellBlock("cells", "triangle", cells),))
    physical_coords = carrier_coords.copy()
    physical_coords[3:, 2] = 0.0
    geometry = CellGeometrySpec(
        {"cells": phx.discretization.lagrange_element("triangle", 1)},
        {"cells": cells},
        physical_coords,
    )
    report = audit_cell_mesh(mesh, geometry)
    assert not report.passed
    assert "self_intersection" in report.issues
    assert dict(report.check_counts)["self_intersection"] >= 1


def test_direct_audit_marks_discontinuous_p1_corners_unresolved() -> None:
    eps_shift = 2.0**-48
    carrier_coords = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 1.0, 0.0),
        ),
        dtype=np.float64,
    )
    cells = np.asarray(((0, 1, 2), (1, 3, 2)), dtype=np.int32)
    mesh = CellMesh(carrier_coords, (CellBlock("cells", "triangle", cells),))
    # Vertex 1 is mapped to two distinct coordinates within 64 eps on the two cells.
    geom_coords = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0, 1.0, 0.0),
            (1.0, 0.0, eps_shift),
        ),
        dtype=np.float64,
    )
    routes = np.asarray(((0, 1, 2), (4, 3, 2)), dtype=np.int32)
    geometry = CellGeometrySpec(
        {"cells": phx.discretization.lagrange_element("triangle", 1)},
        {"cells": routes},
        geom_coords,
    )
    report = audit_cell_mesh(mesh, geometry)
    assert "self_intersection" in report.unresolved
    assert not report.passed


# ---------------------------------------------------------------------------
# CellMeshingResult restoration (periodic & multiregion)
# ---------------------------------------------------------------------------


def _periodic_triangle_mesh(*, bind_actual_geometry: bool) -> CellMesh:
    vectors = np.asarray(((1.0, 0.2), (0.3, 1.1)), dtype=np.float64)
    periodic_cell = PeriodicCell(vectors)
    shape = 5
    vertex_rows = np.arange(shape * shape, dtype=np.int64).reshape(shape, shape)
    lattice_coordinates = np.stack(
        np.meshgrid(np.arange(shape), np.arange(shape), indexing="ij"), axis=-1
    ).reshape((-1, 2))
    representatives = vertex_rows[
        np.arange(shape)[:, None] % 2, np.arange(shape)[None, :] % 2
    ].reshape(-1)
    shifts = np.stack(
        np.meshgrid(np.arange(shape) // 2, np.arange(shape) // 2, indexing="ij"),
        axis=-1,
    ).reshape((-1, 2))
    representative_coordinates = (
        (lattice_coordinates % 2).astype(np.float64) / 2.0
    ) @ vectors
    coordinates = apply_periodic(
        periodic_cell,
        representative_coordinates[representatives],
        shifts,
    )
    triangles = []
    for i in range(shape - 1):
        for j in range(shape - 1):
            a = int(vertex_rows[i, j])
            b = int(vertex_rows[i + 1, j])
            c = int(vertex_rows[i + 1, j + 1])
            d = int(vertex_rows[i, j + 1])
            triangles.extend(((a, b, c), (a, c, d)))
    block = CellBlock(
        "triangles",
        "triangle",
        np.asarray(triangles, dtype=np.int32),
        global_ids=np.arange(500, 500 + len(triangles), dtype=np.int64),
    )
    vertex_ids = np.arange(shape * shape, dtype=np.int64)
    lifted = CellMesh(coordinates, (block,), vertex_global_ids=vertex_ids)
    actual_geometry = CellGeometrySpec.affine(lifted) if bind_actual_geometry else None
    topology = PeriodicMeshTopology(
        lifted,
        periodic_cell,
        representatives,
        shifts,
        actual_geometry=actual_geometry,
    )
    return CellMesh(
        coordinates,
        (block,),
        vertex_global_ids=vertex_ids,
        periodic_topology=topology,
    )


def test_result_from_stored_fields_restores_geometry_bound_periodic_mesh() -> None:
    mesh = _periodic_triangle_mesh(bind_actual_geometry=True)
    geometry = CellGeometrySpec.affine(mesh)
    result = certify_cell_mesh(mesh, SpatialCoordinateContract.si(), geometry=geometry)
    restored = CellMeshingResult.from_stored_fields(result)
    assert restored.result_id == result.result_id
    assert restored.mesh.mesh_id == mesh.mesh_id

    # Negative control: tampering the endpoint geometry must be rejected.
    shifted_coords = np.asarray(geometry.coordinates, dtype=np.float64).copy()
    shifted_coords[0, 0] += 1.0e-6
    tampered_geometry = CellGeometrySpec(
        dict(zip(geometry.block_names, geometry.elements, strict=True)),
        dict(zip(geometry.block_names, geometry.geometry_dofs, strict=True)),
        shifted_coords,
    )
    register_strict_reconstruction(CellMeshingResult)
    tampered_result = reconstruct_strict(
        CellMeshingResult,
        {
            **{
                field.name: getattr(result, field.name)
                for field in dataclasses.fields(CellMeshingResult)
            },
            "geometry": tampered_geometry,
        },
    )
    with pytest.raises(ValueError, match="originally bound coordinate geometry"):
        CellMeshingResult.from_stored_fields(tampered_result)


def test_restore_multiregion_surface_and_junction_mesh_without_meshcore() -> None:
    """Two adjacent unit cubes share a 3-face junction along x=1."""
    # 12 vertices: x in {0, 1, 2}, y in {0, 1}, z in {0, 1}.
    coords = np.asarray(
        [
            (float(x), float(y), float(z))
            for x in (0, 1, 2)
            for y in (0, 1)
            for z in (0, 1)
        ],
        dtype=np.float64,
    )

    def idx(x: int, y: int, z: int) -> int:
        return x * 4 + y * 2 + z

    # Face labels: (left_region, right_region) where 0=exterior, 1=left, 2=right.
    # Normal points out of left_region into right_region.
    quads: list[tuple[tuple[int, int, int, int], tuple[int, int]]] = [
        # x = 0 (out of left -> exterior, normal -x)
        ((idx(0, 0, 0), idx(0, 0, 1), idx(0, 1, 1), idx(0, 1, 0)), (1, 0)),
        # x = 1 shared interface (out of left -> right, normal +x)
        ((idx(1, 0, 0), idx(1, 1, 0), idx(1, 1, 1), idx(1, 0, 1)), (1, 2)),
        # x = 2 (out of right -> exterior, normal +x)
        ((idx(2, 0, 0), idx(2, 1, 0), idx(2, 1, 1), idx(2, 0, 1)), (2, 0)),
        # y = 0 (normal -y)
        ((idx(0, 0, 0), idx(1, 0, 0), idx(1, 0, 1), idx(0, 0, 1)), (1, 0)),
        ((idx(1, 0, 0), idx(2, 0, 0), idx(2, 0, 1), idx(1, 0, 1)), (2, 0)),
        # y = 1 (normal +y)
        ((idx(0, 1, 0), idx(0, 1, 1), idx(1, 1, 1), idx(1, 1, 0)), (1, 0)),
        ((idx(1, 1, 0), idx(1, 1, 1), idx(2, 1, 1), idx(2, 1, 0)), (2, 0)),
        # z = 0 (normal -z)
        ((idx(0, 0, 0), idx(0, 1, 0), idx(1, 1, 0), idx(1, 0, 0)), (1, 0)),
        ((idx(1, 0, 0), idx(1, 1, 0), idx(2, 1, 0), idx(2, 0, 0)), (2, 0)),
        # z = 1 (normal +z)
        ((idx(0, 0, 1), idx(1, 0, 1), idx(1, 1, 1), idx(0, 1, 1)), (1, 0)),
        ((idx(1, 0, 1), idx(2, 0, 1), idx(2, 1, 1), idx(1, 1, 1)), (2, 0)),
    ]
    tris = []
    labels = []
    for (a, b, c, d), pair in quads:
        tris.append((a, b, c))
        tris.append((a, c, d))
        labels.append(pair)
        labels.append(pair)
    faces = np.asarray(tris, dtype=np.int32)
    face_labels = np.asarray(labels, dtype=np.int64)
    plan = MultiRegionSurfaceCapacityPlan(
        vertex_capacity=16,
        edge_capacity=64,
        face_capacity=32,
        region_capacity=4,
        region_pair_capacity=4,
        maximum_edge_valence=4,
        maximum_vertex_region_pairs=4,
        resource_id="split-box-junction-test",
    )
    topology = MultiRegionSurfaceTopology(
        plan,
        faces,
        face_labels,
        ("exterior", "left", "right"),
        ("boundary", "finite", "finite"),
        vertex_count=coords.shape[0],
    )
    mesh = CellMesh.from_triangles(coords, faces, multiregion_surface=topology)
    geometry = CellGeometrySpec.affine(mesh)

    # Without multiregion_surface, bare CellMesh.from_stored_fields refuses the 3-face junction.
    with pytest.raises(ValueError):
        CellMesh.from_stored_fields(mesh)

    # With _restore_multiregion_surface + _restore_mesh_and_geometry, restoration succeeds.
    restored_topology = _restore_multiregion_surface(topology)
    assert restored_topology.lineage_id == topology.lineage_id
    restored_mesh, restored_geom = _restore_mesh_and_geometry(
        mesh, geometry, multiregion_surface=restored_topology
    )
    assert restored_mesh.mesh_id == mesh.mesh_id
    assert restored_geom.geometry_layout_id == geometry.geometry_layout_id


def test_result_from_stored_fields_restores_multiregion_surface_with_junction() -> None:
    if not meshcore_available():
        pytest.skip("meshcore library unavailable")
    from tests.unit.geometry.test_source_shell_admissibility import (
        _partition_region_boxes,
    )

    brep = _partition_region_boxes(
        ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        ((1.0, 0.0, 0.0), (2.0, 1.0, 1.0)),
    )
    scope = phx.meshing.MeshingScope.whole(brep, 2)
    spec = phx.meshing.SurfaceMeshingSpec(
        CellMeshingTarget(2, 3, CellFamilyPolicy(required=("triangle",))),
        scope,
        size_controls=(phx.meshing.UniformSizeControl(scope, 0.5),),
        maximum_deviation=0.05,
    )
    result = phx.meshing.NativeMeshingProvider().plan(brep, spec).execute(prove=True)
    assert result.certification is not None
    assert result.certification.multiregion_surface is not None

    restored = CellMeshingResult.from_stored_fields(result)
    assert restored.result_id == result.result_id
    assert restored.mesh.mesh_id == result.mesh.mesh_id
    assert restored.certification is not None
    assert restored.certification.multiregion_surface is not None
    assert (
        restored.certification.multiregion_surface.lineage_id
        == result.certification.multiregion_surface.lineage_id
    )


# ---------------------------------------------------------------------------
# Mesh array interchange losses & simplex:3 round-trip
# ---------------------------------------------------------------------------


def test_mesh_interop_declares_periodic_quotient_loss() -> None:
    mesh = _periodic_triangle_mesh(bind_actual_geometry=False)
    geometry = CellGeometrySpec.affine(mesh)
    strict = MeshInteropPolicy(SpatialCoordinateContract.si(), allow_lossy=False)
    lossy = MeshInteropPolicy(SpatialCoordinateContract.si(), allow_lossy=True)

    with pytest.raises(ValueError, match="periodic_topology"):
        export_mesh_array_artifact(mesh, geometry, strict)

    _, report = export_mesh_array_artifact(mesh, geometry, lossy)
    assert report.status is AdapterStatus.DECLARED_LOSS
    assert any(loss.path == "periodic_topology" for loss in report.losses)


def test_mesh_interop_declares_exact_coordinate_bank_loss() -> None:
    class _ExactProvider:
        source_id: str = "exact-interval-fixture"
        source_revision: str = "r1"
        source_map_id: str = "exact-interval-map"

        def source_coordinates(
            self,
        ) -> tuple[tuple[Fraction, ...], ...]:
            return ((Fraction(-1, 7),), (Fraction(5, 3),), (Fraction(11, 5),))

    exact = _ExactProvider().source_coordinates()
    coords = np.asarray(tuple((float(row[0]),) for row in exact), dtype=np.float64)
    mesh = CellMesh(
        coords,
        (CellBlock("cells", "interval", np.asarray(((0, 1), (1, 2)), dtype=np.int32)),),
    )
    geometry = CellGeometrySpec(
        {"cells": phx.discretization.lagrange_element("interval", 1)},
        {"cells": np.asarray(((0, 1), (1, 2)), dtype=np.int32)},
        coords,
        source_mesh=mesh,
        source_map=_ExactProvider(),
    )
    strict = MeshInteropPolicy(SpatialCoordinateContract.si(), allow_lossy=False)
    lossy = MeshInteropPolicy(SpatialCoordinateContract.si(), allow_lossy=True)

    with pytest.raises(ValueError, match="geometry.exact_coordinate_bank"):
        export_mesh_array_artifact(mesh, geometry, strict)

    artifact, report = export_mesh_array_artifact(mesh, geometry, lossy)
    assert report.status is AdapterStatus.DECLARED_LOSS
    assert any(loss.path == "geometry.exact_coordinate_bank" for loss in report.losses)
    restored = import_cell_mesh(artifact, lossy)
    assert restored.geometry.exact_coordinate_bank is None


def test_mesh_interop_declares_patch_source_side_loss() -> None:
    mesh = CellMesh.from_triangles(
        np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))),
        np.asarray(((0, 1, 2), (1, 3, 2)), dtype=np.int32),
        vertex_global_ids=np.asarray((10, 20, 30, 40), dtype=np.int64),
        cell_global_ids=np.asarray((100, 200), dtype=np.int64),
    )
    geometry = CellGeometrySpec.affine(mesh)
    cell_set = mesh.entity_set(2)
    edge_set = mesh.entity_set(1)
    zone = MeshZone(
        "solid",
        MeshZoneRole.REGION,
        MeshingScope(
            mesh.mesh_id,
            mesh.numeric_version,
            MeshingEntityKind.MESH,
            2,
            cell_set.entity_set_id,
            cell_set.entity_ids[:1],
        ),
    )
    patch = MeshPatch(
        "interface",
        MeshingScope(
            mesh.mesh_id,
            mesh.numeric_version,
            MeshingEntityKind.MESH,
            1,
            edge_set.entity_set_id,
            edge_set.entity_ids[:1],
        ),
        adjacent_zone_ids=(zone.zone_id,),
        source_adjacent_region_ids=("region-a", "region-b"),
        source_adjacent_region_occurrence_paths=(("root", "a"), ("root", "b")),
    )
    strict = MeshInteropPolicy(SpatialCoordinateContract.si(), allow_lossy=False)
    lossy = MeshInteropPolicy(SpatialCoordinateContract.si(), allow_lossy=True)

    with pytest.raises(ValueError, match="source_adjacent_regions"):
        export_mesh_array_artifact(
            mesh, geometry, strict, zones=(zone,), patches=(patch,)
        )

    _, report = export_mesh_array_artifact(
        mesh, geometry, lossy, zones=(zone,), patches=(patch,)
    )
    assert report.status is AdapterStatus.DECLARED_LOSS
    assert any(
        loss.path == "patches.interface.source_adjacent_regions" for loss in report.losses
    )


def test_mesh_interop_roundtrips_simplex3_losslessly(tmp_path: Path) -> None:
    coords = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    tets = np.asarray(((0, 1, 2, 3),), dtype=np.int32)
    mesh = CellMesh.from_simplices(coords, tets, dimension=3)
    assert mesh.blocks[0].cell_kind == "simplex:3"
    geometry = CellGeometrySpec.affine(mesh)
    strict = MeshInteropPolicy(SpatialCoordinateContract.si(), allow_lossy=False)

    artifact, export_report = export_mesh_array_artifact(mesh, geometry, strict)
    assert export_report.status is AdapterStatus.LOSSLESS
    assert artifact.blocks[0].cell_kind == "simplex:3"
    assert artifact.blocks[0].source_cell_type == "tetra"

    imported = import_cell_mesh(artifact, strict)
    assert imported.report.status is AdapterStatus.LOSSLESS
    assert imported.mesh.mesh_id == mesh.mesh_id
    assert imported.mesh.blocks[0].cell_kind == "simplex:3"

    # External VTU export declares loss of the dimension-qualified simplex:3 kind.
    lossy = MeshInteropPolicy(SpatialCoordinateContract.si(), allow_lossy=True)
    exported_vtu = export_cell_mesh(tmp_path / "simplex3.vtu", mesh, geometry, lossy)
    assert any(loss.path.endswith(".cell_kind") for loss in exported_vtu.report.losses)


# ---------------------------------------------------------------------------
# Connectivity narrowing, localized volume & polygon area
# ---------------------------------------------------------------------------


def test_connectivity_validation_rejects_int64_wrap_and_floats_before_narrowing() -> None:
    pts3 = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    wrapped = np.asarray(((0, 1, 2 + 2**32),), dtype=np.int64)
    floats = np.asarray(((0.0, 1.5, 2.0),), dtype=np.float64)
    meta = SurfaceMetadata(
        source_id="src",
        source_revision="rev1",
        coordinate_contract=SpatialCoordinateContract.si(),
        provenance=("test",),
    )

    with pytest.raises(SurfacePreparationError):
        SurfaceModel.from_triangles(pts3, wrapped, meta)
    with pytest.raises(SurfacePreparationError):
        SurfaceModel.from_triangles(pts3, floats, meta)

    with pytest.raises(ValueError, match="out-of-range"):
        TriangleMesh(pts3, wrapped)
    with pytest.raises(TypeError, match="integer"):
        TriangleMesh(pts3, floats)

    with pytest.raises(ValueError, match="32-bit"):
        CellBlock("tris", "triangle", wrapped)
    with pytest.raises(TypeError, match="integer"):
        CellBlock("tris", "triangle", floats)
    with pytest.raises(ValueError, match="32-bit"):
        CellMesh.from_triangles(pts3, wrapped)
    with pytest.raises(TypeError, match="integer"):
        CellMesh.from_triangles(pts3, floats)
    with pytest.raises(ValueError, match="32-bit"):
        PolyhedralBlock("poly", np.asarray(((0, 1, 2, 3 + 2**32),), dtype=np.int64))
    with pytest.raises(TypeError, match="integer"):
        PolyhedralBlock("poly", np.asarray(((0.0, 1.0, 2.0, 3.5),), dtype=np.float64))

    pts2 = np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    with pytest.raises(ValueError, match="32-bit"):
        CellMesh.from_polygons(pts2, (np.asarray((0, 1, 2 + 2**32), dtype=np.int64),))
    with pytest.raises(TypeError, match="integer"):
        CellMesh.from_polygons(pts2, (np.asarray((0.0, 1.5, 2.0), dtype=np.float64),))

    with pytest.raises(SurfaceRepairError) as exc_info:
        repair_surface_arrays((pts3, floats))
    assert exc_info.value.status == "invalid_input"


def test_surface_signed_volume_is_translation_invariant_at_large_offset() -> None:
    offset = float(2**27)
    base = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    outward = np.asarray(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)), dtype=np.int32)
    meta = SurfaceMetadata(
        source_id="tet",
        source_revision="r1",
        coordinate_contract=SpatialCoordinateContract.si(),
        provenance=("unit-tet",),
    )
    model = SurfaceModel.from_triangles(base + offset, outward, meta)
    strict_gate = SurfaceAuditPolicy(
        minimum_closed_volume=1.0,
        require_closed=True,
        require_outward_orientation=True,
    )
    audit = model.audit(strict_gate)
    assert float(audit.component_signed_volumes[0]) == pytest.approx(1.0 / 6.0, rel=1e-12)
    assert not bool(audit.valid)

    # Inverted translated tet is repaired outward rather than left inverted.
    inward = outward[:, (0, 2, 1)]
    repaired = SurfaceModel.from_triangles(
        base + offset, inward, meta, repair_orientation=True
    )
    repaired_audit = repaired.audit(
        SurfaceAuditPolicy(require_closed=True, require_outward_orientation=True)
    )
    assert bool(repaired_audit.valid)
    assert float(repaired_audit.component_signed_volumes[0]) == pytest.approx(
        1.0 / 6.0, rel=1e-12
    )


def test_from_polygons_is_translation_invariant_at_large_offset() -> None:
    offset = float(2**27)
    ccw_square = np.asarray(
        (
            (offset, offset),
            (offset + 1.0, offset),
            (offset + 1.0, offset + 1.0),
            (offset, offset + 1.0),
        ),
        dtype=np.float64,
    )
    mesh_ccw = CellMesh.from_polygons(
        ccw_square, (np.asarray((0, 1, 2, 3), dtype=np.int32),)
    )
    np.testing.assert_array_equal(
        np.asarray(mesh_ccw.blocks[0].vertices)[0], np.asarray((0, 1, 2, 3))
    )
    # Clockwise loop is oriented counterclockwise.
    mesh_cw = CellMesh.from_polygons(
        ccw_square, (np.asarray((0, 3, 2, 1), dtype=np.int32),)
    )
    np.testing.assert_array_equal(
        np.asarray(mesh_cw.blocks[0].vertices)[0], np.asarray((1, 2, 3, 0))
    )
    # Truly degenerate collinear loop is still rejected.
    collinear = np.asarray(
        ((offset, offset), (offset + 1.0, offset), (offset + 2.0, offset)),
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="nonzero signed area"):
        CellMesh.from_polygons(collinear, (np.asarray((0, 1, 2), dtype=np.int32),))


# ---------------------------------------------------------------------------
# Surface repair policy guards and surface interop metadata
# ---------------------------------------------------------------------------


def test_surface_repair_arrays_are_immutable() -> None:
    closure = SurfaceClosureEvidence(
        triangle_count=1,
        component_count=1,
        boundary_edges=3,
        nonmanifold_edges=0,
        nonmanifold_vertices=0,
        signed_volume=0.0,
    )
    evidence = SurfaceRepairEvidence(
        input_vertex_count=3,
        input_triangle_count=1,
        output_vertex_count=3,
        output_triangle_count=1,
        max_vertex_displacement=0.0,
        welded_vertex_count=0,
        t_junction_splits=0,
        collapsed_sliver_edges=0,
        flipped_cap_edges=0,
        dropped_degenerate_faces=0,
        dropped_duplicate_faces=0,
        rejected_fold_welds=0,
        arrangement_fragments=0,
        canceled_coplanar_fragments=0,
        filled_hole_count=0,
        skipped_large_holes=0,
        added_cap_triangles=0,
        filled_hole_area=0.0,
        flipped_face_count=0,
        cavity_component_count=0,
        pruned_component_count=0,
        pruned_face_count=0,
        split_pinch_vertices=0,
        used_generalized_winding=False,
        closure=closure,
        embedding_verified=True,
        hausdorff_bound=None,
    )
    arrays = SurfaceRepairArrays(
        vertices=np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))),
        triangles=np.asarray(((0, 1, 2),), dtype=np.int64),
        evidence=evidence,
        policy=SurfaceRepairPolicy(),
    )
    assert not arrays.vertices.flags.writeable
    assert not arrays.triangles.flags.writeable
    with pytest.raises(ValueError):
        arrays.vertices[0, 0] = 99.0


def test_verify_repaired_surface_refuses_defects_even_when_pinch_vertices_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import phydrax.geometry.surface._repair as repair_mod

    finding_dtype = np.dtype(
        [("kind", np.int32), ("first", np.int64), ("second", np.int64)]
    )
    pts = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    tris = np.asarray(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)), dtype=np.int64)
    closed = SurfaceClosureEvidence(
        triangle_count=4,
        component_count=1,
        boundary_edges=0,
        nonmanifold_edges=0,
        nonmanifold_vertices=0,
        signed_volume=1.0 / 6.0,
    )
    monkeypatch.setattr(repair_mod, "_compute_closure_evidence", lambda v, t: closed)
    policy = SurfaceRepairPolicy.watertight_solid(split_nonmanifold_pinches=True)
    counters = _RepairCounters(split_pinch_vertices=2)

    @dataclasses.dataclass(frozen=True)
    class _FakeEmbedding:
        findings: np.ndarray

    # Non-contact DEGENERATE finding must fail closed despite split_pinch_vertices > 0.
    deg_findings = np.array(
        [(int(SurfaceFindingKind.DEGENERATE), 0, -1)], dtype=finding_dtype
    )
    monkeypatch.setattr(
        repair_mod,
        "verify_surface_embedding",
        lambda v, t: _FakeEmbedding(findings=deg_findings),
    )
    with pytest.raises(SurfaceRepairError) as exc_info:
        _verify_repaired_surface(pts, tris, policy, counters)
    assert exc_info.value.status == "embedding_failed"

    # Genuine CONTACT persisting after bitwise vertex welding must also fail closed.
    contact_findings = np.array(
        [(int(SurfaceFindingKind.CONTACT), 0, 1)], dtype=finding_dtype
    )
    monkeypatch.setattr(
        repair_mod,
        "verify_surface_embedding",
        lambda v, t: _FakeEmbedding(findings=contact_findings),
    )
    with pytest.raises(SurfaceRepairError) as exc_info2:
        _verify_repaired_surface(pts, tris, policy, counters)
    assert exc_info2.value.status == "embedding_failed"

    # Pure pinch-vertex contact that vanishes after bitwise welding is accepted.
    calls = {"n": 0}

    def _pinch_only_verify(v: np.ndarray, t: np.ndarray) -> _FakeEmbedding:
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeEmbedding(findings=contact_findings)
        return _FakeEmbedding(findings=np.empty((0,), dtype=finding_dtype))

    monkeypatch.setattr(repair_mod, "verify_surface_embedding", _pinch_only_verify)
    _, verified = _verify_repaired_surface(pts, tris, policy, counters)
    assert not verified
    assert calls["n"] == 2


def test_hole_fill_cap_collision_does_not_override_extract_solid_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import phydrax.geometry.surface._repair as repair_mod

    pts = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=np.float64
    )
    tris = np.asarray(((0, 1, 2),), dtype=np.int64)

    class _CleanResult:
        vertices = pts
        triangles = tris
        welded_vertices = 0
        t_junction_splits = 0
        collapsed_edges = 0
        flipped_caps = 0
        dropped_degenerate_faces = 0
        dropped_duplicate_faces = 0
        rejected_fold_welds = 0
        max_vertex_displacement = 0.0

    recorded_calls: list[tuple[bool, bool]] = []

    def _fake_arrange(
        p: np.ndarray,
        t: np.ndarray,
        pol: SurfaceRepairPolicy,
        cnt: _RepairCounters,
        *,
        extract_if_closed: bool,
        force_extract: bool,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        recorded_calls.append((extract_if_closed, force_extract))
        return p, t, False

    monkeypatch.setattr(
        repair_mod, "surface_weld_and_clean", lambda *a, **k: _CleanResult()
    )
    monkeypatch.setattr(repair_mod, "_run_arrangement_stage", _fake_arrange)
    monkeypatch.setattr(
        repair_mod,
        "_run_hole_fill_stage",
        lambda p, t, pol, cnt: (p, t, True),
    )
    monkeypatch.setattr(
        repair_mod,
        "_verify_repaired_surface",
        lambda p, t, pol, cnt: (
            SurfaceClosureEvidence(
                triangle_count=1,
                component_count=1,
                boundary_edges=3,
                nonmanifold_edges=0,
                nonmanifold_vertices=0,
                signed_volume=0.0,
            ),
            True,
        ),
    )
    policy = SurfaceRepairPolicy(
        resolve_self_intersections=True,
        fill_holes=True,
        max_hole_edges=16,
        extract_solid=False,
        verify_embedding=True,
    )
    _repair_surface_core((pts, tris), policy, None)
    assert len(recorded_calls) == 2
    assert all(
        extract_if_closed is False and force_extract is False
        for extract_if_closed, force_extract in recorded_calls
    )


def test_arrangement_stage_does_not_misclassify_system_meshcore_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import phydrax.geometry.surface._repair as repair_mod

    pts = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=np.float64
    )
    tris = np.asarray(((0, 1, 2),), dtype=np.int64)
    policy = SurfaceRepairPolicy(resolve_self_intersections=True)
    counters = _RepairCounters()

    def _raise_alloc(*args: Any, **kwargs: Any) -> Any:
        raise MeshcoreError(MeshcoreStatus.ALLOCATION_FAILURE, "out of memory")

    monkeypatch.setattr(repair_mod, "arrange_soup_or_extract_solid", _raise_alloc)
    with pytest.raises(MeshcoreError) as exc_info:
        _run_arrangement_stage(
            pts, tris, policy, counters, extract_if_closed=False, force_extract=False
        )
    assert exc_info.value.status is MeshcoreStatus.ALLOCATION_FAILURE

    def _raise_arrangement(*args: Any, **kwargs: Any) -> Any:
        raise ArrangementFailure(MeshcoreStatus.UNRESOLVED, 0)

    monkeypatch.setattr(repair_mod, "arrange_soup_or_extract_solid", _raise_arrangement)
    with pytest.raises(SurfaceRepairError) as exc_info2:
        _run_arrangement_stage(
            pts, tris, policy, counters, extract_if_closed=False, force_extract=False
        )
    assert exc_info2.value.status == "embedding_failed"


def test_surface_interop_preserves_reference_frame_coordinate_kind_and_refuses_lossy_repair(
    tmp_path: Path,
) -> None:
    pytest.importorskip("meshio")
    points = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    faces = np.asarray(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)), dtype=np.int32)
    contract = SpatialCoordinateContract(
        METER,
        length_coordinate_kind="comoving",
        coordinate_system="cartesian",
        reference_frame="part-local",
    )
    meta = SurfaceMetadata(
        source_id="nonworld-tet",
        source_revision="rev-42",
        coordinate_contract=contract,
        provenance=("authored",),
        cell_tags=("wall", "wall", "inlet", "outlet"),
    )
    model = SurfaceModel.from_triangles(
        points,
        faces,
        meta,
        vertex_global_ids=np.asarray((10, 20, 30, 40), dtype=np.int64),
        cell_global_ids=np.asarray((100, 200, 300, 400), dtype=np.int64),
    )
    field = PortableSurfaceField(
        "temperature",
        SurfaceFieldAssociation.POINT,
        np.asarray((1.0, 2.0, 3.0, 4.0), dtype=np.float64),
    )

    vtu_path = tmp_path / "nonworld.vtu"
    export_surface(
        vtu_path, model, SurfaceExportPolicy(METER, allow_lossy=False), fields=(field,)
    )
    restored = import_surface(vtu_path, SurfaceImportPolicy(METER, allow_lossy=False))
    restored_contract = restored.model.metadata.coordinate_contract
    assert restored_contract.reference_frame == "part-local"
    assert restored_contract.length_coordinate_kind == "comoving"
    assert restored_contract.spatial_id == contract.spatial_id
    assert not restored.report.lossy

    # Under allow_lossy=False, requesting repair_policy must refuse dropping IDs/tags/fields.
    with pytest.raises(SurfaceLossyOperationError, match="repair_discards"):
        import_surface(
            vtu_path,
            SurfaceImportPolicy(
                METER,
                allow_lossy=False,
                repair_policy=SurfaceRepairPolicy(),
            ),
        )

    # 3MF export preserves reference_frame and length_coordinate_kind in package metadata.
    three_mf_path = tmp_path / "nonworld.3mf"
    export_surface(three_mf_path, model, SurfaceExportPolicy(METER, allow_lossy=True))
    with zipfile.ZipFile(three_mf_path) as archive:
        root = ElementTree.fromstring(archive.read("3D/3dmodel.model"))
    core = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
    md = {
        str(item.get("name")): item.text or "" for item in root.findall(f"{core}metadata")
    }
    assert md["phydrax:reference_frame"] == "part-local"
    assert md["phydrax:length_coordinate_kind"] == "comoving"


def test_repair_changed_orientation_detects_extract_solid_flip() -> None:
    pts = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    inward = np.asarray(((0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)), dtype=np.int64)
    closure = SurfaceClosureEvidence(
        triangle_count=4,
        component_count=1,
        boundary_edges=0,
        nonmanifold_edges=0,
        nonmanifold_vertices=0,
        signed_volume=1.0 / 6.0,
    )
    evidence = SurfaceRepairEvidence(
        input_vertex_count=4,
        input_triangle_count=4,
        output_vertex_count=4,
        output_triangle_count=4,
        max_vertex_displacement=0.0,
        welded_vertex_count=0,
        t_junction_splits=0,
        collapsed_sliver_edges=0,
        flipped_cap_edges=0,
        dropped_degenerate_faces=0,
        dropped_duplicate_faces=0,
        rejected_fold_welds=0,
        arrangement_fragments=4,
        canceled_coplanar_fragments=0,
        filled_hole_count=0,
        skipped_large_holes=0,
        added_cap_triangles=0,
        filled_hole_area=0.0,
        flipped_face_count=0,
        cavity_component_count=0,
        pruned_component_count=0,
        pruned_face_count=0,
        split_pinch_vertices=0,
        used_generalized_winding=False,
        closure=closure,
        embedding_verified=True,
        hausdorff_bound=None,
    )
    policy = SurfaceRepairPolicy.watertight_solid()
    assert _repair_changed_orientation(pts, inward, evidence, policy)
    outward = inward[:, (0, 2, 1)]
    assert not _repair_changed_orientation(pts, outward, evidence, policy)


# ---------------------------------------------------------------------------
# Qualification Python source digest & integral contract fields
# ---------------------------------------------------------------------------


def test_qualification_runtime_identity_changes_on_uncommitted_python_edit(
    tmp_path: Path,
) -> None:
    fake_pkg = tmp_path / "pkg"
    fake_pkg.mkdir()
    mod = fake_pkg / "adapter.py"
    mod.write_text("VALUE = 1\n", encoding="utf-8")
    first = qual_runtime._python_source_digest((("pkg", fake_pkg),))
    mod.write_text("VALUE = 2\n", encoding="utf-8")
    second = qual_runtime._python_source_digest((("pkg", fake_pkg),))
    assert first != second

    identity = qual_runtime.runtime_identity()
    assert isinstance(identity["python_source_digest"], str)
    assert len(identity["python_source_digest"]) == 64


def test_meshing_contracts_reject_fractional_floats_and_booleans() -> None:
    families = CellFamilyPolicy(required=("triangle",))
    with pytest.raises(TypeError, match="integer"):
        CellMeshingTarget(2, 3, families, geometry_order=2.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="integer"):
        CellMeshingTarget(2, 3, families, geometry_order=True)
    with pytest.raises(TypeError, match="integer"):
        CellMeshingTarget(2.5, 3, families)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="integer"):
        CellMeshingTarget(2, True, families)

    with pytest.raises(TypeError, match="integer"):
        MeshingSourceDescriptor(
            "src",
            "rev",
            MeshingSourceKind.BREP,
            2.5,  # ty: ignore[invalid-argument-type]
            3,
            closed=True,
        )
    with pytest.raises(TypeError, match="integer"):
        MeshingSourceDescriptor(
            "src", "rev", MeshingSourceKind.BREP, True, 3, closed=True
        )
