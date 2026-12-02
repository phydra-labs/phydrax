#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import hashlib
from typing import Any

import numpy as np
import pytest

from phydrax import SpatialCoordinateContract
from phydrax.geometry.surface import (
    export_surface,
    import_surface,
    SurfaceExportPolicy,
    SurfaceFileFormat,
    SurfaceImportPolicy,
    SurfaceOrientationPolicy,
    SurfaceUnsupportedFormatError,
)
from phydrax.geometry.surface._contracts import (
    InterfaceSide,
    SurfaceAuditPolicy,
    SurfaceInterface,
    SurfaceMetadata,
    SurfacePreparationError,
    SurfacePreparationStatus,
)
from phydrax.geometry.surface._model import SurfaceModel
from phydrax.interchange._mesh_table import (
    NativeCellBlock,
    NativeMeshData,
    write_native_mesh_file,
)
from phydrax.units import METER


def _metadata(*, tags: Any = ()) -> Any:
    return SurfaceMetadata(
        source_id="unit-tetrahedron",
        source_revision="r1",
        coordinate_contract=SpatialCoordinateContract.si(),
        provenance=("unit-test", "native-triangles"),
        cell_tags=tags,
    )


def _tetrahedron() -> Any:
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
        )
    )
    outward_faces = np.asarray(
        ((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)), dtype=np.int32
    )
    return points, outward_faces


def test_closed_and_open_surfaces_prepare_with_computed_classification() -> None:
    points, faces = _tetrahedron()
    closed = SurfaceModel.from_triangles(
        points,
        faces,
        _metadata(tags=("wall", "wall", "wall", "wall")),
        cell_global_ids=np.asarray((11, 12, 13, 14), dtype=np.int64),
    ).prepare(SurfaceAuditPolicy(require_closed=True, require_outward_orientation=True))

    assert closed.audit.closed
    assert closed.audit.classification == "closed"
    assert closed.audit.component_count == 1
    assert closed.audit.boundary_edge_count == 0
    np.testing.assert_array_equal(
        closed.chart_mapping.chart_ids, np.asarray((0, 1, 2, 3), dtype=np.int32)
    )
    np.testing.assert_array_equal(
        closed.chart_mapping.cell_global_ids,
        np.asarray((11, 12, 13, 14), dtype=np.int64),
    )

    open_model = SurfaceModel.from_triangles(points[:3], faces[:1], _metadata())
    open_surface = open_model.prepare()
    assert open_surface.audit.open
    assert open_surface.audit.classification == "open"
    assert open_surface.audit.boundary_edge_count == 3
    assert open_surface.audit.boundary_loop_count == 1
    with pytest.raises(SurfacePreparationError) as open_error:
        open_model.prepare(SurfaceAuditPolicy(require_closed=True))
    assert open_error.value.status is SurfacePreparationStatus.AUDIT_REJECTED

    component_points = np.vstack((points[:3], points[:3] + np.asarray((3.0, 0.0, 0.0))))
    component_surface = SurfaceModel.from_triangles(
        component_points,
        np.asarray(((0, 2, 1), (3, 5, 4)), dtype=np.int32),
        _metadata(),
    ).prepare()
    assert component_surface.classification == "component"
    assert component_surface.audit.component_count == 2
    assert component_surface.audit.component_classification == ("open", "open")
    assert component_surface.audit.boundary_loop_count == 2


def test_audit_rejects_degenerate_and_capacity_exhausted_surfaces() -> None:
    points = np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)))
    model = SurfaceModel.from_triangles(
        points, np.asarray(((0, 1, 2),), dtype=np.int32), _metadata()
    )
    report = model.audit()

    assert not bool(report.metric_valid)
    assert not bool(report.valid)
    with pytest.raises(SurfacePreparationError) as error:
        model.prepare()
    assert error.value.status is SurfacePreparationStatus.AUDIT_REJECTED
    assert (
        # ty: ignore[missing-union-attribute]
        error.value.report is report or error.value.report.report_id == report.report_id
    )


def test_malformed_nonfinite_and_unrepaired_orientation_fail_typed() -> None:
    points, faces = _tetrahedron()
    nonfinite = points.copy()
    nonfinite[0, 0] = np.nan
    with pytest.raises(SurfacePreparationError) as nonfinite_error:
        SurfaceModel.from_triangles(nonfinite, faces, _metadata())
    assert nonfinite_error.value.status is SurfacePreparationStatus.NONFINITE_GEOMETRY

    with pytest.raises(SurfacePreparationError) as malformed_error:
        SurfaceModel.from_triangles(
            points,
            np.asarray(((0, 0, 1),), dtype=np.int32),
            _metadata(),
        )
    assert malformed_error.value.status is SurfacePreparationStatus.INVALID_INPUT

    nonmanifold_points = np.vstack((points, np.asarray(((0.0, -1.0, 0.0),))))
    with pytest.raises(SurfacePreparationError) as nonmanifold_error:
        SurfaceModel.from_triangles(
            nonmanifold_points,
            np.asarray(((0, 1, 2), (1, 0, 3), (0, 1, 4)), dtype=np.int32),
            _metadata(),
        )
    assert nonmanifold_error.value.status is SurfacePreparationStatus.NONMANIFOLD_TOPOLOGY

    inconsistent = faces.copy()
    inconsistent[0] = inconsistent[0, [0, 2, 1]]
    with pytest.raises(SurfacePreparationError) as orientation_error:
        SurfaceModel.from_triangles(points, inconsistent, _metadata())
    assert (
        orientation_error.value.status
        is SurfacePreparationStatus.INCONSISTENT_ORIENTATION
    )

    repaired = SurfaceModel.from_triangles(
        points,
        inconsistent,
        _metadata(),
        repair_orientation=True,
        orient_closed_outward=True,
    ).prepare(SurfaceAuditPolicy(require_outward_orientation=True))
    assert repaired.model.orientation_repair is not None
    assert (
        repaired.model.orientation_repair.source_topology_id
        != repaired.model.orientation_repair.repaired_topology_id
    )
    np.testing.assert_array_equal(
        repaired.model.orientation_repair.source_face_indices,
        np.arange(faces.shape[0], dtype=np.int64),
    )
    assert bool(repaired.audit.orientation_consistent)


def test_selections_interfaces_and_refresh_remain_exactly_topology_bound() -> None:
    points, faces = _tetrahedron()
    model = SurfaceModel.from_triangles(
        points,
        faces,
        _metadata(tags=("a", "b", "c", "d")),
        vertex_global_ids=np.asarray((101, 102, 103, 104), dtype=np.int64),
        cell_global_ids=np.asarray((11, 12, 13, 14), dtype=np.int64),
    )
    # ty: ignore[invalid-argument-type]
    support = model.bind_selection("dielectric", (12, 14), role="interface")
    interface = SurfaceInterface(
        "material-jump",
        support,
        minus_region="inside",
        plus_region="outside",
    )
    model = model.with_selection(support).with_interface(interface)
    realization = model.prepare()

    np.testing.assert_array_equal(
        realization.chart_ids_for(support), np.asarray((1, 3), dtype=np.int32)
    )
    np.testing.assert_array_equal(
        realization.selection_atlas("dielectric").source_entity_ids,
        np.asarray((1, 3), dtype=np.int32),
    )
    np.testing.assert_array_equal(
        realization.interface_atlas("material-jump").source_entity_ids,
        np.asarray((1, 3), dtype=np.int32),
    )
    assert realization.audit.classification == "interface"
    assert interface.region(InterfaceSide.MINUS) == "inside"
    assert interface.region(InterfaceSide.PLUS) == "outside"

    refreshed = realization.refresh(points * 2.0, numeric_version="deformed-1")
    assert refreshed.mesh.topology_id == realization.mesh.topology_id
    assert refreshed.mesh.geometry_id != realization.mesh.geometry_id
    assert refreshed.chart_mapping.mapping_id == realization.chart_mapping.mapping_id
    np.testing.assert_array_equal(
        refreshed.chart_mapping.cell_global_ids,
        realization.chart_mapping.cell_global_ids,
    )


def test_bounded_surface_interop_preserves_source_identity_and_noop_repair(
    tmp_path: Any,
) -> None:
    points = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), dtype=np.float64
    )
    faces = np.asarray(((0, 1, 2),), dtype=np.int32)
    source = tmp_path / "source.vtu"
    write_native_mesh_file(
        source,
        NativeMeshData(points, (NativeCellBlock("triangle", faces),)),
        file_profile="vtu",
    )
    imported = import_surface(
        source,
        SurfaceImportPolicy(
            METER,
            orientation=SurfaceOrientationPolicy.REPAIR_WITH_EVIDENCE,
            allow_lossy=True,
        ),
    )

    assert imported.model.metadata.source_id == (
        f"vtu-{hashlib.sha256(source.read_bytes()).hexdigest()[:16]}"
    )
    assert imported.report.source_path == str(source.absolute())
    assert not imported.report.orientation_changed
    assert imported.model.orientation_repair is not None

    destination = tmp_path / "roundtrip.vtu"
    exported = export_surface(
        destination,
        imported.model,
        SurfaceExportPolicy(
            METER,
            allow_lossy=True,
            maximum_file_bytes=1_000_000,
        ),
        file_format=SurfaceFileFormat.VTU,
    )
    assert destination.is_file()
    restored = import_surface(destination, SurfaceImportPolicy(METER, allow_lossy=True))
    assert restored.model.metadata.source_id == imported.model.metadata.source_id
    assert (
        exported.report.artifact_digest
        == hashlib.sha256(destination.read_bytes()).hexdigest()
    )
    with pytest.raises(ValueError, match="maximum_file_bytes"):
        SurfaceExportPolicy(METER, maximum_file_bytes=0)


@pytest.mark.parametrize(
    ("extension", "profile", "prefix"),
    (
        ("msh", "gmsh", "gmsh"),
        ("vtk", "vtk", "vtk"),
        ("vtu", "vtu", "vtu"),
        ("stl", "stl", "stl"),
        ("obj", "obj", "obj"),
    ),
)
def test_surface_file_identity_is_location_independent(
    tmp_path: Any, extension: str, profile: str, prefix: str
) -> None:
    left = tmp_path / "left"
    right = tmp_path / "right"
    left.mkdir()
    right.mkdir()
    a = left / f"first.{extension}"
    b = right / f"second.{extension}"
    points, faces = _tetrahedron()
    write_native_mesh_file(
        a,
        NativeMeshData(points, (NativeCellBlock("triangle", faces),)),
        file_profile=profile,
    )
    b.write_bytes(a.read_bytes())
    policy = SurfaceImportPolicy(METER, allow_lossy=True)
    first = import_surface(a, policy)
    second = import_surface(b, policy)
    assert first.model.metadata.source_id == (
        f"{prefix}-{hashlib.sha256(a.read_bytes()).hexdigest()[:16]}"
    )
    assert first.model.metadata.source_id == second.model.metadata.source_id
    assert first.model.model_id == second.model.model_id
    assert first.report.source_path == str(a.absolute())
    assert second.report.source_path == str(b.absolute())
    write_native_mesh_file(
        b,
        NativeMeshData(points * 2.0, (NativeCellBlock("triangle", faces),)),
        file_profile=profile,
    )
    changed = import_surface(b, policy)
    assert changed.model.metadata.source_id != first.model.metadata.source_id
    assert changed.model.model_id != first.model.model_id


def test_triangle_surface_cad_export_refuses(tmp_path: Any) -> None:
    points, faces = _tetrahedron()
    model = SurfaceModel.from_triangles(points, faces, _metadata())
    with pytest.raises(SurfaceUnsupportedFormatError, match="no exact STEP/IGES"):
        export_surface(
            tmp_path / "unsupported.step",
            model,
            SurfaceExportPolicy(METER),
            file_format=SurfaceFileFormat.STEP,
        )
