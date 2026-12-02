from fractions import Fraction
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.discretization._cell_complex import TetrahedralConnectivity
from phydrax.discretization._cell_mesh import SimplicialConnectivity
from phydrax.meshing._quality import _measure_rule


def _mesh(cell_kind: Any) -> Any:
    topology = phx.discretization.reference_cell_topology(cell_kind)
    coordinates = np.asarray(topology.vertices, dtype="float64")
    return phx.discretization.CellMesh(
        coordinates,
        (
            phx.discretization.CellBlock(
                "cells",
                cell_kind,
                np.arange(coordinates.shape[0], dtype=np.int32)[None, :],
            ),
        ),
    )


def test_qualified_simplex_quality_preserves_volume_and_face_orthogonality() -> None:
    points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (1.0 / 3.0, 1.0 / 3.0, 1.0),
            (1.0 / 3.0, 1.0 / 3.0, -1.0),
        ),
        dtype=np.float64,
    )
    mesh = phx.discretization.CellMesh.from_simplices(
        points,
        np.asarray(((0, 1, 2, 3), (0, 2, 1, 4)), dtype=np.int32),
        dimension=3,
    )
    identity = mesh.mesh_id
    quality = phx.meshing.evaluate_cell_quality(mesh)
    faces = phx.meshing.evaluate_finite_volume_quality(mesh)
    np.testing.assert_allclose(quality.measures, (1.0 / 6.0, 1.0 / 6.0), atol=1e-14)
    np.testing.assert_allclose(faces.non_orthogonality, (0.0,), atol=1e-14)
    np.testing.assert_allclose(faces.skewness, (0.0,), atol=1e-14)
    assert np.all(np.asarray(quality.sampled_valid))
    assert mesh.blocks[0].cell_kind == "simplex:3"
    assert mesh.mesh_id == identity


def test_canonical_acceptance_phase_matches_published_result_and_is_ephemeral() -> None:
    import pickle

    from phydrax.meshing._canonical import _certify_cell_mesh_acceptance

    mesh = _mesh("triangle")
    contract = phx.SpatialCoordinateContract.si()
    acceptance = _certify_cell_mesh_acceptance(mesh, contract)
    result = phx.meshing.certify_cell_mesh(mesh, contract)
    assert acceptance.mesh.mesh_id == result.mesh.mesh_id
    assert acceptance.audit.report_id == result.audit.report_id
    assert acceptance.quality.report_id == result.quality.report_id
    with pytest.raises(TypeError, match="cannot be serialized"):
        pickle.dumps(acceptance)


@pytest.mark.parametrize(
    "cell_kind",
    (
        "interval",
        "triangle",
        "quadrilateral",
        "tetrahedron",
        "prism",
        "pyramid",
        "hexahedron",
    ),
    ids=(
        "interval",
        "triangle",
        "quadrilateral",
        "tetrahedron",
        "prism",
        "pyramid",
        "hexahedron",
    ),
)
def test_reference_cell_certifies_positive_quality(cell_kind: str) -> None:
    mesh = _mesh(cell_kind)
    result = phx.meshing.certify_cell_mesh(mesh, phx.SpatialCoordinateContract.si())

    assert result.audit.passed
    assert result.quality.minimum_measure > 0.0
    assert result.quality.minimum_mean_ratio > 0.0
    assert result.quality.maximum_aspect_ratio >= 1.0


@pytest.mark.parametrize(
    "cell_kind",
    ("prism", "pyramid", "hexahedron"),
    ids=("prism", "pyramid", "hexahedron"),
)
def test_jitted_cell_quality_matches_eager_after_clearing_measure_rule_cache(
    cell_kind: str,
) -> None:
    # The first evaluation of a kind may happen under a trace; the cached host
    # quadrature rule must not capture tracers.
    _measure_rule.cache_clear()
    mesh = _mesh(cell_kind)

    compiled = jax.jit(
        lambda coordinates: phx.meshing.evaluate_cell_quality(mesh, coordinates)
    )(mesh.coordinates)

    eager = phx.meshing.evaluate_cell_quality(mesh)
    np.testing.assert_allclose(compiled.measures, eager.measures, rtol=1e-14)
    assert float(compiled.measures[0]) > 0.0


@pytest.mark.parametrize(
    "cell_kind",
    ("triangle", "tetrahedron", "hexahedron", "prism"),
    ids=("triangle", "tetrahedron", "hexahedron", "prism"),
)
def test_canonicalize_cell_mesh_orders_cells_preserves_entity_ids_and_is_idempotent(
    cell_kind: str,
) -> None:
    mesh = _two_cells(cell_kind)
    canonical = phx.meshing.canonicalize_cell_mesh(mesh)

    assert np.array_equal(canonical.blocks[0].global_ids, [10, 20])
    for dimension in range(mesh.topological_dimension + 1):
        assert _entity_ids_by_vertices(canonical, dimension) == _entity_ids_by_vertices(
            mesh, dimension
        )
    assert phx.meshing.canonicalize_cell_mesh(canonical) is canonical


def test_certify_cell_mesh_rejects_label_on_non_canonical_mesh() -> None:
    mesh = _two_cells()
    label = _label(mesh, [20])
    with pytest.raises(phx.meshing.MeshingFailure, match="organization_"):
        phx.meshing.certify_cell_mesh(
            mesh,
            phx.SpatialCoordinateContract.si(),
            labels=(label,),
        )


def test_triangle_quality_is_fixed_topology_differentiable_and_rejects_inversion() -> (
    None
):
    mesh = _mesh("triangle")

    def objective(coordinates: Any) -> Any:
        quality = phx.meshing.evaluate_cell_quality(mesh, coordinates)
        return quality.mean_ratios[0]

    coordinates = jnp.asarray(mesh.coordinates)
    gradient = jax.grad(objective)(coordinates)
    assert gradient.shape == coordinates.shape
    assert bool(jnp.all(jnp.isfinite(gradient)))

    swap = jnp.asarray([2, 1])
    inverted = coordinates.at[jnp.asarray([1, 2])].set(coordinates[swap])
    evaluation = phx.meshing.evaluate_cell_quality(mesh, inverted)
    assert not bool(evaluation.sampled_valid[0])
    with pytest.raises(phx.meshing.MeshingFailure):
        phx.meshing.certify_cell_mesh(
            mesh.with_coordinates(inverted, numeric_version="inverted"),
            phx.SpatialCoordinateContract.si(),
        )


def _two_cells(cell_kind: Any = "triangle") -> Any:
    points = np.asarray(phx.discretization.reference_cell_topology(cell_kind).vertices)
    count = len(points)
    mesh = phx.discretization.CellMesh(
        np.concatenate((points, points + 3.0)),
        (
            phx.discretization.CellBlock(
                "cells",
                cell_kind,
                np.arange(2 * count).reshape(2, count),
                global_ids=np.asarray([20, 10]),
            ),
        ),
        vertex_global_ids=np.arange(2 * count) + 100,
    )
    return phx.discretization.CellMesh(
        mesh.coordinates,
        mesh.blocks,
        vertex_global_ids=mesh.vertex_global_ids,
        entity_global_ids={
            dimension: np.arange(mesh.entity_set(dimension).count) + 1000 * dimension
            for dimension in range(1, mesh.topological_dimension)
        },
    )


def _entity_ids_by_vertices(mesh: Any, dimension: Any) -> Any:
    if dimension == 0:
        return {int(value): int(value) for value in np.asarray(mesh.vertex_global_ids)}
    if dimension == mesh.topological_dimension:
        rows = np.concatenate([np.asarray(block.vertices) for block in mesh.blocks])
    elif dimension == 1:
        rows = np.asarray(mesh.connectivity.edges)
    elif isinstance(mesh.connectivity, phx.discretization.PolyhedralConnectivity):
        offsets = np.asarray(mesh.connectivity.face_vertex_offsets)
        vertices = np.asarray(mesh.connectivity.face_vertex_values)
        rows = [
            vertices[start:stop]
            for start, stop in zip(offsets[:-1], offsets[1:], strict=True)
        ]
    else:
        rows = np.asarray(mesh.connectivity.faces)
    vertex_ids = np.asarray(mesh.vertex_global_ids)
    return {
        frozenset(int(value) for value in vertex_ids[row]): int(identifier)
        for row, identifier in zip(
            rows, np.asarray(mesh.entity_set(dimension).entity_ids), strict=True
        )
    }


def _quadratic_geometry(mesh: Any) -> Any:
    element = phx.discretization.fem.lagrange_element("triangle", 2)
    nodes = np.asarray(element.reference_nodes)
    points = np.asarray(mesh.coordinates)
    local = points[np.asarray(mesh.blocks[0].vertices)]
    coordinates = (
        local[:, :1]
        + nodes[None, :, :1] * (local[:, 1:2] - local[:, :1])
        + nodes[None, :, 1:] * (local[:, 2:3] - local[:, :1])
    )
    vertex_nodes = np.asarray(
        phx.discretization.reference_cell_topology("triangle").vertices
    )
    edge_nodes = ~np.any(np.all(nodes[:, None] == vertex_nodes[None], axis=-1), axis=1)
    coordinates[:, edge_nodes, 1] += 0.05
    routes = np.arange(coordinates.shape[0] * coordinates.shape[1]).reshape(
        coordinates.shape[:2]
    )
    return phx.discretization.CellGeometrySpec(
        {"cells": element},
        {"cells": routes},
        coordinates.reshape(-1, coordinates.shape[-1]),
    )


def test_certify_cell_mesh_rejects_reordering_supplied_geometry() -> None:
    mesh = _two_cells()
    geometry = _quadratic_geometry(mesh)

    with pytest.raises(ValueError, match="reorder supplied geometry"):
        phx.meshing.certify_cell_mesh(
            mesh,
            phx.SpatialCoordinateContract.si(),
            geometry=geometry,
        )


@pytest.mark.parametrize(
    "stale_source",
    (False, True),
    ids=("unknown-entity-id", "stale-source-id"),
)
def test_certify_cell_mesh_rejects_invalid_or_stale_label(stale_source: bool) -> None:
    mesh = _mesh("triangle")
    label = _label(
        mesh,
        [0] if stale_source else [999],
        source_id="old-mesh" if stale_source else None,
    )
    with pytest.raises(phx.meshing.MeshingFailure, match="organization_"):
        phx.meshing.certify_cell_mesh(
            mesh,
            phx.SpatialCoordinateContract.si(),
            labels=(label,),
        )


def test_canonical_mesh_with_quadratic_geometry_audits_and_certifies() -> None:
    mesh = phx.meshing.canonicalize_cell_mesh(_two_cells())
    geometry = _quadratic_geometry(mesh)
    audit = phx.meshing.audit_cell_mesh(mesh, geometry)

    assert audit.quality_scope == "corner_cells"
    assert audit.validity.all_certified
    assert audit.passed
    result = phx.meshing.certify_cell_mesh(
        mesh, phx.SpatialCoordinateContract.si(), geometry=geometry
    )
    assert result.audit.validity.certificate_id == audit.validity.certificate_id


def test_p2_triangle_interior_inversion_is_detected_and_rejected() -> None:
    mesh = _single_triangle()
    # The Jacobian determinant is positive at all six Lagrange nodes and at the
    # corners, but negative inside the cell.
    geometry = _p2_triangle(((0.26, 0.23), (0.58, 0.77), (-0.1, 0.06)))
    certificate = phx.discretization.certify_cell_geometry_validity(geometry, mesh=mesh)

    assert bool(phx.meshing.evaluate_cell_quality(mesh).sampled_valid[0])
    assert int(certificate.status[0]) == phx.discretization.CellValidityStatus.INVALID
    assert float(certificate.determinant_lower[0]) < 0.0
    assert int(certificate.depth[0]) > 0
    with pytest.raises(phx.meshing.MeshingFailure, match="invalid_geometry"):
        phx.meshing.certify_cell_mesh(
            mesh, phx.SpatialCoordinateContract.si(), geometry=geometry
        )


def test_p2_triangle_with_negative_bernstein_coefficient_certifies_when_valid() -> None:
    mesh = _single_triangle()
    # Valid everywhere, but one Bernstein edge coefficient is negative.
    geometry = _p2_triangle(((0.86, -0.17), (0.54, 0.29), (-0.06, 0.51)))
    certified = phx.discretization.certify_cell_geometry_validity(geometry, mesh=mesh)

    assert (
        int(certified.status[0]) == phx.discretization.CellValidityStatus.CERTIFIED_VALID
    )
    assert float(certified.determinant_lower[0]) > 0.0


def test_exact_affine_zero_margin_is_decided_invalid_not_unresolved() -> None:
    equality_mesh = phx.discretization.CellMesh(
        np.asarray(((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0))),
        (phx.discretization.CellBlock("cells", "triangle", np.asarray(((0, 1, 2),))),),
    )
    equality_geometry = phx.discretization.CellGeometrySpec.affine(equality_mesh)
    equality_policy = phx.discretization.CellValidityPolicy(
        relative_determinant_floor=0.5
    )
    decided = phx.discretization.certify_cell_geometry_validity(
        equality_geometry, mesh=equality_mesh, policy=equality_policy
    )

    # The exact affine proof decides the margin is exactly zero against a strict
    # floor, so the cell is invalid; UNRESOLVED is only for undecided enclosures.
    assert int(decided.status[0]) == phx.discretization.CellValidityStatus.INVALID
    rejected = phx.meshing.audit_cell_mesh(
        equality_mesh,
        equality_geometry,
        policy=phx.meshing.CellMeshAuditPolicy(validity_policy=equality_policy),
    )
    assert "invalid_geometry" in rejected.issues
    assert "unresolved_geometry_validity" not in rejected.issues
    recorded = phx.meshing.audit_cell_mesh(
        equality_mesh,
        equality_geometry,
        policy=phx.meshing.CellMeshAuditPolicy(
            validity_policy=equality_policy,
            unresolved=phx.meshing.CellMeshAuditDisposition.RECORD,
        ),
    )
    # Recording undecided proofs never admits a decided invalid cell.
    assert not recorded.passed
    assert "invalid_geometry" in recorded.issues


def _single_triangle() -> Any:
    return phx.discretization.CellMesh(
        np.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))),
        (phx.discretization.CellBlock("cells", "triangle", np.asarray(((0, 1, 2),))),),
    )


def _p2_triangle(edge_nodes: Any) -> Any:
    element = phx.discretization.fem.lagrange_element("triangle", 2)
    nodes = np.asarray(element.reference_nodes, dtype=np.float64).copy()
    nodes[3:] = edge_nodes
    return phx.discretization.CellGeometrySpec(
        {"cells": element}, {"cells": np.arange(6)[None, :]}, nodes
    )


def test_hexahedron_interior_inversion_is_caught_by_validity_certificate() -> None:
    points = np.asarray(
        (
            (-0.62, 0.9, 0.43),
            (0.83, -0.37, -0.44),
            (1.06, 0.71, -0.34),
            (0.37, 1.16, -0.18),
            (0.33, 0.62, 0.51),
            (0.73, 0.42, 1.32),
            (1.1, 1.52, 0.51),
            (-0.67, 0.61, 1.06),
        )
    )
    mesh = phx.discretization.CellMesh(
        points,
        (phx.discretization.CellBlock("cells", "hexahedron", np.arange(8)[None, :]),),
    )
    quality = phx.meshing.evaluate_cell_quality(mesh)
    certificate = phx.discretization.certify_cell_geometry_validity(mesh)

    assert bool(quality.sampled_valid[0])
    assert float(quality.scaled_jacobian[0]) > 0.0
    assert int(certificate.status[0]) == phx.discretization.CellValidityStatus.INVALID
    assert float(certificate.determinant_lower[0]) < 0.0
    assert int(certificate.depth[0]) > 0


@pytest.mark.parametrize(
    "reflex",
    (0, 1, 2, 3),
    ids=("vertex-0", "vertex-1", "vertex-2", "vertex-3"),
)
def test_reflex_quadrilateral_is_marked_invalid(reflex: int) -> None:
    points = np.asarray(
        phx.discretization.reference_cell_topology("quadrilateral").vertices
    )
    points[reflex] = 0.75 * points[(reflex + 2) % 4] + 0.25 * points[reflex]
    mesh = phx.discretization.CellMesh(
        points,
        (phx.discretization.CellBlock("cells", "quadrilateral", np.arange(4)[None, :]),),
    )
    quality = phx.meshing.evaluate_cell_quality(mesh)
    certificate = phx.discretization.certify_cell_geometry_validity(mesh)

    assert float(quality.measures[0]) > 0.0
    assert not bool(quality.sampled_valid[0])
    assert float(quality.scaled_jacobian[0]) < 0.0
    assert float(quality.maximum_angle[0]) > np.pi
    assert int(certificate.status[0]) == phx.discretization.CellValidityStatus.INVALID


def test_tetrahedron_quality_distinguishes_sliver_from_regular() -> None:
    height = 1.0e-3
    points = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, height), (1.0, 0.0, height))
    )
    mesh = phx.discretization.CellMesh(
        points,
        (phx.discretization.CellBlock("cells", "tetrahedron", np.arange(4)[None, :]),),
    )
    sliver = phx.meshing.evaluate_cell_quality(mesh)
    regular_points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.5, 0.5 * np.sqrt(3.0), 0.0),
            (0.5, np.sqrt(3.0) / 6.0, np.sqrt(2.0 / 3.0)),
        )
    )
    regular = phx.meshing.evaluate_cell_quality(
        phx.discretization.CellMesh(
            regular_points,
            (
                phx.discretization.CellBlock(
                    "cells", "tetrahedron", np.arange(4)[None, :]
                ),
            ),
        )
    )

    assert bool(sliver.sampled_valid[0])
    assert float(sliver.aspect_ratios[0]) < 1.5
    assert float(sliver.minimum_angle[0]) < 0.01
    assert float(sliver.maximum_angle[0]) > np.pi - 0.01
    assert float(sliver.radius_ratios[0]) < 0.01
    assert float(sliver.sliver_measures[0]) < 0.01
    assert float(regular.minimum_angle[0]) == pytest.approx(np.arccos(1.0 / 3.0))
    assert float(regular.maximum_angle[0]) == pytest.approx(np.arccos(1.0 / 3.0))
    assert float(regular.radius_ratios[0]) == pytest.approx(1.0)
    assert float(regular.mean_ratios[0]) == pytest.approx(1.0)


def test_warped_quadrilateral_reports_warpage_but_planar_does_not() -> None:
    planar = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0))
    )
    warped = planar.copy()
    warped[2, 2] = 0.3

    def evaluate(points: Any) -> Any:
        mesh = phx.discretization.CellMesh(
            points,
            (
                phx.discretization.CellBlock(
                    "cells", "quadrilateral", np.arange(4)[None, :]
                ),
            ),
        )
        return phx.meshing.evaluate_cell_quality(mesh)

    assert float(evaluate(planar).warpage[0]) == pytest.approx(0.0, abs=1.0e-12)
    quality = evaluate(warped)
    assert float(quality.warpage[0]) > 0.05
    assert bool(quality.sampled_valid[0])


def test_audit_detects_and_optionally_records_coincident_vertices() -> None:
    points = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    )
    mesh = phx.discretization.CellMesh(
        points,
        (
            phx.discretization.CellBlock(
                "cells", "triangle", np.asarray(((0, 1, 2), (3, 4, 5)))
            ),
        ),
    )
    geometry = phx.discretization.CellGeometrySpec.affine(mesh)
    rejected = phx.meshing.audit_cell_mesh(mesh, geometry)
    recorded = phx.meshing.audit_cell_mesh(
        mesh,
        geometry,
        policy=phx.meshing.CellMeshAuditPolicy(
            coincident_vertices=phx.meshing.CellMeshAuditDisposition.RECORD
        ),
    )

    assert rejected.issues == ("coincident_vertices",)
    assert dict(rejected.check_counts)["coincident_vertices"] == 4
    assert recorded.passed
    assert recorded.recorded == ("coincident_vertices",)
    # The welded edge is shared consistently, so no other topology finding.
    assert dict(recorded.check_counts)["inconsistent_orientation"] == 0
    assert dict(recorded.check_counts)["nonmanifold_vertices"] == 0


def test_audit_rejects_nonmanifold_pinched_vertex() -> None:
    points = np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (-1.0, 0.0), (-1.0, -1.0)))
    mesh = phx.discretization.CellMesh(
        points,
        (
            phx.discretization.CellBlock(
                "cells", "triangle", np.asarray(((0, 1, 2), (0, 3, 4)))
            ),
        ),
    )
    audit = phx.meshing.audit_cell_mesh(
        mesh, phx.discretization.CellGeometrySpec.affine(mesh)
    )

    assert not audit.passed
    assert audit.issues == ("nonmanifold_vertices",)
    assert dict(audit.check_counts)["nonmanifold_vertices"] == 1


def test_audit_detects_and_optionally_skips_self_intersection() -> None:
    points = np.asarray(
        ((0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (0.5, 0.5), (2.5, 0.5), (0.5, 2.5))
    )
    mesh = phx.discretization.CellMesh(
        points,
        (
            phx.discretization.CellBlock(
                "cells", "triangle", np.asarray(((0, 1, 2), (3, 4, 5)))
            ),
        ),
    )
    geometry = phx.discretization.CellGeometrySpec.affine(mesh)
    rejected = phx.meshing.audit_cell_mesh(mesh, geometry)
    skipped = phx.meshing.audit_cell_mesh(
        mesh,
        geometry,
        policy=phx.meshing.CellMeshAuditPolicy(
            self_intersection=phx.meshing.CellMeshAuditDisposition.SKIP
        ),
    )

    assert rejected.issues == ("self_intersection",)
    assert "self_intersection" in rejected.evaluated_checks
    assert rejected.skipped_checks == ("open_boundary",)
    assert skipped.passed
    assert skipped.skipped_checks == ("open_boundary", "self_intersection")
    assert "self_intersection" not in skipped.evaluated_checks
    assert "self_intersection" not in dict(skipped.check_counts)


def test_welded_audit_counts_disconnected_vertex_stars() -> None:
    first = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (-1.0, 0.0), (-1.0, -1.0)),
        dtype=np.float64,
    )
    points = np.concatenate((first, first + np.asarray((10.0, 0.0))), axis=0)
    triangles = np.asarray(((0, 1, 2), (0, 3, 4), (5, 6, 7), (5, 8, 9)), dtype=np.int32)
    findings = []
    for cells in (triangles, triangles[::-1]):
        mesh = phx.discretization.CellMesh(
            points, (phx.discretization.CellBlock("cells", "triangle", cells),)
        )
        audit = phx.meshing.audit_cell_mesh(
            mesh, phx.discretization.CellGeometrySpec.affine(mesh)
        )
        findings.append((audit.issues, tuple(audit.check_counts)))
        assert not audit.passed
        assert audit.issues == ("nonmanifold_vertices",)
        assert dict(audit.check_counts)["nonmanifold_vertices"] == 2
    assert findings[0] == findings[1]


@pytest.mark.parametrize("offset", (0, 1 << 33))
@pytest.mark.parametrize("reverse", (False, True))
def test_welded_star_findings_preserve_vertex_and_cell_numbering(
    offset: int, reverse: bool
) -> None:
    points = np.asarray(((0, 0), (1, 0), (1, 1), (-1, 0), (-1, -1)), dtype=np.float64)
    cells = np.asarray(((0, 1, 2), (0, 3, 4)), dtype=np.int32)
    order = np.arange(points.shape[0] - 1, -1, -1) if reverse else np.arange(len(points))
    inverse = np.argsort(order)
    if reverse:
        cells = cells[::-1]
    mesh = phx.discretization.CellMesh(
        points[order],
        (phx.discretization.CellBlock("cells", "triangle", inverse[cells]),),
        vertex_global_ids=np.arange(len(points), dtype=np.int64)[order] + offset,
    )
    report = phx.meshing.audit_cell_mesh(
        mesh, phx.discretization.CellGeometrySpec.affine(mesh)
    )
    assert report.issues == ("nonmanifold_vertices",)
    assert dict(report.check_counts)["nonmanifold_vertices"] == 1


def test_welded_audit_reports_disconnected_edge_and_vertex_stars() -> None:
    points = np.asarray(
        ((0, 0, 0), (0, 0, 1), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)),
        dtype=np.float64,
    )
    mesh = phx.discretization.CellMesh(
        points,
        (
            phx.discretization.CellBlock(
                "cells",
                "tetrahedron",
                np.asarray(((0, 1, 2, 3), (0, 1, 4, 5)), dtype=np.int32),
            ),
        ),
    )
    audit = phx.meshing.audit_cell_mesh(
        mesh, phx.discretization.CellGeometrySpec.affine(mesh)
    )
    assert audit.issues == ("nonmanifold_edges", "nonmanifold_vertices")
    assert dict(audit.check_counts)["nonmanifold_edges"] == 1
    assert dict(audit.check_counts)["nonmanifold_vertices"] == 2
    assert dict(audit.check_counts)["self_intersection"] == 0


@pytest.mark.parametrize(
    ("second", "expected"),
    (
        (((0.5, 0.5, -1), (0.5, 0.5, 1), (1.5, 0.5, 0)), 1),
        (((1, 0, 0), (1, -1, 1), (1, -1, -1)), 1),
        (((1, -(2.0**-40), 0), (1, -1 - 2.0**-40, 1), (1, -1 - 2.0**-40, -1)), 0),
        (((0.5, 0.5, 0), (2.5, 0.5, 0), (0.5, 2.5, 0)), 1),
        (((3, 0, 0), (4, 0, 0), (3, 1, 0)), 0),
    ),
    ids=("crossing", "touching", "touch-perturbed", "coplanar-overlap", "separated"),
)
def test_welded_audit_triangle_contact_is_batch_independent(
    second: tuple[tuple[float, float, float], ...], expected: int
) -> None:
    first = ((0, 0, 0), (2, 0, 0), (0, 2, 0))
    remote = ((10, 0, 0), (12, 0, 0), (10, 2, 0))
    reports = []
    for vertices, cells in (
        ((*first, *second), ((0, 1, 2), (3, 4, 5))),
        ((*first, *second, *remote), ((0, 1, 2), (3, 4, 5), (6, 7, 8))),
    ):
        mesh = phx.discretization.CellMesh(
            np.asarray(vertices, dtype=np.float64),
            (
                phx.discretization.CellBlock(
                    "cells", "triangle", np.asarray(cells, dtype=np.int32)
                ),
            ),
        )
        audit = phx.meshing.audit_cell_mesh(
            mesh, phx.discretization.CellGeometrySpec.affine(mesh)
        )
        assert audit.issues == (("self_intersection",) if expected else ())
        assert dict(audit.check_counts)["self_intersection"] == expected
        reports.append(tuple(audit.check_counts))
    assert reports[0] == reports[1]


@pytest.mark.parametrize(
    ("second", "expected"),
    (
        (((0, 0, 0), (-2, 0, 1), (0, -2, 1)), 0),
        (((0, 0, 0), (1, 1, -1), (1, 1, 1)), 1),
        (((0, 0, 0), (2, 0, 0), (0, -2, 0)), 0),
        (((0, 0, 0), (2, 0, 0), (0, 0, 2)), 0),
        (((0, 0, 0), (2, 0, 0), (0.5, 0.5, 0)), 1),
    ),
    ids=("vertex", "vertex-crossing", "edge", "edge-angled", "edge-folded"),
)
def test_welded_audit_shared_feature_contacts(
    second: tuple[tuple[float, float, float], ...], expected: int
) -> None:
    first = ((0, 0, 0), (2, 0, 0), (0, 2, 0))
    mesh = phx.discretization.CellMesh(
        np.asarray((*first, *second), dtype=np.float64),
        (
            phx.discretization.CellBlock(
                "cells", "triangle", np.asarray(((0, 1, 2), (3, 4, 5)), dtype=np.int32)
            ),
        ),
    )
    report = phx.meshing.audit_cell_mesh(
        mesh, phx.discretization.CellGeometrySpec.affine(mesh)
    )
    assert dict(report.check_counts)["self_intersection"] == expected


@pytest.mark.parametrize("power", (30, 52))
@pytest.mark.parametrize("shift", (1, 10))
def test_welded_audit_uses_nondegenerate_exact_projection(power: int, shift: int) -> None:
    n = 1 << power
    first = ((0, 0, 0), (n, n - 1, n - 1), (n - 1, n - 2, n - 2))
    second = tuple((x + shift, y, z) for x, y, z in first)

    def side(point: tuple[int, int, int]) -> Fraction:
        return Fraction(n - 1) * point[2] - Fraction(n - 2) * point[0]

    # In the exact x-z projection the second triangle is strictly across an
    # edge of the first, even though the floating cross product cancels.
    assert side(first[1]) > 0
    assert all(side(point) < 0 for point in second)
    mesh = phx.discretization.CellMesh(
        np.asarray((*first, *second), dtype=np.float64),
        (
            phx.discretization.CellBlock(
                "cells", "triangle", np.asarray(((0, 1, 2), (3, 4, 5)), dtype=np.int32)
            ),
        ),
    )
    report = phx.meshing.audit_cell_mesh(
        mesh,
        phx.discretization.CellGeometrySpec.affine(mesh),
        policy=phx.meshing.CellMeshAuditPolicy(coincident_vertex_tolerance=0.0),
    )
    assert dict(report.check_counts)["self_intersection"] == 0


def test_welded_host_contact_uses_exact_projection_with_meshcore_present() -> None:
    from phydrax.meshing._audit_topology import _triangle_pairs_intersect

    n = 1 << 52
    first = ((0, 0, 0), (n, n - 1, n - 1), (n - 1, n - 2, n - 2))
    second = tuple((x + 1, y, z) for x, y, z in first)
    # Exact x-z orientation separates the triangles across the first edge.
    assert Fraction(n - 1) ** 2 - Fraction(n) * (n - 2) == 1
    assert all(Fraction(n - 1) * z - Fraction(n - 2) * x < 0 for x, _, z in second)
    points = np.asarray((*first, *second), dtype=np.float64)
    hit, certain = _triangle_pairs_intersect(
        points,
        np.asarray(((0, 1, 2),), dtype=np.int64),
        np.asarray(((3, 4, 5),), dtype=np.int64),
    )
    np.testing.assert_array_equal(hit, (False,))
    np.testing.assert_array_equal(certain, (True,))


def test_welded_audit_keeps_degenerate_contact_among_ordinary_cells() -> None:
    # The degenerate triangle is [0,2] on the x axis. The other triangle's
    # exact y=0 section is [1/2,3/2], so their closed intersection is nonempty.
    # The third triangle lies at x>=3/2 and y>=3/4, while the second has
    # x<=9/8 there, although their axis-aligned boxes overlap.
    lower = (Fraction(0) + Fraction(1)) / 2
    upper = (Fraction(2) + Fraction(1)) / 2
    assert lower < Fraction(1) < upper
    assert Fraction(2) - (Fraction(3, 4) + 1) / 2 < Fraction(3, 2)
    points = np.asarray(
        (
            (0, 0, 0),
            (1, 0, 0),
            (2, 0, 0),
            (0, -1, 0),
            (2, -1, 0),
            (1, 1, 0),
            (1.5, 0.75, 0),
            (2, 0.75, 0),
            (2, 1, 0),
        ),
        dtype=np.float64,
    )
    cells = np.asarray(((0, 1, 2), (3, 4, 5), (6, 7, 8)), dtype=np.int32)
    mesh = phx.discretization.CellMesh(
        points, (phx.discretization.CellBlock("cells", "triangle", cells),)
    )
    report = phx.meshing.audit_cell_mesh(
        mesh, phx.discretization.CellGeometrySpec.affine(mesh)
    )
    assert dict(report.check_counts)["self_intersection"] == 1


def test_welded_contact_batch_retains_pair_order() -> None:
    from phydrax._meshcore import meshcore_available
    from phydrax.meshing._audit_topology import (
        _native_triangle_pairs_intersect,
        _triangle_pairs_intersect,
    )

    # The geometries are a transverse crossing, a separated coplanar pair,
    # and a point in the first triangle's interior; queries reorder them.
    first = ((0, 0, 0), (2, 0, 0), (0, 2, 0))
    second = (
        ((1, -1, -1), (1, -1, 1), (1, 2, 0)),
        ((1.25, 1.25, 0), (2, 1.25, 0), (1.25, 2, 0)),
        ((0.5, 0.5, 0), (0.5, 0.5, 1), (1, 0.5, 1)),
    )
    # (1,0,0) is the second triangle's exact centroid and lies on the first.
    assert (Fraction(-1) + Fraction(-1) + Fraction(2)) / 3 == 0
    assert Fraction(1) + Fraction(0) <= 2
    assert Fraction(5, 4) + Fraction(5, 4) > 2
    assert Fraction(1, 2) + Fraction(1, 2) < 2
    points = np.asarray(
        tuple(p for triangle in second for p in (*first, *triangle)), dtype=np.float64
    )
    rows = np.asarray(((12, 13, 14), (0, 1, 2), (6, 7, 8)), dtype=np.int64)
    other = rows + 3
    classify = (
        _native_triangle_pairs_intersect
        if meshcore_available()
        else _triangle_pairs_intersect
    )
    hit, certain = classify(points, rows, other)
    np.testing.assert_array_equal(hit, (True, True, False))
    np.testing.assert_array_equal(certain, (True, True, True))


def test_audit_accepts_nonconvex_notched_polygon_without_self_intersection() -> None:
    # Notched square: the vertex-zero fan folds over itself, the cell does not.
    points = np.asarray(((0.0, 0.0), (3.0, 0.0), (3.0, 3.0), (1.5, 1.0), (0.0, 3.0)))
    mesh = phx.discretization.CellMesh(
        points,
        (
            phx.discretization.CellBlock(
                "cells", "polygon", np.arange(5, dtype=np.int32)[None, :]
            ),
        ),
    )
    audit = phx.meshing.audit_cell_mesh(
        mesh, phx.discretization.CellGeometrySpec.affine(mesh)
    )

    assert audit.passed
    assert dict(audit.check_counts)["self_intersection"] == 0


@pytest.mark.parametrize(
    "bad_set",
    (False, True),
    ids=("unknown-entity-id", "stale-entity-set-id"),
)
def test_certify_cell_mesh_rejects_invalid_or_stale_association(bad_set: bool) -> None:
    mesh = _mesh("triangle")
    association = _association(
        mesh,
        [0] if bad_set else [999],
        entity_set_id="stale-entity-set" if bad_set else None,
    )
    assert association.complete
    with pytest.raises(phx.meshing.MeshingFailure, match="association_"):
        phx.meshing.certify_cell_mesh(
            mesh,
            phx.SpatialCoordinateContract.si(),
            associations=(association,),
        )


def test_certify_cell_mesh_enforces_complete_association_policy() -> None:
    mesh = phx.meshing.canonicalize_cell_mesh(_two_cells())
    first = _association(mesh, [10], residual=100.0)
    second = _association(mesh, [20], residual=100.0)
    contract = phx.SpatialCoordinateContract.si()
    phx.meshing.certify_cell_mesh(mesh, contract, associations=(first,))
    policy = phx.meshing.CellMeshAuditPolicy(require_complete_association=True)
    with pytest.raises(
        phx.meshing.MeshingFailure, match="incomplete_geometry_association"
    ):
        phx.meshing.certify_cell_mesh(
            mesh, contract, associations=(first,), audit_policy=policy
        )
    result = phx.meshing.certify_cell_mesh(
        mesh,
        contract,
        associations=(first, second),
        audit_policy=policy,
    )
    assert result.audit.passed


def test_certify_cell_mesh_rejects_conflicting_geometry_associations() -> None:
    mesh = _mesh("triangle")
    first = _association(mesh, [0])
    second = phx.meshing.GeometryAssociation(
        first.association_kind,
        first.source_id,
        first.source_revision,
        first.target_entity_set_id,
        first.target_global_ids,
        ("different-face",),
        # ty: ignore[invalid-argument-type]
        [0.0],
    )
    with pytest.raises(
        phx.meshing.MeshingFailure, match="conflicting_geometry_association"
    ):
        phx.meshing.certify_cell_mesh(
            mesh,
            phx.SpatialCoordinateContract.si(),
            associations=(first, second),
        )


def test_metric_quality_measures_shape_in_metric_space() -> None:
    points = np.asarray(((0.0, 0.0), (10.0, 0.0), (5.0, 0.5 * np.sqrt(3.0))))
    mesh = phx.discretization.CellMesh(
        points,
        (phx.discretization.CellBlock("cells", "triangle", np.asarray(((0, 1, 2),))),),
    )
    scope = phx.meshing.MeshingScope(
        mesh.mesh_id,
        mesh.numeric_version,
        phx.meshing.MeshingEntityKind.MESH,
        0,
        mesh.entity_set(0).entity_set_id,
        np.asarray(mesh.vertex_global_ids),
    )

    def quality(tensor: Any) -> Any:
        metric = phx.meshing.MeshMetricField(
            scope,
            np.broadcast_to(tensor, (3, 2, 2)),
            minimum_size=0.01,
            maximum_size=100.0,
        )
        return phx.meshing.evaluate_cell_quality(mesh, metric=metric)

    euclidean = quality(np.eye(2))
    stretched = quality(np.diag((0.01, 1.0)))

    assert bool(jnp.isnan(phx.meshing.evaluate_cell_quality(mesh).metric_quality[0]))
    assert float(euclidean.metric_quality[0]) == pytest.approx(
        float(euclidean.mean_ratios[0])
    )
    assert float(stretched.mean_ratios[0]) < 0.25
    assert float(stretched.metric_quality[0]) == pytest.approx(1.0)


def test_non_applicable_metric_quality_is_nan_at_every_mesh_size() -> None:
    from phydrax.meshing._quality import CellQualityReportArchiveRecipe

    # Large all-NaN XLA CPU min-reductions return +inf; the summary must not.
    count = 12_000
    offsets = np.arange(count, dtype=np.float64)[:, None] * np.asarray((2.0, 0.0, 0.0))
    reference = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )
    coordinates = (offsets[:, None, :] + reference[None]).reshape((-1, 3))
    mesh = phx.discretization.CellMesh.from_tetrahedra(
        coordinates, np.arange(4 * count, dtype=np.int32).reshape((count, 4))
    )
    evaluation = phx.meshing.evaluate_cell_quality(mesh)
    assert bool(jnp.all(jnp.isnan(evaluation.metric_quality)))
    report = phx.meshing.summarize_cell_quality(mesh, evaluation)
    assert np.isnan(report.minimum_metric_quality)
    assert (
        CellQualityReportArchiveRecipe.from_report(report).minimum_metric_quality is None
    )


def test_finite_volume_quality_measures_skewness_and_non_orthogonality() -> None:
    def evaluate(shift: Any) -> Any:
        points = np.asarray(
            (
                (0.0, 0.0),
                (1.0, 0.0),
                (2.0, 0.0),
                (shift, 1.0),
                (1.0 + shift, 1.0),
                (2.0 + shift, 1.0),
            )
        )
        mesh = phx.discretization.CellMesh(
            points,
            (
                phx.discretization.CellBlock(
                    "cells",
                    "quadrilateral",
                    np.asarray(((0, 1, 4, 3), (1, 2, 5, 4))),
                    global_ids=np.asarray((7, 9)),
                ),
            ),
        )
        return phx.meshing.evaluate_finite_volume_quality(mesh)

    orthogonal = evaluate(0.0)
    sheared = evaluate(0.5)

    assert orthogonal.face_global_ids.shape == (1,)
    assert np.array_equal(orthogonal.owner_cell_global_ids, (7,))
    assert np.array_equal(orthogonal.neighbor_cell_global_ids, (9,))
    assert float(orthogonal.non_orthogonality[0]) == pytest.approx(0.0, abs=1.0e-12)
    assert float(orthogonal.skewness[0]) == pytest.approx(0.0, abs=1.0e-12)
    assert float(sheared.non_orthogonality[0]) == pytest.approx(np.arctan(0.5))
    assert float(sheared.skewness[0]) == pytest.approx(0.0, abs=1.0e-12)


def _association(
    mesh: Any, ids: Any, *, entity_set_id: Any = None, residual: Any = 0.0
) -> Any:
    return phx.meshing.GeometryAssociation(
        phx.meshing.GeometryAssociationKind.SURFACE,
        "source",
        "revision",
        mesh.entity_set(mesh.topological_dimension).entity_set_id
        if entity_set_id is None
        else entity_set_id,
        np.asarray(ids),
        tuple("source-face" for _ in ids),
        np.full(len(ids), residual),
    )


def test_association_audit_is_independent_of_row_partition() -> None:
    mesh = phx.meshing.canonicalize_cell_mesh(_two_cells())
    contract = phx.SpatialCoordinateContract.si()
    combined = phx.meshing.certify_cell_mesh(
        mesh, contract, associations=(_association(mesh, [10, 20]),)
    )
    separate = phx.meshing.certify_cell_mesh(
        mesh,
        contract,
        associations=(_association(mesh, [10]), _association(mesh, [20])),
    )
    assert combined.audit.passed and separate.audit.passed
    assert combined.audit.issues == separate.audit.issues


def test_edge_association_audit_is_independent_of_row_partition() -> None:
    mesh = phx.meshing.canonicalize_cell_mesh(_two_cells())
    geometry = phx.discretization.CellGeometrySpec.affine(mesh)
    edges = mesh.entity_set(1)
    identifiers = np.asarray(edges.entity_ids, dtype=np.int64).tolist()
    combined = phx.meshing.audit_cell_mesh(
        mesh,
        geometry,
        associations=(
            _association(mesh, identifiers, entity_set_id=edges.entity_set_id),
        ),
    )
    separate = phx.meshing.audit_cell_mesh(
        mesh,
        geometry,
        associations=tuple(
            _association(mesh, [identifier], entity_set_id=edges.entity_set_id)
            for identifier in identifiers
        ),
    )
    assert combined.passed == separate.passed
    assert combined.issues == separate.issues


def test_adjacent_zone_patch_is_audited_against_exact_face_incidence() -> None:
    mesh = phx.meshing.canonicalize_cell_mesh(
        phx.discretization.CellMesh(
            np.asarray(
                (
                    (0.0, 0.0, 0.0),
                    (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0),
                    (0.0, 0.0, -1.0),
                )
            ),
            (
                phx.discretization.CellBlock(
                    "cells",
                    "tetrahedron",
                    np.asarray(((0, 1, 2, 3), (0, 2, 1, 4))),
                    global_ids=np.asarray((10, 20)),
                ),
            ),
        )
    )

    def scope(dimension: Any, identifiers: Any) -> Any:
        entities = mesh.entity_set(dimension)
        return phx.meshing.MeshingScope(
            mesh.mesh_id,
            mesh.numeric_version,
            phx.meshing.MeshingEntityKind.MESH,
            dimension,
            entities.entity_set_id,
            np.asarray(identifiers),
        )

    fluid = phx.meshing.MeshZone(
        "fluid",
        phx.meshing.MeshZoneRole.REGION,
        scope(3, (10,)),
        material_id="water",
        region_role=phx.meshing.RegionRole.FLUID,
    )
    solid = phx.meshing.MeshZone(
        "solid",
        phx.meshing.MeshZoneRole.REGION,
        scope(3, (20,)),
        material_id="steel",
        region_role=phx.meshing.RegionRole.SOLID,
    )
    face_ids = np.asarray(mesh.entity_set(2).entity_ids)
    # ty: ignore[missing-union-attribute]
    internal = face_ids[~np.asarray(mesh.connectivity.boundary_faces)]
    # ty: ignore[missing-union-attribute]
    exterior = face_ids[np.asarray(mesh.connectivity.boundary_faces)]
    interface = phx.meshing.MeshPatch(
        "fluid-solid",
        scope(2, internal),
        adjacent_zone_ids=(solid.zone_id, fluid.zone_id),
    )
    result = phx.meshing.certify_cell_mesh(
        mesh,
        phx.SpatialCoordinateContract.si(),
        patches=(interface,),
        zones=(fluid, solid),
    )
    assert result.audit.passed

    wrong = phx.meshing.MeshPatch(
        "fluid-solid",
        scope(2, exterior[:1]),
        adjacent_zone_ids=(fluid.zone_id, solid.zone_id),
    )
    with pytest.raises(phx.meshing.MeshingFailure, match="patch_zone_adjacency"):
        phx.meshing.certify_cell_mesh(
            mesh,
            phx.SpatialCoordinateContract.si(),
            patches=(wrong,),
            zones=(fluid, solid),
        )


def _label(mesh: Any, ids: Any, *, source_id: Any = None) -> Any:
    entities = mesh.entity_set(mesh.topological_dimension)
    return phx.meshing.MeshLabel(
        "selection",
        phx.meshing.MeshingScope(
            mesh.mesh_id if source_id is None else source_id,
            mesh.numeric_version,
            phx.meshing.MeshingEntityKind.MESH,
            mesh.topological_dimension,
            entities.entity_set_id,
            np.asarray(ids),
        ),
    )


def test_audit_rejects_mismatched_quality_binding() -> None:
    mesh = _mesh("triangle")
    quality = phx.meshing.evaluate_cell_quality(mesh, 2.0 * mesh.coordinates)
    audit = phx.meshing.audit_cell_mesh(
        mesh,
        phx.discretization.CellGeometrySpec.affine(mesh),
        quality,
    )
    assert not audit.passed
    assert "quality_binding" in audit.issues


def test_audit_rejects_mismatched_geometry_corner_binding() -> None:
    mesh = phx.meshing.canonicalize_cell_mesh(_two_cells())
    geometry = phx.discretization.CellGeometrySpec(
        {"cells": phx.discretization.fem.lagrange_element("triangle", 1)},
        {"cells": np.asarray(mesh.blocks[0].vertices)[::-1]},
        mesh.coordinates,
    )
    audit = phx.meshing.audit_cell_mesh(
        mesh, geometry, phx.meshing.evaluate_cell_quality(mesh)
    )
    assert not audit.passed
    assert "geometry_corner_binding" in audit.issues


def test_cell_meshing_result_rejects_altered_geometry_values() -> None:
    result = phx.meshing.certify_cell_mesh(
        _mesh("triangle"), phx.SpatialCoordinateContract.si()
    )
    geometry = phx.discretization.CellGeometrySpec(
        dict(zip(result.geometry.block_names, result.geometry.elements, strict=True)),
        dict(
            zip(result.geometry.block_names, result.geometry.geometry_dofs, strict=True)
        ),
        result.geometry.coordinates + 1.0,
    )
    assert geometry.geometry_layout_id == result.geometry.geometry_layout_id
    with pytest.raises(ValueError, match="geometry values"):
        _rebuild_result(result, geometry=geometry)


def test_cell_meshing_result_rejects_unaudited_labels() -> None:
    result = phx.meshing.certify_cell_mesh(
        _mesh("triangle"), phx.SpatialCoordinateContract.si()
    )
    with pytest.raises(ValueError, match="audited evidence"):
        _rebuild_result(result, labels=(_label(result.mesh, [0]),))


def _rebuild_result(result: Any, **changes: Any) -> Any:
    return phx.meshing.CellMeshingResult(
        result.mesh,
        changes.pop("geometry", result.geometry),
        result.coordinate_contract,
        result.audit,
        result.quality,
        result.compliance,
        result.trace,
        result.provider,
        result.runtime,
        result.derivative_mode,
        result.provenance,
        **changes,
    )


@pytest.mark.parametrize("kind", ("tetrahedron", "simplex:3"))
def test_result_boundary_must_cover_the_actual_mesh_faces_and_coordinates(
    kind: str,
) -> None:
    result = phx.meshing.certify_cell_mesh(
        _mesh(kind), phx.SpatialCoordinateContract.si()
    )
    mesh = result.mesh
    connectivity = mesh.connectivity
    if isinstance(connectivity, SimplicialConnectivity):
        faces = np.asarray(connectivity.entities[2])
    else:
        assert isinstance(connectivity, TetrahedralConnectivity)
        faces = np.asarray(connectivity.faces)
    metadata = phx.geometry.surface.SurfaceMetadata(
        source_id="boundary",
        source_revision="r1",
        coordinate_contract=result.coordinate_contract,
        provenance=("qualification",),
    )

    def boundary(points: Any, rows: Any) -> Any:
        return phx.geometry.surface.SurfaceModel.from_triangles(
            points,
            rows,
            metadata,
            vertex_global_ids=mesh.vertex_global_ids,
            repair_orientation=True,
        )

    valid = _rebuild_result(result, boundary=boundary(mesh.coordinates, faces))
    assert valid.boundary.mesh.blocks[0].cell_count == 4
    with pytest.raises(ValueError, match="boundary_coordinates"):
        _rebuild_result(
            result, boundary=boundary(np.asarray(mesh.coordinates) + 1.0, faces)
        )
    with pytest.raises(ValueError, match="boundary_coverage"):
        _rebuild_result(result, boundary=boundary(mesh.coordinates, faces[:-1]))


def test_owned_star_manifold_scope_certifies_declared_complete_stars() -> None:
    from phydrax.meshing._audit import CellMeshManifoldScope

    points = np.asarray(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (-1.0, 0.0), (-1.0, -1.0)))
    mesh = phx.discretization.CellMesh(
        points,
        (
            phx.discretization.CellBlock(
                "cells",
                "triangle",
                np.asarray(((0, 1, 2), (0, 3, 4))),
                global_ids=np.asarray((10, 11)),
            ),
        ),
    )
    geometry = phx.discretization.CellGeometrySpec.affine(mesh)
    unscoped = phx.meshing.audit_cell_mesh(mesh, geometry)
    assert unscoped.issues == ("nonmanifold_vertices",)
    assert unscoped.manifold_scope is None

    # The pinched vertex lies outside this patch's declared owned stars.
    halo = CellMeshManifoldScope("owned-star", np.asarray((1, 2, 3, 4)))
    certified = phx.meshing.audit_cell_mesh(mesh, geometry, manifold_scope=halo)
    assert certified.passed
    assert dict(certified.check_counts)["nonmanifold_vertices"] == 0
    assert certified.manifold_scope is halo
    assert certified.report_id != unscoped.report_id

    # An owned vertex whose resident star is pinched is still refused.
    pinched = CellMeshManifoldScope("owned-star", np.asarray((0,)))
    refused = phx.meshing.audit_cell_mesh(mesh, geometry, manifold_scope=pinched)
    assert refused.issues == ("nonmanifold_vertices",)

    # Non-resident star cells sent by their owners complete the star, also
    # through a vertex that is not resident here.
    completed = CellMeshManifoldScope(
        "owned-star",
        np.asarray((0,)),
        star_cells=(
            ("triangle", np.asarray((20, 21)), np.asarray(((0, 2, 7), (0, 7, 3)))),
        ),
    )
    closed = phx.meshing.audit_cell_mesh(mesh, geometry, manifold_scope=completed)
    assert closed.passed
    assert dict(closed.check_counts)["nonmanifold_vertices"] == 0

    with pytest.raises(ValueError, match="absent from the mesh"):
        phx.meshing.audit_cell_mesh(
            mesh,
            geometry,
            manifold_scope=CellMeshManifoldScope(
                "owned-star",
                np.asarray((0,)),
                star_cells=(("triangle", np.asarray((11,)), np.asarray(((0, 2, 3),))),),
            ),
        )
    with pytest.raises(ValueError, match="absent from the audited mesh"):
        phx.meshing.audit_cell_mesh(
            mesh,
            geometry,
            manifold_scope=CellMeshManifoldScope("owned-star", np.asarray((9,))),
        )


_UNIT_TETRAHEDRON = np.asarray(
    ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
)


def _corner_geometry(mesh: Any, x: float, /) -> Any:
    """P1 geometry whose vertex 1 has first coordinate ``x`` (the mesh keeps 1)."""
    coordinates = np.array(mesh.coordinates, dtype=np.float64)
    coordinates[1, 0] = x
    return phx.discretization.CellGeometrySpec(
        {"volume": phx.discretization.fem.lagrange_element("tetrahedron", 1)},
        {"volume": np.asarray(mesh.blocks[0].vertices)},
        coordinates,
    )


def test_geometry_corner_binding_is_decided_exactly_at_64_eps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from phydrax.discretization.fem._reference import FiniteElementSpec
    from phydrax.geometry._domain_coverage import PiecewiseLinearDomain
    from phydrax.meshing import _audit
    from phydrax.meshing._certification_inputs import MeshCertificationInputs
    from phydrax.meshing._certification_schedule import MeshCertificationSchedule

    mesh = phx.discretization.CellMesh(
        _UNIT_TETRAHEDRON,
        (
            phx.discretization.CellBlock(
                "volume", "tetrahedron", np.asarray(((0, 1, 2, 3),), dtype=np.int32)
            ),
        ),
    )
    # The block coordinate scale is 1, so the certified bound is 64 eps = 2^-46.
    edge = 1.0 - 2.0**-46
    beyond = float(np.nextafter(edge, 0.0))
    assert Fraction(1) - Fraction(edge) == Fraction(1, 2**46)
    assert Fraction(1) - Fraction(beyond) > Fraction(1, 2**46)
    bound, outside = _corner_geometry(mesh, edge), _corner_geometry(mesh, beyond)
    assert _audit._geometry_binding(mesh, bound) == ("vertex_geometry", ())
    assert _audit._geometry_binding(mesh, outside) == (
        "vertex_geometry",
        ("geometry_corner_binding",),
    )

    # The former rule contracted the tabulated basis with the coefficients and
    # compared by float allclose: one ulp of tabulation flipped it at this edge.
    element = phx.discretization.fem.lagrange_element("tetrahedron", 1)
    basis = np.asarray(element.tabulate(jnp.asarray(_UNIT_TETRAHEDRON))[0])
    rows = np.asarray(mesh.blocks[0].vertices)
    controls = np.asarray(bound.coordinates)[rows]
    expected = np.asarray(mesh.coordinates)[rows]
    atol = 64.0 * np.finfo(np.float64).eps
    one_low = np.where(basis == 1.0, np.nextafter(1.0, 0.0), basis)
    assert np.allclose(
        np.einsum("vi,cia->cva", basis, controls), expected, rtol=0.0, atol=atol
    )
    assert not np.allclose(
        np.einsum("vi,cia->cva", one_low, controls), expected, rtol=0.0, atol=atol
    )

    domain = PiecewiseLinearDomain(
        np.asarray(bound.coordinates),
        np.asarray(((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)), dtype=np.int64),
        np.tile(np.asarray((0, -1), dtype=np.int64), (4, 1)),
        ("solid",),
        source_id="corner-binding-source",
    )
    result = phx.meshing.certify_cell_mesh(
        mesh,
        phx.SpatialCoordinateContract.si(),
        geometry=bound,
        certification_inputs=MeshCertificationInputs(
            mesh,
            bound,
            MeshCertificationSchedule("volume_plc"),
            source_id=domain.source_id,
            source_revision=domain.source_revision,
            domain=domain,
            cell_regions=np.zeros(1, dtype=np.int64),
        ),
    )
    assert result.audit.passed
    tabulate = FiniteElementSpec.tabulate

    def one_ulp_low(self: Any, points: Any, *args: Any, **kwargs: Any) -> Any:
        values, *rest = tabulate(self, points, *args, **kwargs)
        return (jnp.where(values == 1.0, np.nextafter(1.0, 0.0), values), *rest)

    # Restore under another platform's tabulation keeps the exact verdict.
    monkeypatch.setattr(FiniteElementSpec, "tabulate", one_ulp_low)
    assert _audit._geometry_binding(mesh, bound) == ("vertex_geometry", ())
    restored = phx.meshing.CellMeshingResult.from_stored_fields(result)
    assert restored.audit.report_id == result.audit.report_id
    assert restored.result_id == result.result_id
