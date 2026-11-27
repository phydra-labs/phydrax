#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Discriminating regression tests for Domain 6 audit items 3.1 through 3.17."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax._physical import SpatialCoordinateContract
from phydrax.discretization import PeriodicCell
from phydrax.discretization._cell_geometry import CellGeometrySpec
from phydrax.discretization._cell_geometry_transition_types import (
    CellGeometryTransition,
    CellGeometryTransitionEvidence,
)
from phydrax.discretization._cell_geometry_validity import certify_cell_geometry_validity
from phydrax.discretization._cell_mesh import CellBlock, CellMesh
from phydrax.discretization._nested_reference_types import (
    NestedReferenceWitnesses,
    ReferenceCellMapWitnesses,
)
from phydrax.geometry._domain_coverage import (
    certify_domain_coverage,
    PiecewiseLinearDomain,
)
from phydrax.geometry._global_embedding import certify_global_embedding
from phydrax.geometry._nested_restriction_embedding import (
    certify_nested_restriction_embedding,
    NESTED_RESTRICTION_ROUTE,
    NestedRestrictionPremise,
)
from phydrax.geometry._triangle_surface_distance import directed_distance_bounds
from phydrax.geometry._volume_material_map import (
    declare_material_reference,
    MaterialReferencePolicy,
    MaterialSourceMapCapability,
    prepare_eulerian_volume_overlap,
    prepare_volume_material_map,
    VolumeMaterialDeformation,
    VolumeMaterialMapError,
)
from phydrax.geometry.analytic._trigonometric_level_set import (
    certify_trigonometric_critical_levels,
    TrigonometricCriticalLevels,
    TrigonometricLevelSeparation,
    TrigonometricLevelSet,
    TrigonometricSingularLevelError,
    TrigonometricTable,
    TrigonometricTerm,
)
from phydrax.geometry.implicit import (
    AdaptiveImplicitCover,
    AdaptiveImplicitSurfacePolicy,
    discover_adaptive_implicit_surface,
    discover_periodic_trigonometric_surface,
    ImplicitVolumeClass,
    ImplicitVolumeQuery,
)
from phydrax.geometry.implicit._adaptive_discovery import (
    _cover_identity,
    _FieldEnclosures,
    _root_on_edges,
)
from phydrax.geometry.implicit._analytic_profile import AnalyticImplicitProfile
from phydrax.geometry.implicit._policy import AdaptiveImplicitBoxIssue
from phydrax.geometry.multiregion_surface import (
    MultiRegionSurfacePreparationError,
    MultiRegionSurfaceSeed,
    MultiRegionSurfaceStatus,
    PreparedMultiRegionSurface,
    validate_multiregion_surface,
)
from phydrax.geometry.reconstruction import (
    _envelope,
    reconstruct_dem_region,
    reconstruct_planar_region,
)
from phydrax.geometry.reconstruction._core import _point_digest
from phydrax.meshing._periodic_implicit_realization import (
    prepare_periodic_implicit_realization,
)
from phydrax.meshing._periodic_implicit_volume import mesh_periodic_trigonometric_region
from tests._support.periodic_simplex_cells import kuhn_cell


# ---------------------------------------------------------------------------
# 3.1: Nested tetrahedral restriction must verify shared parent edges
# ---------------------------------------------------------------------------


def _four_tet_fan() -> tuple[CellMesh, CellGeometrySpec]:
    """Four positively oriented tetrahedra sharing the z-axis edge (0, 1)."""
    coordinates = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (-1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
        ),
        dtype=np.float64,
    )
    # Each row (0, a, b, 1) has det([a, b, e_z]) = +1.
    cells = np.asarray(
        (
            (0, 2, 3, 1),
            (0, 3, 4, 1),
            (0, 4, 5, 1),
            (0, 5, 2, 1),
        ),
        dtype=np.int32,
    )
    block = CellBlock(
        "volume",
        "tetrahedron",
        cells,
        global_ids=np.asarray((10, 11, 12, 13), dtype=np.int64),
    )
    mesh = CellMesh(coordinates, (block,), vertex_global_ids=np.arange(6, dtype=np.int64))
    return mesh, CellGeometrySpec.affine(mesh)


def _opposite_fan_restriction(
    source: CellMesh, /, *, split_both: bool
) -> tuple[CellMesh, CellGeometrySpec, NestedReferenceWitnesses]:
    """Retain opposite parents 10 and 12 (sharing only edge (0, 1)); bisect edge in 10."""
    # Reference unit tetrahedron corners: 0=(0,0,0), 1=(1,0,0), 2=(0,1,0), 3=(0,0,1).
    # In parent (0, a, b, 1), local corners 0 and 3 are source vertices 0 and 1,
    # so the midpoint of edge (0, 1) has reference coordinate (0, 0, 1/2).
    r0 = (Fraction(0), Fraction(0), Fraction(0))
    r1 = (Fraction(1), Fraction(0), Fraction(0))
    r2 = (Fraction(0), Fraction(1), Fraction(0))
    r3 = (Fraction(0), Fraction(0), Fraction(1))
    rm = (Fraction(0), Fraction(0), Fraction(1, 2))
    coords = np.vstack(
        (np.asarray(source.coordinates, dtype=np.float64), np.asarray(((0.0, 0.0, 0.5),)))
    )
    midpoint_vertex = 6
    rows: list[tuple[int, int, int, int]] = [
        (0, 2, 3, midpoint_vertex),
        (midpoint_vertex, 2, 3, 1),
    ]
    coarse_ids: list[int] = [10, 10]
    refs: list[tuple[tuple[Fraction, Fraction, Fraction], ...]] = [
        (r0, r1, r2, rm),
        (rm, r1, r2, r3),
    ]
    if split_both:
        rows.extend(((0, 4, 5, midpoint_vertex), (midpoint_vertex, 4, 5, 1)))
        coarse_ids.extend((12, 12))
        refs.extend(((r0, r1, r2, rm), (rm, r1, r2, r3)))
    else:
        rows.append((0, 4, 5, 1))
        coarse_ids.append(12)
        refs.append((r0, r1, r2, r3))
    fine_ids = np.arange(100, 100 + len(rows), dtype=np.int64)
    block = CellBlock(
        "volume",
        "tetrahedron",
        np.asarray(rows, dtype=np.int32),
        global_ids=fine_ids,
    )
    target = CellMesh(
        coords, (block,), vertex_global_ids=np.arange(coords.shape[0], dtype=np.int64)
    )
    witness = NestedReferenceWitnesses(
        fine_ids,
        np.asarray(coarse_ids, dtype=np.int64),
        np.asarray(
            [[[float(c) for c in corner] for corner in cell] for cell in refs],
            dtype=np.float64,
        ),
        fine_reference_exact_vertices=tuple(refs),
    )
    return target, CellGeometrySpec.affine(target), witness


def test_3_1_nested_restriction_checks_shared_parent_edges_without_shared_facet() -> None:
    source, source_geometry = _four_tet_fan()
    source_validity = certify_cell_geometry_validity(source_geometry, mesh=source)
    source_embedding = certify_global_embedding(source, source_geometry, source_validity)
    assert source_embedding.status == "certified"

    # Non-conforming opposite parents: edge (0, 1) bisected in parent 10 only.
    bad_target, bad_geometry, bad_witness = _opposite_fan_restriction(
        source, split_both=False
    )
    bad_transition = CellGeometryTransition(
        source,
        source_geometry,
        bad_target,
        bad_geometry,
        evidence=CellGeometryTransitionEvidence(
            "nested_restriction", refinement_map_count=len(bad_witness.fine_cell_ids)
        ),
        refinement=bad_witness,
    )
    bad_premise = NestedRestrictionPremise(
        source, source_geometry, source_embedding, bad_transition
    )
    bad_validity = certify_cell_geometry_validity(bad_geometry, mesh=bad_target)
    assert (
        certify_nested_restriction_embedding(
            bad_target, bad_geometry, bad_validity, bad_premise
        )
        is None
    )
    direct_verdict = certify_global_embedding(bad_target, bad_geometry, bad_validity)
    shortcut_verdict = certify_global_embedding(
        bad_target, bad_geometry, bad_validity, nested_restriction=bad_premise
    )
    assert direct_verdict.status != "certified"
    assert shortcut_verdict.status == direct_verdict.status

    # Positive control: bisect edge (0, 1) identically in both opposite parents.
    good_target, good_geometry, good_witness = _opposite_fan_restriction(
        source, split_both=True
    )
    good_transition = CellGeometryTransition(
        source,
        source_geometry,
        good_target,
        good_geometry,
        evidence=CellGeometryTransitionEvidence(
            "nested_restriction", refinement_map_count=len(good_witness.fine_cell_ids)
        ),
        refinement=good_witness,
    )
    good_premise = NestedRestrictionPremise(
        source, source_geometry, source_embedding, good_transition
    )
    good_validity = certify_cell_geometry_validity(good_geometry, mesh=good_target)
    evidence = certify_nested_restriction_embedding(
        good_target, good_geometry, good_validity, good_premise
    )
    assert evidence is not None
    assert evidence.route == NESTED_RESTRICTION_ROUTE
    good_verdict = certify_global_embedding(
        good_target, good_geometry, good_validity, nested_restriction=good_premise
    )
    assert good_verdict.status == "certified"


# ---------------------------------------------------------------------------
# 3.2: Validate material labels on both sides of nested multiregion shells
# ---------------------------------------------------------------------------


def _outward_tetrahedron_shell(
    center: tuple[float, float, float], scale: float
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    vertices = np.asarray(
        (
            (cx - scale, cy - scale, cz - scale),
            (cx + scale, cy - scale, cz - scale),
            (cx, cy + scale, cz - scale),
            (cx, cy, cz + scale),
        ),
        dtype=np.float64,
    )
    # Outward-oriented faces (positive divergence volume).
    faces = np.asarray(
        ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
        dtype=np.int64,
    )
    return vertices, faces


def _validate_nested_shells(
    inner_right_region: int, *, inner_center: tuple[float, float, float]
) -> tuple[MultiRegionSurfaceStatus, bool, bool]:
    v_outer, f_outer = _outward_tetrahedron_shell((0.0, 0.0, 0.0), 4.0)
    v_inner, f_inner = _outward_tetrahedron_shell(inner_center, 0.5)
    positions = np.vstack((v_outer, v_inner))
    faces = np.vstack((f_outer, f_inner + v_outer.shape[0]))
    # Region table: 0="A" (finite), 1="B" (finite), 2="exterior" (boundary).
    labels = np.vstack(
        (
            np.tile(np.asarray((0, 2), dtype=np.int64), (f_outer.shape[0], 1)),
            np.tile(
                np.asarray((1, inner_right_region), dtype=np.int64),
                (f_inner.shape[0], 1),
            ),
        )
    )
    seed = MultiRegionSurfaceSeed(
        positions,
        faces,
        labels,
        ("A", "B", "exterior"),
        ("finite", "finite", "boundary"),
        source="nested-shells-test",
    )
    plan = seed.capacity_plan(resource_id="nested-shells-test", headroom=1.25)
    topology = seed.topology(plan)
    state = seed.state(topology)
    evidence = validate_multiregion_surface(topology, state)
    if evidence.accepted:
        PreparedMultiRegionSurface(topology, state)
    else:
        with pytest.raises(MultiRegionSurfacePreparationError):
            PreparedMultiRegionSurface(topology, state)
    return evidence.status, evidence.accepted, evidence.label_orientation_consistent


def test_3_2_multiregion_surface_checks_nested_shell_side_labels() -> None:
    # Nested shells both labeled against exterior overlap A and B -> refused.
    status_bad, accepted_bad, consistent_bad = _validate_nested_shells(
        2, inner_center=(0.0, 0.0, 0.0)
    )
    assert status_bad is MultiRegionSurfaceStatus.LABEL_ORIENTATION_INCONSISTENT
    assert not accepted_bad
    assert not consistent_bad

    # Positive control: inner shell labeled B/A inside outer shell A/exterior.
    status_good, accepted_good, consistent_good = _validate_nested_shells(
        0, inner_center=(0.0, 0.0, 0.0)
    )
    assert status_good is MultiRegionSurfaceStatus.ACCEPTED
    assert accepted_good
    assert consistent_good

    # Converse defect: B/A placed outside A/exterior is not surrounded by A -> refused.
    status_outside, accepted_outside, _ = _validate_nested_shells(
        0, inner_center=(20.0, 0.0, 0.0)
    )
    assert status_outside is MultiRegionSurfaceStatus.LABEL_ORIENTATION_INCONSISTENT
    assert not accepted_outside

    # Positive control with coplanar triangulated faces and a shared internal wall
    # at x = 1 separating A=[0,1]^3 and B=[1,2]x[0,1]^2 (coplanar neighbor faces
    # yield parameter == 0 along rays leaving the face centroid and must not reject).
    box_points = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 1.0, 1.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (1.0, 1.0, 1.0),
            (1.0, 0.0, 1.0),
            (2.0, 0.0, 0.0),
            (2.0, 1.0, 0.0),
            (2.0, 1.0, 1.0),
            (2.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    quads = (
        ((0, 3, 2, 1), (0, 2)),
        ((4, 5, 6, 7), (0, 1)),
        ((8, 9, 10, 11), (1, 2)),
        ((0, 1, 5, 4), (0, 2)),
        ((4, 5, 9, 8), (1, 2)),
        ((3, 7, 6, 2), (0, 2)),
        ((7, 11, 10, 6), (1, 2)),
        ((0, 4, 7, 3), (0, 2)),
        ((4, 8, 11, 7), (1, 2)),
        ((1, 2, 6, 5), (0, 2)),
        ((5, 6, 10, 9), (1, 2)),
    )
    box_faces = np.asarray(
        [tri for (a, b, c, d), _ in quads for tri in ((a, b, c), (a, c, d))],
        dtype=np.int64,
    )
    box_labels = np.asarray(
        [label for _, label in quads for _ in range(2)],
        dtype=np.int64,
    )
    partition_seed = MultiRegionSurfaceSeed(
        box_points,
        box_faces,
        box_labels,
        ("A", "B", "exterior"),
        ("finite", "finite", "boundary"),
        source="shared-interface-partition-test",
    )
    partition_plan = partition_seed.capacity_plan(
        resource_id="shared-interface-partition-test", headroom=1.25
    )
    partition_topology = partition_seed.topology(partition_plan)
    partition_state = partition_seed.state(partition_topology)
    partition_evidence = validate_multiregion_surface(partition_topology, partition_state)
    assert partition_evidence.status is MultiRegionSurfaceStatus.ACCEPTED
    assert partition_evidence.accepted
    assert partition_evidence.label_orientation_consistent
    PreparedMultiRegionSurface(partition_topology, partition_state)


# ---------------------------------------------------------------------------
# 3.3 & 3.4: Triangle surface distance lower bound & non-shrinking subdivision
# ---------------------------------------------------------------------------


def test_3_3_triangle_surface_distance_certifies_zero_lower_on_sliver_tetrahedron() -> (
    None
):
    vertices = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 2.0**-28, 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)), dtype=np.int64)
    lower, upper = directed_distance_bounds(vertices[faces], vertices, faces)
    assert lower == 0.0
    assert upper == 0.0

    # Shifted copy preserves a sound positive lower bound <= upper bound.
    shifted = vertices.copy()
    shifted[:, 2] += 0.1
    shifted_lower, shifted_upper = directed_distance_bounds(
        shifted[faces], vertices, faces
    )
    assert 0.0 < shifted_lower <= shifted_upper
    assert shifted_lower <= 0.1 + 1.0e-12


def test_3_4_triangle_surface_distance_stops_on_adjacent_binary64_cube() -> None:
    low = 2.0**50 + 0.25
    high = 2.0**50 + 0.5
    vertices = np.asarray(
        (
            (low, low, low),
            (high, low, low),
            (high, high, low),
            (low, high, low),
            (low, low, high),
            (high, low, high),
            (high, high, high),
            (low, high, high),
        ),
        dtype=np.float64,
    )
    quads = (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    )
    source_faces = np.asarray(
        [triangle for a, b, c, d in quads for triangle in ((a, b, c), (a, c, d))],
        dtype=np.int64,
    )
    target_faces = np.asarray(
        [triangle for a, b, c, d in quads for triangle in ((a, b, d), (b, c, d))],
        dtype=np.int64,
    )
    lower, upper = directed_distance_bounds(
        vertices[target_faces], vertices, source_faces
    )
    assert lower == 0.0
    assert math.isfinite(upper) and upper >= 0.0


# ---------------------------------------------------------------------------
# 3.5: Match material coverage by (region_id, occurrence_path), not raw name
# ---------------------------------------------------------------------------


def _two_tet_repeated_name_fixture() -> tuple[
    CellMesh,
    CellGeometrySpec,
    PiecewiseLinearDomain,
    MaterialSourceMapCapability,
    Any,
]:
    """Two face-adjacent tetrahedra carrying the same region_id with distinct occurrences."""
    vertices = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    )
    # Tet 0: (0, 1, 2, 3) in z >= 0; Tet 1: (0, 2, 1, 4) in z <= 0.
    block = CellBlock(
        "solid",
        "tetrahedron",
        np.asarray(((0, 1, 2, 3), (0, 2, 1, 4)), dtype=np.int32),
        global_ids=np.asarray((0, 1), dtype=np.int64),
    )
    mesh = CellMesh(vertices, (block,), vertex_global_ids=np.arange(5, dtype=np.int64))
    geometry = CellGeometrySpec.affine(mesh)
    facets = np.asarray(
        (
            # Shared interface between region 0 (above) and region 1 (below):
            # normal (1-0)x(2-0) = +z points into region 0 -> left=1, right=0.
            (0, 1, 2),
            # Outer boundary of region 0 (outward normals):
            (0, 1, 3),
            (1, 2, 3),
            (2, 0, 3),
            # Outer boundary of region 1 (outward normals):
            (0, 4, 1),
            (1, 4, 2),
            (2, 4, 0),
        ),
        dtype=np.int64,
    )
    facet_regions = np.asarray(
        ((1, 0), (0, -1), (0, -1), (0, -1), (1, -1), (1, -1), (1, -1)),
        dtype=np.int64,
    )
    domain = PiecewiseLinearDomain(
        vertices,
        facets,
        facet_regions,
        ("material", "material"),
        source_id="repeated-name-solid",
        region_occurrence_paths=(("occurrence-a",), ("occurrence-b",)),
    )
    validity = certify_cell_geometry_validity(geometry, mesh=mesh)
    embedding = certify_global_embedding(mesh, geometry, validity)
    assert embedding.status == "certified"
    coverage = certify_domain_coverage(
        mesh,
        geometry,
        domain,
        np.asarray((0, 1), dtype=np.int64),
        embedding=embedding,
    )
    assert coverage.status == "certified"
    source_map = MaterialSourceMapCapability(
        domain.source_id,
        domain.source_revision,
        domain.domain_id,
        ("cell-a", "cell-b"),
        ("material", "material"),
        occurrence_paths=(("occurrence-a",), ("occurrence-b",)),
    )
    return mesh, geometry, domain, source_map, coverage


def test_3_5_material_map_matches_repeated_region_names_by_occurrence_path() -> None:
    mesh, geometry, _, source_map, coverage = _two_tet_repeated_name_fixture()
    entities = ("cell-a", "cell-b")
    regions = ("material", "material")
    paths = (("occurrence-a",), ("occurrence-b",))
    swapped_entities = ("cell-b", "cell-a")
    swapped_paths = (("occurrence-b",), ("occurrence-a",))

    # 1. MaterialReferenceDeclaration succeeds with matching occurrences and rejects swapped ones.
    reference = declare_material_reference(
        mesh,
        geometry,
        source_map,
        entities,
        regions,
        coverage,
        frame_id="reference-frame",
        policy=MaterialReferencePolicy.ACCEPTED_CONFIGURATION,
        occurrence_paths=paths,
    )
    assert reference.occurrence_paths == paths
    with pytest.raises(VolumeMaterialMapError, match="differ from certified"):
        declare_material_reference(
            mesh,
            geometry,
            source_map,
            swapped_entities,
            regions,
            coverage,
            frame_id="reference-frame",
            policy=MaterialReferencePolicy.ACCEPTED_CONFIGURATION,
            occurrence_paths=swapped_paths,
        )

    # 2. Fixed-domain EulerianVolumeOverlapMap succeeds and rejects swapped paths.
    overlap = prepare_eulerian_volume_overlap(
        mesh,
        geometry,
        mesh,
        geometry,
        source_map,
        entities,
        entities,
        regions,
        regions,
        source_coverage=coverage,
        target_coverage=coverage,
        source_occurrence_paths=paths,
        target_occurrence_paths=paths,
    )
    assert overlap.source_occurrence_paths == paths
    with pytest.raises(VolumeMaterialMapError, match="differ from certified"):
        prepare_eulerian_volume_overlap(
            mesh,
            geometry,
            mesh,
            geometry,
            source_map,
            swapped_entities,
            entities,
            regions,
            regions,
            source_coverage=coverage,
            target_coverage=coverage,
            source_occurrence_paths=swapped_paths,
            target_occurrence_paths=paths,
        )

    # 3. Moving-material VolumeMaterialMap compares (region_id, occurrence_path), not name alone.
    identity_maps: dict[str, ReferenceCellMapWitnesses] = dict(
        reference.identity_reference_maps
    )
    deformation = VolumeMaterialDeformation(
        reference,
        mesh,
        geometry,
        mesh,
        geometry,
        source_reference_maps=identity_maps,
        target_reference_maps=identity_maps,
        source_coverage=coverage,
        target_coverage=coverage,
        source_frame_id="reference-frame",
        target_frame_id="reference-frame",
    )
    material_map = prepare_volume_material_map(
        mesh,
        geometry,
        mesh,
        geometry,
        deformation,
        entities,
        entities,
        regions,
        regions,
        source_coverage=coverage,
        target_coverage=coverage,
        source_occurrence_paths=paths,
        target_occurrence_paths=paths,
    )
    assert material_map.source_occurrence_paths == paths
    with pytest.raises(VolumeMaterialMapError, match="occurrence"):
        prepare_volume_material_map(
            mesh,
            geometry,
            mesh,
            geometry,
            deformation,
            swapped_entities,
            swapped_entities,
            regions,
            regions,
            source_coverage=coverage,
            target_coverage=coverage,
            source_occurrence_paths=swapped_paths,
            target_occurrence_paths=swapped_paths,
        )


# ---------------------------------------------------------------------------
# 3.6: Authenticate live envelope production, not just content hashes
# ---------------------------------------------------------------------------


def test_3_6_envelope_reproduces_rejects_caller_forged_digest_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vertices = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.0, 1.0, 0.0),
            (0.0, 1.0, 0.0),
        ),
        dtype=np.float64,
    )
    triangles = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int64)
    controls = (0.20, 0.05, 0.05)
    result, genuine = _envelope.produce_envelope(
        vertices, triangles, controls, "remeshed"
    )

    runs: list[int] = []
    kernel = _envelope.surface_envelope

    def counted(*args: Any, **kwargs: Any) -> Any:
        runs.append(1)
        return kernel(*args, **kwargs)

    monkeypatch.setattr(_envelope, "surface_envelope", counted)

    # Producer-issued record skips replay.
    assert _envelope.envelope_reproduces(
        vertices,
        triangles,
        controls,
        "remeshed",
        result.bounds,
        result.surface_vertices,
        result.surface_triangles,
        genuine,
    )
    assert runs == []

    # Freshly constructed digest-consistent record with genuine output must replay.
    copied = _envelope.SurfaceEnvelopeReproduction(
        input_id=genuine.input_id,
        output_id=genuine.output_id,
        carrier_id=genuine.carrier_id,
    )
    assert _envelope.envelope_reproduces(
        vertices,
        triangles,
        controls,
        "remeshed",
        result.bounds,
        result.surface_vertices,
        result.surface_triangles,
        copied,
    )
    assert runs == [1]

    # Forged record binding tampered distance bounds must replay and return False.
    fake_bounds = np.zeros_like(result.bounds)
    forged = _envelope.SurfaceEnvelopeReproduction(
        input_id=genuine.input_id,
        output_id=_envelope._output_id(
            fake_bounds, result.surface_vertices, result.surface_triangles
        ),
        carrier_id=genuine.carrier_id,
    )
    assert not _envelope.envelope_reproduces(
        vertices,
        triangles,
        controls,
        "remeshed",
        fake_bounds,
        result.surface_vertices,
        result.surface_triangles,
        forged,
    )
    assert runs == [1, 1]


# ---------------------------------------------------------------------------
# 3.7: Certify root distance from represented midpoint, not ideal midpoint
# ---------------------------------------------------------------------------


def test_3_7_root_on_edges_bounds_error_from_represented_point() -> None:
    base = 2.0
    step = math.ulp(base)
    endpoints = np.asarray(
        (((base, 0.0, 0.0), (base + step, 0.0, 0.0)),), dtype=np.float64
    )
    signs = np.asarray(((-1, 1),), dtype=np.int8)

    class _StubBounds:
        def point_values(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            values = np.asarray(points, dtype=np.float64)[:, 0] - (base + 0.75 * step)
            return values, values

    # Tolerance between 0.5*u and 0.75*u cannot accept midpoint==base with actual error 0.75*u.
    refused = _root_on_edges(
        _StubBounds(),  # ty: ignore[invalid-argument-type]
        endpoints,
        signs,
        0.6 * step,
    )[0]
    point, error, issue = refused[0], refused[1], refused[2]
    assert point[0] == base
    assert issue == int(AdaptiveImplicitBoxIssue.REPRESENTABILITY)
    assert error >= step

    # Tolerance above full step accepts the endpoint with an honest bound >= step.
    accepted = _root_on_edges(
        _StubBounds(),  # ty: ignore[invalid-argument-type]
        endpoints,
        signs,
        2.0 * step,
    )[0]
    assert accepted[2] == 0
    assert accepted[1] >= step


# ---------------------------------------------------------------------------
# 3.8: Enclose Lipschitz boxes about actual rounded evaluation center
# ---------------------------------------------------------------------------


def test_3_8_lipschitz_box_enclosure_uses_evaluated_center_displacement() -> None:
    base = float(2**52)
    sphere = phx.geometry.Sphere((base + 1.0, 0.0, 0.0), 0.25).compile()
    bounds = _FieldEnclosures(sphere, "lipschitz")
    domain = np.asarray(
        ((base - 2.0, -2.0, -2.0), (base + 3.0, 2.0, 2.0)), dtype=np.float64
    )
    query = ImplicitVolumeQuery(sphere, bounds, domain, "shifted-sphere", True, "q-3-8")
    low = np.asarray(((base, 0.0, 0.0),), dtype=np.float64)
    high = np.asarray(((base + 1.0, 0.0, 0.0),), dtype=np.float64)

    result = query.classify_boxes(low, high)
    # Upper endpoint (base + 1, 0, 0) is the sphere center where f = -0.25.
    assert result.value_lower[0] <= -0.25
    assert int(result.classes[0]) == int(ImplicitVolumeClass.UNKNOWN)


# ---------------------------------------------------------------------------
# 3.9: Separate exact signed-distance semantics from binary64 evaluation error
# ---------------------------------------------------------------------------


def test_3_9_exact_sdf_certificate_and_lipschitz_point_query_enclose_sqrt2_error() -> (
    None
):
    radius = math.sqrt(2.0)
    assert Fraction(radius) ** 2 > 2
    sphere = phx.geometry.Sphere((0.0, 0.0, 0.0), radius).compile()
    assert sphere.field_certificate.evaluation_error is not None
    assert sphere.field_certificate.evaluation_error > 0.0

    bounds = _FieldEnclosures(sphere, "lipschitz")
    point = np.asarray(((1.0, 1.0, 0.0),), dtype=np.float64)
    lower, upper = bounds.point_values(point)
    # Exact field at (1, 1, 0) is sqrt(2) - round(sqrt(2)) ~= -9.667e-17.
    true_value = -9.667293313452913e-17
    assert lower[0] <= true_value <= upper[0]

    # Also verify scale independence at large coordinates where fixed eps would fail.
    scale = 1.0e8
    large_radius = float(math.sqrt(2.0) * scale)
    large_sphere = phx.geometry.Sphere((0.0, 0.0, 0.0), large_radius).compile()
    large_bounds = _FieldEnclosures(large_sphere, "lipschitz")
    large_point = np.asarray(((scale, scale, 0.0),), dtype=np.float64)
    large_lower, large_upper = large_bounds.point_values(large_point)
    # Compute exact sign of 2*scale^2 - large_radius^2 in Fraction.
    diff_sq = 2 * Fraction(scale) ** 2 - Fraction(large_radius) ** 2
    exact_approx = float(diff_sq / (2 * Fraction(large_radius)))
    assert large_lower[0] <= exact_approx <= large_upper[0]


# ---------------------------------------------------------------------------
# 3.10: Include Cartesian lift rounding in periodic vertex fidelity
# ---------------------------------------------------------------------------


def test_3_10_periodic_vertex_root_distance_bounds_cartesian_lift_rounding() -> None:
    table = TrigonometricTable(
        (TrigonometricTerm(1, (("cos", 1), ("cos", 0), ("cos", 0))),)
    )
    origin_x = float(2**35)
    cell = PeriodicCell(
        np.eye(3, dtype=np.float64),
        origin=np.asarray((origin_x, 0.0, 0.0), dtype=np.float64),
    )
    source = TrigonometricLevelSet(table, cell, level=0.5, region="network")
    surface = discover_periodic_trigonometric_surface(
        source,
        policy=AdaptiveImplicitSurfacePolicy(
            relative_cell_diameter=0.25, root_tolerance=1.0e-8
        ),
        source_id="shifted-origin-cosine",
    )
    assert surface.resolved and surface.mesh is not None

    def max_true_plane_distance(coords: np.ndarray) -> float:
        worst = Fraction(0)
        for x_val in coords[:, 0].tolist():
            frac = Fraction(float(x_val)) - Fraction(origin_x)
            u_mod = frac - math.floor(frac)
            dist = min(abs(u_mod - Fraction(1, 6)), abs(u_mod - Fraction(5, 6)))
            if dist > worst:
                worst = dist
        return float(worst)

    surface_coords = np.asarray(surface.mesh.coordinates, dtype=np.float64)
    true_surface_error = max_true_plane_distance(surface_coords)
    assert true_surface_error >= float(Fraction(1, 3) * Fraction(1, 2**17))
    metrics = surface.lattice_metrics()
    assert metrics.vertex_root_distance >= true_surface_error

    # Also verify PeriodicImplicitVolume.vertex_root_distance on a 3D TPMS cell
    # with the same shifted x-origin (both representative and translated lifts).
    tpms_source = TrigonometricLevelSet(
        TrigonometricTable.family("schwarz_p"), cell, level=0.0, region="network"
    )
    tpms_surface = discover_periodic_trigonometric_surface(
        tpms_source,
        policy=AdaptiveImplicitSurfacePolicy(
            relative_cell_diameter=0.25, root_tolerance=1.0e-8
        ),
        source_id="shifted-origin-schwarz-p",
    )
    assert tpms_surface.resolved
    tpms_metrics = tpms_surface.lattice_metrics()
    assert tpms_metrics.vertex_root_distance > tpms_surface.root_error * 10.0

    volume = mesh_periodic_trigonometric_region(tpms_surface)
    assert volume.lift_error > volume.root_error
    assert volume.vertex_root_distance >= volume.root_error + volume.lift_error


# ---------------------------------------------------------------------------
# 3.11 & 3.12: Critical-level authentication and unresolved vs certified errors
# ---------------------------------------------------------------------------


def test_3_11_partial_caller_constructed_critical_levels_are_refused() -> None:
    table = TrigonometricTable(
        (
            TrigonometricTerm(3, (("cos", 1), ("cos", 0), ("cos", 0))),
            TrigonometricTerm(4, (("sin", 1), ("cos", 0), ("cos", 0))),
        )
    )
    cell = PeriodicCell(np.eye(3, dtype=np.float64))
    genuine = certify_trigonometric_critical_levels(table)

    # Keep only the minimum (-5) enclosures, omitting the non-quarter maximum (+5).
    root_min = genuine.root_values[:, 1] < 0.0
    open_min = genuine.unresolved_values[:, 1] < 0.0
    assert np.any(root_min) or np.any(open_min)
    partial = TrigonometricCriticalLevels(
        table,
        root_boxes=genuine.root_boxes[root_min],
        root_values=genuine.root_values[root_min],
        unresolved_boxes=genuine.unresolved_boxes[open_min],
        unresolved_values=genuine.unresolved_values[open_min],
        value_resolution=genuine.value_resolution,
    )
    with pytest.raises(ValueError, match="certify_trigonometric_critical_levels"):
        partial.separate(5.0)
    with pytest.raises(ValueError, match="certify_trigonometric_critical_levels"):
        partial.separation(5.0)
    with pytest.raises(ValueError, match="certify_trigonometric_critical_levels"):
        TrigonometricLevelSet(table, cell, level=5.0, critical_levels=partial)

    # Positive control: genuine certificate accepts regular level 0.0 and
    # isolates non-quarter extrema on a 3D table with isolated critical points.
    accepted = TrigonometricLevelSet(table, cell, level=0.0, critical_levels=genuine)
    assert bool(accepted.compile().validity().accepted)

    isolated_table = TrigonometricTable(
        (
            TrigonometricTerm(3, (("cos", 1), ("cos", 0), ("cos", 0))),
            TrigonometricTerm(4, (("sin", 1), ("cos", 0), ("cos", 0))),
            TrigonometricTerm(1, (("cos", 0), ("cos", 1), ("cos", 0))),
            TrigonometricTerm(1, (("cos", 0), ("cos", 0), ("cos", 1))),
        )
    )
    isolated_genuine = certify_trigonometric_critical_levels(isolated_table)
    with pytest.raises(TrigonometricSingularLevelError):
        TrigonometricLevelSet(
            isolated_table, cell, level=7.0, critical_levels=isolated_genuine
        )


def test_3_12_singular_level_error_distinguishes_unresolved_from_certified() -> None:
    # Exact quarter_point -> certified singularity.
    schwarz_p = TrigonometricTable.family("schwarz_p")
    p_levels = certify_trigonometric_critical_levels(schwarz_p)
    quarter = p_levels.separate(1.0)
    assert quarter.outcome == "quarter_point"
    assert quarter.certified_singular
    quarter_error = TrigonometricSingularLevelError(quarter)
    assert quarter_error.certified_singular
    assert "certified singular level" in str(quarter_error)

    # Krawczyk critical_point -> unresolved separation, not certified equality.
    gyroid = TrigonometricTable.family("gyroid")
    g_levels = certify_trigonometric_critical_levels(gyroid)
    critical = g_levels.separate(1.5)
    assert critical.outcome == "critical_point"
    assert not critical.certified_singular
    critical_error = TrigonometricSingularLevelError(critical)
    assert not critical_error.certified_singular
    assert "unresolved" in str(critical_error)
    assert "not a certified singularity" in str(critical_error)

    # binary64_resolution -> unresolved separation, not certified singularity.
    resolution = TrigonometricLevelSeparation(
        g_levels,
        level=1.5,
        outcome="binary64_resolution",
        evidence_box=np.asarray(((0.0, 0.0, 0.0), (1.0e-15, 1.0e-15, 1.0e-15))),
        evidence_value=(1.499999, 1.500001),
        refined_boxes=1,
    )
    assert not resolution.certified_singular
    resolution_error = TrigonometricSingularLevelError(resolution)
    assert not resolution_error.certified_singular
    assert "unresolved" in str(resolution_error)
    assert "not a certified singularity" in str(resolution_error)


# ---------------------------------------------------------------------------
# 3.13: Refuse certified volume_enclosure() on unauthenticated cover flags
# ---------------------------------------------------------------------------


def test_3_13_unauthenticated_adaptive_cover_cannot_issue_certified_volume() -> None:
    sphere = phx.geometry.Sphere((0.0, 0.0, 0.0), 0.35).compile()
    domain = np.asarray(((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)), dtype=np.float64)
    surface = discover_adaptive_implicit_surface(
        sphere,
        domain=domain,
        policy=AdaptiveImplicitSurfacePolicy(relative_cell_diameter=0.5),
        source_id="auth-cover-sphere",
    )
    assert surface.cover is not None
    genuine_volume = surface.cover.volume_enclosure()
    exact_volume = 4.0 / 3.0 * math.pi * 0.35**3
    assert (
        genuine_volume.inside_lower
        <= exact_volume
        <= (genuine_volume.domain_volume - genuine_volume.outside_lower)
    )

    # Caller repeats one negative half-domain leaf twice to inflate inside_lower.
    half_box = np.asarray(((-1.0, -1.0, -1.0), (0.0, 1.0, 1.0)), dtype=np.float64)
    boxes = np.stack((half_box, half_box), axis=0)
    lower = np.asarray((-1.0, -1.0), dtype=np.float64)
    upper = np.asarray((-0.5, -0.5), dtype=np.float64)
    grad = np.zeros((2, 3), dtype=np.float64)
    forged = AdaptiveImplicitCover(
        boxes,
        lower,
        upper,
        grad,
        grad,
        domain,
        surface.source_id,
        surface.cover.state_id,
        "interval",
        True,
        True,
        _cover_identity(
            boxes,
            lower,
            upper,
            domain,
            surface.source_id,
            surface.cover.state_id,
            "interval",
            True,
        ),
    )
    with pytest.raises(ValueError, match="producer- or replay-certified"):
        forged.volume_enclosure()


# ---------------------------------------------------------------------------
# 3.14: Prove interior margin at the represented torus witness
# ---------------------------------------------------------------------------


def test_3_14_torus_profile_chooses_representable_witness_and_proves_margin() -> None:
    contract = SpatialCoordinateContract.si()
    # inner_radius=0.75, outer_radius=1.25 -> major_radius=1.0, minor_radius=0.25.
    for shift in (float(2**53), float(2**54)):
        torus = phx.geometry.Torus((shift, 0.0, 0.0), 0.75, 1.25).compile()
        profile = AnalyticImplicitProfile(torus, contract)
        assert profile.major_radius == 1.0
        assert profile.radius == 0.25
        assert profile.interior_margin_lower > 0.0
        _, upper = profile.field_bounds.point_values(profile.interior_witness[None, :])
        assert float(upper[0]) < 0.0
        assert not np.array_equal(profile.interior_witness, profile.center)

    # When both x and y centers exceed binary64 resolution for major+minor, refuse.
    unrepresentable = phx.geometry.Torus(
        (float(2**55), float(2**55), 0.0), 0.75, 1.25
    ).compile()
    with pytest.raises(ValueError, match="interior witness"):
        AnalyticImplicitProfile(unrepresentable, contract)


# ---------------------------------------------------------------------------
# 3.15: Bind periodic material blocks to the signed side of the source
# ---------------------------------------------------------------------------


def test_3_15_periodic_implicit_realization_refuses_swapped_material_block() -> None:
    table = TrigonometricTable(
        (TrigonometricTerm(1, (("cos", 1), ("cos", 0), ("cos", 0))),)
    )
    cell = PeriodicCell(np.eye(3, dtype=np.float64))
    mesh = kuhn_cell(
        ((0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0), (0.0, 0.5, 1.0), (0.0, 0.5, 1.0)),
        lambda centres: np.where((centres[:, 0] > 0.25) & (centres[:, 0] < 0.75), 0, 1),
        names=("region", "other"),
    )

    # Network source {cos(2 pi x) <= 0} occupies x in (0.25, 0.75) ("region").
    network = TrigonometricLevelSet(table, cell, level=0.0, region="network")
    plan = prepare_periodic_implicit_realization(mesh, network, region_blocks=("region",))
    level_id = plan.parameter_id("level")
    derivative = float(
        jax.grad(
            lambda value: (
                plan.realize(plan.base_state.updated({level_id: value})).volume_fraction
            )
        )(jnp.asarray(0.0))
    )
    assert derivative == pytest.approx(1.0 / math.pi, rel=1.0e-10)
    with pytest.raises(ValueError, match="signed side|outward"):
        prepare_periodic_implicit_realization(mesh, network, region_blocks=("other",))

    # Complement source {cos(2 pi x) >= 0} occupies "other", not "region".
    complement = TrigonometricLevelSet(table, cell, level=0.0, region="complement")
    prepare_periodic_implicit_realization(mesh, complement, region_blocks=("other",))
    with pytest.raises(ValueError, match="signed side|outward"):
        prepare_periodic_implicit_realization(mesh, complement, region_blocks=("region",))


# ---------------------------------------------------------------------------
# 3.16 & 3.17: Explicit DEM axes for 3-column grids & retained sample count
# ---------------------------------------------------------------------------


def test_3_16_dem_honors_explicit_axes_on_three_column_grid_and_keeps_xyz_mode() -> None:
    heights = np.full((4, 3), 2.0, dtype=np.float64)
    x = np.asarray((0.0, 1.0, 2.0), dtype=np.float64)
    y = np.asarray((0.0, 1.0, 2.0, 3.0), dtype=np.float64)

    prism = reconstruct_dem_region(
        heights, x=x, y=y, recenter=False, tolerance=0.0, extrude_depth=1.0
    )
    assert prism.report.watertight
    assert prism.report.input_points == 12
    assert prism.report.retained_points == 12
    assert prism.report.euler_characteristic == 2

    # Mismatched explicit axis length on a 4x3 grid must fail grid validation.
    with pytest.raises(ValueError, match="match the height grid"):
        reconstruct_dem_region(heights, x=np.asarray((0.0, 1.0)), y=y)

    # No-axes 3-column XYZ point list regression still triangulates as XYZ.
    xyz = np.asarray(
        ((0.0, 0.0, 1.0), (2.0, 0.0, 1.0), (0.0, 3.0, 1.0)), dtype=np.float64
    )
    xyz_prism = reconstruct_dem_region(xyz, recenter=False, tolerance=0.0)
    assert xyz_prism.report.watertight
    assert xyz_prism.report.input_points == 3
    assert xyz_prism.report.retained_points == 3


def test_3_17_planar_and_dem_preserve_input_and_retained_sample_counts() -> None:
    planar_points = np.asarray(
        ((0.0, 0.0), (2.0, 0.0), (0.0, 2.0), (0.0, 0.0)), dtype=np.float64
    )
    planar = reconstruct_planar_region(planar_points, recenter=False, tolerance=1.0e-5)
    assert planar.report.input_points == 4
    assert planar.report.retained_points == 3
    assert planar.report.input_digest == _point_digest(planar_points)

    dem_points = np.asarray(
        (
            (0.0, 0.0, 1.0),
            (2.0, 0.0, 1.0),
            (0.0, 2.0, 1.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    dem = reconstruct_dem_region(
        dem_points, recenter=False, tolerance=1.0e-5, extrude_depth=1.0
    )
    assert dem.report.input_points == 4
    assert dem.report.retained_points == 3
    assert dem.report.input_digest == _point_digest(dem_points)
