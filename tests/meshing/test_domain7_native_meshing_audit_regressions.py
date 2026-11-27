#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Regression tests for Domain 7 native meshing audit fixes (4.1-4.19 and Audit A)."""

from __future__ import annotations

import json
import math
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
import phydrax._meshcore as meshcore
from phydrax._physical import SpatialCoordinateContract
from phydrax.discretization._periodic_cell import PeriodicCell
from phydrax.geometry._curve_boundary import ParametricCurveBoundarySource
from phydrax.geometry._domain_coverage import PiecewiseLinearDomain
from phydrax.geometry._meshing_domain import (
    MeshingDomain,
    MeshingDomainCurve,
    MeshingSurfacePatch,
    PatchCurveUse,
)
from phydrax.geometry._planar_embedding import PlanarEmbedding
from phydrax.geometry.brep._constructors import brep_box, brep_cylinder, brep_sphere
from phydrax.geometry.brep._patches import (
    AbstractSurfacePatch,
    BSplineSurfacePatch,
    ExactLineCurve,
    RevolutionSurface,
)
from phydrax.geometry.implicit import (
    AdaptiveImplicitSurfacePolicy,
    discover_adaptive_implicit_surface,
)
from phydrax.meshing import (
    BlockInterfaceControl,
    BoundaryLayerControl,
    BoundaryLayerRoute,
    CellFamilyPolicy,
    CellMeshingTarget,
    FeatureKind,
    HoleSeed,
    LayerSchedule,
    MeshingFailure,
    MeshingFailureCategory,
    MeshingScope,
    MeshQualityTarget,
    NativeMeshingOptions,
    NativeMeshingProvider,
    ProtectedFeature,
    ProximitySizeControl,
    RegionControl,
    RegionRole,
    RegionSeed,
    SizeCompliancePolicy,
    SizeControlStrength,
    SurfaceMeshingSpec,
    TransfiniteBlock,
    TransfiniteCurveControl,
    UniformSizeControl,
    VolumeFillStrategy,
    VolumeMeshingSpec,
)
from phydrax.meshing._association import GeometrySourceEntityRole
from phydrax.meshing._periodic import PeriodicPointOrbits
from phydrax.meshing._plc_source import PiecewiseLinearComplex
from phydrax.meshing._polyhedral_generation import NativePolyhedralSchedule
from phydrax.meshing._scope import MeshingEntityKind
from phydrax.meshing._volume_generation import NativeVolumeSchedule, PlcSearchBudget
from phydrax.meshing.providers import _native_cad_mesh as native_cad_mesh
from phydrax.meshing.providers._native_cad_bundle import cad_geometry_bundle
from phydrax.meshing.providers._native_octree_hex import (
    _compliance as octree_compliance,
    _publish as octree_publish,
)
from phydrax.meshing.providers._native_periodic import (
    NativePeriodicSource,
    prepare_native_periodic,
)
from phydrax.meshing.providers._native_schedules import NativeStructuredSchedule
from phydrax.meshing.providers._native_sources import (
    NativeImplicitSource,
    NativePlcSource,
    NativeStructuredSource,
)
from phydrax.meshing.providers._native_structured import (
    prepare_native_structured,
    prepare_native_sweep,
)


_CONTRACT_M = SpatialCoordinateContract.si()
_CONTRACT_MM = SpatialCoordinateContract(
    phx.units.MILLIMETER,
    coordinate_system="cartesian",
    reference_frame="lab-mm",
)

_CUBE_QUADS = (
    (0, 2, 3, 1),
    (4, 5, 7, 6),
    (0, 1, 5, 4),
    (2, 6, 7, 3),
    (0, 4, 6, 2),
    (1, 3, 7, 5),
)


def _cube_vertices() -> np.ndarray:
    return np.asarray(
        [[x, y, z] for z in (0.0, 1.0) for y in (0.0, 1.0) for x in (0.0, 1.0)],
        dtype=np.float64,
    )


def _plc_cube(
    *,
    transform: np.ndarray | None = None,
    triangulate: bool = False,
    source_id: str = "audit-plc-cube",
) -> NativePlcSource:
    vertices = _cube_vertices()
    if transform is not None:
        vertices = vertices @ transform.T
    if triangulate:
        polygons = tuple(
            np.asarray(tri, dtype=np.int64)
            for a, b, c, d in _CUBE_QUADS
            for tri in ((a, b, c), (a, c, d))
        )
    else:
        polygons = tuple(np.asarray(quad, dtype=np.int64) for quad in _CUBE_QUADS)
    count = len(polygons)
    complex_ = PiecewiseLinearComplex(
        vertices,
        polygons,
        np.arange(count, dtype=np.int64),
        np.tile(np.asarray((-1, 0), dtype=np.int64), (count, 1)),
        ("solid",),
        vertex_ids=tuple(f"v{row}" for row in range(8)),
        vertex_occurrence_paths=((),) * 8,
        facet_ids=tuple(f"f{row}" for row in range(count)),
        facet_occurrence_paths=((),) * count,
        segment_ids=(),
        segment_occurrence_paths=(),
        region_occurrence_paths=((),),
    )
    return NativePlcSource(complex_, source_id, "r1")


def _face_scope(model: phx.geometry.brep.BRepModel, *rows: int) -> MeshingScope:
    from phydrax.meshing.providers._native_cad_volume import _domain_scope_rows

    domain = MeshingDomain.from_brep(model)
    identifiers = np.asarray(domain.scope_entity_ids(2), dtype=np.int64)
    all_rows = _domain_scope_rows(domain, MeshingScope.whole(model, 2), 2)
    selected = np.sort(
        np.asarray(
            [identifiers[int(np.flatnonzero(all_rows == row)[0])] for row in rows],
            dtype=np.int64,
        )
    )
    return MeshingScope(
        domain.source_id,
        domain.source_revision,
        MeshingEntityKind.GEOMETRY,
        2,
        domain.scope_entity_set_id(2),
        selected,
    )


def _linear_curve(
    first: tuple[float, ...],
    second: tuple[float, ...],
    *,
    source_id: str,
    intervals: int = 2,
) -> TransfiniteCurveControl:
    start = np.asarray(first, dtype=np.float64)
    end = np.asarray(second, dtype=np.float64)
    curve = ExactLineCurve(start, end)
    return TransfiniteCurveControl(curve, source_id, (0.0, 1.0), intervals)


def _single_patch_domain(
    surface: AbstractSurfacePatch,
    u_range: tuple[float, float],
    v_range: tuple[float, float],
    source_id: str,
) -> MeshingDomain:
    u0, u1 = u_range
    v0, v1 = v_range
    uv_corners = np.asarray(((u0, v0), (u1, v0), (u1, v1), (u0, v1)), dtype=np.float64)
    corners = np.asarray(
        surface.evaluate(jnp.asarray(uv_corners, dtype=jnp.float64)), dtype=np.float64
    )
    curves = (
        MeshingDomainCurve(0, 1),
        MeshingDomainCurve(1, 2),
        MeshingDomainCurve(2, 3),
        MeshingDomainCurve(3, 0),
    )
    pcurves = tuple(
        ExactLineCurve(uv_corners[i], uv_corners[(i + 1) % 4]) for i in range(4)
    )
    loop = tuple(
        PatchCurveUse(index, pcurves[index], 0.0, 1.0, sense=1) for index in range(4)
    )
    return MeshingDomain(
        (MeshingSurfacePatch(surface, (loop,)),),
        curves,
        4,
        source_id=source_id,
        source_revision="r1",
        corner_points=corners,
    )


# ---------------------------------------------------------------------------
# 1. _native_cad_bundle.py: surface_parameter_domains ABI ordering
# ---------------------------------------------------------------------------


def test_cad_bundle_serializes_surface_parameter_domains_as_u_then_v() -> None:
    """C++ cad_curving expects ((u_min, u_max), (v_min, v_max)) per face."""
    # 1. Surface with parameter_domain=None serializes as ((-inf, inf), (-inf, inf)).
    sphere_model = brep_sphere(
        1.0, coordinate_contract=_CONTRACT_M, source_id="param-domain-sphere"
    )
    sphere_domain = MeshingDomain.from_brep(sphere_model)
    sphere_domains = cad_geometry_bundle(sphere_domain).model.surface_parameter_domains
    assert sphere_domains.shape[1:] == (2, 2)
    assert sphere_domain.patches[0].surface.parameter_domain is None
    assert tuple(sphere_domains[0, 0].tolist()) == (-np.inf, np.inf)
    assert tuple(sphere_domains[0, 1].tolist()) == (-np.inf, np.inf)

    # 2. BSplineSurfacePatch (u=[0.0, 2.0], v=[0.25, 0.75]) and RevolutionSurface
    #    (u=[0, 2*pi], v=[0.0, 1.0]) must serialize as ((u_min, u_max), (v_min, v_max)),
    #    NOT transposed ((u_min, v_min), (u_max, v_max)).
    meridian = ExactLineCurve(
        np.asarray((1.0, 0.0, -0.5 * math.pi), dtype=np.float64),
        np.asarray((1.0, 0.0, 0.5 * math.pi), dtype=np.float64),
    )
    rev = RevolutionSurface(
        meridian,
        np.zeros(3, dtype=np.float64),
        np.asarray((0.0, 0.0, 1.0), dtype=np.float64),
    )
    grid = np.asarray(
        [
            [[0.0, 0.25, 0.0], [0.0, 0.75, 0.0]],
            [[2.0, 0.25, 0.0], [2.0, 0.75, 0.0]],
        ],
        dtype=np.float64,
    )
    bspline = BSplineSurfacePatch(
        grid,
        np.ones((2, 2), dtype=np.float64),
        np.asarray((0.0, 0.0, 2.0, 2.0), dtype=np.float64),
        np.asarray((0.25, 0.25, 0.75, 0.75), dtype=np.float64),
        1,
        1,
    )
    cases: tuple[
        tuple[AbstractSurfacePatch, tuple[float, float], tuple[float, float], str], ...
    ] = (
        (bspline, (0.0, 2.0), (0.25, 0.75), "param-domain-bspline"),
        (rev, (0.0, 1.0), (0.0, 1.0), "param-domain-revolution"),
    )
    for surface, u_range, v_range, sid in cases:
        domain = _single_patch_domain(surface, u_range, v_range, sid)
        model = cad_geometry_bundle(domain).model
        domains = model.surface_parameter_domains
        assert domains.shape == (1, 2, 2)
        pd = surface.parameter_domain
        assert pd is not None
        expected = (
            (float(pd[0][0]), float(pd[1][0])),
            (float(pd[0][1]), float(pd[1][1])),
        )
        assert domains[0, 0, 0] <= domains[0, 0, 1]
        assert domains[0, 1, 0] <= domains[0, 1, 1]
        np.testing.assert_allclose(domains[0], expected)
    bspline_domains = cad_geometry_bundle(
        _single_patch_domain(bspline, (0.0, 2.0), (0.25, 0.75), "param-bspline-check")
    ).model.surface_parameter_domains
    np.testing.assert_allclose(bspline_domains[0], ((0.0, 2.0), (0.25, 0.75)))
    rev_domains = cad_geometry_bundle(
        _single_patch_domain(rev, (0.0, 1.0), (0.0, 1.0), "param-rev-check")
    ).model.surface_parameter_domains
    np.testing.assert_allclose(rev_domains[0], ((0.0, 2.0 * math.pi), (0.0, 1.0)))


# ---------------------------------------------------------------------------
# 2. _native_cad_mesh.py: P3 UNRESOLVED, 4.7, 4.13-4.16, ValueError, LinAlgError
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("soft", (False, True), ids=["hard", "soft"])
def test_cad_mesh_p3_unresolved_reported_under_hard_and_soft_schedules(
    monkeypatch: pytest.MonkeyPatch,
    soft: bool,
) -> None:
    model = brep_box(
        np.zeros(3), np.ones(3), coordinate_contract=_CONTRACT_M, source_id="p3-unres"
    )
    boundary = MeshingScope.whole(model, 2)
    spec = VolumeMeshingSpec(
        CellMeshingTarget(
            3, 3, CellFamilyPolicy(required=("tetrahedron",)), geometry_order=3
        ),
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(boundary, 0.6, strength=SizeControlStrength.SOFT),
        ),
        maximum_deviation=1e-2,
    )
    schedule = NativeVolumeSchedule(
        radius_edge_bound=2.0,
        minimum_dihedral_degrees=15.5,
        shape_strength=(
            SizeControlStrength.SOFT if soft else SizeControlStrength.HARD
        ),
    )
    plan = NativeMeshingProvider(
        NativeMeshingOptions("cad_tetrahedral", volume_schedule=schedule)
    ).plan(model, spec)
    real_solid = native_cad_mesh.construct_cad_solid(plan.prepared)  # ty: ignore[invalid-argument-type]
    fake_solid = meshcore.CadSolidResult(
        meshcore.MeshcoreStatus.UNRESOLVED, real_solid.surface, real_solid.volume
    )
    monkeypatch.setattr(
        native_cad_mesh, "construct_cad_solid", lambda _prepared: fake_solid
    )
    construction = native_cad_mesh.execute_cad_solid(plan.prepared)  # ty: ignore[invalid-argument-type]
    issues = construction.compliance.issues
    assert "native_unresolved_cubic_cells" in issues
    assert "native_unmet_quality_cells:0" not in issues


@pytest.mark.parametrize("order", (2, 3), ids=["P2", "P3"])
def test_cad_mesh_high_order_seeds_classify_against_curved_solid(order: int) -> None:
    """4.7: A seed in the spherical curved cap outside affine tets is inside the solid."""
    model = brep_sphere(
        1.0, coordinate_contract=_CONTRACT_M, source_id=f"curved-seed-p{order}"
    )
    domain = MeshingDomain.from_brep(model)
    boundary = MeshingScope.whole(model, 2)
    base_spec = VolumeMeshingSpec(
        CellMeshingTarget(
            3, 3, CellFamilyPolicy(required=("tetrahedron",)), geometry_order=order
        ),
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(boundary, 0.9, strength=SizeControlStrength.SOFT),
        ),
        maximum_deviation=0.1,
    )
    schedule = NativeVolumeSchedule(radius_edge_bound=4.0, minimum_dihedral_degrees=5.0)
    provider = NativeMeshingProvider(
        NativeMeshingOptions("cad_tetrahedral", volume_schedule=schedule)
    )
    base_plan = provider.plan(model, base_spec)
    base_candidate = base_plan.execute(prove=False)
    solid = native_cad_mesh.construct_cad_solid(base_plan.prepared)  # ty: ignore[invalid-argument-type]

    # Pick a point inside the curved spherical bulge: strictly outside every
    # affine corner tetrahedron, strictly inside the curved P2/P3 cell.
    points = np.asarray(solid.volume.points, dtype=np.float64)
    tris = np.asarray(solid.surface.triangles, dtype=np.int64)
    # Centroid of the largest boundary triangle projected slightly toward the sphere surface.
    areas = 0.5 * np.linalg.norm(
        np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]]),
        axis=1,
    )
    best_tri = tris[int(np.argmax(areas))]
    affine_center = points[best_tri].mean(axis=0)
    r_affine = float(np.linalg.norm(affine_center))
    assert r_affine < 0.995
    # Point halfway between the affine triangle plane and the curved sphere surface.
    bulge_point = affine_center * ((r_affine + 0.5 * (1.0 - r_affine)) / r_affine)
    # Confirm bulge_point is strictly outside all affine corner tetrahedra.
    cells = np.asarray(solid.volume.tetrahedra, dtype=np.int64)
    faces = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
    corners = [points[cells[:, list(face)]] for face in faces]
    expected_orient = [
        meshcore.exact_orient3d(
            c[:, 0], c[:, 1], c[:, 2], points[cells[:, slot]]
        ).astype(np.int64)
        for slot, c in enumerate(corners)
    ]
    probe = np.broadcast_to(bulge_point, (cells.shape[0], 3))
    signs = np.stack(
        [
            meshcore.exact_orient3d(c[:, 0], c[:, 1], c[:, 2], probe).astype(np.int64)
            * exp
            for c, exp in zip(corners, expected_orient, strict=True)
        ],
        axis=1,
    )
    assert not np.any(np.all(signs >= 0, axis=1))

    region_name = domain.regions[0].name
    # RegionSeed in curved bulge must be ACCEPTED!
    spec_region_seed = VolumeMeshingSpec(
        base_spec.target,
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=base_spec.size_controls,
        region_seeds=(
            RegionSeed(bulge_point, region_name, "steel", RegionRole.SOLID),
        ),
        maximum_deviation=0.1,
    )
    cand_with_seed = provider.plan(model, spec_region_seed).execute(prove=False)
    assert cand_with_seed.mesh.connectivity.cell_count == base_candidate.mesh.connectivity.cell_count

    # HoleSeed in curved bulge must be REFUSED as inside occupied region!
    spec_hole_inside = VolumeMeshingSpec(
        base_spec.target,
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=base_spec.size_controls,
        hole_seeds=(HoleSeed(bulge_point, MeshingScope.whole(model, 3)),),
        maximum_deviation=0.1,
    )
    with pytest.raises(MeshingFailure) as exc_info:
        provider.plan(model, spec_hole_inside).execute(prove=False)
    assert exc_info.value.category is MeshingFailureCategory.REGION_RESOLUTION_FAILED

    # HoleSeed truly outside the sphere must be ACCEPTED!
    spec_hole_outside = VolumeMeshingSpec(
        base_spec.target,
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=base_spec.size_controls,
        hole_seeds=(
            HoleSeed(np.asarray((2.0, 0.0, 0.0)), MeshingScope.whole(model, 3)),
        ),
        maximum_deviation=0.1,
    )
    cand_hole_out = provider.plan(model, spec_hole_outside).execute(prove=False)
    assert cand_hole_out.mesh.connectivity.cell_count > 0


def test_cad_proximity_no_opposing_triangles_and_clamped_epg() -> None:
    """4.13 & 4.14: Perpendicular faces serialize without inf; clamped gap uses physical gap."""
    # 4.13: Perpendicular faces of a unit box with opposite_normals_only=True.
    box = brep_box(
        np.zeros(3), np.ones(3), coordinate_contract=_CONTRACT_M, source_id="perp-prox"
    )
    domain = MeshingDomain.from_brep(box)
    # Find two perpendicular faces by comparing normals.
    normals = []
    probe_uv = jnp.asarray(((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)), dtype=jnp.float64)
    for patch_idx in range(len(domain.patches)):
        surf = domain.patches[patch_idx].surface
        pts = np.asarray(surf.evaluate(probe_uv), dtype=np.float64)
        n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        normals.append(n / np.linalg.norm(n))
    perp_pair = next(
        (i, j)
        for i in range(len(normals))
        for j in range(i + 1, len(normals))
        if abs(float(np.dot(normals[i], normals[j]))) < 1e-9
    )
    prox_perp = ProximitySizeControl(
        _face_scope(box, perp_pair[0]),
        _face_scope(box, perp_pair[1]),
        2,
        minimum_size=0.1,
        opposite_normals_only=True,
    )
    boundary = MeshingScope.whole(box, 2)
    spec_perp = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("tetrahedron",))),
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(boundary, 0.5, strength=SizeControlStrength.SOFT),
            prox_perp,
        ),
        maximum_deviation=1e-3,
    )
    provider = NativeMeshingProvider(
        NativeMeshingOptions(
            "cad_tetrahedral",
            volume_schedule=NativeVolumeSchedule(
                radius_edge_bound=2.0, minimum_dihedral_degrees=15.5
            ),
        )
    )
    cand_perp = provider.plan(box, spec_perp).execute(prove=False)
    report = cand_perp._construction.compliance
    achieved = dict(report.achieved)
    key = f"proximity:{prox_perp.control_id}"
    assert achieved[f"{key}:eligible_pairs"] == 0.0
    assert f"{key}:gap_estimate" not in achieved
    assert f"{key}:minimum_elements_per_gap" not in achieved
    # Canonical JSON encoding must succeed with allow_nan=False.
    json.dumps(achieved, allow_nan=False)

    # 4.14: Thin disk thickness 0.06 with E=4 and clamping minimum_size=0.04 > 0.06/4.
    disk = brep_cylinder(
        1.0, 0.06, coordinate_contract=_CONTRACT_M, source_id="clamped-epg-disk"
    )
    prox_clamped = ProximitySizeControl(
        _face_scope(disk, 0),
        _face_scope(disk, 2),
        4,
        minimum_size=0.04,
        opposite_normals_only=True,
    )
    disk_boundary = MeshingScope.whole(disk, 2)
    spec_disk = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("tetrahedron",))),
        disk_boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(disk_boundary, 0.4, strength=SizeControlStrength.SOFT),
            prox_clamped,
        ),
        maximum_deviation=1e-3,
    )
    cand_disk = provider.plan(disk, spec_disk).execute(prove=False)
    disk_achieved = dict(cand_disk._construction.compliance.achieved)
    disk_key = f"proximity:{prox_clamped.control_id}"
    assert disk_achieved[f"{disk_key}:eligible_pairs"] > 0.0
    assert disk_achieved[f"{disk_key}:gap_estimate"] == pytest.approx(0.06, abs=1e-12)
    # Physical elements per gap ~ 0.06 / 0.04 = 1.5, strictly below clamped 4.0!
    assert disk_achieved[f"{disk_key}:minimum_elements_per_gap"] < 3.0


def test_cad_direct_size_compliance_enforces_hard_minimum_size() -> None:
    """4.15: Authored edge shorter than hard minimum_size raises a compliance issue."""
    thin_box = brep_box(
        np.zeros(3),
        np.asarray((1.0, 1.0, 0.05)),
        coordinate_contract=_CONTRACT_M,
        source_id="min-size-box",
    )
    boundary = MeshingScope.whole(thin_box, 2)
    control = UniformSizeControl(
        boundary,
        0.4,
        minimum_size=0.1,
        strength=SizeControlStrength.HARD,
    )
    spec = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("tetrahedron",))),
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=(control,),
        maximum_deviation=1e-3,
    )
    provider = NativeMeshingProvider(
        NativeMeshingOptions(
            "cad_tetrahedral",
            volume_schedule=NativeVolumeSchedule(
                radius_edge_bound=4.0, minimum_dihedral_degrees=5.0
            ),
        )
    )
    candidate = provider.plan(thin_box, spec).execute(prove=False)
    report = candidate._construction.compliance
    key = f"size:{control.control_id}:minimum"
    assert dict(report.requested)[key] == 0.1
    assert dict(report.achieved)[key] <= 0.05 + 1e-12
    assert key in report.issues


def test_cad_nondefault_plc_search_budget_is_not_silently_ignored() -> None:
    """4.16: Nondefault plc_search_budget is excluded from cad_mesh_solid (routed/refused)."""
    box = brep_box(
        np.zeros(3), np.ones(3), coordinate_contract=_CONTRACT_M, source_id="budget-box"
    )
    boundary = MeshingScope.whole(box, 2)
    custom_budget = PlcSearchBudget(16, 16)
    schedule = NativeVolumeSchedule(
        radius_edge_bound=2.0,
        minimum_dihedral_degrees=15.5,
        plc_search_budget=custom_budget,
    )
    provider = NativeMeshingProvider(
        NativeMeshingOptions("cad_tetrahedral", volume_schedule=schedule)
    )
    # P2 curved volume cannot fall back to affine PLC recovery -> must refuse cleanly.
    spec_p2 = VolumeMeshingSpec(
        CellMeshingTarget(
            3, 3, CellFamilyPolicy(required=("tetrahedron",)), geometry_order=2
        ),
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(boundary, 0.5, strength=SizeControlStrength.SOFT),
        ),
        maximum_deviation=1e-3,
    )
    plan_p2 = provider.plan(box, spec_p2)
    issues = native_cad_mesh.cad_solid_support_issues(plan_p2.prepared)  # ty: ignore[invalid-argument-type]
    assert any("plc search budget" in item.lower() for item in issues)
    with pytest.raises(MeshingFailure) as exc_info:
        plan_p2.execute(prove=False)
    assert exc_info.value.category is MeshingFailureCategory.UNSUPPORTED_COMBINATION


def test_cad_unrelated_value_error_not_misclassified_and_degenerate_cell_quality_guarded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Audit A: Non-proximity ValueError propagates; _cell_quality never raises LinAlgError."""
    # Degenerate zero-volume coplanar tet + zero-length edge tet.
    pts = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.5, 0.5, 0.0),
            (0.0, 0.0, 0.0),
        ),
        dtype=np.float64,
    )
    cells = np.asarray(((0, 1, 2, 3), (0, 4, 1, 2)), dtype=np.int64)
    dihedral, ratio = native_cad_mesh._cell_quality(pts, cells)
    assert dihedral.shape == (2,) and ratio.shape == (2,)
    assert np.all(np.isfinite(dihedral))
    assert np.all(np.isinf(ratio))

    # Unrelated ValueError in cad_mesh_solid must not be rewritten as zero-gap proximity.
    disk = brep_cylinder(
        1.0, 0.1, coordinate_contract=_CONTRACT_M, source_id="unrelated-ve-disk"
    )
    prox = ProximitySizeControl(
        _face_scope(disk, 0), _face_scope(disk, 2), 2, minimum_size=0.05
    )
    boundary = MeshingScope.whole(disk, 2)
    spec = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("tetrahedron",))),
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(boundary, 0.4, strength=SizeControlStrength.SOFT),
            prox,
        ),
        maximum_deviation=1e-3,
    )
    plan = NativeMeshingProvider(
        NativeMeshingOptions(
            "cad_tetrahedral",
            volume_schedule=NativeVolumeSchedule(
                radius_edge_bound=2.0, minimum_dihedral_degrees=15.5
            ),
        )
    ).plan(disk, spec)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError("cad_mesh: inputs must be finite.")

    monkeypatch.setattr(native_cad_mesh, "cad_mesh_solid", _boom)
    with pytest.raises(ValueError, match="inputs must be finite"):
        native_cad_mesh.construct_cad_solid(plan.prepared)  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# 3. _native_structured.py: 4.1, 4.2, 4.4, 4.5
# ---------------------------------------------------------------------------


def test_mapped_sweep_enforces_root_coordinate_contract() -> None:
    """4.1: Mapped sweep adopts root contract when omitted and refuses unit mismatch."""
    from tools.meshing_qualification.scenarios.native_family_matrix import (
        _frame_sweep_source,
    )

    case = _frame_sweep_source(2)
    source = case.source
    spec = case.specification
    assert isinstance(spec, VolumeMeshingSpec)
    # Omitting coordinate_contract adopts the root's meter contract!
    plan = NativeMeshingProvider(case.options).plan(source, spec)
    assert plan.coordinate_contract.spatial_id == _CONTRACT_M.spatial_id
    # Supplying millimeters for a meter root is refused!
    with pytest.raises(MeshingFailure) as exc_info:
        NativeMeshingProvider(case.options).plan(
            source, spec, coordinate_contract=_CONTRACT_MM
        )
    assert exc_info.value.category is MeshingFailureCategory.INVALID_SOURCE
    # Direct prepare_native_sweep also refuses mismatched contract!
    with pytest.raises(MeshingFailure) as exc_direct:
        prepare_native_sweep(
            source, spec, NativeMeshingOptions("sweep"), _CONTRACT_MM
        )
    assert exc_direct.value.category is MeshingFailureCategory.INVALID_SOURCE


def test_structured_fidelity_uses_tighter_of_source_and_specification_deviation() -> None:
    """4.2: Tighter caller maximum_deviation overrides looser source maximum_deviation."""
    # Single quad block with curved quadratic B-spline bottom edge whose linear chord
    # deviates by > 0.01, while source allows 0.2 and caller asks 1e-6 (and 0.0).
    p00 = (0.0, 0.0)
    p10 = (1.0, 0.0)
    p11 = (1.0, 1.0)
    p01 = (0.0, 1.0)
    curved_bottom = phx.geometry.BSplineCurve(
        np.asarray(((0.0, 0.0), (0.5, -0.2), (1.0, 0.0)), dtype=np.float64),
        np.ones((3,), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        2,
    )
    c_left = _linear_curve(p00, p01, source_id="c-left", intervals=2)
    c_right = _linear_curve(p10, p11, source_id="c-right", intervals=2)
    c_bottom = TransfiniteCurveControl(curved_bottom, "c-bottom", (0.0, 1.0), 2)
    c_top = _linear_curve(p01, p11, source_id="c-top", intervals=2)
    curves = (c_left, c_right, c_bottom, c_top)
    block = TransfiniteBlock("curved", curves)
    pwl_domain = PiecewiseLinearDomain(
        np.asarray((p00, p10, p11, p01), dtype=np.float64),
        np.asarray(((0, 1), (1, 2), (2, 3), (3, 0)), dtype=np.int64),
        np.tile(np.asarray((0, -1), dtype=np.int64), (4, 1)),
        ("solid",),
        source_id="curved-tol-src",
    )
    curve_source = ParametricCurveBoundarySource(
        tuple(control.curve for control in curves),
        tuple(control.parameter_range for control in curves),
        source_id="curved-tol-src",
        source_revision=pwl_domain.source_revision,
        curve_entity_ids=tuple(control.source_id for control in curves),
        occurrence_paths=((),) * len(curves),
        chart_ids=tuple(control.source_id for control in curves),
    )
    source = NativeStructuredSource(
        (block,),
        (),
        "curved-tol-src",
        pwl_domain.source_revision,
        fidelity_source=curve_source,
        maximum_deviation=0.2,
        domain=pwl_domain,
    )
    embedding = PlanarEmbedding(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    # Caller requests strictly tighter 1e-6 (and exact 0.0).
    for caller_tol in (1e-6, 0.0):
        spec = SurfaceMeshingSpec(
            CellMeshingTarget(2, 2, CellFamilyPolicy(required=("quadrilateral",))),
            MeshingScope.whole(source, 2),
            size_controls=(),
            maximum_deviation=caller_tol,
            planar_embedding=embedding,
        )
        construction = prepare_native_structured(
            source,
            spec,
            NativeMeshingOptions(
                "structured_transfinite",
                structured_schedule=NativeStructuredSchedule(),
            ),
            _CONTRACT_M,
        ).execute()
        assert construction.certification.fidelity_tolerance == caller_tol
        # Linear chord deviation on curved bottom is ~0.0125 >> 1e-6 -> proof fails!
        plan = NativeMeshingProvider(
            NativeMeshingOptions(
                "structured_transfinite",
                structured_schedule=NativeStructuredSchedule(),
            )
        ).plan(source, spec, coordinate_contract=_CONTRACT_M)
        with pytest.raises(MeshingFailure):
            plan.execute(prove=True)


def test_structured_surface_honors_partial_block_selection() -> None:
    """4.4: Selecting one block of a two-block structured surface meshes only that block."""
    left_block = TransfiniteBlock(
        "left",
        (
            _linear_curve((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), source_id="l-west"),
            _linear_curve((0.5, 0.0, 0.0), (0.5, 1.0, 0.0), source_id="mid"),
            _linear_curve((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), source_id="l-south"),
            _linear_curve((0.0, 1.0, 0.0), (0.5, 1.0, 0.0), source_id="l-north"),
        ),
    )
    right_block = TransfiniteBlock(
        "right",
        (
            _linear_curve((0.5, 0.0, 0.0), (0.5, 1.0, 0.0), source_id="mid"),
            _linear_curve((1.0, 0.0, 0.0), (1.0, 1.0, 0.0), source_id="r-east"),
            _linear_curve((0.5, 0.0, 0.0), (1.0, 0.0, 0.0), source_id="r-south"),
            _linear_curve((0.5, 1.0, 0.0), (1.0, 1.0, 0.0), source_id="r-north"),
        ),
    )
    iface = BlockInterfaceControl("left", 1, "right", 0, (0,), (False,))
    curve_query = ParametricCurveBoundarySource(
        (
            ExactLineCurve(
                np.asarray((0.0, 0.0, 0.0)), np.asarray((1.0, 0.0, 0.0))
            ),
        ),
        ((0.0, 1.0),),
        source_id="two-block-surf",
        source_revision="r1",
        curve_entity_ids=("ref-curve",),
        occurrence_paths=((),),
        chart_ids=("ref-curve",),
    )
    source = NativeStructuredSource(
        (left_block, right_block),
        (iface,),
        "two-block-surf",
        "r1",
        fidelity_source=curve_query,
        maximum_deviation=1e-9,
    )
    from phydrax.meshing._association import source_entity_id

    all_ids = np.asarray(source.scope_entity_ids(2), dtype=np.int64)
    assert all_ids.size == 2
    # Identify the scope entity ID belonging specifically to block "left".
    expected_left_key = source_entity_id(
        "two-block-surf", "r1", "surface", "left", occurrence_path=()
    )
    left_id = next(
        int(eid)
        for eid in all_ids.tolist()
        if source.source_entity_key_for_scope(2, int(eid))[0] == expected_left_key
    )
    partial_scope = MeshingScope(
        source.source_id,
        source.source_revision,
        MeshingEntityKind.GEOMETRY,
        2,
        source.scope_entity_set_id(2),
        np.asarray((left_id,), dtype=np.int64),
    )
    spec_partial = SurfaceMeshingSpec(
        CellMeshingTarget(2, 3, CellFamilyPolicy(required=("quadrilateral",))),
        partial_scope,
        size_controls=(),
    )
    spec_full = SurfaceMeshingSpec(
        CellMeshingTarget(2, 3, CellFamilyPolicy(required=("quadrilateral",))),
        MeshingScope.whole(source, 2),
        size_controls=(),
    )
    options = NativeMeshingOptions(
        "structured_transfinite", structured_schedule=NativeStructuredSchedule()
    )
    partial = prepare_native_structured(source, spec_partial, options, _CONTRACT_M).execute()
    full = prepare_native_structured(source, spec_full, options, _CONTRACT_M).execute()

    assert tuple(block.name for block in partial.mesh.blocks) == ("left",)
    assert partial.mesh.connectivity.cell_count * 2 == full.mesh.connectivity.cell_count
    assert float(np.max(np.asarray(partial.mesh.coordinates)[:, 0])) == pytest.approx(0.5)


def test_structured_region_controls_resolve_by_scope_and_refuse_disabled() -> None:
    """4.5: Material controls bind by canonical scope, honor new names, and refuse disabled."""
    from tools.meshing_qualification.scenarios.native_family_matrix import (
        _CONTRACT,
        _make_profile,
        _volume_specification,
    )

    case = _make_profile("native-family-lifecycle:multiblock-material-hex")
    source = case.source
    assert isinstance(source, NativeStructuredSource)
    assert isinstance(case.specification, VolumeMeshingSpec)
    left_scope = next(
        control.scope
        for control in case.specification.region_controls
        if control.region_name == "left"
    )

    # 1. Control scoped to "left" but named "right": material MUST land on left cells!
    mislabeled_control = RegionControl(
        left_scope, "right", "steel-left", RegionRole.SOLID
    )
    spec_mislabeled = _volume_specification(
        source, 4, "hexahedron", region_controls=(mislabeled_control,)
    )
    res_mislabeled = (
        NativeMeshingProvider(case.options)
        .plan(source, spec_mislabeled, coordinate_contract=_CONTRACT)
        .execute(prove=True)
    )
    coords = np.asarray(res_mislabeled.mesh.coordinates, dtype=np.float64)
    cell_centers_by_id = {
        int(cid): coords[np.asarray(block.vertices[row], dtype=np.int64)].mean(axis=0)
        for block in res_mislabeled.mesh.blocks
        for row, cid in enumerate(np.asarray(block.global_ids, dtype=np.int64).tolist())
    }
    steel_zones = [z for z in res_mislabeled.zones if z.material_id == "steel-left"]
    assert len(steel_zones) == 1
    steel_xs = [
        float(cell_centers_by_id[int(cid)][0])
        for cid in np.asarray(steel_zones[0].scope.entity_ids, dtype=np.int64).tolist()
    ]
    other_zones = [z for z in res_mislabeled.zones if z.material_id != "steel-left"]
    assert len(other_zones) == 1 and other_zones[0].material_id is None
    other_xs = [
        float(cell_centers_by_id[int(cid)][0])
        for cid in np.asarray(other_zones[0].scope.entity_ids, dtype=np.int64).tolist()
    ]
    assert max(steel_xs) < min(other_xs)

    # 2. Control scoped to "left" with a new zone name "coolant-left": name and material kept!
    renamed_control = RegionControl(
        left_scope, "coolant-left", "water", RegionRole.FLUID
    )
    spec_renamed = _volume_specification(
        source, 4, "hexahedron", region_controls=(renamed_control,)
    )
    res_renamed = (
        NativeMeshingProvider(case.options)
        .plan(source, spec_renamed, coordinate_contract=_CONTRACT)
        .execute(prove=True)
    )
    zones_by_name = {z.name: z for z in res_renamed.zones}
    assert "coolant-left" in zones_by_name
    assert zones_by_name["coolant-left"].material_id == "water"
    assert zones_by_name["coolant-left"].region_role is RegionRole.FLUID

    # 3. Control with meshing_enabled=False must be refused!
    disabled_control = RegionControl(
        left_scope, "left", "void-mat", RegionRole.VOID, meshing_enabled=False
    )
    spec_disabled = _volume_specification(
        source, 4, "hexahedron", region_controls=(disabled_control,)
    )
    with pytest.raises(MeshingFailure) as exc_info:
        NativeMeshingProvider(case.options).plan(
            source, spec_disabled, coordinate_contract=_CONTRACT
        )
    assert exc_info.value.category is MeshingFailureCategory.UNSUPPORTED_COMBINATION


# ---------------------------------------------------------------------------
# 4. _native_implicit.py: 4.3 (maximum_deviation=None proof)
# ---------------------------------------------------------------------------


def test_adaptive_implicit_surface_and_volume_prove_with_none_maximum_deviation() -> None:
    """4.3: Adaptive implicit surface & volume with maximum_deviation=None certify cleanly."""
    geometry = phx.geometry.Sphere((0.0, 0.0, 0.0), 0.35).compile()
    domain_box = np.asarray(((-0.6, -0.6, -0.6), (0.6, 0.6, 0.6)), dtype=np.float64)
    policy = AdaptiveImplicitSurfacePolicy(
        relative_cell_diameter=0.12,
        root_tolerance=1e-8,
    )
    discovery = discover_adaptive_implicit_surface(
        geometry, domain=domain_box, policy=policy, source_id="implicit-none-dev"
    )
    source = NativeImplicitSource(
        geometry, "implicit-none-dev", "r1", discovery=discovery
    )

    # Surface route with maximum_deviation=None: both eager and deferred proof pass!
    surf_spec = SurfaceMeshingSpec(
        CellMeshingTarget(2, 3, CellFamilyPolicy(required=("triangle",))),
        MeshingScope.whole(source, 2),
        size_controls=(),
        maximum_deviation=None,
    )
    surf_plan = NativeMeshingProvider(
        NativeMeshingOptions("implicit_surface", implicit_policy=policy)
    ).plan(source, surf_spec, coordinate_contract=_CONTRACT_M)
    surf_deferred = surf_plan.execute(prove=False).prove()
    surf_eager = surf_plan.execute(prove=True)
    assert surf_deferred.certification is not None and surf_deferred.certification.passed
    assert surf_eager.certification is not None and surf_eager.certification.passed
    assert surf_deferred.certification.fidelity is not None
    assert surf_deferred.certification.fidelity.status == "certified"

    # Volume route with maximum_deviation=None: both eager and deferred proof pass!
    vol_spec = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("tetrahedron",))),
        MeshingScope.whole(source, 2),
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(
                MeshingScope.whole(source, 2), 0.25, strength=SizeControlStrength.SOFT
            ),
        ),
        maximum_deviation=None,
    )
    vol_plan = NativeMeshingProvider(
        NativeMeshingOptions(
            "implicit_adaptive_tetrahedral",
            implicit_policy=policy,
            volume_schedule=NativeVolumeSchedule(
                radius_edge_bound=None, minimum_dihedral_degrees=0.0
            ),
        )
    ).plan(source, vol_spec, coordinate_contract=_CONTRACT_M)
    vol_deferred = vol_plan.execute(prove=False).prove()
    vol_eager = vol_plan.execute(prove=True)
    assert vol_deferred.certification is not None and vol_deferred.certification.passed
    assert vol_eager.certification is not None and vol_eager.certification.passed


# ---------------------------------------------------------------------------
# 5. _layer_core_brep.py + _native.py: 4.6 (RegionControl scope rebinding)
# ---------------------------------------------------------------------------


def test_brep_layer_core_handoff_rebinds_region_control_scope() -> None:
    """4.6: Advancing-wall BRep layer/core accepts and publishes domain RegionControl."""
    model = brep_box(
        np.zeros(3), np.ones(3), coordinate_contract=_CONTRACT_M, source_id="layer-rc-box"
    )
    domain = MeshingDomain.from_brep(model)
    boundary = MeshingScope.whole(model, 2)
    region_scope = MeshingScope.whole(model, 3)
    layer_control = BoundaryLayerControl(
        boundary,
        LayerSchedule((0.01, 0.015)),
        route=BoundaryLayerRoute.ADVANCING,
        volume_scope=region_scope,
    )
    target = CellMeshingTarget(
        3,
        3,
        CellFamilyPolicy(
            required=("prism", "tetrahedron"),
            allowed_transitions=("pyramid",),
            allow_mixed=True,
        ),
    )
    options = NativeMeshingOptions(
        "cad_tetrahedral",
        volume_schedule=NativeVolumeSchedule(
            radius_edge_bound=8.0, minimum_dihedral_degrees=0.0
        ),
    )
    spec_plain = VolumeMeshingSpec(
        target,
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(boundary, 0.35, strength=SizeControlStrength.SOFT),
        ),
        layer_controls=(layer_control,),
        maximum_deviation=1e-3,
    )
    region_control = RegionControl(
        region_scope, domain.regions[0].name, "alloy-718", RegionRole.SOLID
    )
    spec_with_rc = VolumeMeshingSpec(
        target,
        boundary,
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(boundary, 0.35, strength=SizeControlStrength.SOFT),
        ),
        region_controls=(region_control,),
        layer_controls=(layer_control,),
        maximum_deviation=1e-3,
    )
    res_plain = (
        NativeMeshingProvider(options).plan(model, spec_plain).execute(prove=True)
    )
    plan_with_rc = NativeMeshingProvider(options).plan(model, spec_with_rc)
    res_with_rc = plan_with_rc.execute(prove=True)
    res_with_rc_deferred = plan_with_rc.execute(prove=False).prove()
    assert res_plain.certification is not None and res_plain.certification.passed
    assert res_with_rc.certification is not None and res_with_rc.certification.passed
    assert (
        res_with_rc_deferred.certification is not None
        and res_with_rc_deferred.certification.passed
    )
    assert res_with_rc.result_id == res_with_rc_deferred.result_id
    assert res_with_rc.mesh.mesh_id == res_plain.mesh.mesh_id
    assert res_with_rc.layer_core_carrier_witness is not None
    assert (
        res_with_rc.layer_core_carrier_witness.specification_id
        == res_with_rc.compliance.specification_id
    )
    assert any(
        zone.material_id == "alloy-718" and zone.region_role is RegionRole.SOLID
        for zone in res_with_rc.zones
    )


# ---------------------------------------------------------------------------
# 6. _native_voronoi.py: 4.8, 4.9, 4.10
# ---------------------------------------------------------------------------


def test_conforming_voronoi_deferred_proof_runs_builder_certify() -> None:
    """4.8: Deferred candidate.prove() publishes identical Voronoi proof diagnostics."""
    source = _plc_cube(source_id="voronoi-deferred-cube")
    spec = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        MeshingScope.whole(source, 2),
        VolumeFillStrategy.POLYHEDRAL,
        size_controls=(
            UniformSizeControl(
                MeshingScope.whole(source, 3), 0.45, strength=SizeControlStrength.SOFT
            ),
        ),
    )
    plan = NativeMeshingProvider(
        NativeMeshingOptions("plc_conforming_voronoi")
    ).plan(source, spec, coordinate_contract=_CONTRACT_M)
    candidate = plan.execute(prove=False)
    # Candidate alone skipped Builder::certify.
    assert "voronoi:certified" not in dict(candidate._construction.compliance.achieved)
    deferred = candidate.prove()
    eager = plan.execute(prove=True)
    achieved = dict(deferred.compliance.achieved)
    assert achieved["voronoi:certified"] == 1.0
    assert achieved["voronoi:open_cell_edges"] == 0.0
    assert achieved["voronoi:delaunay_violations"] == 0.0
    assert "voronoi:boundary_distance_bound_over_size" in achieved
    assert deferred.compliance.report_id == eager.compliance.report_id
    assert deferred.certification is not None and eager.certification is not None
    assert deferred.certification.report_id == eager.certification.report_id
    assert deferred.result_id == eager.result_id


def test_conforming_voronoi_preserves_and_enforces_protected_plc_features() -> None:
    """4.9: Protected PLC corners/curves are classified and gated against their own tolerance."""
    # 1. Axis-aligned cube: exact corner + exact curve pass and emit VERTEX/EDGE roles.
    cube = _plc_cube(source_id="voronoi-prot-cube")
    corner_scope = MeshingScope(
        cube.source_id,
        cube.source_revision,
        MeshingEntityKind.GEOMETRY,
        0,
        cube.scope_entity_set_id(0),
        np.asarray(cube.scope_entity_ids(0), dtype=np.int64)[:1],
    )
    edge_scope = MeshingScope(
        cube.source_id,
        cube.source_revision,
        MeshingEntityKind.GEOMETRY,
        1,
        cube.scope_entity_set_id(1),
        np.asarray(cube.scope_entity_ids(1), dtype=np.int64)[:1],
    )
    spec_exact = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        MeshingScope.whole(cube, 2),
        VolumeFillStrategy.POLYHEDRAL,
        size_controls=(
            UniformSizeControl(
                MeshingScope.whole(cube, 3), 0.45, strength=SizeControlStrength.SOFT
            ),
        ),
        protected_features=(
            ProtectedFeature(
                corner_scope, FeatureKind.CORNER, maximum_deviation=1e-9, hard=True
            ),
            ProtectedFeature(
                edge_scope, FeatureKind.CURVE, maximum_deviation=1e-9, hard=True
            ),
        ),
    )
    res_exact = (
        NativeMeshingProvider(NativeMeshingOptions("plc_conforming_voronoi"))
        .plan(cube, spec_exact, coordinate_contract=_CONTRACT_M)
        .execute(prove=True)
    )
    assert res_exact.certification is not None and res_exact.certification.passed
    assert any(
        GeometrySourceEntityRole.VERTEX in assoc.source_roles
        for assoc in res_exact.associations
    )
    assert any(
        GeometrySourceEntityRole.EDGE in assoc.source_roles
        for assoc in res_exact.associations
    )

    # 2. Oblique (rotated) PLC cube with loose whole-mesh tol 0.05 but tight curve tol 1e-7.
    rot = np.eye(3)
    for axis, angle in enumerate((0.3, 0.5, 0.7)):
        i, j = (k for k in range(3) if k != axis)
        turn = np.eye(3)
        turn[i, i] = turn[j, j] = math.cos(angle)
        turn[i, j], turn[j, i] = -math.sin(angle), math.sin(angle)
        rot = rot @ turn
    oblique = _plc_cube(
        transform=rot, triangulate=True, source_id="voronoi-prot-oblique"
    )
    oblique_edge_scope = MeshingScope(
        oblique.source_id,
        oblique.source_revision,
        MeshingEntityKind.GEOMETRY,
        1,
        oblique.scope_entity_set_id(1),
        np.asarray(oblique.scope_entity_ids(1), dtype=np.int64)[:1],
    )
    spec_tight_curve = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        MeshingScope.whole(oblique, 2),
        VolumeFillStrategy.POLYHEDRAL,
        size_controls=(
            UniformSizeControl(
                MeshingScope.whole(oblique, 3), 0.35, strength=SizeControlStrength.SOFT
            ),
        ),
        protected_features=(
            ProtectedFeature(
                oblique_edge_scope, FeatureKind.CURVE, maximum_deviation=1e-7, hard=True
            ),
        ),
        maximum_deviation=0.05,
    )
    with pytest.raises(MeshingFailure) as exc_info:
        NativeMeshingProvider(NativeMeshingOptions("plc_conforming_voronoi")).plan(
            oblique, spec_tight_curve, coordinate_contract=_CONTRACT_M
        ).execute(prove=True)
    assert exc_info.value.category in (
        MeshingFailureCategory.COMPLIANCE_FAILED,
        MeshingFailureCategory.ASSOCIATION_FAILED,
    )


def test_voronoi_and_octree_hex_validate_seed_coordinates() -> None:
    """4.10: Exterior region seeds and interior hole seeds are refused on Voronoi & octree."""
    cube = _plc_cube(source_id="seed-check-cube")
    provider_vor = NativeMeshingProvider(NativeMeshingOptions("plc_conforming_voronoi"))

    def _vor_spec(
        *,
        region_seeds: tuple[RegionSeed, ...] = (),
        hole_seeds: tuple[HoleSeed, ...] = (),
    ) -> VolumeMeshingSpec:
        return VolumeMeshingSpec(
            CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
            MeshingScope.whole(cube, 2),
            VolumeFillStrategy.POLYHEDRAL,
            size_controls=(
                UniformSizeControl(
                    MeshingScope.whole(cube, 3), 0.45, strength=SizeControlStrength.SOFT
                ),
            ),
            region_seeds=region_seeds,
            hole_seeds=hole_seeds,
        )

    # Interior region seed accepted and assigns material.
    res_in = provider_vor.plan(
        cube,
        _vor_spec(
            region_seeds=(
                RegionSeed(np.asarray((0.5, 0.5, 0.5)), "solid", "mat-a", RegionRole.SOLID),
            )
        ),
        coordinate_contract=_CONTRACT_M,
    ).execute(prove=False)
    assert res_in._construction.organization.zones[0].material_id == "mat-a"

    # Exterior region seed refused.
    with pytest.raises(MeshingFailure) as exc_ext:
        provider_vor.plan(
            cube,
            _vor_spec(
                region_seeds=(
                    RegionSeed(
                        np.asarray((2.0, 2.0, 2.0)), "solid", "mat-a", RegionRole.SOLID
                    ),
                )
            ),
            coordinate_contract=_CONTRACT_M,
        ).execute(prove=False)
    assert exc_ext.value.category is MeshingFailureCategory.REGION_RESOLUTION_FAILED

    # Interior hole seed refused; exterior hole seed accepted.
    with pytest.raises(MeshingFailure) as exc_hole:
        provider_vor.plan(
            cube,
            _vor_spec(
                hole_seeds=(
                    HoleSeed(np.asarray((0.5, 0.5, 0.5)), MeshingScope.whole(cube, 3)),
                )
            ),
            coordinate_contract=_CONTRACT_M,
        ).execute(prove=False)
    assert exc_hole.value.category is MeshingFailureCategory.REGION_RESOLUTION_FAILED

    cand_hole_out = provider_vor.plan(
        cube,
        _vor_spec(
            hole_seeds=(
                HoleSeed(np.asarray((2.0, 2.0, 2.0)), MeshingScope.whole(cube, 3)),
            )
        ),
        coordinate_contract=_CONTRACT_M,
    ).execute(prove=False)
    assert cand_hole_out.mesh.connectivity.cell_count > 0

    # Octree hex-dominant: exterior region seed refused, interior accepted.
    provider_oct = NativeMeshingProvider(NativeMeshingOptions("plc_octree_hex_dominant"))

    def _oct_spec(region_seeds: tuple[RegionSeed, ...]) -> VolumeMeshingSpec:
        return VolumeMeshingSpec(
            CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
            MeshingScope.whole(cube, 2),
            VolumeFillStrategy.HEX_DOMINANT_POLYHEDRAL_TRANSITION,
            size_controls=(
                UniformSizeControl(
                    MeshingScope.whole(cube, 3), 0.25, strength=SizeControlStrength.SOFT
                ),
            ),
            region_seeds=region_seeds,
        )

    res_oct_in = provider_oct.plan(
        cube,
        _oct_spec(
            (RegionSeed(np.asarray((0.5, 0.5, 0.5)), "solid", "mat-b", RegionRole.SOLID),)
        ),
        coordinate_contract=_CONTRACT_M,
    ).execute(prove=False)
    assert res_oct_in._construction.organization.zones[0].material_id == "mat-b"

    with pytest.raises(MeshingFailure) as exc_oct_out:
        provider_oct.plan(
            cube,
            _oct_spec(
                (RegionSeed(np.asarray((2.0, 2.0, 2.0)), "solid", "mat-b", RegionRole.SOLID),)
            ),
            coordinate_contract=_CONTRACT_M,
        ).execute(prove=False)
    assert exc_oct_out.value.category is MeshingFailureCategory.REGION_RESOLUTION_FAILED


# ---------------------------------------------------------------------------
# 7. _native_octree_hex.py: 4.18, 4.19, Audit A (NaN wall heights)
# ---------------------------------------------------------------------------


def test_octree_hex_rejects_edge_size_control_enforces_bounds_and_core_cap() -> None:
    """4.18 & 4.19: Edge size control refused; min/max bounds & core_maximum_size enforced."""
    cube = _plc_cube(source_id="octree-controls-cube")
    provider = NativeMeshingProvider(NativeMeshingOptions("plc_octree_hex_dominant"))
    wall = MeshingScope.whole(cube, 2)
    solid = MeshingScope.whole(cube, 3)

    # 4.18a: Edge-scoped uniform size control (dim 1) must be refused at preflight.
    edge_scope = MeshingScope(
        cube.source_id,
        cube.source_revision,
        MeshingEntityKind.GEOMETRY,
        1,
        cube.scope_entity_set_id(1),
        np.asarray(cube.scope_entity_ids(1), dtype=np.int64)[:1],
    )
    spec_edge = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        wall,
        VolumeFillStrategy.HEX_DOMINANT_POLYHEDRAL_TRANSITION,
        size_controls=(
            UniformSizeControl(solid, 0.25, strength=SizeControlStrength.SOFT),
            UniformSizeControl(edge_scope, 0.125, strength=SizeControlStrength.SOFT),
        ),
    )
    with pytest.raises(MeshingFailure) as exc_edge:
        provider.plan(cube, spec_edge, coordinate_contract=_CONTRACT_M)
    assert exc_edge.value.category is MeshingFailureCategory.UNSUPPORTED_COMBINATION

    # 4.18b: Hard minimum_size / maximum_size bounds are measured and gated.
    # For target=0.3 on unit cube, octree grid snaps to 0.25 -> violates minimum_size=0.3.
    hard_min_ctrl = UniformSizeControl(
        solid, 0.3, minimum_size=0.3, strength=SizeControlStrength.HARD
    )
    spec_bound = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        wall,
        VolumeFillStrategy.HEX_DOMINANT_POLYHEDRAL_TRANSITION,
        size_controls=(hard_min_ctrl,),
        size_compliance=SizeCompliancePolicy(
            absolute_tolerance=1e-4, relative_tolerance=1e-4
        ),
    )
    cand_bound = provider.plan(
        cube, spec_bound, coordinate_contract=_CONTRACT_M
    ).execute(prove=False)
    assert (
        f"minimum_size:{hard_min_ctrl.control_id}"
        in cand_bound._construction.compliance.issues
    )
    # Clipped boundary cells on rotated/scaled 0.9 box or max_size=0.25 with target=0.25:
    # Check maximum_size row is also recorded and enforced when exceeded.
    scaled_cube = _plc_cube(
        transform=np.diag((0.9, 0.9, 0.9)), source_id="octree-max-bound-cube"
    )
    hard_max_ctrl = UniformSizeControl(
        MeshingScope.whole(scaled_cube, 3),
        0.2,
        maximum_size=0.2,
        strength=SizeControlStrength.HARD,
    )
    spec_max_bound = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        MeshingScope.whole(scaled_cube, 2),
        VolumeFillStrategy.HEX_DOMINANT_POLYHEDRAL_TRANSITION,
        size_controls=(hard_max_ctrl,),
        size_compliance=SizeCompliancePolicy(
            absolute_tolerance=1e-4, relative_tolerance=1e-4
        ),
    )
    cand_max_bound = provider.plan(
        scaled_cube, spec_max_bound, coordinate_contract=_CONTRACT_M
    ).execute(prove=False)
    assert (
        f"size:{hard_max_ctrl.control_id}:maximum"
        in dict(cand_max_bound._construction.compliance.requested)
    )
    assert (
        f"size:{hard_max_ctrl.control_id}:maximum_cell_size"
        in dict(cand_max_bound._construction.compliance.achieved)
    )

    # 4.19: Layer core_maximum_size lowers the grid core size and audits compliance.
    layer_capped = BoundaryLayerControl(
        wall,
        LayerSchedule((0.02, 0.024)),
        route=BoundaryLayerRoute.PROVIDER,
        volume_scope=solid,
        core_maximum_size=0.25,
    )
    spec_capped = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        wall,
        VolumeFillStrategy.HEX_DOMINANT_POLYHEDRAL_TRANSITION,
        size_controls=(
            UniformSizeControl(solid, 0.5, strength=SizeControlStrength.SOFT),
        ),
        layer_controls=(layer_capped,),
    )
    cand_capped = provider.plan(
        cube, spec_capped, coordinate_contract=_CONTRACT_M
    ).execute(prove=False)
    achieved_cap = dict(cand_capped._construction.compliance.achieved)
    cap_key = f"layers:{layer_capped.control_id}:core_maximum_size"
    assert cap_key in achieved_cap
    assert achieved_cap[cap_key] <= 0.25 + 1e-9
    assert cand_capped._construction.compliance.passed

    # 4.19b: core_maximum_size below explicit boundary_size is refused at preflight.
    layer_too_small = BoundaryLayerControl(
        wall,
        LayerSchedule((0.02, 0.024)),
        route=BoundaryLayerRoute.PROVIDER,
        volume_scope=solid,
        core_maximum_size=0.0625,
    )
    spec_conflict = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        wall,
        VolumeFillStrategy.HEX_DOMINANT_POLYHEDRAL_TRANSITION,
        size_controls=(
            UniformSizeControl(solid, 0.25, strength=SizeControlStrength.SOFT),
            UniformSizeControl(wall, 0.125, strength=SizeControlStrength.SOFT),
        ),
        layer_controls=(layer_too_small,),
    )
    with pytest.raises(MeshingFailure) as exc_cap:
        provider.plan(cube, spec_conflict, coordinate_contract=_CONTRACT_M)
    assert exc_cap.value.category is MeshingFailureCategory.UNSUPPORTED_COMBINATION


def test_octree_hex_compliance_rejects_nan_degenerate_wall_heights() -> None:
    """Audit A: Zero-area lower wall face must fail compliance, never silently pass NaN."""
    cube = _plc_cube(source_id="octree-nan-layer")
    wall = MeshingScope.whole(cube, 2)
    solid = MeshingScope.whole(cube, 3)
    layer = BoundaryLayerControl(
        wall,
        LayerSchedule((0.1,)),
        route=BoundaryLayerRoute.PROVIDER,
        volume_scope=solid,
    )
    spec = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("polyhedron",))),
        wall,
        VolumeFillStrategy.HEX_DOMINANT_POLYHEDRAL_TRANSITION,
        size_controls=(
            UniformSizeControl(solid, 0.5, strength=SizeControlStrength.SOFT),
        ),
        layer_controls=(layer,),
    )
    # Build a single-cell HexDominant marked as a layer cell whose lower quad is collinear/zero-area.
    points = np.asarray(
        (
            (0.0, 0.0, 0.1),
            (1.0, 0.0, 0.1),
            (1.0, 1.0, 0.1),
            (0.0, 1.0, 0.1),
            # Degenerate zero-area lower wall face (all 4 points collinear on y=0, z=0).
            (0.0, 0.0, 0.0),
            (0.3, 0.0, 0.0),
            (0.6, 0.0, 0.0),
            (1.0, 0.0, 0.0),
        ),
        dtype=np.float64,
    )
    faces = (
        (0, 1, 2, 3),
        (4, 7, 6, 5),
        (0, 4, 5, 1),
        (1, 5, 6, 2),
        (2, 6, 7, 3),
        (3, 7, 4, 0),
    )
    native = meshcore.HexDominant(
        status=meshcore.MeshcoreStatus.OK,
        points=points,
        face_offsets=np.arange(0, 25, 4, dtype=np.int64),
        face_vertices=np.asarray(faces, dtype=np.int32).reshape(-1),
        face_owner=np.zeros(6, dtype=np.int32),
        face_neighbor=np.full(6, -1, dtype=np.int32),
        face_facets=np.arange(6, dtype=np.int32),
        cell_kinds=np.zeros(1, dtype=np.int32),
        cell_roles=np.asarray((2,), dtype=np.int32),  # _LAYER
        cell_vertex_offsets=np.asarray((0, 8), dtype=np.int64),
        cell_vertices=np.arange(8, dtype=np.int32),
        vertex_triangles=np.full(8, -1, dtype=np.int32),
        vertex_kinds=np.zeros(8, dtype=np.int32),
        stats=np.zeros(26, dtype=np.float64),
    )
    published = octree_publish(native)
    report = octree_compliance(spec, published)
    assert not report.passed
    assert any("degenerate_wall_face" in issue for issue in report.issues)
    # Zero NaN/Inf values may leak into achieved compliance rows.
    assert all(math.isfinite(val) for _, val in report.achieved)


# ---------------------------------------------------------------------------
# 8. _native_periodic.py, _native_periodic_size.py, _native.py: 4.11, 4.12, 4.17, Audit A
# ---------------------------------------------------------------------------


def _periodic_2d_source(
    *, owner_local: bool = False
) -> tuple[NativePeriodicSource, PeriodicPointOrbits]:
    cell = PeriodicCell(np.asarray(((1.0, 0.2), (0.3, 1.1)), dtype=np.float64))
    fractional = np.asarray(
        ((0.11, 0.13), (0.58, 0.17), (0.31, 0.62), (0.84, 0.77)),
        dtype=np.float64,
    )
    orbits = PeriodicPointOrbits(
        cell,
        np.asarray(cell.cartesian(fractional), dtype=np.float64),
        np.asarray((91, 4, 53, 17), dtype=np.int64),
    )
    source = NativePeriodicSource(
        orbits,
        "periodic-audit-2d",
        "r1",
        point_owner_ranks=np.zeros((4,), dtype=np.int32) if owner_local else None,
    )
    return source, orbits


@pytest.mark.parametrize("owner_local", (False, True), ids=["serial", "owner-local"])
def test_periodic_rejects_high_order_and_mixed_required_families(
    owner_local: bool,
) -> None:
    """4.11: Both serial and owner-local periodic routes reject P2 and mixed required families."""
    source, _ = _periodic_2d_source(owner_local=owner_local)
    domain_scope = MeshingScope.whole(source, 2)
    size_scope = (
        domain_scope if owner_local else MeshingScope.whole(source, 0)
    )
    size_ctrl = UniformSizeControl(
        size_scope, 0.7, strength=SizeControlStrength.SOFT
    )
    options = NativeMeshingOptions("periodic_delaunay")

    spec_p2 = SurfaceMeshingSpec(
        CellMeshingTarget(
            2, 2, CellFamilyPolicy(required=("triangle",)), geometry_order=2
        ),
        domain_scope,
        size_controls=(size_ctrl,),
    )
    with pytest.raises(ValueError, match="geometry_order=1"):
        prepare_native_periodic(source, spec_p2, options, _CONTRACT_M)

    spec_mixed = SurfaceMeshingSpec(
        CellMeshingTarget(
            2,
            2,
            CellFamilyPolicy(
                required=("triangle", "quadrilateral"), allow_mixed=True
            ),
        ),
        domain_scope,
        size_controls=(size_ctrl,),
    )
    with pytest.raises(ValueError, match="only the corresponding simplex family"):
        prepare_native_periodic(source, spec_mixed, options, _CONTRACT_M)


def _periodic_square_2d_source() -> NativePeriodicSource:
    cell = PeriodicCell(np.eye(2, dtype=np.float64))
    points = np.asarray(
        ((0.125, 0.125), (0.625, 0.125), (0.125, 0.625), (0.625, 0.625)),
        dtype=np.float64,
    )
    orbits = PeriodicPointOrbits(cell, points, np.asarray((7, 3, 11, 5), dtype=np.int64))
    return NativePeriodicSource(orbits, "periodic-square-2d", "r1")


def test_periodic_triangle_enforces_hard_quality_target_minimum_angle() -> None:
    """4.12: Hard MeshQualityTarget minimum angle gates non-equilateral periodic triangles."""
    source = _periodic_square_2d_source()
    domain_scope = MeshingScope.whole(source, 2)
    size_ctrl = UniformSizeControl(
        MeshingScope.whole(source, 0), 0.5, strength=SizeControlStrength.SOFT
    )
    provider = NativeMeshingProvider(NativeMeshingOptions("periodic_delaunay"))
    # First measure achieved angle under a soft target.
    soft_spec = SurfaceMeshingSpec(
        CellMeshingTarget(2, 2, CellFamilyPolicy(required=("triangle",))),
        domain_scope,
        size_controls=(size_ctrl,),
        size_compliance=SizeCompliancePolicy(),
        quality_target=MeshQualityTarget(minimum_angle=0.9, hard=False),
    )
    soft_result = provider.plan(
        source, soft_spec, coordinate_contract=_CONTRACT_M
    ).execute(prove=True)
    achieved_angle = dict(soft_result.compliance.achieved)["minimum_angle"]
    assert 0.0 < achieved_angle < math.pi / 3.0

    # Request a hard target strictly above achieved_angle and below pi/3 -> MUST FAIL!
    requested_angle = min(math.pi / 3.0 - 1e-3, achieved_angle + 0.05)
    assert requested_angle > achieved_angle
    hard_spec = SurfaceMeshingSpec(
        CellMeshingTarget(2, 2, CellFamilyPolicy(required=("triangle",))),
        domain_scope,
        size_controls=(size_ctrl,),
        size_compliance=SizeCompliancePolicy(),
        quality_target=MeshQualityTarget(minimum_angle=requested_angle, hard=True),
    )
    with pytest.raises(MeshingFailure) as exc_info:
        provider.plan(source, hard_spec, coordinate_contract=_CONTRACT_M).execute(
            prove=True
        )
    assert exc_info.value.category is MeshingFailureCategory.COMPLIANCE_FAILED
    assert "minimum_angle" in str(exc_info.value)


def test_periodic_size_compliance_distinguishes_soft_and_hard_controls() -> None:
    """4.17: Soft periodic size misses stay diagnostic; hard misses fail compliance."""
    source = _periodic_square_2d_source()
    domain_scope = MeshingScope.whole(source, 2)
    vertex_scope = MeshingScope.whole(source, 0)
    provider = NativeMeshingProvider(NativeMeshingOptions("periodic_delaunay"))

    # Square half-unit lattice has edges 0.5 and diagonal 0.5*sqrt(2) ~= 0.7071, which
    # misses the tight [0.49, 0.51] min/max band -> diagnostic under SOFT, fails under HARD.
    def _spec(strength: SizeControlStrength) -> SurfaceMeshingSpec:
        return SurfaceMeshingSpec(
            CellMeshingTarget(2, 2, CellFamilyPolicy(required=("triangle",))),
            domain_scope,
            size_controls=(
                UniformSizeControl(
                    vertex_scope,
                    0.5,
                    minimum_size=0.49,
                    maximum_size=0.51,
                    strength=strength,
                ),
            ),
            size_compliance=SizeCompliancePolicy(
                absolute_tolerance=1e-4, relative_tolerance=1e-4
            ),
        )

    soft_cand = provider.plan(
        source, _spec(SizeControlStrength.SOFT), coordinate_contract=_CONTRACT_M
    ).execute(prove=False)
    hard_cand = provider.plan(
        source, _spec(SizeControlStrength.HARD), coordinate_contract=_CONTRACT_M
    ).execute(prove=False)

    assert soft_cand._construction.compliance.issues == ()
    assert len(soft_cand._construction.compliance.achieved) >= 2
    assert len(hard_cand._construction.compliance.issues) >= 1
    with pytest.raises(MeshingFailure) as exc_info:
        hard_cand.prove()
    assert exc_info.value.category is MeshingFailureCategory.COMPLIANCE_FAILED


def test_native_provider_refuses_mismatched_route_schedules_when_route_is_none() -> None:
    """Audit A: Mismatched route schedules under route=None are refused, not silently dropped."""
    cube = _plc_cube(source_id="mismatch-opt-cube")
    spec = VolumeMeshingSpec(
        CellMeshingTarget(3, 3, CellFamilyPolicy(required=("tetrahedron",))),
        MeshingScope.whole(cube, 2),
        VolumeFillStrategy.SIMPLEX,
        size_controls=(
            UniformSizeControl(
                MeshingScope.whole(cube, 2), 0.5, strength=SizeControlStrength.SOFT
            ),
        ),
    )
    for bad_options in (
        NativeMeshingOptions(structured_schedule=NativeStructuredSchedule()),
        NativeMeshingOptions(polyhedral_schedule=NativePolyhedralSchedule()),
        NativeMeshingOptions(hex_core_fraction=0.5),
    ):
        with pytest.raises(MeshingFailure) as exc_info:
            NativeMeshingProvider(bad_options).plan(
                cube, spec, coordinate_contract=_CONTRACT_M
            )
        assert exc_info.value.category is MeshingFailureCategory.UNSUPPORTED_COMBINATION
