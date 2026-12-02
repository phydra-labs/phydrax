"""Native CAD solid route: one ``cad_mesh_solid`` call to the candidate.

CAD volume plans construct here at every proof level: curves, faces and the
fixed-boundary volume (geometry order 1 or 2) come from one native call and
become the candidate mesh as exported. ``prove()`` certifies that candidate
with the native verifiers (:mod:`phydrax.meshing._native_cad_certificate`)
on the boundary chart realization the call exported.

The native stage already adopts its PLC recovery as a tetrahedral mesh,
refines and improves it, so the exported final arrays become a
:class:`CellMesh` directly (as the PLC route's ``_make_construction`` does)
rather than through ``TetMesh3D.from_recovery``.

Patch and region controls and region/hole seeds are honored on the native
candidate: boundary triangles group by their native source face and zones by
tetrahedron region through the PLC route's organization substrate
(:func:`~._native_volume.source_organization`), and seeds are classified by an
exact point-in-shell test against the candidate surface. Multiple solids
require the exact planar regional source proof. Protected features, layer
controls, and unsupported sources keep the existing route
(:func:`cad_solid_support_issues`).

The candidate's compliance reports no achieved source deviation: the bound is
V3's, in the certificate.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from ..._bvh import bvh_overlap_pair_blocks, prepare_bvh
from ..._meshcore import (
    cad_geometry_evaluate,
    cad_mesh,
    cad_mesh_solid,
    CadEntityKind,
    CadGeometryQuantity,
    CadModel,
    CadProximityControl,
    CadSolidResult,
    CadSurfaceResult,
    exact_orient3d,
    MeshcoreStatus,
)
from ...discretization._cell_geometry import CellGeometrySpec
from ...discretization._cell_mesh import CellMesh
from ...discretization._reference_cell import reference_cell_topology
from ...discretization._topology import sorted_unique_rows
from ...discretization.fem._reference import (
    cubic_tetrahedron_geometry_element,
    FiniteElementSpec,
    lagrange_element,
)
from ...geometry.brep._native_bundle import (
    cad_bundle_support_issues,
    cad_geometry_bundle,
)
from ...typing import checked
from .._association import GeometryAssociation
from .._certification_schedule import MeshCertificationSchedule
from .._contracts import MeshingFailure, MeshingFailureCategory, MeshingFailureEvidence
from .._native_cad_certificate import (
    native_cad_wall_feature_supported,
    NativeCadSurfaceWitness,
)
from .._native_cad_records import _native_cad_regional_surface, native_cad_records
from .._native_cad_shell import source_shell
from .._native_construction import (
    NativeCertificationRequest,
    NativeMeshConstruction,
    NativeMeshOrganization,
)
from .._result import MeshingComplianceReport
from .._sizing import (
    CAD_CHART_SURFACE_SIZE,
    ProximitySizeControl,
    size_statistic,
    SizeControlStrength,
    stored_circumradius_measures,
    triangle_circumradii,
    UniformSizeControl,
)
from .._volume_generation import (
    _shape_targets_gated,
    NativeVolumeSchedule,
    PLC_SEARCH_BUDGET,
)
from ._native import _PreparedDirectBRepCadVolume
from ._native_cad_volume import (
    _domain_scope_rows,
    _region_row,
    cad_facet_regions,
    cad_patch_control_rows,
    cad_region_seeds,
)
from ._native_volume import source_organization, SourceOrganizationLayout


# Native cell edge order (phx_mc_cad_quadratic_nodes): 01 02 03 12 13 23.
_NATIVE_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
_BLOCK = "native-cad-tetrahedra"


@checked
def cad_solid_support_issues(
    prepared: _PreparedDirectBRepCadVolume, /
) -> tuple[str, ...]:
    """Why a prepared CAD volume cannot take the native route."""
    issues: list[str] = []
    specification = prepared.specification
    if specification.layer_controls:
        issues.append("layer controls take the layer/core route")
    schedule = prepared.options.volume_schedule
    if schedule is not None and schedule.plc_search_budget != PLC_SEARCH_BUDGET:
        issues.append(
            "nondefault PLC search budget requires the PLC volume recovery route"
        )
    tolerance = specification.maximum_deviation
    if specification.protected_features and (
        tolerance is None
        or any(
            not native_cad_wall_feature_supported(prepared.domain, feature, tolerance)
            for feature in specification.protected_features
        )
    ):
        issues.append("protected features need their own deviation and evidence")
    issues.extend(cad_bundle_support_issues(prepared.domain))
    if len(prepared.domain.regions) > 1 and not issues:
        if specification.target.geometry_order != 1:
            issues.append("regional native CAD proof requires affine tetrahedra")
        else:
            refusal = source_shell(prepared.domain).refusal
            if refusal is not None:
                issues.append(f"regional native CAD source proof refused: {refusal}")
    return tuple(issues)


def _quadratic_geometry(cell_kind: str, solid: CadSolidResult, /) -> CellGeometrySpec:
    """P2 map of the native edge nodes: vertex DOFs name points, edge DOFs nodes."""
    volume = solid.volume
    element = lagrange_element(cell_kind, 2)
    vertices = np.asarray(reference_cell_topology(cell_kind).vertices, dtype=np.float64)
    nodes = np.asarray(element.reference_nodes, dtype=np.float64)
    point_count = volume.points.shape[0]
    cells = np.asarray(volume.tetrahedra, dtype=np.int64)
    cell_edges = np.asarray(volume.cell_edges, dtype=np.int64)
    route = np.empty((cells.shape[0], nodes.shape[0]), dtype=np.int32)
    for dof, node in enumerate(nodes):
        corner = np.flatnonzero(np.all(vertices == node, axis=1))
        if corner.size:
            route[:, dof] = cells[:, int(corner[0])]
            continue
        slot = next(
            row
            for row, (a, b) in enumerate(_NATIVE_EDGES)
            if np.array_equal(0.5 * (vertices[a] + vertices[b]), node)
        )
        route[:, dof] = point_count + cell_edges[:, slot]
    coordinates = np.concatenate(
        (np.asarray(volume.points, dtype=np.float64), volume.nodes), axis=0
    )
    return CellGeometrySpec({_BLOCK: element}, {_BLOCK: route}, coordinates)


def _cubic_geometry(cell_kind: str, solid: CadSolidResult, /) -> CellGeometrySpec:
    volume = solid.volume
    extra = volume.cubic_cell_nodes
    count = volume.points.shape[0]
    additional = volume.cubic_nodes.shape[0]
    if (
        additional == 0
        or count + additional > np.iinfo(np.int32).max
        or extra.shape != (volume.tetrahedra.shape[0], 16)
        or np.any(extra < 0)
        or np.any(extra >= additional)
    ):
        raise ValueError("Native cubic CAD coordinates have an incompatible node bank.")
    route = np.empty((volume.tetrahedra.shape[0], 20), dtype=np.int32)
    route[:, :4] = volume.tetrahedra
    route[:, 4:] = count + extra
    return CellGeometrySpec(
        {_BLOCK: cubic_tetrahedron_geometry_element(cell_kind)},
        {_BLOCK: route},
        np.concatenate((volume.points, volume.cubic_nodes)),
    )


def _size_compliance(
    prepared: _PreparedDirectBRepCadVolume,
    solid: CadSolidResult,
    issues: list[str],
    requested: list[tuple[str, float]],
    achieved: list[tuple[str, float]],
    /,
) -> None:
    """Size statistics of each face size control on its boundary triangles.

    The target statistics judge the circumradius the CAD face stage bounds
    on the stored coordinates (``CAD_CHART_SURFACE_SIZE``: R <= h / sqrt(2)
    up to the rounding allowance); ``maximum_size`` bounds the longest
    boundary edge.
    """
    from ._native_cad_volume import _domain_scope_rows

    specification = prepared.specification
    policy = specification.size_compliance
    surface = solid.surface
    points = np.asarray(solid.volume.points, dtype=np.float64)
    triangles = np.asarray(surface.triangles, dtype=np.int64)
    patches = np.asarray(surface.triangle_patches, dtype=np.int64)
    declaration = CAD_CHART_SURFACE_SIZE
    for control in specification.size_controls:
        # Proximity controls report their own rows (_proximity_compliance).
        if isinstance(control, ProximitySizeControl):
            continue
        if not isinstance(control, UniformSizeControl):
            issues.append(f"size_control:{control.control_id}:unsupported")
            continue
        rows = _domain_scope_rows(prepared.domain, control.scope, 2)
        faces = triangles[np.isin(patches, rows)]
        if faces.shape[0] == 0:
            issues.append(f"size_control:{control.control_id}:no_boundary_faces")
            continue
        radii = triangle_circumradii(points, faces)
        measures = stored_circumradius_measures(points, faces)
        for statistic in policy.target_statistics:
            value = size_statistic(radii, statistic)
            key = f"size:{control.control_id}:{statistic}_circumradius"
            requested.append((key, declaration.bound_factor * control.target_size))
            achieved.append((key, value))
            if control.strength is SizeControlStrength.HARD and declaration.exceeds(
                measures, statistic, control.target_size, policy
            ):
                issues.append(key)
        if control.minimum_size is not None or control.maximum_size is not None:
            edges = sorted_unique_rows(
                np.sort(faces[:, ((0, 1), (1, 2), (2, 0))], axis=2).reshape((-1, 2))
            )
            lengths = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
            if control.minimum_size is not None:
                minimum = float(np.min(lengths))
                key = f"size:{control.control_id}:minimum"
                requested.append((key, control.minimum_size))
                achieved.append((key, minimum))
                if (
                    control.strength is SizeControlStrength.HARD
                    and minimum < control.minimum_size
                ):
                    issues.append(key)
            if control.maximum_size is not None:
                maximum = float(np.max(lengths))
                key = f"size:{control.control_id}:maximum"
                requested.append((key, control.maximum_size))
                achieved.append((key, maximum))
                if (
                    control.strength is SizeControlStrength.HARD
                    and maximum > control.maximum_size
                ):
                    issues.append(key)


def _triangle_distances(
    queries: np.ndarray, corners: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each query to the nearest triangle and that triangle's row.

    The closest point of each triangle by its Voronoi region (Ericson,
    Real-Time Collision Detection 5.1.5), queries in blocks.
    """
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    ab, ac, bc = b - a, c - a, c - b
    distance = np.empty((queries.shape[0],), dtype=np.float64)
    nearest = np.empty((queries.shape[0],), dtype=np.int64)
    block = max(1, 2**22 // max(1, corners.shape[0]))
    for start in range(0, queries.shape[0], block):
        p = queries[start : start + block, None, :]
        ap, bp, cp = p - a, p - b, p - c
        d1, d2 = np.sum(ab * ap, axis=2), np.sum(ac * ap, axis=2)
        d3, d4 = np.sum(ab * bp, axis=2), np.sum(ac * bp, axis=2)
        d5, d6 = np.sum(ab * cp, axis=2), np.sum(ac * cp, axis=2)
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        with np.errstate(divide="ignore", invalid="ignore"):
            total = va + vb + vc
            v, w = vb / total, vc / total
            closest = a + v[..., None] * ab + w[..., None] * ac
            edge_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            closest = np.where(
                ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[..., None],
                b + edge_bc[..., None] * bc,
                closest,
            )
            closest = np.where(
                ((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None],
                a + (d2 / (d2 - d6))[..., None] * ac,
                closest,
            )
            closest = np.where(
                ((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None],
                a + (d1 / (d1 - d3))[..., None] * ab,
                closest,
            )
        closest = np.where(((d6 >= 0) & (d5 <= d6))[..., None], c, closest)
        closest = np.where(((d3 >= 0) & (d4 <= d3))[..., None], b, closest)
        closest = np.where(((d1 <= 0) & (d2 <= 0))[..., None], a, closest)
        lengths = np.linalg.norm(p - closest, axis=2)
        rows = np.argmin(lengths, axis=1)
        nearest[start : start + block] = rows
        distance[start : start + block] = lengths[np.arange(rows.size), rows]
    return distance, nearest


def _triangle_normals(points: np.ndarray, triangles: np.ndarray, /) -> np.ndarray:
    corners = points[triangles]
    return np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])


def _surface_proxy_deviations(
    model: CadModel,
    points: np.ndarray,
    surface: CadSurfaceResult,
    tolerance: float,
    /,
) -> np.ndarray:
    """Each boundary triangle's deviation bound from its face.

    The sag of its circumcircle (radius R) on the osculating sphere of the
    largest principal curvature kappa at its defined corners,
    kappa R^2 / (1 + sqrt(1 - kappa^2 R^2)), at most the tolerance
    (cad_proximity.hpp, proxy_deviation): the native field's own bound.
    """
    triangles = np.asarray(surface.triangles, dtype=np.int64)
    patches = np.asarray(surface.triangle_patches, dtype=np.int64)
    uv = np.asarray(surface.triangle_uv, dtype=np.float64).reshape((-1, 3, 2))
    kappa = np.zeros((triangles.shape[0],), dtype=np.float64)
    defined = np.zeros((triangles.shape[0],), dtype=np.bool_)
    for face in np.unique(patches):
        rows = np.flatnonzero(patches == face)
        corners = uv[rows].reshape((-1, 2))

        def evaluate(parameters: np.ndarray, face: int = int(face)) -> np.ndarray:
            return cad_geometry_evaluate(
                model,
                CadEntityKind.SURFACE,
                face,
                parameters,
                CadGeometryQuantity.DIFFERENTIAL,
            )

        # Model corners (dimension 0, poles among them) are evaluated one by
        # one: one the evaluation refuses (a pole's chart edge) is undefined,
        # like a non-finite curvature.
        single = np.asarray(surface.vertex_dimensions)[triangles[rows]].reshape(-1) == 0
        differential = np.full((corners.shape[0], 8), np.nan)
        if (~single).any():
            differential[~single] = evaluate(corners[~single])
        for row in np.flatnonzero(single):
            try:
                differential[row] = evaluate(corners[row : row + 1])[0]
            except ValueError:
                continue
        curvature = np.abs(differential[:, 6:8]).max(axis=1).reshape((-1, 3))
        finite = np.isfinite(curvature)
        kappa[rows] = np.where(finite, curvature, 0.0).max(axis=1)
        defined[rows] = finite.any(axis=1)
    radius = triangle_circumradii(points, triangles)
    kr = kappa * radius
    with np.errstate(invalid="ignore"):
        sag = kappa * radius**2 / (1.0 + np.sqrt(1.0 - kr**2))
    return np.where(defined & (kr < 1.0), np.minimum(sag, tolerance), tolerance)


def _proxy_deviations(
    model: CadModel, solid: CadSolidResult, tolerance: float, /
) -> np.ndarray:
    return _surface_proxy_deviations(
        model,
        np.asarray(solid.volume.points, dtype=np.float64),
        solid.surface,
        tolerance,
    )


def _face_corners(model: CadModel, rows: np.ndarray, /) -> set[int]:
    """The model corners on the given faces (curve ends and poles)."""
    corners: set[int] = set()
    offsets = np.asarray(model.loop_use_offsets, dtype=np.int64)
    for loop, face in enumerate(np.asarray(model.loop_surfaces, dtype=np.int64)):
        if face not in rows:
            continue
        for use in range(int(offsets[loop]), int(offsets[loop + 1])):
            entity = int(model.use_entities[use])
            if int(model.use_kinds[use]) == 0:
                corners.update(int(x) for x in model.curve_corners[entity])
            else:
                corners.add(entity)
    return corners


def _proximity_controls(
    prepared: _PreparedDirectBRepCadVolume, model: CadModel, /
) -> tuple[tuple[ProximitySizeControl, CadProximityControl], ...]:
    """The specification's proximity controls over model face rows.

    Scopes that touch (share a corner or curve) have a gap reaching zero, so
    a control on them must declare ``minimum_size`` (Gmsh refuses touching
    scopes outright).
    """
    from ._native_cad_volume import _domain_scope_rows

    result = []
    for control in prepared.specification.size_controls:
        if not isinstance(control, ProximitySizeControl):
            continue
        source = _domain_scope_rows(prepared.domain, control.source_scope, 2)
        target = _domain_scope_rows(prepared.domain, control.target_scope, 2)
        if control.minimum_size is None and _face_corners(model, source) & _face_corners(
            model, target
        ):
            raise MeshingFailure(
                MeshingFailureCategory.INVALID_SPECIFICATION,
                "ProximitySizeControl scopes touch, so their gap reaches zero; "
                "declare minimum_size for the native CAD solid route.",
                stage="size_field_resolution",
            )
        result.append(
            (
                control,
                CadProximityControl(
                    tuple(int(x) for x in source),
                    tuple(int(x) for x in target),
                    control.elements_per_gap,
                    control.minimum_size,
                    control.maximum_size,
                    control.opposite_normals_only,
                ),
            )
        )
    return tuple(result)


def _proximity_compliance(
    solid: CadSolidResult,
    controls: tuple[tuple[ProximitySizeControl, CadProximityControl], ...],
    deviations: np.ndarray,
    requested: list[tuple[str, float]],
    achieved: list[tuple[str, float]],
    /,
) -> None:
    """Each proximity control's statement on its scoped boundary triangles.

    The control's size at a triangle is the local gap at its centroid (the
    distance to the other scope's boundary triangles less that triangle's
    deviation bound, the native field's lower bound) over elements_per_gap,
    clamped to its bounds; the CAD face stage's statement is the
    circumradius bound R <= size / sqrt(2) (``CAD_CHART_SURFACE_SIZE``), so a
    triangle's ratio is R over that bound. Rows: the requested
    elements_per_gap and bounds; the smallest gap estimate, the largest ratio
    and the elements per gap it achieves. The gap is an estimate, not a
    certified bound: the sag bound takes the curvature at the proxy
    triangle's corners only, so on a curved scope it can understate the
    deviation. The rows are therefore report-only and raise no issue, even
    for a HARD control.
    """
    factor = CAD_CHART_SURFACE_SIZE.bound_factor
    points = np.asarray(solid.volume.points, dtype=np.float64)
    triangles = np.asarray(solid.surface.triangles, dtype=np.int64)
    patches = np.asarray(solid.surface.triangle_patches, dtype=np.int64)
    normals = _triangle_normals(points, triangles)
    radii = triangle_circumradii(points, triangles)
    for control, native in controls:
        key = f"proximity:{control.control_id}"
        requested.append((f"{key}:elements_per_gap", float(control.elements_per_gap)))
        for name, bound in (
            ("minimum_size", control.minimum_size),
            ("maximum_size", control.maximum_size),
        ):
            if bound is not None:
                requested.append((f"{key}:{name}", bound))
        gaps_eligible: list[np.ndarray] = []
        ratios_eligible: list[np.ndarray] = []
        elements_per_gap_eligible: list[np.ndarray] = []
        for own, other in (
            (native.source_faces, native.target_faces),
            (native.target_faces, native.source_faces),
        ):
            mine = np.flatnonzero(np.isin(patches, own))
            theirs = np.flatnonzero(np.isin(patches, other))
            if mine.size == 0 or theirs.size == 0:
                continue
            centroids = points[triangles[mine]].mean(axis=1)
            distance, nearest = _triangle_distances(centroids, points[triangles[theirs]])
            gap = np.maximum(0.0, distance - deviations[theirs[nearest]])
            if control.opposite_normals_only:
                facing = np.sum(normals[mine] * normals[theirs[nearest]], axis=1) < 0.0
                eligible = facing & np.isfinite(gap)
            else:
                eligible = np.isfinite(gap)
            if not np.any(eligible):
                continue
            gap_e = gap[eligible]
            radii_e = radii[mine[eligible]]
            size = np.clip(
                gap_e / control.elements_per_gap,
                0.0 if control.minimum_size is None else control.minimum_size,
                np.inf if control.maximum_size is None else control.maximum_size,
            )
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios_eligible.append(radii_e / (factor * size))
                # Measure achieved elements per gap from the unclamped physical
                # gap and each triangle's realized size (R / factor).
                elements_per_gap_eligible.append((factor * gap_e) / radii_e)
            gaps_eligible.append(gap_e)
        eligible_count = sum(values.size for values in gaps_eligible)
        achieved.append((f"{key}:eligible_pairs", float(eligible_count)))
        if eligible_count == 0:
            continue
        gap = np.concatenate(gaps_eligible)
        ratio = np.concatenate(ratios_eligible)
        epg = np.concatenate(elements_per_gap_eligible)
        finite_ratio = ratio[np.isfinite(ratio)]
        largest = float(np.max(finite_ratio)) if finite_ratio.size else 0.0
        achieved.extend(
            (
                (f"{key}:gap_estimate", float(np.min(gap))),
                (f"{key}:maximum_circumradius_ratio", largest),
            )
        )
        finite_epg = epg[np.isfinite(epg)]
        if finite_epg.size:
            achieved.append(
                (f"{key}:minimum_elements_per_gap", float(np.min(finite_epg)))
            )


def _cell_quality(points: np.ndarray, cells: np.ndarray, /) -> tuple[np.ndarray, ...]:
    """Per cell: the smallest dihedral angle (degrees) and the radius-edge ratio."""
    corners = points[cells]
    smallest = np.full((cells.shape[0],), np.inf, dtype=np.float64)
    for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
        k, m = (x for x in range(4) if x not in (i, j))
        e = corners[:, j] - corners[:, i]
        e_norm = np.linalg.norm(e, axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            e = e / e_norm
            u = corners[:, k] - corners[:, i]
            v = corners[:, m] - corners[:, i]
            u -= np.sum(u * e, axis=1, keepdims=True) * e
            v -= np.sum(v * e, axis=1, keepdims=True) * e
            denom = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
            cosine = np.sum(u * v, axis=1) / denom
        angle = np.where(
            np.isfinite(cosine),
            np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))),
            0.0,
        )
        smallest = np.minimum(smallest, angle)
    edges = corners[:, 1:] - corners[:, :1]
    rhs = 0.5 * np.sum(edges**2, axis=2)
    det = np.linalg.det(edges)
    nonsingular = np.isfinite(det) & (np.abs(det) > 0.0)
    radius = np.full((cells.shape[0],), np.inf, dtype=np.float64)
    if np.any(nonsingular):
        try:
            center = np.linalg.solve(edges[nonsingular], rhs[nonsingular, :, None])[
                ..., 0
            ]
            radius[nonsingular] = np.linalg.norm(center, axis=1)
        except np.linalg.LinAlgError:
            for row in np.flatnonzero(nonsingular):
                try:
                    center_row = np.linalg.solve(edges[row], rhs[row])
                    radius[row] = float(np.linalg.norm(center_row))
                except np.linalg.LinAlgError:
                    radius[row] = np.inf
    shortest = np.min(
        np.linalg.norm(
            corners[:, (0, 0, 0, 1, 1, 2)] - corners[:, (1, 2, 3, 2, 3, 3)], axis=2
        ),
        axis=1,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(shortest > 0.0, radius / shortest, np.inf)
    return smallest, ratio


def _thin_region_findings(
    model: CadModel,
    solid: CadSolidResult,
    sizes: np.ndarray,
    deviations: np.ndarray,
    radius_edge_bound: float | None,
    minimum_dihedral_degrees: float,
    /,
) -> list[str]:
    """Input findings: unmet cells in a region thinner than the targets allow at h.

    A cell in a slab of thickness t that stands on a boundary triangle of
    circumradius rho has its apex within t of the triangle's plane. Its best
    placement, an equilateral triangle with the apex over its circumcenter
    at height t, has radius-edge ratio sqrt(rho^2 + t^2) / (2 t) and
    dihedral atan(2 t / rho) at the base edges; the radius-edge bound B and
    the dihedral target theta then need rho <= t sqrt(4 B^2 - 1) and
    rho <= 2 t / tan(theta), i.e. t >= rho / k with
    k = min(sqrt(4 B^2 - 1), 2 / tan(theta)) (B = 2, theta = 15.5 deg: k =
    sqrt(15)). At the requested size h the face stage's triangles reach
    rho = h / sqrt(2) (``CAD_CHART_SURFACE_SIZE``), so the targets allow a
    thickness t >= h / (sqrt(2) k) at h. An unmet cell's thickness is taken
    through its centroid c: with A the nearest boundary face and B the
    nearest other face whose nearest triangle faces A's, the two faces come
    within d(c, A) + d(c, B) of each other plus the two triangles' deviation
    bounds (_proxy_deviations), an upper bound t+ of the local thickness. A
    face pair is reported when some unmet cell there has t+ below the
    thickness its faces' smaller h allows.
    """
    bound = np.inf if radius_edge_bound is None else float(radius_edge_bound)
    theta = np.radians(float(minimum_dihedral_degrees))
    k = min(
        np.sqrt(4.0 * bound**2 - 1.0),
        2.0 / np.tan(theta) if theta > 0.0 else np.inf,
    )
    if not np.isfinite(k):
        return []
    volume = solid.volume
    points = np.asarray(volume.points, dtype=np.float64)
    cells = np.asarray(volume.tetrahedra, dtype=np.int64)
    dihedral, ratio = _cell_quality(points, cells)
    unmet = (dihedral < float(minimum_dihedral_degrees)) | (ratio > bound)
    if not unmet.any():
        return []
    centroids = points[cells[unmet]].mean(axis=1)
    triangles = np.asarray(solid.surface.triangles, dtype=np.int64)
    patches = np.asarray(solid.surface.triangle_patches, dtype=np.int64)
    normals = _triangle_normals(points, triangles)
    factor = float(CAD_CHART_SURFACE_SIZE.bound_factor)
    faces = np.unique(patches)
    distance = np.empty((centroids.shape[0], faces.size))
    nearest = np.empty((centroids.shape[0], faces.size), dtype=np.int64)
    for column, face in enumerate(faces):
        rows = np.flatnonzero(patches == face)
        found, row = _triangle_distances(centroids, points[triangles[rows]])
        distance[:, column], nearest[:, column] = found, rows[row]
    regions: dict[tuple[int, int], list[float]] = {}
    for cell in range(centroids.shape[0]):
        order = np.argsort(distance[cell], kind="stable")
        first = nearest[cell, order[0]]
        for column in order[1:]:
            other = nearest[cell, column]
            if np.dot(normals[first], normals[other]) >= 0.0:
                continue
            thickness = (
                distance[cell, order[0]]
                + distance[cell, column]
                + deviations[first]
                + deviations[other]
            )
            low, high = sorted((int(faces[order[0]]), int(faces[column])))
            pair = (low, high)
            needed = factor * float(min(sizes[pair[0]], sizes[pair[1]])) / k
            if thickness < needed:
                entry = regions.setdefault(pair, [0.0, 0.0, needed])
                entry[0] += 1.0
                entry[1] = max(entry[1], thickness)
            break
    findings = []
    for (a, b), (count, thickness, required) in sorted(regions.items()):
        findings.append(
            f"input_thin_region_below_volume_targets:faces={a},{b}:"
            f"unmet_cells={int(count)}:thickness_at_most={float(thickness)!r}:"
            f"thickness_needed={float(required)!r}:"
            f"size={float(min(sizes[a], sizes[b]))!r}:"
            "the volume targets are unattainable in this region at the requested "
            "size; a ProximitySizeControl on these faces or relaxed targets "
            "resolve it"
        )
    return findings


def _has_zero_proximity_gap(
    model: CadModel,
    sizes: np.ndarray,
    deviation: float,
    proximity: tuple[tuple[ProximitySizeControl, CadProximityControl], ...],
    /,
) -> bool:
    """Confirm whether an unclamped proximity control reaches a zero gap bound."""
    unclamped = tuple(
        (control, native) for control, native in proximity if control.minimum_size is None
    )
    if not unclamped:
        return False
    try:
        proxy = cad_mesh(
            model,
            sizes,
            np.full(sizes.shape, deviation, dtype=np.float64),
            np.full((model.curve_nodes.size,), deviation, dtype=np.float64),
        )
    except ValueError:
        return False
    points = np.asarray(proxy.points, dtype=np.float64)
    triangles = np.asarray(proxy.triangles, dtype=np.int64)
    if triangles.shape[0] == 0:
        return False
    patches = np.asarray(proxy.triangle_patches, dtype=np.int64)
    normals = _triangle_normals(points, triangles)
    deviations = _surface_proxy_deviations(model, points, proxy, float(deviation))
    for control, native in unclamped:
        for own, other in (
            (native.source_faces, native.target_faces),
            (native.target_faces, native.source_faces),
        ):
            mine = np.flatnonzero(np.isin(patches, own))
            theirs = np.flatnonzero(np.isin(patches, other))
            if mine.size == 0 or theirs.size == 0:
                continue
            own_vertices = np.unique(triangles[mine].reshape(-1))
            vertex_dist, vertex_near = _triangle_distances(
                points[own_vertices], points[triangles[theirs]]
            )
            zero_rows = np.flatnonzero(
                vertex_dist - deviations[theirs[vertex_near]] <= 0.0
            )
            if zero_rows.size:
                if not control.opposite_normals_only:
                    return True
                incident_by_vertex: dict[int, list[int]] = {}
                for tri_row, corners in zip(
                    mine.tolist(), triangles[mine].tolist(), strict=True
                ):
                    for corner in corners:
                        incident_by_vertex.setdefault(corner, []).append(tri_row)
                for row in zero_rows.tolist():
                    v_idx = int(own_vertices[row])
                    t_row = int(theirs[vertex_near[row]])
                    incident = incident_by_vertex[v_idx]
                    if np.any(np.sum(normals[incident] * normals[t_row], axis=1) < 0.0):
                        return True
    return False


@checked
def construct_cad_solid(prepared: _PreparedDirectBRepCadVolume, /) -> CadSolidResult:
    """One native ``cad_mesh_solid`` call for the prepared CAD volume.

    Face sizes are the boundary preparation's per-face sizes, the source
    tolerance is the request's ``maximum_deviation`` on every face and curve,
    and the volume targets are the route's volume schedule. A native refusal
    (UNRESOLVED without cells) raises; unmet quality targets are compliance
    issues.
    """
    domain = prepared.domain
    specification = prepared.specification
    schedule = prepared.options.volume_schedule
    deviation = specification.maximum_deviation
    boundary = prepared.boundary_request
    if schedule is None or deviation is None or cad_solid_support_issues(prepared):
        raise ValueError("The prepared CAD volume has no native route.")
    domain.require_current(domain.source_id, domain.source_revision)
    sizes = np.asarray(boundary.size_values, dtype=np.float64)
    model = cad_geometry_bundle(domain).model
    order = specification.target.geometry_order
    proximity = _proximity_controls(prepared, model)
    try:
        return cad_mesh_solid(
            model,
            sizes,
            np.full(sizes.shape, deviation, dtype=np.float64),
            np.full((model.curve_nodes.size,), deviation, dtype=np.float64),
            radius_edge_bound=(
                np.inf
                if schedule.radius_edge_bound is None
                else schedule.radius_edge_bound
            ),
            min_dihedral_degrees=schedule.minimum_dihedral_degrees,
            min_relative_determinant=schedule.minimum_relative_determinant,
            geometry_order=order,
            proximity_controls=tuple(native for _, native in proximity),
            sampled_minimum_scaled_jacobian=prepared.options.sampled_minimum_scaled_jacobian,
            sampled_minimum_determinant_ratio=prepared.options.sampled_minimum_determinant_ratio,
            maximum_dihedral_degrees=prepared.options.cad_maximum_dihedral_degrees,
        )
    except ValueError as error:
        if not _has_zero_proximity_gap(model, sizes, float(deviation), proximity):
            raise
        # The native field refuses a zero size: a gap lower bound reaching
        # zero (the scopes within the deviation of each other) without a
        # minimum_size.
        raise MeshingFailure(
            MeshingFailureCategory.INVALID_SPECIFICATION,
            "The native CAD solid refused its proximity size field (a "
            "ProximitySizeControl gap bound reaches zero without minimum_size): "
            f"{error}",
            stage="size_field_resolution",
        ) from error


@lru_cache(maxsize=16)
def _bernstein_tet_basis_table(
    degree: int, ref_nodes_bytes: bytes, node_count: int, /
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cached tetrahedron Bernstein Vandermonde, multi-indices, and multinomial coeffs."""
    reference_nodes = np.frombuffer(ref_nodes_bytes, dtype=np.float64).reshape(
        (node_count, 3)
    )
    bary = np.column_stack(
        (
            1.0 - np.sum(reference_nodes, axis=1),
            reference_nodes[:, 0],
            reference_nodes[:, 1],
            reference_nodes[:, 2],
        )
    )
    multi_indices_list = [
        (a0, a1, a2, degree - a0 - a1 - a2)
        for a0 in range(degree + 1)
        for a1 in range(degree + 1 - a0)
        for a2 in range(degree + 1 - a0 - a1)
    ]
    multi_indices = np.asarray(multi_indices_list, dtype=np.int64)
    fact_p = math.factorial(degree)
    coeffs = np.asarray(
        [
            fact_p
            / (
                math.factorial(a0)
                * math.factorial(a1)
                * math.factorial(a2)
                * math.factorial(a3)
            )
            for a0, a1, a2, a3 in multi_indices_list
        ],
        dtype=np.float64,
    )
    vandermonde = np.empty((node_count, multi_indices.shape[0]), dtype=np.float64)
    for col, (a0, a1, a2, a3) in enumerate(multi_indices_list):
        vandermonde[:, col] = (
            coeffs[col]
            * (bary[:, 0] ** a0)
            * (bary[:, 1] ** a1)
            * (bary[:, 2] ** a2)
            * (bary[:, 3] ** a3)
        )
    vandermonde.setflags(write=False)
    multi_indices.setflags(write=False)
    coeffs.setflags(write=False)
    return vandermonde, multi_indices, coeffs


def _bernstein_tet_eval(
    degree: int,
    multi_indices: np.ndarray,
    coeffs: np.ndarray,
    xi: np.ndarray,
    /,
    *,
    need_grads: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Vectorized pure-NumPy Bernstein basis values and optional gradients on tetrahedra."""
    count = xi.shape[0]
    bary = np.column_stack((1.0 - np.sum(xi, axis=1), xi[:, 0], xi[:, 1], xi[:, 2]))
    powers = np.empty((count, 4, degree + 1), dtype=np.float64)
    powers[:, :, 0] = 1.0
    for power in range(1, degree + 1):
        powers[:, :, power] = powers[:, :, power - 1] * bary
    a0 = multi_indices[:, 0]
    a1 = multi_indices[:, 1]
    a2 = multi_indices[:, 2]
    a3 = multi_indices[:, 3]
    p0 = powers[:, 0, a0]
    p1 = powers[:, 1, a1]
    p2 = powers[:, 2, a2]
    p3 = powers[:, 3, a3]
    values = coeffs[None, :] * p0 * p1 * p2 * p3
    if not need_grads:
        return values, None
    d0 = (
        np.where(a0 > 0, coeffs * a0, 0.0)[None, :]
        * powers[:, 0, np.maximum(a0 - 1, 0)]
        * p1
        * p2
        * p3
    )
    d1 = (
        np.where(a1 > 0, coeffs * a1, 0.0)[None, :]
        * p0
        * powers[:, 1, np.maximum(a1 - 1, 0)]
        * p2
        * p3
    )
    d2 = (
        np.where(a2 > 0, coeffs * a2, 0.0)[None, :]
        * p0
        * p1
        * powers[:, 2, np.maximum(a2 - 1, 0)]
        * p3
    )
    d3 = (
        np.where(a3 > 0, coeffs * a3, 0.0)[None, :]
        * p0
        * p1
        * p2
        * powers[:, 3, np.maximum(a3 - 1, 0)]
    )
    grads = np.stack((d1 - d0, d2 - d0, d3 - d0), axis=2)
    return values, grads


def _reference_simplex_lattice(divisions: int, /) -> np.ndarray:
    points = [
        (i / divisions, j / divisions, k / divisions)
        for i in range(divisions + 1)
        for j in range(divisions + 1 - i)
        for k in range(divisions + 1 - i - j)
    ]
    return np.asarray(points, dtype=np.float64)


def _solve_3x3_batch(
    matrices: np.ndarray, rhs: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Solve batched 3x3 linear systems, marking singular or non-finite rows false."""
    count = matrices.shape[0]
    solutions = np.zeros((count, 3), dtype=np.float64)
    det = np.linalg.det(matrices)
    solvable = np.isfinite(det) & (np.abs(det) > 0.0)
    ok = np.zeros((count,), dtype=np.bool_)
    if not np.any(solvable):
        return solutions, ok
    try:
        solved = np.linalg.solve(matrices[solvable], rhs[solvable, :, None])[..., 0]
        solutions[solvable] = solved
        ok[solvable] = np.all(np.isfinite(solved), axis=1)
    except np.linalg.LinAlgError:
        for row in np.flatnonzero(solvable).tolist():
            try:
                solved_row = np.linalg.solve(matrices[row], rhs[row])
            except np.linalg.LinAlgError:
                continue
            if np.all(np.isfinite(solved_row)):
                solutions[row] = solved_row
                ok[row] = True
    return solutions, ok


def _bvh_overlap_pairs_all(
    first_min: np.ndarray,
    first_max: np.ndarray,
    second_min: np.ndarray,
    second_max: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    first_bvh = prepare_bvh(first_min, first_max, dtype=np.float64)
    second_bvh = prepare_bvh(second_min, second_max, dtype=np.float64)
    first_parts: list[np.ndarray] = []
    second_parts: list[np.ndarray] = []
    for left, right in bvh_overlap_pair_blocks(
        first_bvh, second_bvh, include_touching=True
    ):
        first_parts.append(left)
        second_parts.append(right)
    if not first_parts:
        empty = np.empty((0,), dtype=np.int64)
        return empty, empty
    return np.concatenate(first_parts), np.concatenate(second_parts)


def _invert_curved_tetrahedra_batch(
    degree: int,
    multi_indices: np.ndarray,
    coeffs: np.ndarray,
    cand_bezier: np.ndarray,
    cand_nodes: np.ndarray,
    cand_seeds: np.ndarray,
    lattice_ref: np.ndarray,
    lattice_bernstein: np.ndarray,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    """Batch-invert curved tetrahedron maps F(xi) == seed in vectorized NumPy."""
    count = cand_seeds.shape[0]
    solved_mask = np.zeros((count,), dtype=np.bool_)
    solved_xi = np.zeros((count, 3), dtype=np.float64)
    if count == 0:
        return solved_mask, solved_xi
    corners = cand_nodes[:, :4, :]
    scale = np.max(np.linalg.norm(cand_nodes - corners[:, :1, :], axis=2), axis=1)
    valid_scale = np.isfinite(scale) & (scale > 0.0)
    if not np.any(valid_scale):
        return solved_mask, solved_xi
    residual_tol = 1e-11 * scale

    # 1. Affine inverse clamped into the reference tetrahedron.
    affine_edges = np.transpose(corners[:, 1:, :] - corners[:, :1, :], (0, 2, 1))
    affine_xi, affine_ok = _solve_3x3_batch(affine_edges, cand_seeds - corners[:, 0, :])
    start1 = np.clip(affine_xi, 0.0, 1.0)

    # 2. Closest point on a dense reference simplex lattice.
    sampled = lattice_bernstein[None, :, :] @ cand_bezier
    closest = np.argmin(np.sum((sampled - cand_seeds[:, None, :]) ** 2, axis=2), axis=1)
    start2 = lattice_ref[closest]

    def run_newton(initial_xi: np.ndarray, run_mask: np.ndarray) -> None:
        active = np.flatnonzero(run_mask)
        if not active.size:
            return
        xi = initial_xi[active].copy()
        for _ in range(25):
            vals, grads = _bernstein_tet_eval(
                degree, multi_indices, coeffs, xi, need_grads=True
            )
            if grads is None:
                raise RuntimeError("Curved Newton step requires Bernstein gradients.")
            bez = cand_bezier[active]
            pos = (vals[:, None, :] @ bez)[:, 0, :]
            diff = cand_seeds[active] - pos
            err = np.linalg.norm(diff, axis=1)
            done = err <= residual_tol[active]
            if np.any(done):
                done_rows = active[done]
                solved_mask[done_rows] = True
                solved_xi[done_rows] = xi[done]
            rem = ~done
            if not np.any(rem):
                return
            active = active[rem]
            xi = xi[rem]
            bez = bez[rem]
            grads = grads[rem]
            diff = diff[rem]
            err = err[rem]
            jac = np.transpose(bez, (0, 2, 1)) @ grads
            step, step_ok = _solve_3x3_batch(jac, diff)
            if not np.any(step_ok):
                return
            active = active[step_ok]
            xi = xi[step_ok]
            bez = bez[step_ok]
            err = err[step_ok]
            step = step[step_ok]
            searching = np.ones((active.size,), dtype=np.bool_)
            improved = np.zeros((active.size,), dtype=np.bool_)
            next_xi = xi.copy()
            for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
                cand_pos = np.flatnonzero(searching)
                if not cand_pos.size:
                    break
                trial = xi[cand_pos] + alpha * step[cand_pos]
                in_range = np.max(np.abs(trial), axis=1) <= 8.0
                if not np.any(in_range):
                    continue
                eval_pos = cand_pos[in_range]
                trial_in = trial[in_range]
                t_vals, _ = _bernstein_tet_eval(
                    degree, multi_indices, coeffs, trial_in, need_grads=False
                )
                t_pos = (t_vals[:, None, :] @ bez[eval_pos])[:, 0, :]
                t_err = np.linalg.norm(cand_seeds[active[eval_pos]] - t_pos, axis=1)
                better = t_err < err[eval_pos]
                if np.any(better):
                    good = eval_pos[better]
                    next_xi[good] = trial_in[better]
                    improved[good] = True
                    searching[good] = False
            if not np.any(improved):
                return
            active = active[improved]
            xi = next_xi[improved]
        if active.size:
            vals, _ = _bernstein_tet_eval(
                degree, multi_indices, coeffs, xi, need_grads=False
            )
            pos = (vals[:, None, :] @ cand_bezier[active])[:, 0, :]
            done = (
                np.linalg.norm(cand_seeds[active] - pos, axis=1) <= residual_tol[active]
            )
            if np.any(done):
                done_rows = active[done]
                solved_mask[done_rows] = True
                solved_xi[done_rows] = xi[done]

    run_newton(start1, valid_scale & affine_ok)
    run_newton(start2, valid_scale & ~solved_mask)
    return solved_mask, solved_xi


def _affine_tet_seed_holders(
    points: np.ndarray,
    cells: np.ndarray,
    cell_global_rows: np.ndarray,
    seeds: np.ndarray,
    surface: set[tuple[int, ...]],
    /,
) -> tuple[list[list[int]], list[bool]]:
    """Classify seeds against affine tetrahedra via AABB BVH + exact orient3d."""
    seed_count = seeds.shape[0]
    holders: list[list[int]] = [[] for _ in range(seed_count)]
    on_surface = [False] * seed_count
    if seed_count == 0 or cells.shape[0] == 0:
        return holders, on_surface
    tet_verts = points[cells]
    tet_min = np.min(tet_verts, axis=1)
    tet_max = np.max(tet_verts, axis=1)
    cand_seeds, cand_locals = _bvh_overlap_pairs_all(seeds, seeds, tet_min, tet_max)
    if not cand_seeds.size:
        return holders, on_surface
    faces = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
    unique_locals, inverse_locals = np.unique(cand_locals, return_inverse=True)
    sub_cells = cells[unique_locals]
    expected = [
        exact_orient3d(
            points[sub_cells[:, face[0]]],
            points[sub_cells[:, face[1]]],
            points[sub_cells[:, face[2]]],
            points[sub_cells[:, slot]],
        ).astype(np.int64)
        for slot, face in enumerate(faces)
    ]
    pair_cells = cells[cand_locals]
    pair_points = seeds[cand_seeds]
    signs = np.stack(
        [
            exact_orient3d(
                points[pair_cells[:, face[0]]],
                points[pair_cells[:, face[1]]],
                points[pair_cells[:, face[2]]],
                pair_points,
            ).astype(np.int64)
            * expected[slot][inverse_locals]
            for slot, face in enumerate(faces)
        ],
        axis=1,
    )
    inside = np.flatnonzero(np.all(signs >= 0, axis=1))
    for hit in inside.tolist():
        seed_row = int(cand_seeds[hit])
        local = int(cand_locals[hit])
        cell_idx = int(cell_global_rows[local])
        holders[seed_row].append(cell_idx)
        for slot in np.flatnonzero(signs[hit] == 0).tolist():
            if tuple(sorted(cells[local, list(faces[slot])].tolist())) in surface:
                on_surface[seed_row] = True
    return holders, on_surface


def _curved_seed_regions(
    solid: CadSolidResult,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    seeds: np.ndarray,
    /,
) -> np.ndarray:
    """Classify seeds against the emitted high-order (P2/P3) curved tetrahedra."""
    elements, routes, coordinates = geometry.resolve(mesh)
    element = elements[0]
    if not isinstance(element, FiniteElementSpec):
        raise TypeError("Curved CAD seed classification requires FiniteElementSpec.")
    route = np.asarray(routes[0], dtype=np.int64)
    coords = np.asarray(coordinates, dtype=np.float64)
    volume = solid.volume
    cells = np.asarray(volume.tetrahedra, dtype=np.int64)
    regions = np.asarray(volume.tetrahedron_regions, dtype=np.int64)
    surface = {
        tuple(sorted(triangle))
        for triangle in np.asarray(solid.surface.triangles, dtype=np.int64).tolist()
    }
    faces = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
    cell_nodes = coords[route]
    ref_nodes = np.ascontiguousarray(element.reference_nodes, dtype=np.float64)
    bary_ref = np.column_stack(
        (
            1.0 - np.sum(ref_nodes, axis=1),
            ref_nodes[:, 0],
            ref_nodes[:, 1],
            ref_nodes[:, 2],
        )
    )
    linear_nodes = np.transpose(
        np.transpose(cell_nodes[:, :4], (0, 2, 1)) @ bary_ref.T, (0, 2, 1)
    )
    is_curved = np.max(np.abs(cell_nodes - linear_nodes), axis=(1, 2)) > 0.0
    affine_rows = np.flatnonzero(~is_curved)
    curved_rows = np.flatnonzero(is_curved)
    affine_points = np.asarray(volume.points, dtype=np.float64)
    seeds_f64 = np.asarray(seeds, dtype=np.float64)
    holders, on_surface = _affine_tet_seed_holders(
        affine_points, cells[affine_rows], affine_rows, seeds_f64, surface
    )
    if curved_rows.size and seeds_f64.shape[0]:
        vandermonde, multi_indices, coeffs = _bernstein_tet_basis_table(
            element.degree, ref_nodes.tobytes(), ref_nodes.shape[0]
        )
        curved_nodes = cell_nodes[curved_rows]
        node_count = ref_nodes.shape[0]
        rhs = np.transpose(curved_nodes, (1, 0, 2)).reshape((node_count, -1))
        bezier = np.transpose(
            np.linalg.solve(vandermonde, rhs).reshape((node_count, curved_rows.size, 3)),
            (1, 0, 2),
        )
        box_min = np.min(bezier, axis=1)
        box_max = np.max(bezier, axis=1)
        margin = 1e-9 * np.maximum(1.0, np.max(box_max - box_min, axis=1, keepdims=True))
        cand_seeds, cand_locals = _bvh_overlap_pairs_all(
            seeds_f64, seeds_f64, box_min - margin, box_max + margin
        )
        if cand_seeds.size:
            lattice_ref = _reference_simplex_lattice(4)
            lattice_bernstein, _ = _bernstein_tet_eval(
                element.degree, multi_indices, coeffs, lattice_ref, need_grads=False
            )
            solved_mask, solved_xi = _invert_curved_tetrahedra_batch(
                element.degree,
                multi_indices,
                coeffs,
                bezier[cand_locals],
                curved_nodes[cand_locals],
                seeds_f64[cand_seeds],
                lattice_ref,
                lattice_bernstein,
            )
            bary_tol = 1e-9
            for pair_idx in np.flatnonzero(solved_mask).tolist():
                xi = solved_xi[pair_idx]
                bary = np.asarray(
                    (1.0 - xi[0] - xi[1] - xi[2], xi[0], xi[1], xi[2]),
                    dtype=np.float64,
                )
                if not np.all(bary >= -bary_tol):
                    continue
                seed_row = int(cand_seeds[pair_idx])
                cell_idx = int(curved_rows[cand_locals[pair_idx]])
                holders[seed_row].append(cell_idx)
                for slot in np.flatnonzero(bary <= bary_tol).tolist():
                    if (
                        tuple(sorted(cells[cell_idx, list(faces[slot])].tolist()))
                        in surface
                    ):
                        on_surface[seed_row] = True
    result = np.full((seeds_f64.shape[0],), -1, dtype=np.int64)
    for row, seed in enumerate(seeds_f64):
        if not holders[row]:
            continue
        if on_surface[row] or np.unique(regions[holders[row]]).size != 1:
            raise MeshingFailure(
                MeshingFailureCategory.REGION_RESOLUTION_FAILED,
                f"Native CAD seed {seed.tolist()!r} lies on the certified surface.",
                provider_code="plc_source_invalid_seed",
                stage="volume_meshing",
            )
        result[row] = int(regions[holders[row][0]])
    return result


def _seed_regions(
    solid: CadSolidResult,
    seeds: np.ndarray,
    /,
    *,
    mesh: CellMesh | None = None,
    geometry: CellGeometrySpec | None = None,
) -> np.ndarray:
    """Source region row holding each seed point, -1 outside the solid.

    For affine solids, exact orientation predicates against the closed corner
    tetrahedra classify each seed. For curved (P2/P3) solids, seeds are
    classified against the emitted curved tetrahedron maps (Bernstein hull
    culling and map inversion). A seed on a surface triangle has no unambiguous
    side and is refused (as the PLC recovery refuses a seed on a constrained
    face).
    """
    volume = solid.volume
    has_curved = volume.nodes.size > 0 or volume.cubic_nodes.size > 0
    if has_curved:
        if mesh is None or geometry is None:
            raise ValueError(
                "High-order CAD seed classification requires the emitted mesh and curved geometry."
            )
        return _curved_seed_regions(solid, mesh, geometry, seeds)
    coordinates = np.asarray(volume.points, dtype=np.float64)
    cells = np.asarray(volume.tetrahedra, dtype=np.int64)
    regions = np.asarray(volume.tetrahedron_regions, dtype=np.int64)
    surface = {
        tuple(sorted(triangle))
        for triangle in np.asarray(solid.surface.triangles, dtype=np.int64).tolist()
    }
    seeds_f64 = np.asarray(seeds, dtype=np.float64)
    holders, on_surface = _affine_tet_seed_holders(
        coordinates,
        cells,
        np.arange(cells.shape[0], dtype=np.int64),
        seeds_f64,
        surface,
    )
    result = np.full((seeds_f64.shape[0],), -1, dtype=np.int64)
    for row, seed in enumerate(seeds_f64):
        if not holders[row]:
            continue
        if on_surface[row] or np.unique(regions[holders[row]]).size != 1:
            raise MeshingFailure(
                MeshingFailureCategory.REGION_RESOLUTION_FAILED,
                f"Native CAD seed {seed.tolist()!r} lies on the certified surface.",
                # The PLC recovery refuses a seed on a constrained face.
                provider_code="plc_source_invalid_seed",
                stage="volume_meshing",
            )
        result[row] = int(regions[holders[row][0]])
    return result


def _check_seeds(
    prepared: _PreparedDirectBRepCadVolume,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    solid: CadSolidResult,
    /,
) -> None:
    """Region seeds must lie in their region and hole seeds outside the solid.

    A single-region seed classification is the source's own: a hole seed in
    a source region would leak through its bounding faces, and a region seed
    elsewhere contradicts them, both refused as the PLC recovery refuses
    them (REGION_LEAK, INCONSISTENT_REGIONS). Outside the solid every seed
    is in the void, as on the existing route: a hole seed there is a no-op
    and a region seed leaks, wherever it lies relative to the hull.
    """
    domain = prepared.domain
    specification = prepared.specification
    for seed in specification.hole_seeds:
        _domain_scope_rows(domain, seed.scope, 3)
    points = [
        np.asarray(seed.point, dtype=np.float64)
        for seed in (*specification.region_seeds, *specification.hole_seeds)
    ]
    if not points:
        return
    if any(point.shape != (3,) for point in points):
        raise ValueError("CAD volume seeds must be three-dimensional points.")
    found = _seed_regions(solid, np.stack(points), mesh=mesh, geometry=geometry)
    expected = [
        _region_row(domain, seed.region_name) for seed in specification.region_seeds
    ] + [-1] * len(specification.hole_seeds)
    for point, region, wanted in zip(points, found.tolist(), expected, strict=True):
        if region == wanted:
            continue
        located = "outside the solid" if region < 0 else f"in region {region}"
        raise MeshingFailure(
            MeshingFailureCategory.REGION_RESOLUTION_FAILED,
            f"Native CAD {'hole' if wanted < 0 else 'region'} seed "
            f"{point.tolist()!r} lies {located}"
            + ("" if wanted < 0 else f", not in its source region {wanted}")
            + ".",
            # The PLC recovery's codes: a void label meeting a region leaks,
            # two regions are inconsistent.
            provider_code=(
                "plc_source_region_leak"
                if region < 0 or wanted < 0
                else "plc_source_inconsistent_regions"
            ),
            stage="volume_meshing",
        )


def _organization(
    prepared: _PreparedDirectBRepCadVolume,
    mesh: CellMesh,
    geometry: CellGeometrySpec,
    solid: CadSolidResult,
    associations: tuple[GeometryAssociation, ...],
    /,
) -> NativeMeshOrganization:
    """Source-face patches, region zones and region evidence (PLC substrate).

    Boundary triangles group by their native source face; zones are the
    tetrahedron regions. Controls and seeds are the existing route's
    (``_native_cad_volume``), mapped to the same source rows.
    """
    domain = prepared.domain
    specification = prepared.specification
    _check_seeds(prepared, mesh, geometry, solid)
    facet_regions = cad_facet_regions(domain)
    surface = solid.surface
    patches, zones, labels, evidence = source_organization(
        domain,
        SourceOrganizationLayout(
            mesh,
            tuple(domain.entity_id(3, row) for row in range(len(domain.regions))),
            tuple(tuple(path) for path in domain.region_source_occurrences),
            np.asarray(solid.volume.tetrahedron_regions, dtype=np.int64),
            tuple(domain.entity_id(2, row) for row in range(len(domain.patches))),
            tuple(tuple(path) for path in domain.source_occurrences[2]),
            facet_regions,
            np.asarray(surface.triangles, dtype=np.int64),
            np.asarray(surface.triangle_patches, dtype=np.int64),
            np.asarray(surface.curve_edges, dtype=np.int64).reshape((-1, 2)),
        ),
        tuple(
            zip(
                (control.name for control in specification.patch_controls),
                cad_patch_control_rows(domain, specification, facet_regions),
                strict=True,
            )
        ),
        specification.region_controls,
        cad_region_seeds(domain, specification),
    )
    return NativeMeshOrganization(
        patches=patches,
        zones=zones,
        labels=labels,
        associations=associations,
        region_boundary_evidence=evidence,
    )


def _cad_failure_evidence(
    solid: CadSolidResult, deviation: float, /, *, volume_recovery: bool
) -> MeshingFailureEvidence:
    curves = solid.surface.curve_failures
    faces = solid.surface.face_failures
    initial_faces = solid.surface.initial_face_failures
    achieved = {
        "unresolved_curve_intervals": float(curves.size),
        "face_findings": float(faces.size),
    }
    if solid.surface.surface_refinement_retries:
        achieved["surface_refinement_retries"] = float(
            solid.surface.surface_refinement_retries
        )
        achieved["initial_face_findings"] = float(initial_faces.size)
    findings: list[str] = []
    for kind, field, bank in (
        ("curve", "curve", curves),
        ("face", "face", faces),
        ("initial_face", "face", initial_faces),
    ):
        fields = bank.dtype.names
        if fields is None:
            raise RuntimeError("Native CAD failure banks require named fields.")
        for row in bank:
            count_key = f"{kind}_{int(row[field])}_findings"
            achieved[count_key] = achieved.get(count_key, 0.0) + 1.0
            findings.append(
                f"{kind}_finding:"
                + ":".join(f"{name}={row[name].tolist()!r}" for name in fields)
            )
    if volume_recovery:
        stats = solid.volume.stats[0]
        for name in ("recovery_attempts", "recovery_status", "recovery_reason"):
            achieved[name] = float(stats[name])
    return MeshingFailureEvidence(
        requested_quantities={"maximum_deviation": deviation},
        achieved_quantities=achieved,
        checkpoint="cad_volume_recovery"
        if volume_recovery
        else "cad_surface_construction",
        logical_findings=findings,
    )


def _cad_surface_failure(solid: CadSolidResult, deviation: float, /) -> MeshingFailure:
    curves = solid.surface.curve_failures
    faces = solid.surface.face_failures
    if faces.size:
        row = faces[0]
        first = (
            f"; first face {int(row['face'])}, reason {int(row['reason'])}, "
            f"triangle {int(row['triangle'])}, refusal {int(row['refusal_kind'])}"
        )
    elif curves.size:
        first = f"; first unresolved interval on curve {int(curves[0]['curve'])}"
    else:
        first = ""
    return MeshingFailure(
        MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
        "Native CAD surface construction did not reach volume recovery "
        f"(status {solid.status.name}, {curves.size} unresolved curve "
        f"intervals and {faces.size} face findings{first}).",
        provider_code="native_cad_surface_unresolved",
        stage="surface_meshing",
        evidence=_cad_failure_evidence(solid, deviation, volume_recovery=False),
    )


def _cad_solid_compliance(
    prepared: _PreparedDirectBRepCadVolume,
    schedule: NativeVolumeSchedule,
    deviation: float,
    solid: CadSolidResult,
    model: CadModel,
    proximity: tuple[tuple[ProximitySizeControl, CadProximityControl], ...],
    sizes: np.ndarray,
    /,
) -> MeshingComplianceReport:
    """Report forced and unforced quality misses without treating a constructed volume as a certificate."""
    specification = prepared.specification
    order = specification.target.geometry_order
    stats = solid.volume.stats[0]
    # Unmet cells split per cell: forced by the input (a rim wedge below the
    # dihedral target explains every failure of the cell) or not; only the
    # unforced ones are an issue.
    forced = int(stats["unmet_forced_cells"])
    unforced = int(stats["unmet_unforced_cells"])
    quadratic = stats["quadratic"]
    quadratic_unresolved = int(quadratic["final_invalid"]) + int(
        quadratic["final_unresolved"]
    )
    issues: list[str] = []
    gated = _shape_targets_gated(schedule)
    mapped_shape = (
        (
            "sampled_minimum_scaled_jacobian",
            prepared.options.sampled_minimum_scaled_jacobian,
            "unmet_scaled_jacobian_cells",
        ),
        (
            "sampled_minimum_determinant_ratio",
            prepared.options.sampled_minimum_determinant_ratio,
            "unmet_determinant_ratio_cells",
        ),
    )
    mapped_miss = any(int(stats[count]) for _, _, count in mapped_shape)
    affine_unresolved = unforced > 0 or (
        order == 1 and solid.status is MeshcoreStatus.UNRESOLVED and not mapped_miss
    )
    cubic_unresolved = (
        order == 3
        and solid.status is MeshcoreStatus.UNRESOLVED
        and unforced == 0
        and not mapped_miss
    )
    quadratic_status_unresolved = (
        order == 2
        and solid.status is MeshcoreStatus.UNRESOLVED
        and unforced == 0
        and not mapped_miss
        and quadratic_unresolved == 0
    )
    deviations = (
        _proxy_deviations(model, solid, float(deviation))
        if proximity or (gated and affine_unresolved)
        else None
    )
    requested: list[tuple[str, float]] = [
        ("maximum_deviation", float(deviation)),
        ("minimum_dihedral_degrees", float(schedule.minimum_dihedral_degrees)),
    ]
    if schedule.radius_edge_bound is not None:
        requested.append(("radius_edge_bound", float(schedule.radius_edge_bound)))
    achieved: list[tuple[str, float]] = [
        ("unmet_quality_cells", float(int(stats["unmet_cells"]))),
        ("unmet_forced_quality_cells", float(forced)),
        ("unmet_unforced_quality_cells", float(unforced)),
    ]
    maximum_dihedral = prepared.options.cad_maximum_dihedral_degrees
    if maximum_dihedral < 180.0:
        requested.append(("maximum_dihedral_degrees", maximum_dihedral))
        achieved.append(
            ("unmet_upper_dihedral_cells", float(stats["unmet_upper_dihedral_cells"]))
        )
    for name, target, count in mapped_shape:
        if target > 0.0:
            requested.append((name, target))
            missed = int(stats[count])
            achieved.append((count, float(missed)))
            if missed:
                issues.append(f"native_{count}:{missed}")
    if solid.surface.surface_refinement_retries:
        achieved.extend(
            (
                (
                    "surface_refinement_retries",
                    float(solid.surface.surface_refinement_retries),
                ),
                (
                    "initial_face_findings",
                    float(solid.surface.initial_face_failures.size),
                ),
            )
        )
    if gated:
        if affine_unresolved:
            issues.append(f"native_unmet_quality_cells:{unforced}")
            # Input finding: a rim whose true wedge is below the dihedral
            # target makes that target unattainable in a neighborhood of the
            # rim for any mesh (cad_mesh.cpp, count_forced_cells); relaxing
            # minimum_dihedral_degrees below the wedge is the remedy.
            target = float(schedule.minimum_dihedral_degrees)
            wedges = solid.volume.curve_rim_wedges
            for curve in np.flatnonzero(wedges < target):
                issues.append(
                    f"input_rim_wedge_below_dihedral_target:curve={int(curve)}:"
                    f"wedge_degrees={float(wedges[curve])!r}:"
                    f"target_degrees={target!r}:"
                    "the dihedral target is unattainable near this rim for any mesh"
                )
            # Input finding: unmet cells where the solid is thinner than the
            # targets allow at its boundary size (_thin_region_findings); the
            # request's size is kept, a ProximitySizeControl is the remedy.
            if deviations is None:
                raise RuntimeError("Thin-region diagnostics require proxy deviations.")
            issues.extend(
                _thin_region_findings(
                    model,
                    solid,
                    sizes,
                    deviations,
                    schedule.radius_edge_bound,
                    target,
                )
            )
    else:
        # A soft schedule publishes unmet shape rows; validity, determinant,
        # construction and high-order curving rows of unforced cells stay hard
        # (as the Python route). A forced cell is never an issue (cad_mesh.cpp).
        hard = int(stats["unmet_hard_cells"])
        if hard:
            issues.append(f"native_unmet_quality_cells:{hard}")
        achieved.append(
            ("soft_shape_target_unmet_count", float(stats["unmet_shape_rows"]))
        )
    if quadratic_unresolved:
        issues.append(f"native_unresolved_quadratic_cells:{quadratic_unresolved}")
    elif quadratic_status_unresolved:
        issues.append("native_unresolved_quadratic_cells")
    if cubic_unresolved:
        issues.append("native_unresolved_cubic_cells")
    _size_compliance(prepared, solid, issues, requested, achieved)
    if proximity:
        if deviations is None:
            raise RuntimeError("Proximity compliance requires proxy deviations.")
        _proximity_compliance(solid, proximity, deviations, requested, achieved)
    # The achieved protected bounds are published by acceptance after V3,
    # never inferred from the numeric construction controls.
    requested.extend(
        (f"protected:{feature.feature_id}:maximum_deviation", feature.maximum_deviation)
        for feature in specification.protected_features
    )
    compliance = MeshingComplianceReport(
        specification.specification_id,
        issues=tuple(issues),
        requested=tuple(requested),
        achieved=tuple(achieved),
    )
    return compliance


@checked
def execute_cad_solid(
    prepared: _PreparedDirectBRepCadVolume, /
) -> NativeMeshConstruction:
    """Construct the CAD solid natively; ``prove()`` certifies the candidate."""
    domain = prepared.domain
    specification = prepared.specification
    schedule = prepared.options.volume_schedule
    deviation = specification.maximum_deviation
    boundary = prepared.boundary_request
    if schedule is None or deviation is None:
        raise ValueError(
            "Native CAD solid execution requires an explicit volume schedule and maximum_deviation."
        )
    if not all(control.meshing_enabled for control in specification.region_controls):
        raise MeshingFailure(
            MeshingFailureCategory.UNSUPPORTED_COMBINATION,
            "Native CAD volume meshing meshes every source region: region "
            "controls must keep meshing enabled.",
            stage="volume_meshing",
        )
    order = specification.target.geometry_order
    sizes = np.asarray(boundary.size_values, dtype=np.float64)
    solid = construct_cad_solid(prepared)
    model = cad_geometry_bundle(domain).model
    proximity = _proximity_controls(prepared, model)
    volume = solid.volume
    stats = volume.stats[0]
    if volume.tetrahedra.shape[0] == 0:
        if int(stats["recovery_attempts"]) == 0:
            raise _cad_surface_failure(solid, deviation)
        raise MeshingFailure(
            MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
            "Native CAD volume recovery refused the surface (status "
            f"{solid.status.name}, recovery status "
            f"{int(stats['recovery_status'])}, reason "
            f"{int(stats['recovery_reason'])}, entity kind "
            f"{int(stats['failure_kind'])} row {int(stats['failure_entity'])}, "
            f"smallest-angle sine {float(stats['failure_measure'])!r}).",
            provider_code="native_cad_volume_unresolved",
            stage="volume_meshing",
            evidence=(
                _cad_failure_evidence(solid, deviation, volume_recovery=True)
                if solid.surface.surface_refinement_retries
                else None
            ),
        )
    mesh = CellMesh.from_simplices(
        np.asarray(volume.points, dtype=np.float64),
        np.asarray(volume.tetrahedra, dtype=np.int64),
        dimension=3,
        block_name=_BLOCK,
        numeric_version=domain.source_revision,
    )
    match order:
        case 1:
            geometry = CellGeometrySpec.affine(mesh)
        case 2:
            geometry = _quadratic_geometry(mesh.blocks[0].cell_kind, solid)
        case 3:
            geometry = _cubic_geometry(mesh.blocks[0].cell_kind, solid)
        case _:
            raise ValueError(f"Unsupported native CAD geometry order {order!r}.")
    compliance = _cad_solid_compliance(
        prepared, schedule, deviation, solid, model, proximity, sizes
    )
    regions = np.asarray(volume.tetrahedron_regions, dtype=np.int64)
    witness = NativeCadSurfaceWitness(
        mesh, solid.surface, len(cad_geometry_bundle(domain).model.loop_surfaces)
    )
    if len(domain.regions) > 1:
        _native_cad_regional_surface(mesh, domain, witness, native_surface=solid.surface)
    records, associations = native_cad_records(
        mesh, domain, regions, witness, float(deviation)
    )
    certification = NativeCertificationRequest(
        MeshCertificationSchedule("volume_cad"),
        domain.source_id,
        domain.source_revision,
        domain=domain,
        cell_regions=regions,
        # The boundary preparation's query selects every source face (support).
        fidelity_source=boundary.boundary_source,
        fidelity_tolerance=float(deviation),
        protected_features=specification.protected_features,
        feature_source=domain,
        native_cad_surface=witness,
        native_cad_records=records,
    )
    return NativeMeshConstruction(
        mesh,
        prepared.coordinate_contract,
        compliance,
        certification,
        geometry=geometry,
        organization=_organization(prepared, mesh, geometry, solid, associations),
    )


__all__ = [
    "cad_solid_support_issues",
    "construct_cad_solid",
    "execute_cad_solid",
]
