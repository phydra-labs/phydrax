#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax._coordinate_measure import CoordinateMeasurePlan
from phydrax._sharp_measures import SharpMeasureFidelity
from phydrax.applications.solid_mechanics._diffuse_loads import (
    diffuse_surface_load_action,
    DiffuseLoadEvidence,
    DiffuseSurfaceTraction,
    prepare_diffuse_surface_traction,
)
from phydrax.applications.solid_mechanics._loads import (
    MechanicalLoadSemantics,
    MechanicalLoadState,
)
from phydrax.discretization._integration_domain import IntegrationDomain
from phydrax.discretization._simplex_clipping import freudenthal_subsimplices
from phydrax.discretization.fem._embedded import (
    bucket_embedded_quadrature,
    bucket_embedded_surface_quadrature,
    EmbeddedQuadratureBucket,
    EmbeddedSurfaceQuadrature,
)
from phydrax.discretization.fem._hp_runtime import (
    finite_element_hp_trace_constraint_plan,
)
from phydrax.discretization.fem._local_provider import FiniteElementGeometryActions
from phydrax.discretization.fem._unfitted import (
    CutCellStatus,
    DiffuseDomainPlan,
    evaluate_diffuse_fields,
    evaluate_diffuse_fields_at_points,
    LevelSetSignConvention,
    prepare_cut_finite_element_plan,
    prune_phantom_hp_slaves,
    trim_inactive_cells,
    TrimmedMeshPlan,
)
from phydrax.geometry.simplicial._bvh import SegmentBVH, TriangleBVH
from phydrax.geometry.simplicial._mesh import TriangleMesh
from phydrax.integration._deformed_measure import DeformedMeasurePlan


def _grid_quad_mesh(nx: int, ny: int) -> phx.discretization.CellMesh:
    xs = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.stack((gx.ravel(), gy.ravel()), axis=-1)

    def vid(i: int, j: int) -> int:
        return i * (ny + 1) + j

    cells = [
        [vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)]
        for i in range(nx)
        for j in range(ny)
    ]
    return phx.discretization.CellMesh(
        coords,
        (
            phx.discretization.CellBlock(
                "quads", "quadrilateral", np.asarray(cells, dtype=np.int32)
            ),
        ),
    )


def _grid_tri_mesh(nx: int, ny: int) -> phx.discretization.CellMesh:
    xs = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.stack((gx.ravel(), gy.ravel()), axis=-1)

    def vid(i: int, j: int) -> int:
        return i * (ny + 1) + j

    cells: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            v00, v10, v11, v01 = (
                vid(i, j),
                vid(i + 1, j),
                vid(i + 1, j + 1),
                vid(i, j + 1),
            )
            cells.append([v00, v10, v11])
            cells.append([v00, v11, v01])
    return phx.discretization.CellMesh.from_triangles(
        coords, np.asarray(cells, dtype=np.int32)
    )


def _grid_hex_mesh(nx: int, ny: int, nz: int) -> phx.discretization.CellMesh:
    xs = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    zs = np.linspace(0.0, 1.0, nz + 1, dtype=np.float64)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    cells = [
        [
            vid(i, j, k),
            vid(i + 1, j, k),
            vid(i + 1, j + 1, k),
            vid(i, j + 1, k),
            vid(i, j, k + 1),
            vid(i + 1, j, k + 1),
            vid(i + 1, j + 1, k + 1),
            vid(i, j + 1, k + 1),
        ]
        for i in range(nx)
        for j in range(ny)
        for k in range(nz)
    ]
    return phx.discretization.CellMesh(
        coords,
        (
            phx.discretization.CellBlock(
                "hexes", "hexahedron", np.asarray(cells, dtype=np.int32)
            ),
        ),
    )


def _grid_tet_mesh(nx: int, ny: int, nz: int) -> phx.discretization.CellMesh:
    xs = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    zs = np.linspace(0.0, 1.0, nz + 1, dtype=np.float64)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)
    kuhn = freudenthal_subsimplices(3).astype(np.int32)

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    cells: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for tet in kuhn:
                    cells.append(
                        [vid(i + int(v[0]), j + int(v[1]), k + int(v[2])) for v in tet]
                    )
    return phx.discretization.CellMesh.from_tetrahedra(
        coords, np.asarray(cells, dtype=np.int32)
    )


def _scalar_fe(
    mesh: phx.discretization.CellMesh, cell_kind: str
) -> phx.discretization.FiniteElementDiscretization:
    field = phx.discretization.FiniteElementFieldSpec(
        "u",
        phx.discretization.lagrange_element(cell_kind, 1),
    )
    return phx.discretization.FiniteElementPlan(mesh, field).prepare()


def _quad_basis_and_gradients(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate Q1 basis and reference gradients for points ``(cells, q, 2)``."""
    u = points[..., 0]
    v = points[..., 1]
    basis = np.stack(
        ((1.0 - u) * (1.0 - v), u * (1.0 - v), u * v, (1.0 - u) * v), axis=-1
    )
    du = np.stack((-(1.0 - v), 1.0 - v, v, -v), axis=-1)
    dv = np.stack((-(1.0 - u), -u, u, 1.0 - u), axis=-1)
    grads = np.stack((du, dv), axis=-1)
    return basis, grads


def _evaluate_embedded_volume_integral(
    discretization: phx.discretization.FiniteElementDiscretization,
    vol_quad: phx.discretization.EmbeddedQuadrature,
) -> float:
    """Integrate ``1`` over all cells using ``FiniteElementGeometryActions`` per-cell weights."""
    total = 0.0
    offset = 0
    for block_idx, block in enumerate(discretization.mesh.blocks):
        count = block.cell_count
        ref_pts = vol_quad.reference_points[offset : offset + count]
        ref_wts = vol_quad.reference_weights[offset : offset + count]
        valid = vol_quad.valid[offset : offset + count]
        offset += count

        coord_elem = phx.discretization.lagrange_element(block.cell_kind, 1)
        # Tabulate per-cell reference points via vmap over cells.
        basis, grads = jax.vmap(coord_elem.tabulate)(ref_pts)
        gathers = discretization.coordinate_dofs[block_idx]
        actions = FiniteElementGeometryActions(
            discretization.default_runtime.geometry_layout_id,
            "cell",
            basis,
            grads,
            gathers,
            jnp.where(valid, ref_wts, 0.0),
        )
        metric = actions.realize(discretization.default_runtime)
        total += float(jnp.sum(jnp.where(valid, metric.physical_weights, 0.0)))
    return total


@pytest.mark.strict_jax
def test_geometry_actions_per_cell_weights_and_1d_fingerprint_preservation() -> None:
    mesh = _grid_quad_mesh(2, 1)
    discretization = _scalar_fe(mesh, "quadrilateral")
    gathers = discretization.coordinate_dofs[0]
    layout_id = discretization.default_runtime.geometry_layout_id

    shared_pts = np.asarray([[0.25, 0.25], [0.75, 0.75]], dtype=np.float64)
    quad_elem = phx.discretization.lagrange_element("quadrilateral", 1)
    shared_basis, shared_grads = quad_elem.tabulate(jnp.asarray(shared_pts))
    weights_1d = jnp.asarray([0.5, 0.5], dtype=jnp.float64)

    shared_actions = FiniteElementGeometryActions(
        layout_id, "cell", shared_basis, shared_grads, gathers, weights_1d
    )
    # 1D weights on shared basis must retain exact canonical action_id fingerprint.
    expected_id = phx._fingerprint.canonical_fingerprint(
        {
            "kind": "finite-element-local-geometry-actions",
            "runtime_layout": layout_id,
            "domain_kind": "cell",
            "coordinate_basis": phx._fingerprint.array_tree_fingerprint(shared_basis),
            "coordinate_gradients": phx._fingerprint.array_tree_fingerprint(shared_grads),
            "coordinate_gathers": phx._fingerprint.array_tree_fingerprint(gathers),
            "coordinate_hessians": None,
            "reference_weights": phx._fingerprint.array_tree_fingerprint(weights_1d),
        }
    )
    assert shared_actions.action_id == expected_id

    # Per-cell (cells, q) weights with per-cell (cells, q, i) basis:
    # cell 0 keeps full area (sum ref weights = 1.0 -> physical 0.5),
    # cell 1 keeps left half (sum ref weights = 0.5 -> physical 0.25) plus a zero padded point.
    per_cell_pts = np.asarray(
        [
            [[0.25, 0.5], [0.75, 0.5], [0.0, 0.0]],
            [[0.25, 0.5], [0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    per_cell_wts = np.asarray(
        [
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    pc_basis, pc_grads = _quad_basis_and_gradients(per_cell_pts)
    pc_actions = FiniteElementGeometryActions(
        layout_id, "cell", pc_basis, pc_grads, gathers, per_cell_wts
    )
    metric = jax.jit(lambda actions, rt: actions.realize(rt))(
        pc_actions, discretization.default_runtime
    )
    assert metric.physical_weights.shape == (2, 3)
    assert jnp.allclose(
        jnp.sum(metric.physical_weights, axis=-1),
        jnp.asarray([0.5, 0.25]),
        atol=1e-13,
    )
    # Linear integrand f(x, y) = x over [0, 0.5]x[0, 1] and [0.5, 0.75]x[0, 1]:
    # cell 0: 0.5 * 0.25 = 0.125; cell 1: 0.25 * 0.625 = 0.15625.
    x_integral = float(jnp.sum(metric.points[..., 0] * metric.physical_weights))
    assert math.isclose(x_integral, 0.125 + 0.15625, abs_tol=1e-13)

    # 1D weights still allowed on per-cell basis.
    pc_actions_1d = FiniteElementGeometryActions(
        layout_id,
        "cell",
        pc_basis,
        pc_grads,
        gathers,
        jnp.asarray([0.5, 0.25, 0.25], dtype=jnp.float64),
    )
    assert pc_actions_1d.realize(
        discretization.default_runtime
    ).physical_weights.shape == (2, 3)

    # Fail-closed: 2D weights on non-per-cell (2D) basis must be refused.
    with pytest.raises(ValueError, match="inconsistent"):
        FiniteElementGeometryActions(
            layout_id,
            "cell",
            shared_basis,
            shared_grads,
            gathers,
            jnp.ones((2, 2), dtype=jnp.float64),
        )
    # Fail-closed: wrong cell count on 2D weights must be refused.
    with pytest.raises(ValueError, match="inconsistent"):
        FiniteElementGeometryActions(
            layout_id,
            "cell",
            pc_basis,
            pc_grads,
            gathers,
            jnp.ones((3, 3), dtype=jnp.float64),
        )


def test_embedded_surface_quadrature_and_capacity_bucketing() -> None:
    mesh = _grid_quad_mesh(2, 1)
    discretization = _scalar_fe(mesh, "quadrilateral")
    domain = discretization.cell_domain

    # Power-of-two capacity bucketing with variable per-cell counts (0 and 5 -> q_cap = 8).
    vol = bucket_embedded_quadrature(
        domain,
        [np.empty((0, 2), dtype=np.float64), np.full((5, 2), 0.5, dtype=np.float64)],
        [np.empty((0,), dtype=np.float64), np.full((5,), 0.2, dtype=np.float64)],
        classification_version="step-1",
    )
    assert vol.reference_points.shape == (2, 8, 2)
    assert vol.reference_weights.shape == (2, 8)
    assert vol.valid.shape == (2, 8)
    assert int(jnp.sum(vol.valid[0])) == 0
    assert int(jnp.sum(vol.valid[1])) == 5

    # Explicit minimum_capacity bucket policy.
    policy = EmbeddedQuadratureBucket(minimum_capacity=12, power_of_two=False)
    assert policy.capacity_for(0) == 12
    assert policy.capacity_for(5) == 12
    assert policy.capacity_for(15) == 15

    surf = policy.pack_surface_quadrature(
        domain,
        [
            np.asarray([[0.5, 0.25], [0.5, 0.75]], dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
        ],
        [
            np.asarray([0.5, 0.5], dtype=np.float64),
            np.empty((0,), dtype=np.float64),
        ],
        [
            np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
        ],
        fidelity=SharpMeasureFidelity.EXACT,
        classification_version="step-1",
    )
    assert isinstance(surf, EmbeddedSurfaceQuadrature)
    assert surf.reference_points.shape == (2, 12, 2)
    assert surf.outward_normals.shape == (2, 12, 2)
    assert surf.fidelity is SharpMeasureFidelity.EXACT
    assert int(jnp.sum(surf.valid)) == 2

    # Fail-closed: active non-unit normal must be refused.
    with pytest.raises(ValueError, match="unit vectors"):
        bucket_embedded_surface_quadrature(
            domain,
            [
                np.asarray([[0.5, 0.5]], dtype=np.float64),
                np.empty((0, 2), dtype=np.float64),
            ],
            [np.asarray([0.5], dtype=np.float64), np.empty((0,), dtype=np.float64)],
            [
                np.asarray([[2.0, 0.0]], dtype=np.float64),
                np.empty((0, 2), dtype=np.float64),
            ],
            classification_version="bad-normal",
        )

    # Fail-closed: capacity smaller than required per-cell count must be refused.
    with pytest.raises(ValueError, match="exceeds bucket capacity"):
        bucket_embedded_quadrature(
            domain,
            [np.zeros((3, 2), dtype=np.float64), np.zeros((1, 2), dtype=np.float64)],
            [np.ones((3,), dtype=np.float64), np.ones((1,), dtype=np.float64)],
            classification_version="too-small",
            capacity=2,
        )

    # Fail-closed: non-cell domain must be refused.
    with pytest.raises(ValueError, match="cell IntegrationDomain"):
        EmbeddedSurfaceQuadrature(
            discretization.interior_facet_domain,
            np.zeros((1, 1, 2), dtype=np.float64),
            np.zeros((1, 1), dtype=np.float64),
            np.zeros((1, 1, 2), dtype=np.float64),
            np.zeros((1, 1), dtype=np.bool_),
            classification_version="bad-domain",
        )


@pytest.mark.strict_jax
@pytest.mark.parametrize("cell_kind", ["quadrilateral", "triangle"])
@pytest.mark.parametrize("sign_convention", ["negative_inside", "positive_inside"])
def test_cut_fem_2d_tilted_plane_exact_volume_surface_and_ghost_facets(
    cell_kind: str,
    sign_convention: LevelSetSignConvention,
) -> None:
    mesh = _grid_quad_mesh(4, 4) if cell_kind == "quadrilateral" else _grid_tri_mesh(4, 4)
    discretization = _scalar_fe(mesh, cell_kind)
    coords = np.asarray(mesh.coordinates, dtype=np.float64)

    # Plane x + 0.5*y <= 0.85 inside [0, 1]^2.
    # Intersection with [0, 1]^2: (0,0), (0.85,0), (0.35,1), (0,1) -> trapezoid!
    # Exact area = 0.5 * (0.85 + 0.35) * 1.0 = 0.60.
    # Exact interface segment from (0.85, 0) to (0.35, 1) -> length = sqrt(0.5^2 + 1^2) = sqrt(1.25).
    norm_factor = math.sqrt(1.25)
    signed_neg = (coords[:, 0] + 0.5 * coords[:, 1] - 0.85) / norm_factor
    nodal_sdf = signed_neg if sign_convention == "negative_inside" else -signed_neg

    plan = prepare_cut_finite_element_plan(
        discretization,
        nodal_sdf,
        sign_convention=sign_convention,
        quadrature_order=2,
        classification_version=f"plane-2d-{cell_kind}-{sign_convention}",
    )

    assert plan.formulation == "sharp_cut"
    assert plan.fidelity is SharpMeasureFidelity.EXACT
    assert plan.surface_quadrature.fidelity is SharpMeasureFidelity.EXACT

    integrated_area = _evaluate_embedded_volume_integral(
        discretization, plan.volume_quadrature
    )
    assert math.isclose(integrated_area, 0.60, abs_tol=1e-12)

    surf = plan.surface_quadrature
    integrated_length = float(jnp.sum(jnp.where(surf.valid, surf.physical_weights, 0.0)))
    assert math.isclose(integrated_length, norm_factor, abs_tol=1e-12)

    expected_normal = np.asarray([1.0 / norm_factor, 0.5 / norm_factor], dtype=np.float64)
    active_normals = np.asarray(surf.outward_normals)[np.asarray(surf.valid)]
    assert active_normals.shape[0] > 0
    assert np.allclose(active_normals, expected_normal[None, :], atol=1e-12)

    # Verify ghost_facet_domain selects every active-active interior facet adjacent to a cut cell.
    assert plan.ghost_facet_domain is not None
    assert plan.ghost_facet_domain.kind == "interior_facet"
    base_facets = discretization.interior_facet_domain
    active_set = set(np.asarray(plan.active_cells).tolist())
    cut_set = set(np.asarray(plan.cut_cells).tolist())
    expected_facets = [
        int(eid)
        for eid, owner, nbr in zip(
            np.asarray(base_facets.entity_indices).tolist(),
            np.asarray(base_facets.owner_cells).tolist(),
            np.asarray(base_facets.neighbor_cells).tolist(),
            strict=True,
        )
        if owner in active_set
        and nbr in active_set
        and (owner in cut_set or nbr in cut_set)
    ]
    assert np.asarray(plan.ghost_facet_domain.entity_indices).tolist() == expected_facets
    ghost_owners = np.asarray(plan.ghost_facet_domain.owner_cells).tolist()
    ghost_nbrs = np.asarray(plan.ghost_facet_domain.neighbor_cells).tolist()
    assert all(
        owner in active_set and nbr in active_set
        for owner, nbr in zip(ghost_owners, ghost_nbrs, strict=True)
    )
    assert np.all(
        np.asarray(plan.cell_status)[np.asarray(plan.cut_cells)] == int(CutCellStatus.CUT)
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("cell_kind", ["hexahedron", "tetrahedron"])
def test_cut_fem_3d_tilted_plane_exact_volume_and_surface(cell_kind: str) -> None:
    mesh = (
        _grid_hex_mesh(2, 2, 2) if cell_kind == "hexahedron" else _grid_tet_mesh(2, 2, 2)
    )
    discretization = _scalar_fe(mesh, cell_kind)
    coords = np.asarray(mesh.coordinates, dtype=np.float64)

    # Half-space x + y + z <= 1.0 inside [0, 1]^3:
    # Exact volume = 1/6, exact cap triangle area = sqrt(3)/2, outward normal = (1, 1, 1)/sqrt(3).
    inv_sqrt3 = 1.0 / math.sqrt(3.0)
    nodal_sdf = (coords[:, 0] + coords[:, 1] + coords[:, 2] - 1.0) * inv_sqrt3

    plan = prepare_cut_finite_element_plan(
        discretization,
        nodal_sdf,
        sign_convention="negative_inside",
        quadrature_order=2,
        classification_version=f"plane-3d-{cell_kind}",
    )

    assert plan.fidelity is SharpMeasureFidelity.EXACT
    vol = _evaluate_embedded_volume_integral(discretization, plan.volume_quadrature)
    assert math.isclose(vol, 1.0 / 6.0, abs_tol=1e-12)

    surf = plan.surface_quadrature
    area = float(jnp.sum(jnp.where(surf.valid, surf.physical_weights, 0.0)))
    assert math.isclose(area, math.sqrt(3.0) / 2.0, abs_tol=1e-12)

    active_normals = np.asarray(surf.outward_normals)[np.asarray(surf.valid)]
    expected_normal = np.full((3,), inv_sqrt3, dtype=np.float64)
    assert np.allclose(active_normals, expected_normal[None, :], atol=1e-12)
    assert plan.ghost_facet_domain is not None
    assert plan.ghost_facet_domain.entity_indices.size > 0


def test_cut_fem_curved_circle_and_sphere_convergence_and_fidelity() -> None:
    mesh_2d = _grid_quad_mesh(8, 8)
    fe_2d = _scalar_fe(mesh_2d, "quadrilateral")
    radius = 0.35
    center_2d = jnp.asarray([0.5, 0.5], dtype=jnp.float64)

    def circle_sdf(points: Array) -> Array:
        return jnp.linalg.norm(points - center_2d, axis=-1) - radius

    plan_s1 = prepare_cut_finite_element_plan(
        fe_2d, circle_sdf, subdivision=1, quadrature_order=2
    )
    plan_s2 = prepare_cut_finite_element_plan(
        fe_2d,
        circle_sdf,
        subdivision=2,
        quadrature_order=2,
        enclosure_bound=1.0e-2,
    )
    assert plan_s1.fidelity is SharpMeasureFidelity.UNQUALIFIED
    assert plan_s2.fidelity is SharpMeasureFidelity.CERTIFIED_BOUNDED_ERROR

    exact_area = math.pi * radius**2
    exact_perim = 2.0 * math.pi * radius
    err_area_1 = abs(
        _evaluate_embedded_volume_integral(fe_2d, plan_s1.volume_quadrature) - exact_area
    )
    err_area_2 = abs(
        _evaluate_embedded_volume_integral(fe_2d, plan_s2.volume_quadrature) - exact_area
    )
    perim_2 = float(
        jnp.sum(
            jnp.where(
                plan_s2.surface_quadrature.valid,
                plan_s2.surface_quadrature.physical_weights,
                0.0,
            )
        )
    )
    assert err_area_2 < 0.35 * err_area_1
    assert err_area_2 < 3.0e-3
    assert abs(perim_2 - exact_perim) < 5.0e-3

    # 3D sphere on 4x4x4 hex mesh: verify O(h^2) convergence from subdivision=1 to 2.
    mesh_3d = _grid_hex_mesh(4, 4, 4)
    fe_3d = _scalar_fe(mesh_3d, "hexahedron")
    center_3d = jnp.asarray([0.5, 0.5, 0.5], dtype=jnp.float64)

    def sphere_sdf(points: Array) -> Array:
        return jnp.linalg.norm(points - center_3d, axis=-1) - radius

    plan_3d_s1 = prepare_cut_finite_element_plan(
        fe_3d, sphere_sdf, subdivision=1, quadrature_order=2
    )
    plan_3d_s2 = prepare_cut_finite_element_plan(
        fe_3d, sphere_sdf, subdivision=2, quadrature_order=2
    )
    vol_3d_s1 = _evaluate_embedded_volume_integral(fe_3d, plan_3d_s1.volume_quadrature)
    vol_3d_s2 = _evaluate_embedded_volume_integral(fe_3d, plan_3d_s2.volume_quadrature)
    area_3d_s2 = float(
        jnp.sum(
            jnp.where(
                plan_3d_s2.surface_quadrature.valid,
                plan_3d_s2.surface_quadrature.physical_weights,
                0.0,
            )
        )
    )
    exact_vol_3d = (4.0 / 3.0) * math.pi * radius**3
    exact_area_3d = 4.0 * math.pi * radius**2
    err_vol_s1 = abs(vol_3d_s1 - exact_vol_3d)
    err_vol_s2 = abs(vol_3d_s2 - exact_vol_3d)
    assert err_vol_s2 < 0.35 * err_vol_s1
    assert err_vol_s2 / exact_vol_3d < 0.08
    assert abs(area_3d_s2 - exact_area_3d) / exact_area_3d < 0.08


@pytest.mark.strict_jax
def test_diffuse_domain_plan_profiles_fidelity_and_pure_jax_jit() -> None:
    # Refuse any attempt to claim sharp fidelity on a diffuse domain.
    with pytest.raises(ValueError, match="UNQUALIFIED"):
        DiffuseDomainPlan(0.1, fidelity=SharpMeasureFidelity.EXACT)
    with pytest.raises(ValueError, match="UNQUALIFIED"):
        DiffuseDomainPlan(0.1, fidelity=SharpMeasureFidelity.CERTIFIED_BOUNDED_ERROR)

    plan_tanh_neg = DiffuseDomainPlan(
        0.1, minimum_density=1.0e-4, sign_convention="negative_inside", profile="tanh"
    )
    plan_tanh_pos = DiffuseDomainPlan(
        0.1, minimum_density=1.0e-4, sign_convention="positive_inside", profile="tanh"
    )
    plan_cos_neg = DiffuseDomainPlan(
        0.1, minimum_density=1.0e-4, sign_convention="negative_inside", profile="cosine"
    )
    assert plan_tanh_neg.fidelity is SharpMeasureFidelity.UNQUALIFIED
    assert plan_tanh_neg.formulation == "diffuse_domain"

    # Two cells: cell 0 has linear SDF s(x) = x - 0.5, cell 1 is constant (zero gradient, far outside).
    nodal_sdf = jnp.asarray(
        [
            [-0.5, 0.5, 0.5, -0.5],
            [100.0, 100.0, 100.0, 100.0],
        ],
        dtype=jnp.float64,
    )
    ref_pts = np.asarray([[[0.0, 0.5], [0.5, 0.5], [1.0, 0.5]]], dtype=np.float64)
    basis_single, grads_single = _quad_basis_and_gradients(ref_pts)
    basis = jnp.asarray(basis_single[0], dtype=jnp.float64)
    phys_grads = jnp.broadcast_to(
        jnp.asarray(grads_single, dtype=jnp.float64), (2, 3, 4, 2)
    )

    jitted_eval = jax.jit(evaluate_diffuse_fields, static_argnums=(0,))
    fields_neg = jitted_eval(plan_tanh_neg, nodal_sdf, basis, phys_grads)
    fields_pos = jitted_eval(plan_tanh_pos, -nodal_sdf, basis, phys_grads)
    fields_cos = jitted_eval(plan_cos_neg, nodal_sdf, basis, phys_grads)

    # Exact sign-convention parity.
    assert jnp.allclose(fields_neg.heaviside, fields_pos.heaviside, atol=1e-14)
    assert jnp.allclose(fields_neg.dirac, fields_pos.dirac, atol=1e-14)
    assert jnp.allclose(
        fields_neg.outward_normals, fields_pos.outward_normals, atol=1e-14
    )
    assert jnp.array_equal(fields_neg.normal_defined, fields_pos.normal_defined)

    # Cell 0 at x=0.5 has s=0 -> H=0.5, delta_tanh = 1/(2*0.1) = 5.0, delta_cos = 1/0.1 = 10.0, n=(1, 0).
    assert math.isclose(float(fields_neg.heaviside[0, 1]), 0.5, abs_tol=1e-14)
    assert math.isclose(float(fields_neg.dirac[0, 1]), 5.0, abs_tol=1e-14)
    assert math.isclose(float(fields_cos.heaviside[0, 1]), 0.5, abs_tol=1e-14)
    assert math.isclose(float(fields_cos.dirac[0, 1]), 10.0, abs_tol=1e-14)
    assert jnp.allclose(
        fields_neg.outward_normals[0, 1], jnp.asarray([1.0, 0.0]), atol=1e-14
    )
    assert bool(fields_neg.normal_defined[0, 1]) is True

    # Cell 1 far outside (s/eps = 1000) & zero gradient: clamped to minimum_density, dirac == 0, normal_defined == False.
    assert jnp.allclose(fields_neg.heaviside[1], 1.0e-4, atol=1e-14)
    assert jnp.allclose(fields_neg.dirac[1], 0.0, atol=1e-14)
    assert not bool(jnp.any(fields_neg.normal_defined[1]))

    # Reverse-mode AD must stay completely finite even at s/eps = 1000 and grad_s == 0.
    def loss_fn(nodal: Array) -> Array:
        out = evaluate_diffuse_fields(plan_tanh_neg, nodal, basis, phys_grads)
        return jnp.sum(out.heaviside + out.dirac + jnp.sum(out.outward_normals, axis=-1))

    grad_nodal = jax.jit(jax.grad(loss_fn))(nodal_sdf)
    assert bool(jnp.all(jnp.isfinite(grad_nodal)))


def test_trim_inactive_cells_and_prune_phantom_hp_slaves() -> None:
    mesh = _grid_quad_mesh(3, 2)  # 6 cells, 12 vertices
    active_mask = np.asarray([True, False, True, True, False, False], dtype=np.bool_)
    trimmed = trim_inactive_cells(mesh, active_mask, numeric_version="step-2")

    assert trimmed.source_mesh_id == mesh.mesh_id
    assert trimmed.pruned_cell_count == 3
    assert np.asarray(trimmed.active_cell_indices).tolist() == [0, 2, 3]
    assert sum(block.cell_count for block in trimmed.trimmed_mesh.blocks) == 3

    remap = np.asarray(trimmed.vertex_remap)
    active_verts = np.asarray(trimmed.active_vertex_indices)
    assert trimmed.trimmed_mesh.coordinates.shape[0] == active_verts.size
    assert np.all(remap[active_verts] == np.arange(active_verts.size))
    inactive_verts = np.setdiff1d(np.arange(mesh.coordinates.shape[0]), active_verts)
    assert np.all(remap[inactive_verts] == -1)
    # Compacted mesh must be directly usable in FiniteElementPlan.
    fe_trimmed = _scalar_fe(trimmed.trimmed_mesh, "quadrilateral")
    assert fe_trimmed.cell_domain.entity_indices.size == 3

    # Fail-closed when zero active cells remain.
    with pytest.raises(ValueError, match="zero active cells"):
        trim_inactive_cells(mesh, np.zeros((6,), dtype=np.bool_))

    # Phantom-slave pruning on an hp trace constraint plan:
    # Full DOFs: 0, 1, 2 (masters -> cols 0, 1, 2);
    # Slave 3 = 0.5 * DOF0 + 0.5 * DOF1 (+ inert 0.0 * DOF2);
    # Slave 4 = 0.25 * DOF1 + 0.75 * DOF2.
    hp_plan = finite_element_hp_trace_constraint_plan(
        5,
        jnp.asarray([3, 4], dtype=jnp.int32),
        jnp.asarray([[0, 1, 2], [1, 2, 0]], dtype=jnp.int32),
        jnp.asarray([[0.5, 0.5, 0.0], [0.25, 0.75, 0.0]], dtype=jnp.float64),
    )

    # Prune exterior master 2 AND exterior slave 4 (slave 3 has only 0.0 weight on master 2 -> inert!).
    active_dofs = np.asarray([True, True, False, True, False], dtype=np.bool_)
    pruned = prune_phantom_hp_slaves(hp_plan, active_dofs)
    assert pruned.full_dof_count == 3
    assert pruned.reduced_dof_count == 2

    u_red_full = jnp.asarray([1.5, -2.0, 0.0], dtype=jnp.float64)
    expected_active = hp_plan.expand(u_red_full)[jnp.asarray(active_dofs)]
    assert jnp.allclose(pruned.expand(u_red_full[:2]), expected_active, atol=1e-14)
    # Pullback transpose consistency.
    dual_active = jnp.asarray([0.3, -0.7, 1.2], dtype=jnp.float64)
    dual_full = jnp.asarray([0.3, -0.7, 0.0, 1.2, 0.0], dtype=jnp.float64)
    assert jnp.allclose(
        pruned.pullback_raw(dual_active), hp_plan.pullback_raw(dual_full)[:2], atol=1e-14
    )

    # Fail-closed: pruning master 1 while keeping active slave 3 (weight 0.5 on master 1) MUST raise ValueError!
    dangling_mask = np.asarray([True, False, True, True, False], dtype=np.bool_)
    with pytest.raises(ValueError, match="inactive master"):
        prune_phantom_hp_slaves(hp_plan, dangling_mask)


def test_diffuse_surface_traction_thin_slab_spill_guard_conservation_and_action() -> None:
    # 2D thin slab [0, 1] x [0.45, 0.55] embedded in [0, 1]^2.
    mesh = _grid_quad_mesh(8, 20)
    field = phx.discretization.FiniteElementFieldSpec(
        "u", phx.discretization.lagrange_element("quadrilateral", 1), component_shape=(2,)
    )
    discretization = phx.discretization.FiniteElementPlan(mesh, field).prepare()
    geom = discretization.block_geometries[0][0]
    pts = geom.physical_points  # (cells, q, 2)
    wts = geom.physical_weights  # (cells, q)

    def slab_sdf_and_grad(points: Array, y_center: float) -> tuple[Array, Array]:
        dy = points[..., 1] - y_center
        sdf = jnp.abs(dy) - 0.05
        grad_y = jnp.where(dy >= 0.0, 1.0, -1.0)
        grads = jnp.stack((jnp.zeros_like(dy), grad_y), axis=-1)
        return sdf, grads

    sdf_vals, sdf_grads = slab_sdf_and_grad(pts, 0.50)

    # SegmentBVH on top face y = 0.55 ONLY, oriented right-to-left so SegmentBVH right-hand normal is (0, +1).
    patch_verts = jnp.asarray([[1.0, 0.55], [0.0, 0.55]], dtype=jnp.float64)
    patch_edges = jnp.asarray([[0, 1]], dtype=jnp.int32)
    patch_bvh = SegmentBVH(patch_verts, patch_edges)
    diffuse_plan = DiffuseDomainPlan(
        0.04, sign_convention="negative_inside", profile="tanh"
    )
    traction = jnp.asarray([2.0, -3.5], dtype=jnp.float64)
    patch_area = 1.0

    # maximum_patch_distance = 0.15 intentionally spans past the bottom face (distance 0.10)!
    load = prepare_diffuse_surface_traction(
        traction,
        patch_bvh,
        patch_area,
        pts,
        wts,
        sdf_vals,
        sdf_grads,
        diffuse_plan,
        maximum_patch_distance=0.15,
        load_id="slab-top-traction",
    )

    assert isinstance(load, DiffuseSurfaceTraction)
    assert isinstance(load.evidence, DiffuseLoadEvidence)
    assert load.semantics == MechanicalLoadSemantics(
        "body",
        "reference",
        "reference",
        "reference",
        "potential",
        potential_certified=True,
        closure_id=None,
        orientation_id=None,
    )
    assert bool(load.evidence.valid) is True
    assert float(load.evidence.spill_rejected_fraction) > 0.3
    assert float(load.evidence.minimum_normal_alignment) > 0.99

    jitted_force = jax.jit(lambda tr, p, s, g: tr.force_density(p, s, g))
    force_density = jitted_force(load, pts, sdf_vals, sdf_grads)
    # Opposite-facing back wall (y < 0.50) MUST receive strictly zero traction spill.
    back_face_mask = pts[..., 1] < 0.50
    assert bool(jnp.all(force_density[back_face_mask] == 0.0))

    # Total force conservation at initial build to machine precision.
    total_force = jnp.sum(force_density * wts[..., None], axis=(0, 1))
    assert jnp.allclose(total_force, patch_area * traction, atol=1e-12)

    # Conservation scale remains strictly frozen under subsequent SDF perturbation.
    saved_scale = float(load.conservation_scale)
    perturbed_sdf, perturbed_grads = slab_sdf_and_grad(pts, 0.52)
    perturbed_force = jitted_force(load, pts, perturbed_sdf, perturbed_grads)
    assert float(load.conservation_scale) == saved_scale
    assert bool(jnp.all(jnp.isfinite(perturbed_force)))

    # AbstractMechanicalLoad.evaluate with volume DeformedMeasureState & potential density.
    flat_ref = pts.reshape((-1, 2))
    flat_disp = jnp.broadcast_to(
        jnp.asarray([0.1, -0.2], dtype=jnp.float64), flat_ref.shape
    )
    flat_cur = flat_ref + flat_disp
    measure = DeformedMeasurePlan("volume", wts.reshape((-1,))).evaluate(
        jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (flat_ref.shape[0], 2, 2))
    )
    eval_result = load.evaluate(
        flat_ref,
        flat_cur,
        measure,
        MechanicalLoadState(1.0),
        (sdf_vals.reshape((-1,)), sdf_grads.reshape((-1, 2))),
    )
    assert bool(eval_result.valid) is True
    assert eval_result.potential_density is not None
    expected_work = -jnp.sum(eval_result.total_force_density * flat_disp, axis=-1)
    assert jnp.allclose(eval_result.potential_density, expected_work, atol=1e-12)

    # Variational SourceAction compiles and integrates exact conserved nodal force.
    action = diffuse_surface_load_action("u", load, sdf_vals, sdf_grads)
    compiled = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("diffuse-load", "u", (action,)),
        discretization,
        execution_policy=phx.equations.FiniteElementExecutionPolicy(
            realization="matrix_free"
        ),
    )
    zeros = jnp.zeros((discretization.dof_maps[0].global_dof_count, 2), dtype=jnp.float64)
    residual = compiled.full_residual(zeros)
    # SourceAction residual contributes -int N_i * f dOmega -> sum over nodes = -patch_area * traction.
    assert jnp.allclose(jnp.sum(residual, axis=0), -patch_area * traction, atol=1e-12)


def test_diffuse_surface_traction_curved_ring_and_3d_cylinder_local_normals() -> None:
    # 2D thin annular ring: R_in = 0.30, R_out = 0.40, centered at (0.5, 0.5).
    # Mean normal over the full 360-degree outer circle is identically zero, so only
    # pointwise local-normal alignment works while rejecting inner-wall spill!
    n_seg = 64
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False, dtype=np.float64)
    r_in, r_out = 0.30, 0.40
    ring_verts = np.stack(
        (0.5 + r_out * np.cos(angles), 0.5 + r_out * np.sin(angles)), axis=-1
    )
    ring_edges = np.stack(
        (
            np.arange(n_seg, dtype=np.int32),
            (np.arange(n_seg, dtype=np.int32) + 1) % n_seg,
        ),
        axis=-1,
    )
    ring_bvh = SegmentBVH(ring_verts, ring_edges)

    grid = np.linspace(0.02, 0.98, 48, dtype=np.float64)
    gx, gy = np.meshgrid(grid, grid, indexing="ij")
    pts_2d = np.stack((gx.ravel(), gy.ravel()), axis=-1)
    dx = pts_2d[:, 0] - 0.5
    dy = pts_2d[:, 1] - 0.5
    r = np.sqrt(dx * dx + dy * dy)
    safe_r = np.maximum(r, 1.0e-12)
    radial = np.stack((dx / safe_r, dy / safe_r), axis=-1)

    r_mid = 0.5 * (r_in + r_out)
    sdf_ring = np.where(r >= r_mid, r - r_out, r_in - r)
    grad_ring = np.where((r >= r_mid)[:, None], radial, -radial)
    wts_2d = np.full((pts_2d.shape[0],), (0.96 / 47.0) ** 2, dtype=np.float64)

    plan = DiffuseDomainPlan(0.03, sign_convention="negative_inside", profile="tanh")
    traction_2d = np.asarray([1.5, -0.75], dtype=np.float64)
    ring_area = 2.0 * math.pi * r_out
    ring_load = prepare_diffuse_surface_traction(
        traction_2d,
        ring_bvh,
        ring_area,
        pts_2d,
        wts_2d,
        sdf_ring,
        grad_ring,
        plan,
        maximum_patch_distance=0.14,  # covers inner wall at distance 0.10!
        load_id="outer-ring",
    )
    f_ring = ring_load.force_density(pts_2d, sdf_ring, grad_ring)
    assert bool(jnp.all(f_ring[r < r_mid] == 0.0))
    assert float(ring_load.evidence.spill_rejected_fraction) > 0.2
    assert jnp.allclose(
        jnp.sum(f_ring * wts_2d[:, None], axis=0), ring_area * traction_2d, atol=1e-12
    )

    # Inverted patch normals (clockwise edges -> inward normals) must fail closed with W_discrete == 0.
    inverted_bvh = SegmentBVH(ring_verts, ring_edges[:, ::-1])
    with pytest.raises(ValueError, match="W_discrete <= 0"):
        prepare_diffuse_surface_traction(
            traction_2d,
            inverted_bvh,
            ring_area,
            pts_2d[r >= r_mid],
            wts_2d[r >= r_mid],
            sdf_ring[r >= r_mid],
            grad_ring[r >= r_mid],
            plan,
            maximum_patch_distance=0.05,
        )

    # 3D thin cylindrical shell using TriangleBVH on outer radius R_out = 0.40, height z in [0, 1].
    n_theta = 24
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False, dtype=np.float64)
    bottom = np.stack(
        (r_out * np.cos(thetas), r_out * np.sin(thetas), np.zeros(n_theta)), axis=-1
    )
    top = np.stack(
        (r_out * np.cos(thetas), r_out * np.sin(thetas), np.ones(n_theta)), axis=-1
    )
    cyl_verts = np.concatenate((bottom, top), axis=0)
    faces: list[list[int]] = []
    for i in range(n_theta):
        nxt = (i + 1) % n_theta
        faces.append([i, nxt, n_theta + nxt])
        faces.append([i, n_theta + nxt, n_theta + i])
    cyl_bvh = TriangleBVH(TriangleMesh(cyl_verts, np.asarray(faces, dtype=np.int32)))

    # Quadrature points around both outer wall (r = 0.40) and inner wall (r = 0.30).
    sample_theta = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False, dtype=np.float64)
    sample_z = np.asarray([0.25, 0.75], dtype=np.float64)
    sample_r = np.asarray([r_in, r_out], dtype=np.float64)
    rr, tt, zz = np.meshgrid(sample_r, sample_theta, sample_z, indexing="ij")
    pts_3d = np.stack((rr * np.cos(tt), rr * np.sin(tt), zz), axis=-1).reshape((-1, 3))
    r_3d = np.sqrt(pts_3d[:, 0] ** 2 + pts_3d[:, 1] ** 2)
    rad_3d = np.stack(
        (pts_3d[:, 0] / r_3d, pts_3d[:, 1] / r_3d, np.zeros_like(r_3d)), axis=-1
    )
    sdf_3d = np.where(r_3d >= r_mid, r_3d - r_out, r_in - r_3d)
    grad_3d = np.where((r_3d >= r_mid)[:, None], rad_3d, -rad_3d)
    wts_3d = np.ones((pts_3d.shape[0],), dtype=np.float64) * 0.01

    traction_3d = np.asarray([0.5, -1.0, 2.0], dtype=np.float64)
    cyl_area = 2.0 * math.pi * r_out * 1.0
    cyl_load = prepare_diffuse_surface_traction(
        traction_3d,
        cyl_bvh,
        cyl_area,
        pts_3d,
        wts_3d,
        sdf_3d,
        grad_3d,
        plan,
        maximum_patch_distance=0.14,
        load_id="outer-cylinder",
    )
    f_cyl = cyl_load.force_density(pts_3d, sdf_3d, grad_3d)
    assert bool(jnp.all(f_cyl[r_3d < r_mid] == 0.0))
    assert float(cyl_load.evidence.spill_rejected_fraction) > 0.4
    assert jnp.allclose(
        jnp.sum(f_cyl * wts_3d[:, None], axis=0), cyl_area * traction_3d, atol=1e-12
    )


@pytest.mark.strict_jax
def test_cut_fem_ghost_facets_exclude_cut_exterior_on_untrimmed_mesh() -> None:
    """Untrimmed 4x4 quad mesh cut at x = 0.35 selects zero cut-EXTERIOR facets."""
    mesh = _grid_quad_mesh(4, 4)
    discretization = _scalar_fe(mesh, "quadrilateral")
    coords = np.asarray(mesh.coordinates, dtype=np.float64)
    nodal_sdf = (
        coords[:, 0] - 0.35
    )  # x <= 0.35 active: col0 INTERIOR, col1 CUT, cols 2-3 EXTERIOR

    plan = prepare_cut_finite_element_plan(
        discretization,
        nodal_sdf,
        sign_convention="negative_inside",
        quadrature_order=2,
        classification_version="untrimmed-x035",
    )
    status = np.asarray(plan.cell_status)
    assert int(np.sum(status == int(CutCellStatus.INTERIOR))) == 4
    assert int(np.sum(status == int(CutCellStatus.CUT))) == 4
    assert int(np.sum(status == int(CutCellStatus.EXTERIOR))) == 8

    # Confirm cut-EXTERIOR facets exist on the full mesh and none enter ghost_facet_domain.
    base = discretization.interior_facet_domain
    base_owners = np.asarray(base.owner_cells)
    base_nbrs = np.asarray(base.neighbor_cells)
    cut_ext_count = int(
        np.sum(
            (
                (status[base_owners] == int(CutCellStatus.CUT))
                & (status[base_nbrs] == int(CutCellStatus.EXTERIOR))
            )
            | (
                (status[base_owners] == int(CutCellStatus.EXTERIOR))
                & (status[base_nbrs] == int(CutCellStatus.CUT))
            )
        )
    )
    assert cut_ext_count == 4

    assert plan.ghost_facet_domain is not None
    ghost_owners = np.asarray(plan.ghost_facet_domain.owner_cells)
    ghost_nbrs = np.asarray(plan.ghost_facet_domain.neighbor_cells)
    # 4 INTERIOR-CUT facets between col 0 and col 1 + 3 CUT-CUT facets within col 1 = 7 facets.
    assert ghost_owners.size == 7
    assert np.all(status[ghost_owners] != int(CutCellStatus.EXTERIOR))
    assert np.all(status[ghost_nbrs] != int(CutCellStatus.EXTERIOR))
    assert np.all(
        (status[ghost_owners] == int(CutCellStatus.CUT))
        | (status[ghost_nbrs] == int(CutCellStatus.CUT))
    )


@pytest.mark.strict_jax
def test_cut_fem_q1_non_affine_saddle_fidelity_and_affine_exactness() -> None:
    """Non-affine Q1 nodal quad/hex fields are not EXACT; affine Q1 and simplicial P1 stay EXACT."""
    quad_mesh = _grid_quad_mesh(1, 1)
    quad_fe = _scalar_fe(quad_mesh, "quadrilateral")
    quad_coords = np.asarray(quad_mesh.coordinates, dtype=np.float64)
    # Vertex ordering from _grid_quad_mesh(1, 1): (0,0), (0,1), (1,0), (1,1).
    # Saddle field phi(x, y) = (2x - 1)(2y - 1) has values +1 at (0,0)/(1,1) and -1 at (1,0)/(0,1).
    saddle_quad = (2.0 * quad_coords[:, 0] - 1.0) * (2.0 * quad_coords[:, 1] - 1.0)
    plan_saddle = prepare_cut_finite_element_plan(quad_fe, saddle_quad)
    assert plan_saddle.fidelity is SharpMeasureFidelity.UNQUALIFIED
    assert plan_saddle.surface_quadrature.fidelity is SharpMeasureFidelity.UNQUALIFIED

    plan_saddle_bounded = prepare_cut_finite_element_plan(
        quad_fe, saddle_quad, enclosure_bound=1.0e-2
    )
    assert plan_saddle_bounded.fidelity is SharpMeasureFidelity.CERTIFIED_BOUNDED_ERROR

    affine_quad = 0.7 * quad_coords[:, 0] - 0.4 * quad_coords[:, 1] - 0.1
    assert (
        prepare_cut_finite_element_plan(quad_fe, affine_quad).fidelity
        is SharpMeasureFidelity.EXACT
    )

    # 3D hex: trilinear cross term u*v*w must downgrade from EXACT; affine field stays EXACT.
    hex_mesh = _grid_hex_mesh(1, 1, 1)
    hex_fe = _scalar_fe(hex_mesh, "hexahedron")
    hex_coords = np.asarray(hex_mesh.coordinates, dtype=np.float64)
    non_affine_hex = (
        hex_coords[:, 0]
        + hex_coords[:, 1]
        + hex_coords[:, 2]
        - 1.2
        + 0.5 * hex_coords[:, 0] * hex_coords[:, 1] * hex_coords[:, 2]
    )
    assert (
        prepare_cut_finite_element_plan(hex_fe, non_affine_hex).fidelity
        is SharpMeasureFidelity.UNQUALIFIED
    )
    affine_hex = (
        0.4 * hex_coords[:, 0] + 0.3 * hex_coords[:, 1] - 0.2 * hex_coords[:, 2] - 0.1
    )
    assert (
        prepare_cut_finite_element_plan(hex_fe, affine_hex).fidelity
        is SharpMeasureFidelity.EXACT
    )

    # Simplicial P1 nodal field is always EXACT even when sampled from a nonlinear formula.
    tri_mesh = _grid_tri_mesh(2, 2)
    tri_fe = _scalar_fe(tri_mesh, "triangle")
    tri_coords = np.asarray(tri_mesh.coordinates, dtype=np.float64)
    tri_saddle = (2.0 * tri_coords[:, 0] - 1.0) * (2.0 * tri_coords[:, 1] - 1.0) + 0.15
    assert (
        prepare_cut_finite_element_plan(tri_fe, tri_saddle).fidelity
        is SharpMeasureFidelity.EXACT
    )


@pytest.mark.strict_jax
def test_cut_fem_refuses_axisymmetric_measure_warped_hex_interior_and_trimmed_plan_types() -> (
    None
):
    """Non-Cartesian measure fails closed; warped interior hex stays INTERIOR; TrimmedMeshPlan checks types."""
    # 1. Axisymmetric-rz coordinate_measure must fail closed.
    axi_mesh = _grid_quad_mesh(2, 2)
    axi_field = phx.discretization.FiniteElementFieldSpec(
        "u", phx.discretization.lagrange_element("quadrilateral", 1)
    )
    axi_fe = phx.discretization.FiniteElementPlan(
        axi_mesh,
        axi_field,
        coordinate_measure=CoordinateMeasurePlan("axisymmetric-rz", radial_axis=0),
    ).prepare()
    axi_coords = np.asarray(axi_mesh.coordinates, dtype=np.float64)
    with pytest.raises(ValueError, match="Cartesian coordinate measure"):
        prepare_cut_finite_element_plan(axi_fe, axi_coords[:, 0] - 0.5)

    # 2. All-inside warped 3D hexahedron with quadrature_order=1 must be classified INTERIOR.
    warped_coords = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (1.2, 1.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0, 0.0, 1.3),
            (1.4, 1.3, 0.8),
            (0.0, 1.1, 1.2),
        ),
        dtype=np.float64,
    )
    warped_hex = phx.discretization.CellMesh(
        warped_coords,
        (
            phx.discretization.CellBlock(
                "warped",
                "hexahedron",
                np.asarray([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32),
            ),
        ),
    )
    warped_fe = _scalar_fe(warped_hex, "hexahedron")
    all_inside_sdf = np.full((8,), -1.0, dtype=np.float64)
    warped_plan = prepare_cut_finite_element_plan(
        warped_fe,
        all_inside_sdf,
        sign_convention="negative_inside",
        quadrature_order=1,
    )
    assert np.asarray(warped_plan.cell_status).tolist() == [int(CutCellStatus.INTERIOR)]
    assert np.asarray(warped_plan.cut_cells).size == 0
    assert math.isclose(
        float(warped_plan.volume_fractions[0]), 1.0, rel_tol=0.0, abs_tol=1e-15
    )
    assert warped_plan.ghost_facet_domain is None

    # 3. TrimmedMeshPlan rejects float/bool index arrays and bool pruned_cell_count.
    with pytest.raises(TypeError, match="integer"):
        TrimmedMeshPlan(
            axi_mesh.mesh_id,
            axi_mesh,
            np.asarray([0.0, 1.0], dtype=np.float64),
            np.asarray([0, 1], dtype=np.int32),
            np.asarray([0, 1], dtype=np.int32),
            0,
        )
    with pytest.raises(TypeError, match="integer"):
        TrimmedMeshPlan(
            axi_mesh.mesh_id,
            axi_mesh,
            np.asarray([0, 1], dtype=np.int32),
            np.asarray([True, False], dtype=np.bool_),
            np.asarray([0, 1], dtype=np.int32),
            0,
        )
    with pytest.raises(TypeError, match="integer"):
        TrimmedMeshPlan(
            axi_mesh.mesh_id,
            axi_mesh,
            np.asarray([0, 1], dtype=np.int32),
            np.asarray([0, 1], dtype=np.int32),
            np.asarray([0.0, 1.0], dtype=np.float64),
            0,
        )
    with pytest.raises(TypeError, match="pruned_cell_count"):
        TrimmedMeshPlan(
            axi_mesh.mesh_id,
            axi_mesh,
            np.asarray([0, 1], dtype=np.int32),
            np.asarray([0, 1], dtype=np.int32),
            np.asarray([0, 1], dtype=np.int32),
            True,
        )


def test_diffuse_surface_load_action_unrelated_user_args_subset_domain_and_evidence() -> (
    None
):
    """Unrelated user_args fall back cleanly; subset domains slice SDFs; evidence validates bounds."""
    mesh = _grid_quad_mesh(4, 4)  # 16 cells
    field = phx.discretization.FiniteElementFieldSpec(
        "u", phx.discretization.lagrange_element("quadrilateral", 1), component_shape=(2,)
    )
    discretization = phx.discretization.FiniteElementPlan(mesh, field).prepare()
    geom = discretization.block_geometries[0][0]
    pts = geom.physical_points  # (16, 4, 2)
    wts = geom.physical_weights  # (16, 4)

    def slab_sdf(points: Array, y_center: float) -> tuple[Array, Array]:
        dy = points[..., 1] - jnp.asarray(y_center, dtype=points.dtype)
        sdf = jnp.abs(dy) - jnp.asarray(0.1, dtype=points.dtype)
        grad_y = jnp.where(
            dy >= jnp.asarray(0.0, dtype=points.dtype),
            jnp.asarray(1.0, dtype=points.dtype),
            jnp.asarray(-1.0, dtype=points.dtype),
        )
        return sdf, jnp.stack((jnp.zeros_like(dy), grad_y), axis=-1)

    sdf_vals, sdf_grads = slab_sdf(pts, 0.5)
    patch_bvh = SegmentBVH(
        jnp.asarray([[1.0, 0.6], [0.0, 0.6]], dtype=jnp.float64),
        jnp.asarray([[0, 1]], dtype=jnp.int32),
    )
    diffuse_plan = DiffuseDomainPlan(
        0.08, sign_convention="negative_inside", profile="tanh"
    )
    traction = jnp.asarray([1.5, -2.0], dtype=jnp.float64)
    load = prepare_diffuse_surface_traction(
        traction,
        patch_bvh,
        1.0,
        pts,
        wts,
        sdf_vals,
        sdf_grads,
        diffuse_plan,
        maximum_patch_distance=0.25,
        load_id="slab-subset-test",
    )

    # 1. Full-domain action ignores unrelated user_args and honors explicit SDF overrides.
    full_action = diffuse_surface_load_action("u", load, sdf_vals, sdf_grads)
    full_compiled = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("diffuse-full", "u", (full_action,)),
        discretization,
        execution_policy=phx.equations.FiniteElementExecutionPolicy(
            realization="matrix_free"
        ),
    )
    zeros = jnp.zeros((discretization.dof_maps[0].global_dof_count, 2), dtype=jnp.float64)
    res_base = full_compiled.full_residual(zeros)
    res_unrelated_map = full_compiled.full_residual(zeros, {"temp": 300.0})
    res_unrelated_tuple = full_compiled.full_residual(zeros, (300.0, 1.0))
    assert jnp.allclose(res_unrelated_map, res_base, atol=1e-14)
    assert jnp.allclose(res_unrelated_tuple, res_base, atol=1e-14)

    shifted_sdf, shifted_grads = slab_sdf(pts, 0.55)
    res_override_map = full_compiled.full_residual(
        zeros, {"sdf_values": shifted_sdf, "sdf_gradients": shifted_grads}
    )
    res_override_fields = full_compiled.full_residual(
        zeros,
        evaluate_diffuse_fields_at_points(diffuse_plan, shifted_sdf, shifted_grads),
    )
    assert jnp.allclose(res_override_map, res_override_fields, atol=1e-14)
    assert not bool(jnp.allclose(res_override_map, res_base, atol=1e-6))

    # 2. Subset domain (8 of 16 cells, non-contiguous indices) works with full OR pre-sliced SDFs.
    subset_indices = np.asarray([0, 2, 4, 6, 8, 10, 12, 14], dtype=np.int32)
    sub_domain = IntegrationDomain(
        "cell",
        subset_indices,
        discretization.cell_domain.support_id,
        discretization.cell_domain.entity_set_id,
    )
    sub_action_from_full = diffuse_surface_load_action(
        "u", load, sdf_vals, sdf_grads, domain=sub_domain
    )
    sub_action_presliced = diffuse_surface_load_action(
        "u",
        load,
        sdf_vals[subset_indices],
        sdf_grads[subset_indices],
        domain=sub_domain,
    )
    sub_compiled = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("diffuse-sub", "u", (sub_action_from_full,)),
        discretization,
        execution_policy=phx.equations.FiniteElementExecutionPolicy(
            realization="matrix_free"
        ),
    )
    sub_compiled_pre = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("diffuse-sub-pre", "u", (sub_action_presliced,)),
        discretization,
        execution_policy=phx.equations.FiniteElementExecutionPolicy(
            realization="matrix_free"
        ),
    )
    res_sub = sub_compiled.full_residual(zeros)
    res_sub_pre = sub_compiled_pre.full_residual(zeros)
    res_sub_unrelated = sub_compiled.full_residual(zeros, {"temp": 300.0})
    assert jnp.allclose(res_sub, res_sub_pre, atol=1e-14)
    assert jnp.allclose(res_sub_unrelated, res_sub, atol=1e-14)

    # Sum of nodal residual over subset matches direct force integration over those 8 cells.
    sub_force = load.force_density(
        pts[subset_indices], sdf_vals[subset_indices], sdf_grads[subset_indices]
    )
    expected_sub_total = jnp.sum(sub_force * wts[subset_indices, :, None], axis=(0, 1))
    assert jnp.allclose(jnp.sum(res_sub, axis=0), -expected_sub_total, atol=1e-12)

    # Subset action handles BOTH full-mesh (16, 4) and subset (8, 4) runtime SDF overrides.
    res_sub_override_full = sub_compiled.full_residual(
        zeros, {"sdf_values": shifted_sdf, "sdf_gradients": shifted_grads}
    )
    res_sub_override_sliced = sub_compiled.full_residual(
        zeros,
        {
            "sdf_values": shifted_sdf[subset_indices],
            "sdf_gradients": shifted_grads[subset_indices],
        },
    )
    assert jnp.allclose(res_sub_override_full, res_sub_override_sliced, atol=1e-14)

    # 3. DiffuseLoadEvidence rejects negative/non-finite quantities and out-of-range spill fraction.
    with pytest.raises(ValueError, match="target_area"):
        DiffuseLoadEvidence(
            target_area=-1.0,
            discrete_weight=1.0,
            conservation_scale=1.0,
            spill_rejected_fraction=0.1,
            minimum_normal_alignment=0.9,
            valid=True,
        )
    with pytest.raises(ValueError, match="discrete_weight"):
        DiffuseLoadEvidence(
            target_area=1.0,
            discrete_weight=math.nan,
            conservation_scale=1.0,
            spill_rejected_fraction=0.1,
            minimum_normal_alignment=0.9,
            valid=True,
        )
    with pytest.raises(ValueError, match="conservation_scale"):
        DiffuseLoadEvidence(
            target_area=1.0,
            discrete_weight=1.0,
            conservation_scale=-0.5,
            spill_rejected_fraction=0.1,
            minimum_normal_alignment=0.9,
            valid=True,
        )
    with pytest.raises(ValueError, match="spill_rejected_fraction"):
        DiffuseLoadEvidence(
            target_area=1.0,
            discrete_weight=1.0,
            conservation_scale=1.0,
            spill_rejected_fraction=1.2,
            minimum_normal_alignment=0.9,
            valid=True,
        )
    with pytest.raises(TypeError, match="boolean"):
        DiffuseLoadEvidence(
            target_area=1.0,
            discrete_weight=1.0,
            conservation_scale=1.0,
            spill_rejected_fraction=0.2,
            minimum_normal_alignment=0.9,
            valid=1,
        )


@pytest.mark.strict_jax
def test_diffuse_surface_traction_3d_triangle_bvh_strict_jax() -> None:
    """3D TriangleBVH diffuse surface traction & action evaluator pass under strict_jax."""
    mesh = _grid_hex_mesh(2, 2, 2)  # 8 hex cells
    field = phx.discretization.FiniteElementFieldSpec(
        "u", phx.discretization.lagrange_element("hexahedron", 1), component_shape=(3,)
    )
    discretization = phx.discretization.FiniteElementPlan(mesh, field).prepare()
    geom = discretization.block_geometries[0][0]
    pts = geom.physical_points  # (8, 8, 3)
    wts = geom.physical_weights  # (8, 8)

    # Planar slab z in [0.4, 0.6] with TriangleBVH on top face z = 0.6 (outward normal +z).
    dy = pts[..., 2] - jnp.asarray(0.5, dtype=jnp.float64)
    sdf_vals = jnp.abs(dy) - jnp.asarray(0.1, dtype=jnp.float64)
    grad_z = jnp.where(
        dy >= jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
        jnp.asarray(-1.0, dtype=jnp.float64),
    )
    sdf_grads = jnp.stack((jnp.zeros_like(dy), jnp.zeros_like(dy), grad_z), axis=-1)

    top_verts = np.asarray(
        ((0.0, 0.0, 0.6), (1.0, 0.0, 0.6), (1.0, 1.0, 0.6), (0.0, 1.0, 0.6)),
        dtype=np.float64,
    )
    top_faces = np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32)
    patch_bvh = TriangleBVH(TriangleMesh(top_verts, top_faces))
    diffuse_plan = DiffuseDomainPlan(
        0.1, sign_convention="negative_inside", profile="tanh"
    )
    traction = jnp.asarray([1.0, -0.5, 2.0], dtype=jnp.float64)
    load = prepare_diffuse_surface_traction(
        traction,
        patch_bvh,
        1.0,
        pts,
        wts,
        sdf_vals,
        sdf_grads,
        diffuse_plan,
        maximum_patch_distance=0.35,
        load_id="hex-top-strict",
    )
    force = load.force_density(pts, sdf_vals, sdf_grads)
    assert jnp.allclose(
        jnp.sum(force * wts[..., None], axis=(0, 1)), traction, atol=1e-12
    )

    sub_idx = np.asarray([1, 3, 5, 7], dtype=np.int32)
    sub_domain = IntegrationDomain(
        "cell",
        sub_idx,
        discretization.cell_domain.support_id,
        discretization.cell_domain.entity_set_id,
    )
    action = diffuse_surface_load_action(
        "u", load, sdf_vals, sdf_grads, domain=sub_domain
    )
    sub_pts = pts[sub_idx]
    eval_base = action.source.evaluate(sub_pts, None)
    eval_unrelated = action.source.evaluate(sub_pts, {"temp": 300.0})
    eval_override_full = action.source.evaluate(
        sub_pts, {"sdf_values": sdf_vals, "sdf_gradients": sdf_grads}
    )
    assert jnp.allclose(eval_base, force[sub_idx], atol=1e-14)
    assert jnp.allclose(eval_unrelated, eval_base, atol=1e-14)
    assert jnp.allclose(eval_override_full, eval_base, atol=1e-14)
