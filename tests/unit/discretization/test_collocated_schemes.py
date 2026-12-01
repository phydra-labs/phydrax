#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
from phydrax.discretization._cell_complex import polyhedral_connectivity
from phydrax.discretization._cell_mesh import CellBlock, CellMesh
from phydrax.discretization.finite_volume._collocated_schemes import (
    cell_limited_gradient,
    compute_collocated_face_metrics,
    ConvectionSchemeKind,
    ddt_flux_correction,
    evaluate_convection_face_weights,
    evaluate_face_normal_gradient,
    face_flux_courant_number,
    FaceNormalGradientKind,
    gauss_green_gradient,
    GradientLimiterKind,
    GradientSchemeKind,
    interpolate_cell_to_face,
    prepare_cell_face_gather_table,
    prepare_reconstruct_gram_factors,
    reconstruct_cell_vector,
    TemporalSchemeKind,
)
from phydrax.discretization.finite_volume._unstructured import (
    UnstructuredFiniteVolumeDiscretization,
    UnstructuredFiniteVolumePlan,
)
from phydrax.discretization.finite_volume._unstructured_incompressible import (
    PreparedUnstructuredCollocatedOperators,
)


pytestmark = pytest.mark.strict_jax


def _quad_grid_operators(
    x_nodes: np.ndarray,
    y_nodes: np.ndarray,
    *,
    shear: float = 0.0,
    distort: float = 0.0,
    nonorthogonality_clamp: float = 0.05,
    regularization_tolerance: float = 1e-9,
) -> PreparedUnstructuredCollocatedOperators:
    nx = x_nodes.size - 1
    ny = y_nodes.size - 1
    xs, ys = np.meshgrid(x_nodes, y_nodes, indexing="xy")
    x_flat = xs.reshape((-1,))
    y_flat = ys.reshape((-1,))
    x_coords = x_flat + shear * y_flat + distort * x_flat * y_flat
    y_coords = y_flat + 0.5 * distort * x_flat * (1.0 - y_flat)
    vertices = np.stack((x_coords, y_coords), axis=-1).astype(np.float64)
    quads = []
    for j in range(ny):
        for i in range(nx):
            ll = j * (nx + 1) + i
            lr = ll + 1
            ul = ll + (nx + 1)
            ur = ul + 1
            quads.append((ll, lr, ur, ul))
    discretization = UnstructuredFiniteVolumePlan(
        vertices, quadrilaterals=np.asarray(quads, dtype=np.int32)
    ).prepare()
    gradient = phx.discretization.CellPolynomialReconstructionPlan(1).prepare(
        discretization
    )
    return PreparedUnstructuredCollocatedOperators(
        discretization,
        gradient,
        nonorthogonality_clamp=nonorthogonality_clamp,
        regularization_tolerance=regularization_tolerance,
    )


def _triangle_operators(
    nx: int = 4, ny: int = 4
) -> PreparedUnstructuredCollocatedOperators:
    x_nodes = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    y_nodes = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    xs, ys = np.meshgrid(x_nodes, y_nodes, indexing="xy")
    vertices = np.stack((xs.reshape((-1,)), ys.reshape((-1,))), axis=-1)
    triangles = []
    for j in range(ny):
        for i in range(nx):
            ll = j * (nx + 1) + i
            lr = ll + 1
            ul = ll + (nx + 1)
            ur = ul + 1
            triangles.append((ll, lr, ur))
            triangles.append((ll, ur, ul))
    discretization = UnstructuredFiniteVolumePlan(
        vertices, triangles=np.asarray(triangles, dtype=np.int32)
    ).prepare()
    gradient = phx.discretization.CellPolynomialReconstructionPlan(1).prepare(
        discretization
    )
    return PreparedUnstructuredCollocatedOperators(discretization, gradient)


def _tetrahedral_operators() -> PreparedUnstructuredCollocatedOperators:
    vertices = np.asarray(
        (
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (0.7, 0.7, 0.7),
            (-1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, -1.0),
        ),
        dtype=np.float64,
    )
    x, y, z = vertices.T
    vertices = np.stack(
        (x + 0.11 * y + 0.04 * z, y + 0.07 * z + 0.03 * x, z + 0.05 * x),
        axis=-1,
    )
    tetrahedra = np.asarray(
        (
            (0, 1, 2, 3),
            (1, 2, 3, 4),
            (0, 2, 3, 5),
            (0, 1, 3, 6),
            (0, 1, 2, 7),
        ),
        dtype=np.int32,
    )
    discretization = UnstructuredFiniteVolumePlan(
        vertices, tetrahedra=tetrahedra
    ).prepare()
    gradient = phx.discretization.CellPolynomialReconstructionPlan(1).prepare(
        discretization
    )
    return PreparedUnstructuredCollocatedOperators(discretization, gradient)


def _periodic_quad_operators() -> PreparedUnstructuredCollocatedOperators:
    x_nodes = np.asarray((0.0, 0.15, 0.40, 0.75, 1.0), dtype=np.float64)
    y_nodes = np.asarray((0.0, 0.20, 0.55, 1.0), dtype=np.float64)
    nx = x_nodes.size - 1
    ny = y_nodes.size - 1
    xs, ys = np.meshgrid(x_nodes, y_nodes, indexing="xy")
    vertices = np.stack((xs.reshape((-1,)), ys.reshape((-1,))), axis=-1)
    quads = []
    for j in range(ny):
        for i in range(nx):
            ll = j * (nx + 1) + i
            lr = ll + 1
            ul = ll + (nx + 1)
            ur = ul + 1
            quads.append((ll, lr, ur, ul))
    quad_array = np.asarray(quads, dtype=np.int32)
    base_disc = UnstructuredFiniteVolumePlan(
        vertices, quadrilaterals=quad_array
    ).prepare()
    fc = np.asarray(base_disc.face_centers, dtype=np.float64)
    bnd = np.flatnonzero(np.asarray(base_disc.neighbor_cells) < 0)
    left = bnd[np.isclose(fc[bnd, 0], 0.0)]
    right = bnd[np.isclose(fc[bnd, 0], 1.0)]
    bottom = bnd[np.isclose(fc[bnd, 1], 0.0)]
    top = bnd[np.isclose(fc[bnd, 1], 1.0)]
    left = left[np.argsort(fc[left, 1])]
    right = right[np.argsort(fc[right, 1])]
    bottom = bottom[np.argsort(fc[bottom, 0])]
    top = top[np.argsort(fc[top, 0])]
    joins = np.concatenate(
        (np.stack((left, right), axis=-1), np.stack((bottom, top), axis=-1)), axis=0
    ).astype(np.int32)
    translations = np.concatenate(
        (
            np.broadcast_to(np.asarray((1.0, 0.0), dtype=np.float64), (left.size, 2)),
            np.broadcast_to(np.asarray((0.0, 1.0), dtype=np.float64), (bottom.size, 2)),
        ),
        axis=0,
    )
    connectivity = base_disc.connectivity
    assert isinstance(connectivity, phx.discretization.PolygonalConnectivity)
    edges = np.asarray(connectivity.edges, dtype=np.int32)
    seam_plan = UnstructuredFiniteVolumePlan(
        vertices,
        quadrilaterals=quad_array,
        boundary_patches={"__periodic_seam__": edges[np.sort(joins.reshape(-1))]},
    )
    periodic_plan = UnstructuredFiniteVolumePlan._with_owner_local_joins(
        seam_plan, None, joins, translations
    )
    discretization = periodic_plan.prepare()
    gradient = phx.discretization.CellPolynomialReconstructionPlan(1).prepare(
        discretization
    )
    return PreparedUnstructuredCollocatedOperators(discretization, gradient)


def _extruded_hex_discretization(
    *, nx: int = 2, ny: int = 2, nz: int = 2, rotation: np.ndarray | None = None
) -> UnstructuredFiniteVolumeDiscretization:
    x_nodes = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    y_nodes = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    z_nodes = np.linspace(0.0, 0.5, nz + 1, dtype=np.float64)
    vertices = np.asarray(
        [(x, y, z) for z in z_nodes for y in y_nodes for x in x_nodes],
        dtype=np.float64,
    )
    if rotation is not None:
        vertices = vertices @ rotation.T
    layer = (nx + 1) * (ny + 1)
    cells = []
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                v0 = k * layer + j * (nx + 1) + i
                v1 = v0 + 1
                v2 = v1 + (nx + 1)
                v3 = v0 + (nx + 1)
                cells.append(
                    (
                        v0,
                        v1,
                        v2,
                        v3,
                        v0 + layer,
                        v1 + layer,
                        v2 + layer,
                        v3 + layer,
                    )
                )
    cell_array = np.asarray(cells, dtype=np.int32)
    mesh = CellMesh(
        vertices,
        (CellBlock("volume", "hexahedron", cell_array),),
        polyhedral_connectivity=polyhedral_connectivity(
            (("hexahedron", cell_array),), vertices.shape[0]
        ),
    )
    return UnstructuredFiniteVolumePlan.from_cell_mesh(mesh).prepare()


def _reconstruct_from_tables(
    discretization: UnstructuredFiniteVolumeDiscretization,
    face_flux: jax.Array,
    gram_inv: jax.Array,
) -> jax.Array:
    indices, _, valid = prepare_cell_face_gather_table(discretization)
    dtype = face_flux.dtype
    unit_normals = (
        discretization.area_vectors / discretization.face_measures[:, None]
    ).astype(dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    rhs = jnp.sum(
        jnp.where(valid, face_flux[indices], zero)[:, :, None] * unit_normals[indices],
        axis=1,
    )
    return phx.ein.contract("cij,cj->ci", gram_inv.astype(dtype), rhs)


def _face_values_from_weights(
    operators: PreparedUnstructuredCollocatedOperators,
    field: jax.Array,
    owner_weight: jax.Array,
    deferred: jax.Array,
) -> jax.Array:
    owner = operators.discretization.owner_cells
    neighbor = operators.discretization.neighbor_cells
    safe_neighbor = jnp.maximum(neighbor, 0)
    tail_ones = (1,) * (field.ndim - 1)
    weight = owner_weight.reshape((owner.size,) + tail_ones)
    one = jnp.asarray(1.0, dtype=field.dtype)
    return weight * field[owner] + (one - weight) * field[safe_neighbor] + deferred


def test_face_metrics_stretched_tilted_skewed_3d_and_periodic() -> None:
    x_stretched = np.asarray((0.0, 0.08, 0.22, 0.50, 1.0), dtype=np.float64)
    y_stretched = np.asarray((0.0, 0.12, 0.35, 1.0), dtype=np.float64)
    stretched = _quad_grid_operators(x_stretched, y_stretched)
    interior = stretched.interior_faces
    weights = stretched.interpolation_weights
    assert jnp.any(jnp.abs(weights[interior] - 0.5) > 0.1)
    np.testing.assert_allclose(weights[~interior], 1.0, rtol=0.0, atol=1e-15)

    slope = jnp.asarray((1.7, -0.9), dtype=jnp.float64)
    offset = jnp.asarray(0.35, dtype=jnp.float64)
    cell_centers = stretched.discretization.cell_centers
    face_centers = stretched.discretization.face_centers
    linear_cell = jnp.sum(cell_centers * slope[None, :], axis=-1) + offset
    linear_face_exact = jnp.sum(face_centers * slope[None, :], axis=-1) + offset
    interpolated = stretched.interpolate_cell_to_face(
        linear_cell, boundary_values=linear_face_exact
    )
    np.testing.assert_allclose(interpolated, linear_face_exact, rtol=1e-13, atol=1e-13)
    owner = stretched.discretization.owner_cells
    neighbor = jnp.maximum(stretched.discretization.neighbor_cells, 0)
    naive_midpoint = 0.5 * (linear_cell[owner] + linear_cell[neighbor])
    assert (
        float(jnp.max(jnp.abs(naive_midpoint[interior] - linear_face_exact[interior])))
        > 0.02
    )

    inv_diag = 2.0 + 0.6 * cell_centers[:, 0] + 0.4 * cell_centers[:, 1]
    inv_face_exact = 2.0 + 0.6 * face_centers[:, 0] + 0.4 * face_centers[:, 1]
    inv_face = stretched.interpolate_inverse_momentum_weighted(
        inv_diag, boundary_values=inv_face_exact
    )
    np.testing.assert_allclose(inv_face, inv_face_exact, rtol=1e-13, atol=1e-13)

    # Tilted 60-degree parallelogram mesh + high clamp forces non-orthogonality clamping
    shear = float(np.tan(np.radians(60.0)))
    x_uniform = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    y_uniform = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    tilted_clamped = _quad_grid_operators(
        x_uniform, y_uniform, shear=shear, nonorthogonality_clamp=0.8
    )
    connector = tilted_clamped.owner_to_face - tilted_clamped.neighbor_to_face
    recomposed = (
        tilted_clamped.orthogonal_delta_coeffs[:, None] * connector
        + tilted_clamped.nonorthogonal_correction_vectors
    )
    np.testing.assert_allclose(
        recomposed[tilted_clamped.interior_faces],
        tilted_clamped.unit_normals[tilted_clamped.interior_faces],
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        tilted_clamped.nonorthogonal_correction_vectors[~tilted_clamped.interior_faces],
        0.0,
        atol=1e-15,
    )
    connector_mag = jnp.linalg.norm(connector, axis=-1)
    assert jnp.all(
        tilted_clamped.orthogonal_delta_coeffs <= 1.0 / (0.8 * connector_mag) + 1e-12
    )

    # Distorted skewed mesh: skewness vector is nonzero and lies in the face plane
    skewed = _quad_grid_operators(x_uniform, y_uniform, distort=0.22)
    skew_int = skewed.skewness_vectors[skewed.interior_faces]
    assert float(jnp.max(jnp.linalg.norm(skew_int, axis=-1))) > 1e-4
    np.testing.assert_allclose(
        jnp.sum(skew_int * skewed.unit_normals[skewed.interior_faces], axis=-1),
        0.0,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        skewed.skewness_vectors[~skewed.interior_faces], 0.0, atol=1e-15
    )

    # 3D tetrahedral mesh: verify gather table deterministic ascending order and prepared_id
    tet = _tetrahedral_operators()
    indices_host = np.asarray(tet.cell_face_indices)
    valid_host = np.asarray(tet.cell_face_valid)
    for row in range(indices_host.shape[0]):
        row_faces = indices_host[row, valid_host[row]]
        assert row_faces.size == 4
        assert np.all(np.diff(row_faces) > 0)
    tet_alt = PreparedUnstructuredCollocatedOperators(
        tet.discretization,
        tet.gradient,
        nonorthogonality_clamp=0.1,
        regularization_tolerance=1e-8,
    )
    assert tet_alt.prepared_id != tet.prepared_id
    tet_same = PreparedUnstructuredCollocatedOperators(tet.discretization, tet.gradient)
    assert tet_same.prepared_id == tet.prepared_id

    # Periodic mesh: seamless positive connector & exact stretched seam weights
    periodic = _periodic_quad_operators()
    assert periodic.discretization.periodic_face_translations is not None
    assert jnp.all(periodic.projected_distances > 0.0)
    assert jnp.all(periodic.interior_faces)
    per_connector = periodic.owner_to_face - periodic.neighbor_to_face
    assert jnp.all(jnp.sum(per_connector * periodic.unit_normals, axis=-1) > 0.0)
    recomposed_per = (
        periodic.orthogonal_delta_coeffs[:, None] * per_connector
        + periodic.nonorthogonal_correction_vectors
    )
    np.testing.assert_allclose(
        recomposed_per, periodic.unit_normals, rtol=1e-13, atol=1e-13
    )
    x_seams = jnp.abs(periodic.discretization.periodic_face_translations[:, 0]) > 0.5
    assert int(jnp.sum(x_seams)) == 3
    # Cell 0 width 0.15 (d_P=0.075), cell 3 width 0.25 (d_N=0.125) => w_f = 0.625, delta = 5.0
    np.testing.assert_allclose(
        periodic.interpolation_weights[x_seams], 0.625, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        periodic.orthogonal_delta_coeffs[x_seams], 5.0, rtol=1e-13, atol=1e-13
    )
    per_centers = periodic.discretization.cell_centers
    periodic_field = jnp.sin(2.0 * jnp.pi * per_centers[:, 0]) + 0.5 * jnp.cos(
        2.0 * jnp.pi * per_centers[:, 1]
    )
    per_face_centers = periodic.discretization.face_centers
    per_face_exact = jnp.sin(2.0 * jnp.pi * per_face_centers[:, 0]) + 0.5 * jnp.cos(
        2.0 * jnp.pi * per_face_centers[:, 1]
    )
    per_interp = periodic.interpolate_cell_to_face(periodic_field)
    seams = jnp.any(periodic.discretization.periodic_face_translations != 0.0, axis=-1)
    assert bool(jnp.any(seams))
    assert float(jnp.max(jnp.abs(per_interp[seams] - per_face_exact[seams]))) < 0.25


def test_gauss_green_gradient_linear_exactness_and_skewness_correction() -> None:
    x_stretched = np.asarray((0.0, 0.1, 0.3, 0.65, 1.0), dtype=np.float64)
    y_stretched = np.asarray((0.0, 0.15, 0.45, 1.0), dtype=np.float64)
    stretched = _quad_grid_operators(x_stretched, y_stretched)
    centers = stretched.discretization.cell_centers
    faces = stretched.discretization.face_centers
    slope = jnp.asarray((2.3, -1.4), dtype=jnp.float64)
    scalar = jnp.sum(centers * slope[None, :], axis=-1) + 0.5
    scalar_bnd = jnp.sum(faces * slope[None, :], axis=-1) + 0.5
    grad_scalar = stretched.gauss_green_gradient(scalar, boundary_values=scalar_bnd)
    np.testing.assert_allclose(
        grad_scalar,
        jnp.broadcast_to(slope[None, :], grad_scalar.shape),
        rtol=1e-12,
        atol=1e-12,
    )

    matrix = jnp.asarray(((1.2, -0.7), (0.4, 2.1), (-0.8, 0.5)), dtype=jnp.float64)
    bias = jnp.asarray((0.1, -0.2, 0.3), dtype=jnp.float64)[None, :]
    vector = centers @ matrix.T + bias
    vector_bnd = faces @ matrix.T + bias
    grad_vector = gauss_green_gradient(
        stretched, vector, boundary_values=vector_bnd, skewness_corrected=True
    )
    np.testing.assert_allclose(
        grad_vector,
        jnp.broadcast_to(matrix[None, :, :], grad_vector.shape),
        rtol=1e-12,
        atol=1e-12,
    )

    # Skewed unstructured mesh: skewness_corrected=True significantly reduces error
    skewed = _quad_grid_operators(
        np.linspace(0.0, 1.0, 6, dtype=np.float64),
        np.linspace(0.0, 1.0, 6, dtype=np.float64),
        distort=0.25,
    )
    sc = skewed.discretization.cell_centers
    sf = skewed.discretization.face_centers
    s_field = jnp.sum(sc * slope[None, :], axis=-1)
    s_bnd = jnp.sum(sf * slope[None, :], axis=-1)
    uncorrected = gauss_green_gradient(
        skewed, s_field, boundary_values=s_bnd, skewness_corrected=False
    )
    corrected = gauss_green_gradient(
        skewed, s_field, boundary_values=s_bnd, skewness_corrected=True
    )
    expected = jnp.broadcast_to(slope[None, :], uncorrected.shape)
    err_uncorr = float(jnp.max(jnp.abs(uncorrected - expected)))
    err_corr = float(jnp.max(jnp.abs(corrected - expected)))
    assert err_uncorr > 1e-3
    assert err_corr < 0.05 * err_uncorr

    v_field = sc @ matrix.T
    v_bnd = sf @ matrix.T
    v_uncorr = gauss_green_gradient(
        skewed, v_field, boundary_values=v_bnd, skewness_corrected=False
    )
    v_corr = gauss_green_gradient(
        skewed, v_field, boundary_values=v_bnd, skewness_corrected=True
    )
    v_expected = jnp.broadcast_to(matrix[None, :, :], v_uncorr.shape)
    assert float(jnp.max(jnp.abs(v_corr - v_expected))) < 0.05 * float(
        jnp.max(jnp.abs(v_uncorr - v_expected))
    )

    # Tilted 60-degree parallelogram mesh (m_f == 0): exact to machine precision
    tilted = _quad_grid_operators(
        np.linspace(0.0, 1.0, 5, dtype=np.float64),
        np.linspace(0.0, 1.0, 5, dtype=np.float64),
        shear=float(np.tan(np.radians(60.0))),
    )
    tc = tilted.discretization.cell_centers
    tf = tilted.discretization.face_centers
    t_grad = gauss_green_gradient(
        tilted,
        jnp.sum(tc * slope[None, :], axis=-1),
        boundary_values=jnp.sum(tf * slope[None, :], axis=-1),
        skewness_corrected=True,
    )
    np.testing.assert_allclose(
        t_grad, jnp.broadcast_to(slope[None, :], t_grad.shape), rtol=1e-12, atol=1e-12
    )


def test_cell_limited_gradient_monotonicity_exactness_and_ad() -> None:
    operators = _quad_grid_operators(
        np.linspace(0.0, 1.0, 8, dtype=np.float64),
        np.linspace(0.0, 1.0, 6, dtype=np.float64),
    )
    centers = operators.discretization.cell_centers
    faces = operators.discretization.face_centers
    slope = jnp.asarray((1.5, -0.8), dtype=jnp.float64)
    linear = jnp.sum(centers * slope[None, :], axis=-1) + 0.25
    linear_bnd = jnp.sum(faces * slope[None, :], axis=-1) + 0.25
    expected = jnp.broadcast_to(slope[None, :], (operators.discretization.cell_count, 2))

    # Exactness on linear field for none and Barth-Jespersen (both base schemes)
    for base in ("wlsq", "gauss-green"):
        base_scheme: GradientSchemeKind = base
        for lim in ("none", "barth-jespersen"):
            limiter: GradientLimiterKind = lim
            grad = operators.cell_limited_gradient(
                linear,
                base_scheme=base_scheme,
                limiter=limiter,
                boundary_values=linear_bnd,
            )
            np.testing.assert_allclose(grad, expected, rtol=1e-11, atol=1e-11)

    # Venkatakrishnan exact on uniform interior cells for linear field
    venkat_grad = cell_limited_gradient(
        operators,
        linear,
        base_scheme="gauss-green",
        limiter="venkatakrishnan",
        venkatakrishnan_k=1.0,
        boundary_values=linear_bnd,
    )
    interior_cells = (
        (centers[:, 0] > 0.2)
        & (centers[:, 0] < 0.8)
        & (centers[:, 1] > 0.2)
        & (centers[:, 1] < 0.8)
    )
    np.testing.assert_allclose(
        venkat_grad[interior_cells], expected[interior_cells], rtol=1e-11, atol=1e-11
    )

    # Monotonicity on a step discontinuity
    step = jnp.where(centers[:, 0] < 0.5, 1.0, 0.0)
    step_bnd = jnp.where(faces[:, 0] < 0.5, 1.0, 0.0)
    indices = operators.cell_face_indices
    is_owner = operators.cell_face_is_owner
    valid = operators.cell_face_valid
    r_cf = jnp.where(
        is_owner[:, :, None],
        operators.owner_to_face[indices],
        operators.neighbor_to_face[indices],
    )
    for limiter_name, k_val in (("barth-jespersen", 1.0), ("venkatakrishnan", 0.0)):
        limiter_kind: GradientLimiterKind = limiter_name
        grad_step = cell_limited_gradient(
            operators,
            step,
            base_scheme="gauss-green",
            limiter=limiter_kind,
            venkatakrishnan_k=k_val,
            boundary_values=step_bnd,
        )
        extrap_val = step[:, None] + jnp.sum(grad_step[:, None, :] * r_cf, axis=-1)
        masked_val = jnp.where(valid, extrap_val, step[:, None])
        assert float(jnp.min(masked_val)) >= -1e-14
        assert float(jnp.max(masked_val)) <= 1.0 + 1e-14

    # Relaxation < 1 widens bounds strictly relative to relaxation = 1
    spike = jnp.exp(-30.0 * ((centers[:, 0] - 0.5) ** 2 + (centers[:, 1] - 0.5) ** 2))
    grad_strict = cell_limited_gradient(
        operators, spike, base_scheme="wlsq", limiter="barth-jespersen", relaxation=1.0
    )
    grad_relaxed = cell_limited_gradient(
        operators, spike, base_scheme="wlsq", limiter="barth-jespersen", relaxation=0.5
    )
    assert float(jnp.linalg.norm(grad_relaxed)) >= float(jnp.linalg.norm(grad_strict))

    # Zero-NaN reverse-mode AD on flat zero-gradient fields
    flat = jnp.full((operators.discretization.cell_count,), 3.25, dtype=jnp.float64)
    for limiter_name, k_val in (
        ("barth-jespersen", 1.0),
        ("venkatakrishnan", 1.0),
        ("venkatakrishnan", 0.0),
    ):
        limiter_kind = limiter_name

        def loss(
            field: jax.Array,
            lim_kind: GradientLimiterKind = limiter_kind,
            kv: float = k_val,
        ) -> jax.Array:
            g = cell_limited_gradient(
                operators,
                field,
                base_scheme="gauss-green",
                limiter=lim_kind,
                venkatakrishnan_k=kv,
            )
            return jnp.sum(g * g)

        grad_flat = jax.grad(loss)(flat)
        assert bool(jnp.all(jnp.isfinite(grad_flat)))


def test_face_normal_gradient_tilted_mesh_schemes_and_ad() -> None:
    shear = float(np.tan(np.radians(60.0)))
    operators = _quad_grid_operators(
        np.linspace(0.0, 1.0, 5, dtype=np.float64),
        np.linspace(0.0, 1.0, 5, dtype=np.float64),
        shear=shear,
    )
    centers = operators.discretization.cell_centers
    faces = operators.discretization.face_centers
    normals = operators.unit_normals
    interior = operators.interior_faces
    slope = jnp.asarray((1.4, -2.1), dtype=jnp.float64)
    field = jnp.sum(centers * slope[None, :], axis=-1) + 0.3
    bnd_val = jnp.sum(faces * slope[None, :], axis=-1) + 0.3
    exact_sn = jnp.sum(normals * slope[None, :], axis=-1)

    sn_uncorr, nonortho_uncorr = evaluate_face_normal_gradient(
        operators, field, scheme="uncorrected", boundary_values=bnd_val
    )
    np.testing.assert_allclose(nonortho_uncorr, 0.0, atol=1e-15)
    assert float(jnp.max(jnp.abs(sn_uncorr[interior] - exact_sn[interior]))) > 0.2

    for grad_scheme_name in ("gauss-green", "wlsq"):
        grad_scheme: GradientSchemeKind = grad_scheme_name
        sn_corr, nonortho_corr = evaluate_face_normal_gradient(
            operators,
            field,
            scheme="corrected",
            gradient_scheme=grad_scheme,
            boundary_values=bnd_val,
        )
        np.testing.assert_allclose(
            sn_corr[interior], exact_sn[interior], rtol=1e-11, atol=1e-11
        )
        assert float(jnp.max(jnp.abs(nonortho_corr[interior]))) > 0.2
        np.testing.assert_allclose(nonortho_corr[~interior], 0.0, atol=1e-15)

    # Limited-corrected endpoints and intermediate bound
    sn_lim0, nonortho_lim0 = evaluate_face_normal_gradient(
        operators,
        field,
        scheme="limited-corrected",
        limit_coeff=0.0,
        boundary_values=bnd_val,
    )
    np.testing.assert_allclose(sn_lim0, sn_uncorr, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(nonortho_lim0, 0.0, atol=1e-15)

    sn_lim1, _ = evaluate_face_normal_gradient(
        operators,
        field,
        scheme="limited-corrected",
        limit_coeff=1.0,
        boundary_values=bnd_val,
    )
    np.testing.assert_allclose(
        sn_lim1[interior], exact_sn[interior], rtol=1e-11, atol=1e-11
    )

    sn_lim_half, nonortho_half = evaluate_face_normal_gradient(
        operators,
        field,
        scheme="limited-corrected",
        limit_coeff=0.5,
        boundary_values=bnd_val,
    )
    ortho_only = sn_uncorr[interior]
    assert bool(jnp.all(jnp.abs(nonortho_half[interior]) <= jnp.abs(ortho_only) + 1e-12))
    np.testing.assert_allclose(
        sn_lim_half[interior],
        ortho_only + nonortho_half[interior],
        rtol=1e-13,
        atol=1e-13,
    )

    # Vector field + explicit boundary_normal_gradients precedence
    matrix = jnp.asarray(((1.1, -0.6), (0.3, 1.9)), dtype=jnp.float64)
    vec = centers @ matrix.T
    vec_bnd = faces @ matrix.T
    vec_sn_exact = normals @ matrix.T
    vec_sn, _ = evaluate_face_normal_gradient(
        operators,
        vec,
        scheme="corrected",
        boundary_values=vec_bnd,
        boundary_normal_gradients=vec_sn_exact,
    )
    np.testing.assert_allclose(vec_sn, vec_sn_exact, rtol=1e-11, atol=1e-11)

    # Zero-NaN AD on flat and linear fields
    flat = jnp.ones((operators.discretization.cell_count,), dtype=jnp.float64)
    for scheme_name in ("uncorrected", "corrected", "limited-corrected"):
        scheme_kind: FaceNormalGradientKind = scheme_name

        def loss(f: jax.Array, sk: FaceNormalGradientKind = scheme_kind) -> jax.Array:
            sn, nonortho = evaluate_face_normal_gradient(
                operators, f, scheme=sk, limit_coeff=0.5
            )
            return jnp.sum(sn * sn) + jnp.sum(nonortho * nonortho)

        assert bool(jnp.all(jnp.isfinite(jax.grad(loss)(flat))))
        assert bool(jnp.all(jnp.isfinite(jax.grad(loss)(field))))


def test_convection_face_weights_all_schemes_tvd_and_ad() -> None:
    x_stretched = np.asarray((0.0, 0.1, 0.25, 0.45, 0.70, 1.0), dtype=np.float64)
    y_stretched = np.asarray((0.0, 0.2, 0.5, 1.0), dtype=np.float64)
    operators = _quad_grid_operators(x_stretched, y_stretched)
    centers = operators.discretization.cell_centers
    faces = operators.discretization.face_centers
    interior = operators.interior_faces
    areas = operators.discretization.area_vectors
    vel = jnp.asarray((1.3, -0.7), dtype=jnp.float64)
    face_flux = jnp.sum(areas * vel[None, :], axis=-1)

    slope = jnp.asarray((1.8, -0.6), dtype=jnp.float64)
    scalar = jnp.sum(centers * slope[None, :], axis=-1) + 0.4
    scalar_bnd = jnp.sum(faces * slope[None, :], axis=-1) + 0.4

    # Linear exactness for linear, linear-upwind, linear-upwind-v (scalar fallback), limited-linear
    for scheme_name in ("linear", "linear-upwind", "linear-upwind-v", "limited-linear"):
        scheme_kind: ConvectionSchemeKind = scheme_name
        w_imp, deferred = evaluate_convection_face_weights(
            operators,
            scalar,
            face_flux,
            scheme=scheme_kind,
            gradient_scheme="gauss-green",
            gradient_limiter="barth-jespersen",
            boundary_values=scalar_bnd,
        )
        phi_f = _face_values_from_weights(operators, scalar, w_imp, deferred)
        np.testing.assert_allclose(
            phi_f[interior], scalar_bnd[interior], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(w_imp[~interior], 1.0, atol=1e-15)
        np.testing.assert_allclose(deferred[~interior], 0.0, atol=1e-15)
        if scheme_name != "linear":
            expected_up = jnp.where(face_flux >= 0.0, 1.0, 0.0)
            np.testing.assert_allclose(w_imp[interior], expected_up[interior], atol=1e-15)

    # Upwind exactness on constant field and exact selection of upwind cell
    w_up, def_up = evaluate_convection_face_weights(
        operators, scalar, face_flux, scheme="upwind"
    )
    np.testing.assert_allclose(def_up, 0.0, atol=1e-15)
    owner = operators.discretization.owner_cells
    neighbor = jnp.maximum(operators.discretization.neighbor_cells, 0)
    expected_upwind_val = jnp.where(face_flux >= 0.0, scalar[owner], scalar[neighbor])
    np.testing.assert_allclose(
        _face_values_from_weights(operators, scalar, w_up, def_up)[interior],
        expected_upwind_val[interior],
        rtol=1e-14,
        atol=1e-14,
    )

    # Vector linear exactness including one identically zero component
    vec_linear = jnp.stack((2.0 * centers[:, 0] + 0.1, jnp.zeros_like(scalar)), axis=-1)
    vec_bnd = jnp.stack((2.0 * faces[:, 0] + 0.1, jnp.zeros_like(scalar_bnd)), axis=-1)
    for scheme_name in ("linear", "linear-upwind", "linear-upwind-v", "limited-linear"):
        scheme_kind = scheme_name
        w_v, def_v = evaluate_convection_face_weights(
            operators,
            vec_linear,
            face_flux,
            scheme=scheme_kind,
            boundary_values=vec_bnd,
        )
        vec_f = _face_values_from_weights(operators, vec_linear, w_v, def_v)
        np.testing.assert_allclose(
            vec_f[interior], vec_bnd[interior], rtol=1e-11, atol=1e-11
        )

    # TVD monotonicity on step discontinuity across uniform grid
    uniform = _quad_grid_operators(
        np.linspace(0.0, 1.0, 10, dtype=np.float64),
        np.linspace(0.0, 1.0, 4, dtype=np.float64),
    )
    uc = uniform.discretization.cell_centers
    uf = uniform.discretization.face_centers
    u_int = uniform.interior_faces
    u_flux = jnp.sum(
        uniform.discretization.area_vectors
        * jnp.asarray((1.0, 0.0), dtype=jnp.float64)[None, :],
        axis=-1,
    )
    step = jnp.where(uc[:, 0] < 0.5, 1.0, 0.0)
    step_bnd = jnp.where(uf[:, 0] < 0.5, 1.0, 0.0)
    u_owner = uniform.discretization.owner_cells
    u_nbr = jnp.maximum(uniform.discretization.neighbor_cells, 0)
    lo = jnp.minimum(step[u_owner], step[u_nbr])
    hi = jnp.maximum(step[u_owner], step[u_nbr])
    for scheme_name in ("upwind", "linear-upwind", "limited-linear"):
        scheme_kind = scheme_name
        w_s, d_s = evaluate_convection_face_weights(
            uniform,
            step,
            u_flux,
            scheme=scheme_kind,
            boundary_values=step_bnd,
        )
        phi_s = _face_values_from_weights(uniform, step, w_s, d_s)
        assert bool(jnp.all(phi_s[u_int] >= lo[u_int] - 1e-13))
        assert bool(jnp.all(phi_s[u_int] <= hi[u_int] + 1e-13))

    # Vector step on linear-upwind-v: projection along d_vec never overshoots downwind
    vec_step = jnp.stack((step, 0.5 * (1.0 - step)), axis=-1)
    vec_step_bnd = jnp.stack((step_bnd, 0.5 * (1.0 - step_bnd)), axis=-1)
    w_vs, d_vs = evaluate_convection_face_weights(
        uniform,
        vec_step,
        u_flux,
        scheme="linear-upwind-v",
        boundary_values=vec_step_bnd,
    )
    vec_phi_s = _face_values_from_weights(uniform, vec_step, w_vs, d_vs)
    assert bool(jnp.all(vec_phi_s[u_int] >= -1e-13))
    assert bool(jnp.all(vec_phi_s[u_int] <= 1.0 + 1e-13))

    # Zero-NaN reverse-mode AD on flat fields for all 5 schemes (scalar & vector)
    flat_s = jnp.full((operators.discretization.cell_count,), 2.0, dtype=jnp.float64)
    flat_v = jnp.full((operators.discretization.cell_count, 2), 2.0, dtype=jnp.float64)
    for scheme_name in (
        "upwind",
        "linear",
        "linear-upwind",
        "linear-upwind-v",
        "limited-linear",
    ):
        scheme_kind = scheme_name

        def loss_scalar(
            f: jax.Array, sk: ConvectionSchemeKind = scheme_kind
        ) -> jax.Array:
            w, d = evaluate_convection_face_weights(
                operators, f, face_flux, scheme=sk, skewness_corrected=True
            )
            vals = _face_values_from_weights(operators, f, w, d)
            return jnp.sum(vals * vals)

        def loss_vector(
            f: jax.Array, sk: ConvectionSchemeKind = scheme_kind
        ) -> jax.Array:
            w, d = evaluate_convection_face_weights(
                operators, f, face_flux, scheme=sk, skewness_corrected=True
            )
            vals = _face_values_from_weights(operators, f, w, d)
            return jnp.sum(vals * vals)

        assert bool(jnp.all(jnp.isfinite(jax.grad(loss_scalar)(flat_s))))
        assert bool(jnp.all(jnp.isfinite(jax.grad(loss_vector)(flat_v))))


def test_reconstruct_cell_vector_2d_3d_and_rank_deficient_planar_meshes() -> None:
    # 1. 2D triangles
    tri = _triangle_operators()
    u_2d = jnp.asarray((2.4, -1.7), dtype=jnp.float64)
    flux_2d = jnp.sum(tri.discretization.area_vectors * u_2d[None, :], axis=-1)
    rec_2d = tri.reconstruct_cell_vector(flux_2d)
    np.testing.assert_allclose(
        rec_2d, jnp.broadcast_to(u_2d[None, :], rec_2d.shape), rtol=1e-12, atol=1e-12
    )

    # 2. 3D tetrahedra
    tet = _tetrahedral_operators()
    u_3d = jnp.asarray((1.5, -2.3, 0.8), dtype=jnp.float64)
    flux_3d = jnp.sum(tet.discretization.area_vectors * u_3d[None, :], axis=-1)
    rec_3d = reconstruct_cell_vector(tet, flux_3d)
    np.testing.assert_allclose(
        rec_3d, jnp.broadcast_to(u_3d[None, :], rec_3d.shape), rtol=1e-12, atol=1e-12
    )

    # 3. 2D-in-3D planar embedded triangles in an oblique plane (rank-2 3x3 Gram matrix)
    theta, phi = 0.55, -0.42
    rot_z = np.asarray(
        (
            (np.cos(theta), -np.sin(theta), 0.0),
            (np.sin(theta), np.cos(theta), 0.0),
            (0.0, 0.0, 1.0),
        ),
        dtype=np.float64,
    )
    rot_x = np.asarray(
        (
            (1.0, 0.0, 0.0),
            (0.0, np.cos(phi), -np.sin(phi)),
            (0.0, np.sin(phi), np.cos(phi)),
        ),
        dtype=np.float64,
    )
    rotation = rot_z @ rot_x
    verts_2d = np.asarray(
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
        dtype=np.float64,
    )
    embedded = UnstructuredFiniteVolumePlan(
        verts_2d @ rotation.T,
        triangles=np.asarray(((0, 1, 2), (0, 2, 3)), dtype=np.int32),
    ).prepare()
    gram_inv_emb = prepare_reconstruct_gram_factors(embedded)
    eigvals = np.linalg.eigvalsh(np.asarray(gram_inv_emb))
    np.testing.assert_allclose(eigvals[:, 0], 0.0, atol=1e-13)
    assert bool(np.all(eigvals[:, 1:] > 0.0))
    u_plane = jnp.asarray(rotation @ np.asarray((1.9, -0.7, 0.0), dtype=np.float64))
    flux_emb = jnp.sum(embedded.area_vectors * u_plane[None, :], axis=-1)
    rec_emb = _reconstruct_from_tables(embedded, flux_emb, gram_inv_emb)
    np.testing.assert_allclose(
        rec_emb, jnp.broadcast_to(u_plane[None, :], rec_emb.shape), rtol=1e-12, atol=1e-12
    )

    # 4. 3D oblique hex mesh with planar z-faces masked out (rank-2 3x3 Gram matrix)
    hex_disc = _extruded_hex_discretization(nx=2, ny=2, nz=2, rotation=rotation)
    hex_grad = phx.discretization.CellPolynomialReconstructionPlan(1).prepare(hex_disc)
    hex_ops = PreparedUnstructuredCollocatedOperators(hex_disc, hex_grad)
    plane_normal = jnp.asarray(rotation @ np.asarray((0.0, 0.0, 1.0), dtype=np.float64))
    empty_faces = (
        jnp.abs(jnp.sum(hex_ops.unit_normals * plane_normal[None, :], axis=-1)) > 0.99
    )
    assert int(jnp.sum(empty_faces)) == 12
    active_gram_inv = prepare_reconstruct_gram_factors(
        hex_disc, active_faces=~empty_faces
    )
    active_eigs = np.linalg.eigvalsh(np.asarray(active_gram_inv))
    np.testing.assert_allclose(active_eigs[:, 0], 0.0, atol=1e-13)
    hex_ops_planar = eqx.tree_at(
        lambda op: op.reconstruct_gram_inverse, hex_ops, active_gram_inv
    )
    flux_hex = jnp.where(
        empty_faces,
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.sum(hex_disc.area_vectors * u_plane[None, :], axis=-1),
    )
    rec_hex = reconstruct_cell_vector(hex_ops_planar, flux_hex)
    np.testing.assert_allclose(
        rec_hex, jnp.broadcast_to(u_plane[None, :], rec_hex.shape), rtol=1e-12, atol=1e-12
    )


def test_ddt_flux_correction_bdf1_bdf2_damping_and_masking() -> None:
    operators = _quad_grid_operators(
        np.linspace(0.0, 1.0, 4, dtype=np.float64),
        np.linspace(0.0, 1.0, 4, dtype=np.float64),
    )
    areas = operators.discretization.area_vectors
    interior = operators.interior_faces
    n_cells = operators.discretization.cell_count
    dt = jnp.asarray(0.05, dtype=jnp.float64)

    u_old = jnp.broadcast_to(jnp.asarray((2.0, -1.0), dtype=jnp.float64), (n_cells, 2))
    u_old2 = jnp.broadcast_to(jnp.asarray((1.5, -0.5), dtype=jnp.float64), (n_cells, 2))
    interp_1 = jnp.sum(areas * operators.interpolate_cell_to_face(u_old), axis=-1)
    interp_2 = jnp.sum(areas * operators.interpolate_cell_to_face(u_old2), axis=-1)

    # Zero mismatch -> zero correction
    zero_corr = operators.ddt_flux_correction(u_old, interp_1, dt, scheme="bdf1")
    np.testing.assert_allclose(zero_corr, 0.0, atol=1e-15)

    # Steady-state -> always zero
    phi_old = interp_1 + 0.1 * jnp.where(interp_1 >= 0.0, 1.0, -1.0)
    steady = ddt_flux_correction(operators, u_old, phi_old, dt, scheme="steady-state")
    np.testing.assert_allclose(steady, 0.0, atol=1e-15)

    # Exact BDF1 mismatch with nonlinear damping factor
    m1 = phi_old - interp_1
    expected_alpha = 1.0 - jnp.minimum(
        jnp.abs(m1) / jnp.where(jnp.abs(phi_old) > 0.0, jnp.abs(phi_old), 1.0), 1.0
    )
    expected_alpha = jnp.where(jnp.abs(phi_old) > 1e-30, expected_alpha, 0.0)
    expected_bdf1 = jnp.where(interior, (expected_alpha / dt) * m1, 0.0)
    bdf1 = ddt_flux_correction(operators, u_old, phi_old, dt, scheme="bdf1")
    np.testing.assert_allclose(bdf1, expected_bdf1, rtol=1e-13, atol=1e-13)

    # Crank-Nicolson matches BDF1 flux mismatch rate
    cn = ddt_flux_correction(operators, u_old, phi_old, dt, scheme="crank-nicolson")
    np.testing.assert_allclose(cn, expected_bdf1, rtol=1e-13, atol=1e-13)

    # Large mismatch (|m1| >= |phi_old|) is completely damped to zero
    huge_mismatch_phi = 0.25 * interp_1
    damped = ddt_flux_correction(operators, u_old, huge_mismatch_phi, dt, scheme="bdf1")
    np.testing.assert_allclose(damped, 0.0, atol=1e-15)

    # BDF2 with history_depth=2 vs history_depth=1 auto-fallback
    phi_old2 = interp_2 + 0.04 * jnp.where(interp_2 >= 0.0, 1.0, -1.0)
    m2 = phi_old2 - interp_2
    expected_bdf2 = jnp.where(
        interior, (expected_alpha / dt) * (2.0 * m1 - 0.5 * m2), 0.0
    )
    bdf2 = ddt_flux_correction(
        operators,
        u_old,
        phi_old,
        dt,
        scheme="bdf2",
        velocity_old2=u_old2,
        face_flux_old2=phi_old2,
        history_depth=2,
    )
    np.testing.assert_allclose(bdf2, expected_bdf2, rtol=1e-13, atol=1e-13)

    bdf2_fallback = ddt_flux_correction(
        operators,
        u_old,
        phi_old,
        dt,
        scheme="bdf2",
        velocity_old2=u_old2,
        face_flux_old2=phi_old2,
        history_depth=1,
    )
    np.testing.assert_allclose(bdf2_fallback, expected_bdf1, rtol=1e-13, atol=1e-13)

    # Explicit zero_boundary_mask selectively zeroes masked boundary faces only
    boundary_indices = np.flatnonzero(~np.asarray(interior))
    mask = np.ones((operators.discretization.face_measures.size,), dtype=np.bool_)
    mask[boundary_indices[0]] = False
    masked_corr = ddt_flux_correction(
        operators,
        u_old,
        phi_old,
        dt,
        scheme="bdf1",
        zero_boundary_mask=mask,
    )
    expected_unmasked_bnd = float(((expected_alpha / dt) * m1)[boundary_indices[0]])
    np.testing.assert_allclose(
        masked_corr[boundary_indices[0]], expected_unmasked_bnd, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(masked_corr[boundary_indices[1:]], 0.0, atol=1e-15)
    np.testing.assert_allclose(masked_corr[interior], expected_bdf1[interior], rtol=1e-13)

    # Zero-NaN AD on zero flux
    zero_u = jnp.zeros_like(u_old)
    zero_phi = jnp.zeros_like(phi_old)

    def loss(u: jax.Array, phi: jax.Array) -> jax.Array:
        c = ddt_flux_correction(operators, u, phi, dt, scheme="bdf1")
        return jnp.sum(c * c)

    grad_u, grad_phi = jax.grad(loss, argnums=(0, 1))(zero_u, zero_phi)
    assert bool(jnp.all(jnp.isfinite(grad_u)))
    assert bool(jnp.all(jnp.isfinite(grad_phi)))


def test_face_flux_courant_number_analytical_and_jit() -> None:
    x_nodes = np.asarray((0.0, 0.2, 0.5, 1.0), dtype=np.float64)
    y_nodes = np.asarray((0.0, 0.25, 1.0), dtype=np.float64)
    operators = _quad_grid_operators(x_nodes, y_nodes)
    u_val, v_val = 1.6, -0.9
    dt = jnp.asarray(0.04, dtype=jnp.float64)
    vel = jnp.asarray((u_val, v_val), dtype=jnp.float64)
    face_flux = jnp.sum(operators.discretization.area_vectors * vel[None, :], axis=-1)

    cell_co, max_co, mean_co = operators.courant_number(face_flux, dt)
    dx = np.diff(x_nodes)
    dy = np.diff(y_nodes)
    expected_co = np.asarray(
        [
            (abs(u_val) / dx[i] + abs(v_val) / dy[j]) * 0.04
            for j in range(dy.size)
            for i in range(dx.size)
        ],
        dtype=np.float64,
    )
    volumes = np.asarray(operators.discretization.cell_volumes)
    expected_mean = float(np.sum(expected_co * volumes) / np.sum(volumes))
    np.testing.assert_allclose(cell_co, expected_co, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(max_co, float(np.max(expected_co)), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(mean_co, expected_mean, rtol=1e-13, atol=1e-13)

    jitted_co, jitted_max, jitted_mean = eqx.filter_jit(face_flux_courant_number)(
        operators, face_flux, dt
    )
    np.testing.assert_allclose(jitted_co, cell_co, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(jitted_max, max_co, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(jitted_mean, mean_co, rtol=1e-14, atol=1e-14)


def test_selector_and_parameter_validation_contracts() -> None:
    operators = _triangle_operators(2, 2)
    scalar = jnp.ones((operators.discretization.cell_count,), dtype=jnp.float64)
    flux = jnp.ones((operators.discretization.face_measures.size,), dtype=jnp.float64)
    vel = jnp.ones((operators.discretization.cell_count, 2), dtype=jnp.float64)

    with pytest.raises(ValueError, match="nonorthogonality_clamp"):
        compute_collocated_face_metrics(
            operators.discretization, nonorthogonality_clamp=0.0
        )
    with pytest.raises(ValueError, match="regularization_tolerance"):
        prepare_reconstruct_gram_factors(
            operators.discretization, regularization_tolerance=-1e-6
        )
    with pytest.raises(ValueError, match="base_scheme"):
        cell_limited_gradient(
            operators,
            scalar,
            base_scheme="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="limiter"):
        cell_limited_gradient(
            operators,
            scalar,
            limiter="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="relaxation"):
        cell_limited_gradient(operators, scalar, relaxation=0.0)
    with pytest.raises(ValueError, match="venkatakrishnan_k"):
        cell_limited_gradient(operators, scalar, venkatakrishnan_k=-0.1)
    with pytest.raises(ValueError, match="scheme"):
        evaluate_face_normal_gradient(
            operators,
            scalar,
            scheme="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="limit_coeff"):
        evaluate_face_normal_gradient(operators, scalar, limit_coeff=1.5)
    with pytest.raises(ValueError, match="scheme"):
        evaluate_convection_face_weights(
            operators,
            scalar,
            flux,
            scheme="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="limiter_coeff"):
        evaluate_convection_face_weights(operators, scalar, flux, limiter_coeff=0.0)
    with pytest.raises(ValueError, match="scheme"):
        ddt_flux_correction(
            operators,
            vel,
            flux,
            0.1,
            scheme="invalid",  # ty: ignore[invalid-argument-type]
        )
    with pytest.raises(ValueError, match="history_depth"):
        ddt_flux_correction(operators, vel, flux, 0.1, history_depth=-1)
    scheme_valid: TemporalSchemeKind = "bdf1"
    assert scheme_valid == "bdf1"


def test_cell_limited_gradient_boundary_linear_exactness_and_none_validation() -> None:
    quad_ops = _quad_grid_operators(
        np.linspace(0.0, 1.0, 6, dtype=np.float64),
        np.linspace(0.0, 1.0, 5, dtype=np.float64),
    )
    tri_ops = _triangle_operators(4, 4)
    slope = jnp.asarray((1.7, -1.2), dtype=jnp.float64)
    for ops in (quad_ops, tri_ops):
        centers = ops.discretization.cell_centers
        linear = jnp.sum(centers * slope[None, :], axis=-1) + 0.3
        expected = jnp.broadcast_to(slope[None, :], (ops.discretization.cell_count, 2))
        grad = cell_limited_gradient(
            ops,
            linear,
            base_scheme="wlsq",
            limiter="barth-jespersen",
            boundary_values=None,
        )
        np.testing.assert_allclose(grad, expected, rtol=1e-11, atol=1e-11)

    bad_bv = jnp.zeros((1,), dtype=jnp.float64)
    linear_quad = jnp.sum(quad_ops.discretization.cell_centers * slope[None, :], axis=-1)
    with pytest.raises(ValueError, match="Boundary values must have shape"):
        cell_limited_gradient(
            quad_ops,
            linear_quad,
            base_scheme="wlsq",
            limiter="none",
            boundary_values=bad_bv,
        )


def test_ddt_flux_correction_traced_history_depth_and_bdf2_validation() -> None:
    operators = _quad_grid_operators(
        np.linspace(0.0, 1.0, 4, dtype=np.float64),
        np.linspace(0.0, 1.0, 4, dtype=np.float64),
    )
    areas = operators.discretization.area_vectors
    n_cells = operators.discretization.cell_count
    dt = jnp.asarray(0.05, dtype=jnp.float64)
    u_old = jnp.broadcast_to(jnp.asarray((2.0, -1.0), dtype=jnp.float64), (n_cells, 2))
    u_old2 = jnp.broadcast_to(jnp.asarray((1.4, -0.4), dtype=jnp.float64), (n_cells, 2))
    interp_1 = jnp.sum(areas * operators.interpolate_cell_to_face(u_old), axis=-1)
    interp_2 = jnp.sum(areas * operators.interpolate_cell_to_face(u_old2), axis=-1)
    phi_old = interp_1 + 0.08 * jnp.where(interp_1 >= 0.0, 1.0, -1.0)
    phi_old2 = interp_2 + 0.03 * jnp.where(interp_2 >= 0.0, 1.0, -1.0)

    ref_bdf1 = ddt_flux_correction(operators, u_old, phi_old, dt, scheme="bdf1")
    ref_bdf2 = ddt_flux_correction(
        operators,
        u_old,
        phi_old,
        dt,
        scheme="bdf2",
        velocity_old2=u_old2,
        face_flux_old2=phi_old2,
        history_depth=2,
    )

    @eqx.filter_jit
    def eval_traced(depth: jax.Array) -> jax.Array:
        return operators.ddt_flux_correction(
            u_old,
            phi_old,
            dt,
            scheme="bdf2",
            velocity_old2=u_old2,
            face_flux_old2=phi_old2,
            history_depth=depth,
        )

    np.testing.assert_allclose(
        eval_traced(jnp.asarray(1, dtype=jnp.int32)), ref_bdf1, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        eval_traced(jnp.asarray(2, dtype=jnp.int32)), ref_bdf2, rtol=1e-13, atol=1e-13
    )

    with pytest.raises(RuntimeError, match="history_depth must be nonnegative"):
        eval_traced(jnp.asarray(-1, dtype=jnp.int32)).block_until_ready()

    @eqx.filter_jit
    def eval_traced_bdf1(depth: jax.Array) -> jax.Array:
        return ddt_flux_correction(
            operators, u_old, phi_old, dt, scheme="bdf1", history_depth=depth
        )

    with pytest.raises(RuntimeError, match="history_depth must be nonnegative"):
        eval_traced_bdf1(jnp.asarray(-1, dtype=jnp.int32)).block_until_ready()

    @eqx.filter_jit
    def eval_traced_missing_old2(depth: jax.Array) -> jax.Array:
        return ddt_flux_correction(
            operators, u_old, phi_old, dt, scheme="bdf2", history_depth=depth
        )

    np.testing.assert_allclose(
        eval_traced_missing_old2(jnp.asarray(1, dtype=jnp.int32)),
        ref_bdf1,
        rtol=1e-13,
        atol=1e-13,
    )
    with pytest.raises(RuntimeError, match="requires velocity_old2 and face_flux_old2"):
        eval_traced_missing_old2(jnp.asarray(2, dtype=jnp.int32)).block_until_ready()

    with pytest.raises(
        ValueError, match="requires both velocity_old2 and face_flux_old2"
    ):
        ddt_flux_correction(
            operators, u_old, phi_old, dt, scheme="bdf2", velocity_old2=u_old2
        )
    with pytest.raises(
        ValueError, match="requires both velocity_old2 and face_flux_old2"
    ):
        ddt_flux_correction(
            operators, u_old, phi_old, dt, scheme="bdf2", face_flux_old2=phi_old2
        )
    with pytest.raises(ValueError, match="requires velocity_old2 and face_flux_old2"):
        ddt_flux_correction(operators, u_old, phi_old, dt, scheme="bdf2", history_depth=2)
    with pytest.raises(TypeError, match="history_depth"):
        ddt_flux_correction(
            operators,
            u_old,
            phi_old,
            dt,
            history_depth=True,
        )
    with pytest.raises(TypeError, match="history_depth"):
        ddt_flux_correction(
            operators,
            u_old,
            phi_old,
            dt,
            history_depth=1.5,
        )
    with pytest.raises(TypeError, match="history_depth"):
        ddt_flux_correction(
            operators,
            u_old,
            phi_old,
            dt,
            history_depth=jnp.asarray(2.0, dtype=jnp.float64),
        )
    with pytest.raises(ValueError, match="history_depth"):
        ddt_flux_correction(
            operators,
            u_old,
            phi_old,
            dt,
            history_depth=jnp.asarray((1, 2), dtype=jnp.int32),
        )


def test_bool_for_float_rejection_and_operators_type_validation() -> None:
    operators = _triangle_operators(2, 2)
    scalar = jnp.ones((operators.discretization.cell_count,), dtype=jnp.float64)
    flux = jnp.ones((operators.discretization.face_measures.size,), dtype=jnp.float64)
    vel = jnp.ones((operators.discretization.cell_count, 2), dtype=jnp.float64)

    with pytest.raises(TypeError, match="nonorthogonality_clamp"):
        compute_collocated_face_metrics(
            operators.discretization,
            nonorthogonality_clamp=True,
        )
    with pytest.raises(TypeError, match="regularization_tolerance"):
        prepare_reconstruct_gram_factors(
            operators.discretization,
            regularization_tolerance=False,
        )
    with pytest.raises(TypeError, match="nonorthogonality_clamp"):
        PreparedUnstructuredCollocatedOperators(
            operators.discretization,
            operators.gradient,
            nonorthogonality_clamp=True,
        )
    with pytest.raises(TypeError, match="regularization_tolerance"):
        PreparedUnstructuredCollocatedOperators(
            operators.discretization,
            operators.gradient,
            regularization_tolerance=False,
        )
    with pytest.raises(TypeError, match="relaxation"):
        cell_limited_gradient(operators, scalar, relaxation=True)
    with pytest.raises(TypeError, match="venkatakrishnan_k"):
        cell_limited_gradient(operators, scalar, venkatakrishnan_k=False)
    with pytest.raises(TypeError, match="limit_coeff"):
        evaluate_face_normal_gradient(operators, scalar, limit_coeff=True)
    with pytest.raises(TypeError, match="limiter_coeff"):
        evaluate_convection_face_weights(operators, scalar, flux, limiter_coeff=True)
    with pytest.raises(TypeError, match="dt"):
        ddt_flux_correction(operators, vel, flux, True)
    with pytest.raises(TypeError, match="dt"):
        face_flux_courant_number(operators, flux, True)

    bad_ops = operators.discretization
    with pytest.raises(TypeError, match="PreparedUnstructuredCollocatedOperators"):
        interpolate_cell_to_face(
            bad_ops,  # ty: ignore[invalid-argument-type]
            scalar,
        )
    with pytest.raises(TypeError, match="PreparedUnstructuredCollocatedOperators"):
        gauss_green_gradient(
            bad_ops,  # ty: ignore[invalid-argument-type]
            scalar,
        )
    with pytest.raises(TypeError, match="PreparedUnstructuredCollocatedOperators"):
        cell_limited_gradient(
            bad_ops,  # ty: ignore[invalid-argument-type]
            scalar,
        )
    with pytest.raises(TypeError, match="PreparedUnstructuredCollocatedOperators"):
        evaluate_face_normal_gradient(
            bad_ops,  # ty: ignore[invalid-argument-type]
            scalar,
        )
    with pytest.raises(TypeError, match="PreparedUnstructuredCollocatedOperators"):
        evaluate_convection_face_weights(
            bad_ops,  # ty: ignore[invalid-argument-type]
            scalar,
            flux,
        )
    with pytest.raises(TypeError, match="PreparedUnstructuredCollocatedOperators"):
        reconstruct_cell_vector(
            bad_ops,  # ty: ignore[invalid-argument-type]
            flux,
        )
    with pytest.raises(TypeError, match="PreparedUnstructuredCollocatedOperators"):
        ddt_flux_correction(
            bad_ops,  # ty: ignore[invalid-argument-type]
            vel,
            flux,
            0.1,
        )
    with pytest.raises(TypeError, match="PreparedUnstructuredCollocatedOperators"):
        face_flux_courant_number(
            bad_ops,  # ty: ignore[invalid-argument-type]
            flux,
            0.1,
        )
