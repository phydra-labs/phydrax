#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
import phydrax.sparse._linear as sparse_linear
from phydrax.discretization import (
    AbstractCollocatedFVBoundary,
    assemble_fv_system,
    AssembledFVSystem,
    BoundaryFaceDim,
    CellBlock,
    CellMesh,
    CellPolynomialReconstructionPlan,
    CollocatedFVBoundarySet,
    ConvectionSchemeKind,
    EmptyFVBoundary,
    EvaluatedFVBoundaryData,
    extract_momentum_coupling,
    FaceNormalGradientKind,
    finite_volume as fv,
    FixedFluxPressureFVBoundary,
    FixedGradientFVBoundary,
    FixedValueFVBoundary,
    FVBoundaryContext,
    FVConvectionTerm,
    FVDiffusionTerm,
    FVExplicitSourceTerm,
    FVLinearSourceTerm,
    FVTemporalTerm,
    GradientLimiterKind,
    GradientSchemeKind,
    InletOutletFVBoundary,
    LinearSourceMode,
    MomentumCouplingData,
    pin_cells,
    pin_reference_cell,
    PolygonalConnectivity,
    polyhedral_connectivity,
    PreparedFaceCSRAssemblyPlan,
    PreparedUnstructuredCollocatedOperators,
    reconstruct_pressure_face_flux,
    relax_field,
    relax_matrix,
    RobinFVBoundary,
    SlipDampingMode,
    SlipFVBoundary,
    SymmetryFVBoundary,
    TemporalSchemeKind,
    to_component_sparse_operator,
    to_sparse_operator,
    TotalPressureFVBoundary,
    UnstructuredFiniteVolumeDiscretization,
    UnstructuredFiniteVolumePlan,
    UnstructuredFVTerm,
    ZeroGradientFVBoundary,
)


pytestmark = pytest.mark.strict_jax


def _single_cell_discretization() -> UnstructuredFiniteVolumeDiscretization:
    vertices = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), dtype=np.float64
    )
    quads = np.asarray(((0, 1, 2, 3),), dtype=np.int32)
    return UnstructuredFiniteVolumePlan(vertices, quadrilaterals=quads).prepare()


def _quad_mesh_with_patches(
    nx: int,
    ny: int,
    *,
    shear: float = 0.0,
    distort: float = 0.0,
    rotation_degrees: float = 0.0,
) -> tuple[
    UnstructuredFiniteVolumeDiscretization, PreparedUnstructuredCollocatedOperators
]:
    x_nodes = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    y_nodes = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    xs, ys = np.meshgrid(x_nodes, y_nodes, indexing="xy")
    xf = xs.reshape((-1,))
    yf = ys.reshape((-1,))
    xc = xf + shear * yf + distort * xf * yf
    yc = yf + 0.5 * distort * xf * (1.0 - yf)
    vertices = np.stack((xc, yc), axis=-1)
    if rotation_degrees != 0.0:
        theta = np.radians(rotation_degrees)
        rot = np.asarray(
            ((np.cos(theta), -np.sin(theta)), (np.sin(theta), np.cos(theta))),
            dtype=np.float64,
        )
        vertices = vertices @ rot.T

    def vid(i: int, j: int) -> int:
        return j * (nx + 1) + i

    quads = np.asarray(
        [
            (vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1))
            for j in range(ny)
            for i in range(nx)
        ],
        dtype=np.int32,
    )
    patches = {
        "left": np.asarray(
            [(vid(0, j), vid(0, j + 1)) for j in range(ny)], dtype=np.int32
        ),
        "right": np.asarray(
            [(vid(nx, j), vid(nx, j + 1)) for j in range(ny)], dtype=np.int32
        ),
        "bottom": np.asarray(
            [(vid(i, 0), vid(i + 1, 0)) for i in range(nx)], dtype=np.int32
        ),
        "top": np.asarray(
            [(vid(i, ny), vid(i + 1, ny)) for i in range(nx)], dtype=np.int32
        ),
    }
    discretization = UnstructuredFiniteVolumePlan(
        vertices, quadrilaterals=quads, boundary_patches=patches
    ).prepare()
    gradient = CellPolynomialReconstructionPlan(1).prepare(discretization)
    operators = PreparedUnstructuredCollocatedOperators(discretization, gradient)
    return discretization, operators


def _triangle_discretization(
    nx: int = 3, ny: int = 3
) -> UnstructuredFiniteVolumeDiscretization:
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
    return UnstructuredFiniteVolumePlan(
        vertices, triangles=np.asarray(triangles, dtype=np.int32)
    ).prepare()


def _tetrahedral_discretization() -> UnstructuredFiniteVolumeDiscretization:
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
    return UnstructuredFiniteVolumePlan(vertices, tetrahedra=tetrahedra).prepare()


def _warped_polyhedral_discretization() -> UnstructuredFiniteVolumeDiscretization:
    x_nodes = np.linspace(0.0, 1.0, 3, dtype=np.float64)
    y_nodes = np.linspace(0.0, 1.0, 3, dtype=np.float64)
    z_nodes = np.linspace(0.0, 1.0, 3, dtype=np.float64)
    vertices = np.asarray(
        [(x, y, z) for z in z_nodes for y in y_nodes for x in x_nodes],
        dtype=np.float64,
    )
    # Perturb interior and face-center nodes to warp internal quad faces out of plane.
    vertices[13] += np.asarray((0.06, -0.05, 0.07), dtype=np.float64)
    vertices[14] += np.asarray((0.0, 0.04, -0.05), dtype=np.float64)
    vertices[16] += np.asarray((-0.04, 0.0, 0.05), dtype=np.float64)
    layer = 9
    cells = []
    for k in range(2):
        for j in range(2):
            for i in range(2):
                v0 = k * layer + j * 3 + i
                v1 = v0 + 1
                v2 = v1 + 3
                v3 = v0 + 3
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


def _two_cell_periodic_discretization() -> UnstructuredFiniteVolumeDiscretization:
    vertices = np.asarray(
        (
            (0.0, 0.0),
            (0.5, 0.0),
            (1.0, 0.0),
            (0.0, 1.0),
            (0.5, 1.0),
            (1.0, 1.0),
        ),
        dtype=np.float64,
    )
    quads = np.asarray(((0, 1, 4, 3), (1, 2, 5, 4)), dtype=np.int32)
    base_disc = UnstructuredFiniteVolumePlan(vertices, quadrilaterals=quads).prepare()
    fc = np.asarray(base_disc.face_centers, dtype=np.float64)
    bnd = np.flatnonzero(np.asarray(base_disc.neighbor_cells) < 0)
    left = bnd[np.isclose(fc[bnd, 0], 0.0)]
    right = bnd[np.isclose(fc[bnd, 0], 1.0)]
    walls = bnd[~(np.isclose(fc[bnd, 0], 0.0) | np.isclose(fc[bnd, 0], 1.0))]
    joins = np.stack((left, right), axis=-1).astype(np.int32)
    translations = np.broadcast_to(
        np.asarray((1.0, 0.0), dtype=np.float64), (left.size, 2)
    )
    connectivity = base_disc.connectivity
    assert isinstance(connectivity, PolygonalConnectivity)
    edges = np.asarray(connectivity.edges, dtype=np.int32)
    seam_plan = UnstructuredFiniteVolumePlan(
        vertices,
        quadrilaterals=quads,
        boundary_patches={
            "walls": edges[walls],
            "__periodic_seam__": edges[np.sort(joins.reshape(-1))],
        },
    )
    periodic_plan = UnstructuredFiniteVolumePlan._with_owner_local_joins(
        seam_plan, None, joins, translations
    )
    return periodic_plan.prepare()


def _reference_dense_matrix(
    plan: PreparedFaceCSRAssemblyPlan,
    diag: jax.Array,
    upper: jax.Array,
    lower: jax.Array,
) -> np.ndarray:
    n = plan.cell_count
    mat = np.zeros((n, n), dtype=np.float64)
    diag_np = np.asarray(diag, dtype=np.float64)
    upper_np = np.asarray(upper, dtype=np.float64)
    lower_np = np.asarray(lower, dtype=np.float64)
    own_np = np.asarray(plan.interior_owners, dtype=np.int32)
    nei_np = np.asarray(plan.interior_neighbors, dtype=np.int32)
    for c in range(n):
        mat[c, c] += diag_np[c]
    for k in range(plan.interior_face_count):
        o = int(own_np[k])
        nb = int(nei_np[k])
        mat[o, nb] += upper_np[k]
        mat[nb, o] += lower_np[k]
    return mat


def _integrated_face_flux_divergence(
    operators: PreparedUnstructuredCollocatedOperators,
    face_flux: jax.Array,
) -> jax.Array:
    """Compute ``(1 / V_i) sum_{f in i} sign_{if} face_flux[f]`` without atomics."""
    dtype = face_flux.dtype
    indices = operators.cell_face_indices
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    sign = jnp.where(operators.cell_face_is_owner, one, -one)
    signed = jnp.where(operators.cell_face_valid, sign, zero)
    flux_sum = jnp.sum(signed * face_flux[indices], axis=1)
    return flux_sum / operators.discretization.cell_volumes.astype(dtype)


def test_track_b_public_facade_exports() -> None:
    d = phx.discretization
    pairs: tuple[tuple[object, object], ...] = (
        (d.ConvectionSchemeKind, fv.ConvectionSchemeKind),
        (d.FaceNormalGradientKind, fv.FaceNormalGradientKind),
        (d.GradientLimiterKind, fv.GradientLimiterKind),
        (d.GradientSchemeKind, fv.GradientSchemeKind),
        (d.TemporalSchemeKind, fv.TemporalSchemeKind),
        (d.cell_limited_gradient, fv.cell_limited_gradient),
        (d.compute_collocated_face_metrics, fv.compute_collocated_face_metrics),
        (d.ddt_flux_correction, fv.ddt_flux_correction),
        (d.evaluate_convection_face_weights, fv.evaluate_convection_face_weights),
        (d.evaluate_face_normal_gradient, fv.evaluate_face_normal_gradient),
        (d.face_flux_courant_number, fv.face_flux_courant_number),
        (d.gauss_green_gradient, fv.gauss_green_gradient),
        (d.interpolate_cell_to_face, fv.interpolate_cell_to_face),
        (d.prepare_cell_face_gather_table, fv.prepare_cell_face_gather_table),
        (d.prepare_reconstruct_gram_factors, fv.prepare_reconstruct_gram_factors),
        (d.reconstruct_cell_vector, fv.reconstruct_cell_vector),
        (d.AbstractCollocatedFVBoundary, fv.AbstractCollocatedFVBoundary),
        (d.BoundaryFaceDim, fv.BoundaryFaceDim),
        (d.CollocatedFVBoundarySet, fv.CollocatedFVBoundarySet),
        (d.EmptyFVBoundary, fv.EmptyFVBoundary),
        (d.EvaluatedFVBoundaryData, fv.EvaluatedFVBoundaryData),
        (d.FVBoundaryContext, fv.FVBoundaryContext),
        (d.FixedFluxPressureFVBoundary, fv.FixedFluxPressureFVBoundary),
        (d.FixedGradientFVBoundary, fv.FixedGradientFVBoundary),
        (d.FixedValueFVBoundary, fv.FixedValueFVBoundary),
        (d.InletOutletFVBoundary, fv.InletOutletFVBoundary),
        (d.RobinFVBoundary, fv.RobinFVBoundary),
        (d.SlipDampingMode, fv.SlipDampingMode),
        (d.SlipFVBoundary, fv.SlipFVBoundary),
        (d.SymmetryFVBoundary, fv.SymmetryFVBoundary),
        (d.TotalPressureFVBoundary, fv.TotalPressureFVBoundary),
        (d.ZeroGradientFVBoundary, fv.ZeroGradientFVBoundary),
        (d.AssembledFVSystem, fv.AssembledFVSystem),
        (d.FVConvectionTerm, fv.FVConvectionTerm),
        (d.FVDiffusionTerm, fv.FVDiffusionTerm),
        (d.FVExplicitSourceTerm, fv.FVExplicitSourceTerm),
        (d.FVLinearSourceTerm, fv.FVLinearSourceTerm),
        (d.FVTemporalTerm, fv.FVTemporalTerm),
        (d.LinearSourceMode, fv.LinearSourceMode),
        (d.MomentumCouplingData, fv.MomentumCouplingData),
        (d.PreparedFaceCSRAssemblyPlan, fv.PreparedFaceCSRAssemblyPlan),
        (d.UnstructuredFVTerm, fv.UnstructuredFVTerm),
        (d.assemble_fv_system, fv.assemble_fv_system),
        (d.extract_momentum_coupling, fv.extract_momentum_coupling),
        (d.pin_cells, fv.pin_cells),
        (d.pin_reference_cell, fv.pin_reference_cell),
        (d.reconstruct_pressure_face_flux, fv.reconstruct_pressure_face_flux),
        (d.relax_field, fv.relax_field),
        (d.relax_matrix, fv.relax_matrix),
        (d.to_component_sparse_operator, fv.to_component_sparse_operator),
        (d.to_sparse_operator, fv.to_sparse_operator),
    )
    for top_symbol, sub_symbol in pairs:
        assert top_symbol is sub_symbol
    # Touch imported type aliases cleanly.
    _ = (
        AbstractCollocatedFVBoundary,
        BoundaryFaceDim,
        ConvectionSchemeKind,
        EvaluatedFVBoundaryData,
        FaceNormalGradientKind,
        GradientLimiterKind,
        GradientSchemeKind,
        LinearSourceMode,
        MomentumCouplingData,
        SlipDampingMode,
        TemporalSchemeKind,
        UnstructuredFVTerm,
    )


def test_all_ten_collocated_boundaries_flat_evaluation_and_masks() -> None:
    disc, ops = _quad_mesh_with_patches(3, 2)
    n_cells = disc.cell_count
    n_faces = disc.face_measures.size
    centers = disc.cell_centers
    scalar = 1.5 + 0.4 * centers[:, 0] - 0.3 * centers[:, 1]

    # Set 1: FixedValue, FixedGradient, ZeroGradient, Robin
    bset_basic = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(2.5),
            "right": FixedGradientFVBoundary(-1.2),
            "bottom": ZeroGradientFVBoundary(),
            "top": RobinFVBoundary(0.4, 3.0, 0.8),
        },
    )
    assert bset_basic.has_fixed_value
    assert (
        bset_basic.boundary_set_id
        == CollocatedFVBoundarySet(
            disc,
            {
                "left": FixedValueFVBoundary(2.5),
                "right": FixedGradientFVBoundary(-1.2),
                "bottom": ZeroGradientFVBoundary(),
                "top": RobinFVBoundary(0.4, 3.0, 0.8),
            },
        ).boundary_set_id
    )
    ev_basic = bset_basic.evaluate(scalar, ops)
    slot_map = {
        name: slots
        for name, slots in zip(
            bset_basic.patch_names, bset_basic.patch_boundary_slots, strict=True
        )
    }
    face_map = {
        name: faces
        for name, faces in zip(
            bset_basic.patch_names, bset_basic.patch_face_indices, strict=True
        )
    }
    owner_map = {
        name: owners
        for name, owners in zip(
            bset_basic.patch_names, bset_basic.patch_owners, strict=True
        )
    }
    delta = ops.orthogonal_delta_coeffs

    # FixedValue
    sl = slot_map["left"]
    np.testing.assert_allclose(ev_basic.value[sl], 2.5, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(ev_basic.value_fraction[sl], 1.0, atol=1e-15)
    np.testing.assert_allclose(ev_basic.ref_value[sl], 2.5, atol=1e-15)
    np.testing.assert_allclose(ev_basic.ref_grad[sl], 0.0, atol=1e-15)
    assert bool(jnp.all(ev_basic.fixes_value[sl]))
    assert not bool(jnp.any(ev_basic.empty_face[sl]))

    # FixedGradient
    sr = slot_map["right"]
    expected_right = scalar[owner_map["right"]] - 1.2 / delta[face_map["right"]]
    np.testing.assert_allclose(ev_basic.value[sr], expected_right, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ev_basic.value_fraction[sr], 0.0, atol=1e-15)
    np.testing.assert_allclose(ev_basic.ref_grad[sr], -1.2, atol=1e-15)
    assert not bool(jnp.any(ev_basic.fixes_value[sr]))

    # ZeroGradient
    sb = slot_map["bottom"]
    np.testing.assert_allclose(
        ev_basic.value[sb], scalar[owner_map["bottom"]], atol=1e-15
    )
    np.testing.assert_allclose(ev_basic.value_fraction[sb], 0.0, atol=1e-15)
    np.testing.assert_allclose(ev_basic.ref_grad[sb], 0.0, atol=1e-15)
    assert not bool(jnp.any(ev_basic.fixes_value[sb]))

    # Robin
    st = slot_map["top"]
    expected_top = 0.4 * 3.0 + 0.6 * (
        scalar[owner_map["top"]] + 0.8 / delta[face_map["top"]]
    )
    np.testing.assert_allclose(ev_basic.value[st], expected_top, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ev_basic.value_fraction[st], 0.4, atol=1e-15)
    np.testing.assert_allclose(ev_basic.ref_value[st], 3.0, atol=1e-15)
    np.testing.assert_allclose(ev_basic.ref_grad[st], 0.8, atol=1e-15)
    assert bool(jnp.all(ev_basic.fixes_value[st]))

    # Set 2: InletOutlet (flow reversal), TotalPressure (inflow/outflow switch),
    # FixedFluxPressure (external ref_grad), Empty
    bset_flow = CollocatedFVBoundarySet(
        disc,
        {
            "left": InletOutletFVBoundary(5.0),
            "right": TotalPressureFVBoundary(10.0, density=2.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": EmptyFVBoundary(),
        },
    )
    face_flux = jnp.zeros((n_faces,), dtype=jnp.float64)
    # Left has 2 faces: first inflow (-1.0), second outflow (+1.5)
    face_flux = face_flux.at[face_map["left"]].set(
        jnp.asarray((-1.0, 1.5), dtype=jnp.float64)
    )
    # Right has 2 faces: first inflow (-0.5), second outflow (+0.5)
    face_flux = face_flux.at[face_map["right"]].set(
        jnp.asarray((-0.5, 0.5), dtype=jnp.float64)
    )
    vel = jnp.stack(
        (
            jnp.full((n_cells,), 3.0, dtype=jnp.float64),
            jnp.full((n_cells,), 4.0, dtype=jnp.float64),
        ),
        axis=-1,
    )
    prescribed_grad = jnp.full((n_faces,), 2.75, dtype=jnp.float64)
    ctx = FVBoundaryContext(
        face_flux=face_flux,
        velocity=vel,
        prescribed_normal_gradient=prescribed_grad,
    )
    ev_flow = bset_flow.evaluate(scalar, ops, context=ctx)
    # InletOutlet: inflow -> value=5.0, f_D=1, fixes_value=True; outflow -> owner, f_D=0, fixes_value=False
    sl2 = bset_flow.patch_boundary_slots[bset_flow.patch_names.index("left")]
    np.testing.assert_allclose(
        ev_flow.value[sl2],
        jnp.asarray((5.0, scalar[owner_map["left"][1]]), dtype=jnp.float64),
        rtol=1e-14,
        atol=1e-14,
    )
    np.testing.assert_allclose(ev_flow.value_fraction[sl2], (1.0, 0.0), atol=1e-15)
    np.testing.assert_array_equal(np.asarray(ev_flow.fixes_value[sl2]), [True, False])

    # TotalPressure: |u|^2 = 25, rho = 2 -> dynamic drop = 0.5 * 2 * 25 = 25 -> inflow p = 10 - 25 = -15, outflow p = 10
    sr2 = bset_flow.patch_boundary_slots[bset_flow.patch_names.index("right")]
    np.testing.assert_allclose(ev_flow.value[sr2], (-15.0, 10.0), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ev_flow.value_fraction[sr2], (1.0, 1.0), atol=1e-15)
    assert bool(jnp.all(ev_flow.fixes_value[sr2]))

    # FixedFluxPressure
    sb2 = bset_flow.patch_boundary_slots[bset_flow.patch_names.index("bottom")]
    np.testing.assert_allclose(ev_flow.ref_grad[sb2], 2.75, atol=1e-15)
    np.testing.assert_allclose(
        ev_flow.value[sb2],
        scalar[owner_map["bottom"]] + 2.75 / delta[face_map["bottom"]],
        rtol=1e-13,
        atol=1e-13,
    )
    assert not bool(jnp.any(ev_flow.fixes_value[sb2]))

    # Empty
    st2 = bset_flow.patch_boundary_slots[bset_flow.patch_names.index("top")]
    assert bool(jnp.all(ev_flow.empty_face[st2]))
    assert not bool(jnp.any(ev_flow.fixes_value[st2]))
    assert not bool(jnp.any(ev_flow.empty_face[sl2]))

    # Set 3: Slip & Symmetry in both implicit and deferred modes on vector field
    vec = jnp.stack((1.2 + centers[:, 0], -0.8 + centers[:, 1]), axis=-1)
    bset_slip_imp = CollocatedFVBoundarySet(
        disc,
        {
            "left": SlipFVBoundary("implicit"),
            "right": SymmetryFVBoundary("implicit"),
            "bottom": SlipFVBoundary("deferred"),
            "top": SymmetryFVBoundary("deferred"),
        },
    )
    assert not bset_slip_imp.has_fixed_value
    ev_slip = bset_slip_imp.evaluate(vec, ops)
    for patch_name, expected_implicit in (
        ("left", True),
        ("right", True),
        ("bottom", False),
        ("top", False),
    ):
        idx = bset_slip_imp.patch_names.index(patch_name)
        slots = bset_slip_imp.patch_boundary_slots[idx]
        faces = bset_slip_imp.patch_face_indices[idx]
        owners = bset_slip_imp.patch_owners[idx]
        normals = ops.unit_normals[faces]
        # Boundary value must have zero normal component
        normal_vel = jnp.sum(ev_slip.value[slots] * normals, axis=-1)
        np.testing.assert_allclose(normal_vel, 0.0, atol=1e-14)
        assert bool(jnp.all(ev_slip.implicit_normal_damping[slots])) is expected_implicit
        if expected_implicit:
            np.testing.assert_allclose(ev_slip.ref_grad[slots], 0.0, atol=1e-15)
        else:
            u_n = jnp.sum(vec[owners] * normals, axis=-1, keepdims=True) * normals
            expected_grad = -delta[faces][:, None] * u_n
            np.testing.assert_allclose(
                ev_slip.ref_grad[slots], expected_grad, rtol=1e-13, atol=1e-13
            )

    # Patch coverage validation
    with pytest.raises(ValueError, match="missing patches"):
        CollocatedFVBoundarySet(disc, {"left": ZeroGradientFVBoundary()})


def test_oblique_45_degree_slip_and_symmetry_walls() -> None:
    disc, ops = _quad_mesh_with_patches(5, 5, rotation_degrees=45.0)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    # Channel axis is along (cos 45, sin 45); impose an oblique inlet velocity
    # with both tangential and nonzero normal components so slip walls must deflect flow.
    inlet_u = jnp.asarray((1.0, 0.25), dtype=jnp.float64)
    bset_implicit = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(inlet_u),
            "right": ZeroGradientFVBoundary(),
            "bottom": SlipFVBoundary("implicit"),
            "top": SymmetryFVBoundary("implicit"),
        },
    )
    bset_deferred = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(inlet_u),
            "right": ZeroGradientFVBoundary(),
            "bottom": SlipFVBoundary("deferred"),
            "top": SymmetryFVBoundary("deferred"),
        },
    )

    def solve_picard(
        bset: CollocatedFVBoundarySet, *, iterations: int, alpha: float
    ) -> tuple[jax.Array, AssembledFVSystem]:
        u0 = jnp.broadcast_to(inlet_u[None, :], (disc.cell_count, 2))
        alpha_arr = jnp.asarray(alpha, dtype=jnp.float64)

        @eqx.filter_jit
        def run_loop(u_init: jax.Array) -> jax.Array:
            def body(_: int, u_curr: jax.Array) -> jax.Array:
                sys_i = assemble_fv_system(
                    plan,
                    ops,
                    u_curr,
                    bset,
                    (FVDiffusionTerm(1.0, sn_grad="uncorrected"),),
                )
                u_c0 = jnp.linalg.solve(
                    to_component_sparse_operator(sys_i, 0).as_dense(), sys_i.rhs[:, 0]
                )
                u_c1 = jnp.linalg.solve(
                    to_component_sparse_operator(sys_i, 1).as_dense(), sys_i.rhs[:, 1]
                )
                return relax_field(jnp.stack((u_c0, u_c1), axis=-1), u_curr, alpha_arr)

            return jax.lax.fori_loop(0, iterations, body, u_init)

        u_final = run_loop(u0)
        system = assemble_fv_system(
            plan,
            ops,
            u_final,
            bset,
            (FVDiffusionTerm(1.0, sn_grad="uncorrected"),),
        )
        return u_final, system

    u_imp, sys_imp = solve_picard(bset_implicit, iterations=200, alpha=1.0)
    u_def, sys_def = solve_picard(bset_deferred, iterations=600, alpha=0.12)

    assert sys_imp.diag_component_offset is not None
    assert sys_def.diag_component_offset is None
    assert float(jnp.max(sys_imp.diag_component_offset)) > 0.0

    # Implicit and deferred modes converge to the exact same fixed-point solution
    np.testing.assert_allclose(u_imp, u_def, rtol=1e-10, atol=1e-10)

    # Verify wall boundary normal velocity is zero and tangential velocity is freely nonzero
    ev_imp = bset_implicit.evaluate(u_imp, ops)
    for wall_name in ("bottom", "top"):
        idx = bset_implicit.patch_names.index(wall_name)
        slots = bset_implicit.patch_boundary_slots[idx]
        faces = bset_implicit.patch_face_indices[idx]
        normals = ops.unit_normals[faces]
        # Verify oblique 45-degree normals (both components +/- 1/sqrt(2))
        np.testing.assert_allclose(
            jnp.abs(normals), 1.0 / np.sqrt(2.0), rtol=1e-13, atol=1e-13
        )
        u_wall = ev_imp.value[slots]
        u_normal = jnp.sum(u_wall * normals, axis=-1)
        np.testing.assert_allclose(u_normal, 0.0, atol=1e-14)
        tangents = jnp.stack((-normals[:, 1], normals[:, 0]), axis=-1)
        u_tangent = jnp.abs(jnp.sum(u_wall * tangents, axis=-1))
        assert float(jnp.min(u_tangent)) > 0.3

    # Verify momentum coupling consistency WITH diag_component_offset at fixed point:
    # A_full U = rhs => HbyA == U!
    sys_final = assemble_fv_system(
        plan,
        ops,
        u_imp,
        bset_implicit,
        (FVDiffusionTerm(1.0, sn_grad="uncorrected"),),
    )
    coupling = extract_momentum_coupling(sys_final, u_imp, disc.cell_volumes)
    np.testing.assert_allclose(coupling.h_by_a, u_imp, rtol=1e-9, atol=1e-9)


def test_convection_boundary_neumann_rhs_and_empty_masking() -> None:
    disc, ops = _quad_mesh_with_patches(3, 2)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    n_faces = disc.face_measures.size
    centers = disc.cell_centers
    field = 0.5 + 1.1 * centers[:, 0] + 0.7 * centers[:, 1]

    # Non-unit face flux with both positive and negative boundary fluxes
    rng = np.random.default_rng(7)
    face_flux = jnp.asarray(rng.uniform(-2.5, 3.0, size=(n_faces,)), dtype=jnp.float64)
    # Force strong non-unit fluxes on each boundary patch
    bset = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(4.0),
            "right": FixedGradientFVBoundary(3.2),
            "bottom": RobinFVBoundary(0.25, 1.5, -2.4),
            "top": EmptyFVBoundary(),
        },
    )
    scale = 1.75
    sys_conv = assemble_fv_system(
        plan,
        ops,
        field,
        bset,
        (FVConvectionTerm(face_flux, scheme="upwind", scale=scale),),
    )
    bdata = bset.evaluate(field, ops)
    f_b = face_flux[plan.boundary_face_indices]
    delta_b = ops.orthogonal_delta_coeffs[plan.boundary_face_indices]
    active = ~bdata.empty_face
    expected_b_diag = jnp.where(active, scale * f_b * (1.0 - bdata.value_fraction), 0.0)
    expected_b_rhs = jnp.where(
        active,
        -scale
        * f_b
        * (
            bdata.value_fraction * bdata.ref_value
            + (1.0 - bdata.value_fraction) * bdata.ref_grad / delta_b
        ),
        0.0,
    )
    np.testing.assert_allclose(
        sys_conv.boundary_diag, expected_b_diag, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        sys_conv.boundary_rhs, expected_b_rhs, rtol=1e-13, atol=1e-13
    )
    # Empty top patch contributes exact zero for both convection and diffusion
    top_slots = bset.patch_boundary_slots[bset.patch_names.index("top")]
    np.testing.assert_allclose(sys_conv.boundary_diag[top_slots], 0.0, atol=1e-15)
    np.testing.assert_allclose(sys_conv.boundary_rhs[top_slots], 0.0, atol=1e-15)

    sys_diff = assemble_fv_system(
        plan,
        ops,
        field,
        bset,
        (FVDiffusionTerm(2.0, sn_grad="uncorrected"),),
    )
    np.testing.assert_allclose(sys_diff.boundary_diag[top_slots], 0.0, atol=1e-15)
    np.testing.assert_allclose(sys_diff.boundary_rhs[top_slots], 0.0, atol=1e-15)


@pytest.mark.parametrize(
    ("mesh_kind", "expect_simple"),
    [
        pytest.param("tri2d", True, id="2d-triangles"),
        pytest.param("quad2d", True, id="2d-quads"),
        pytest.param("tet3d", True, id="3d-tetrahedra"),
        pytest.param("poly3d", True, id="3d-warped-polyhedra"),
        pytest.param("single_cell", True, id="single-cell-zero-interior"),
        pytest.param("periodic_2cell", False, id="2cell-periodic-multiedge"),
    ],
)
def test_face_csr_plan_topologies_dense_spmv_and_csr_slots(
    mesh_kind: str, expect_simple: bool
) -> None:
    if mesh_kind == "tri2d":
        disc = _triangle_discretization(3, 3)
    elif mesh_kind == "quad2d":
        disc, _ = _quad_mesh_with_patches(3, 3, distort=0.1)
    elif mesh_kind == "tet3d":
        disc = _tetrahedral_discretization()
    elif mesh_kind == "poly3d":
        disc = _warped_polyhedral_discretization()
    elif mesh_kind == "single_cell":
        disc = _single_cell_discretization()
    elif mesh_kind == "periodic_2cell":
        disc = _two_cell_periodic_discretization()
    else:
        raise AssertionError(mesh_kind)

    plan = PreparedFaceCSRAssemblyPlan.from_discretization(disc)
    assert plan.is_simple_graph is expect_simple
    if expect_simple:
        assert plan.csr_source_index is not None
    else:
        assert plan.csr_source_index is None
    if mesh_kind == "single_cell":
        assert plan.interior_face_count == 0
        assert plan.cell_interior_faces.shape == (1, 0)
    if mesh_kind == "periodic_2cell":
        assert plan.cell_count == 2
        assert plan.interior_face_count == 2

    rng = np.random.default_rng(42)
    diag = jnp.asarray(rng.uniform(2.0, 5.0, size=(plan.cell_count,)), dtype=jnp.float64)
    upper = jnp.asarray(
        rng.uniform(-1.0, 0.5, size=(plan.interior_face_count,)), dtype=jnp.float64
    )
    lower = jnp.asarray(
        rng.uniform(-1.0, 0.5, size=(plan.interior_face_count,)), dtype=jnp.float64
    )
    op = plan.build_sparse_operator(diag, upper, lower)
    ref = _reference_dense_matrix(plan, diag, upper, lower)

    # Bit-exact / machine-precision dense and SpMV / transpose SpMV parity
    np.testing.assert_allclose(op.as_dense(), ref, rtol=1e-14, atol=1e-14)
    x = jnp.asarray(rng.normal(size=(plan.cell_count,)), dtype=jnp.float64)
    np.testing.assert_allclose(op.mv(x), ref @ np.asarray(x), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        op.transpose_mv(x), ref.T @ np.asarray(x), rtol=1e-13, atol=1e-13
    )

    # Verify canonical CSR storage and diag_csr_slots
    storage = op.sparse_storage()
    np.testing.assert_allclose(
        storage.values[plan.diag_csr_slots], np.diag(ref), rtol=1e-14, atol=1e-14
    )

    # Verify float32 assembly on a float64 plan adapts spaces cleanly without host sync
    op32 = plan.build_sparse_operator(
        diag.astype(jnp.float32), upper.astype(jnp.float32), lower.astype(jnp.float32)
    )
    x32 = x.astype(jnp.float32)
    np.testing.assert_allclose(
        op32.mv(x32), (ref @ np.asarray(x)).astype(np.float32), rtol=1e-5, atol=1e-5
    )


def test_filter_jit_linalg_refresh_and_jvp_vjp_ad() -> None:
    disc, ops = _quad_mesh_with_patches(4, 4, distort=0.1)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    bset = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(1.0),
            "right": FixedValueFVBoundary(0.0),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    field0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    gamma0 = jnp.ones((disc.face_measures.size,), dtype=jnp.float64)
    src0 = jnp.ones((disc.cell_count,), dtype=jnp.float64)
    spd_props = phx.linalg.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={"self_adjoint": "construction", "positive_definite": "construction"},
    )
    sys0 = assemble_fv_system(
        plan,
        ops,
        field0,
        bset,
        (
            FVDiffusionTerm(gamma0, sn_grad="uncorrected"),
            FVExplicitSourceTerm(src0),
        ),
    )
    op0 = to_sparse_operator(sys0, properties=spd_props)
    policy = phx.linalg.LinearSolvePolicy(
        phx.linalg.ConjugateGradient(),
        tolerance=phx.linalg.TolerancePolicy(
            relative=1e-12, absolute=1e-12, max_steps=200
        ),
    )
    prepared0 = phx.linalg.prepare(
        phx.linalg.LinearSystem(op0, problem_id="fv-refresh-test"), policy
    )

    @eqx.filter_jit
    def reassemble_refresh_solve(
        plan_arg: PreparedFaceCSRAssemblyPlan,
        gamma_scale: jax.Array,
        rhs_scale: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        sys_k = assemble_fv_system(
            plan_arg,
            ops,
            field0,
            bset,
            (
                FVDiffusionTerm(gamma_scale * gamma0, sn_grad="uncorrected"),
                FVExplicitSourceTerm(rhs_scale * src0),
            ),
        )
        op_k = to_sparse_operator(sys_k, properties=spd_props)
        refreshed = phx.linalg.refresh(
            prepared0, phx.linalg.LinearSystem(op_k, problem_id="fv-refresh-test")
        )
        result = phx.linalg.solve(refreshed, sys_k.rhs)
        res = jnp.linalg.norm(op_k.mv(result.value) - sys_k.rhs)
        storage = op_k.sparse_storage()
        return result.value, res, storage.values[plan_arg.diag_csr_slots]

    sol1, res1, diag1 = reassemble_refresh_solve(
        plan, jnp.asarray(2.5, dtype=jnp.float64), jnp.asarray(1.3, dtype=jnp.float64)
    )
    sol2, res2, diag2 = reassemble_refresh_solve(
        plan, jnp.asarray(0.7, dtype=jnp.float64), jnp.asarray(-0.9, dtype=jnp.float64)
    )
    assert float(res1) < 1e-10
    assert float(res2) < 1e-10
    assert float(jnp.linalg.norm(sol1 - sol2)) > 0.1
    np.testing.assert_allclose(diag1 / diag2, 2.5 / 0.7, rtol=1e-12, atol=1e-12)

    # Exact JVP and VJP AD through assemble_fv_system -> to_sparse_operator -> mv
    n_faces = disc.face_measures.size
    rng = np.random.default_rng(123)
    flux = jnp.asarray(rng.uniform(-1.0, 1.0, size=(n_faces,)), dtype=jnp.float64)
    field_init = jnp.asarray(
        rng.uniform(0.1, 1.0, size=(disc.cell_count,)), dtype=jnp.float64
    )
    probe = jnp.asarray(rng.normal(size=(disc.cell_count,)), dtype=jnp.float64)
    weight_vec = jnp.asarray(rng.normal(size=(disc.cell_count,)), dtype=jnp.float64)

    def objective(
        gamma_val: jax.Array, flux_val: jax.Array, phi_val: jax.Array
    ) -> jax.Array:
        system = assemble_fv_system(
            plan,
            ops,
            phi_val,
            bset,
            (
                FVTemporalTerm(scheme="bdf1", dt=0.2, previous=field_init),
                FVConvectionTerm(flux_val, scheme="linear-upwind", bounded=True),
                FVDiffusionTerm(gamma_val, sn_grad="limited-corrected", limit_coeff=0.5),
                FVLinearSourceTerm(0.3, mode="sign-split"),
            ),
        )
        op = to_sparse_operator(system)
        return jnp.sum(weight_vec * (op.mv(probe) - system.rhs))

    gamma_pt = jnp.asarray(1.4, dtype=jnp.float64)
    g_gamma, g_flux, g_phi = jax.grad(objective, argnums=(0, 1, 2))(
        gamma_pt, flux, field_init
    )
    assert bool(jnp.isfinite(g_gamma))
    assert bool(jnp.all(jnp.isfinite(g_flux)))
    assert bool(jnp.all(jnp.isfinite(g_phi)))

    # Finite-difference check on JVP and VJP
    t_gamma = jnp.asarray(0.7, dtype=jnp.float64)
    t_flux = jnp.asarray(rng.normal(size=(n_faces,)), dtype=jnp.float64)
    t_phi = jnp.asarray(rng.normal(size=(disc.cell_count,)), dtype=jnp.float64)
    _, jvp_val = jax.jvp(
        objective, (gamma_pt, flux, field_init), (t_gamma, t_flux, t_phi)
    )
    vjp_dot = g_gamma * t_gamma + jnp.sum(g_flux * t_flux) + jnp.sum(g_phi * t_phi)
    np.testing.assert_allclose(jvp_val, vjp_dot, rtol=1e-11, atol=1e-11)

    eps = 1e-6
    fd = (
        objective(gamma_pt + eps * t_gamma, flux + eps * t_flux, field_init + eps * t_phi)
        - objective(
            gamma_pt - eps * t_gamma, flux - eps * t_flux, field_init - eps * t_phi
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(jvp_val, fd, rtol=1e-5, atol=1e-5)


def test_bounded_convection_m_matrix_and_susp_linearity() -> None:
    disc, ops = _quad_mesh_with_patches(4, 4)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    bset = CollocatedFVBoundarySet(
        disc,
        {
            "left": ZeroGradientFVBoundary(),
            "right": ZeroGradientFVBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    # Synthetic non-solenoidal flux with BOTH positive and negative divergence cells
    fc = disc.face_centers
    synthetic_u = jnp.stack(
        (jnp.sin(2.0 * jnp.pi * fc[:, 0]), jnp.cos(2.0 * jnp.pi * fc[:, 1])), axis=-1
    )
    face_flux = jnp.sum(synthetic_u * disc.area_vectors, axis=-1)
    div_f = _integrated_face_flux_divergence(ops, face_flux) * disc.cell_volumes
    assert bool(jnp.any(div_f > 1e-3))
    assert bool(jnp.any(div_f < -1e-3))

    const_field = jnp.full((disc.cell_count,), 2.7, dtype=jnp.float64)
    sys_unbounded = assemble_fv_system(
        plan,
        ops,
        const_field,
        bset,
        (FVConvectionTerm(face_flux, scheme="upwind", bounded=False),),
    )
    sys_bounded = assemble_fv_system(
        plan,
        ops,
        const_field,
        bset,
        (FVConvectionTerm(face_flux, scheme="upwind", bounded=True),),
    )
    # Check M-matrix diagonal dominance on bounded system: diag >= sum_{j != i} |A_ij|
    a_unb = to_sparse_operator(sys_unbounded).as_dense()
    a_bnd = to_sparse_operator(sys_bounded).as_dense()
    off_sum_unb = jnp.sum(jnp.abs(a_unb - jnp.diag(jnp.diag(a_unb))), axis=1)
    off_sum_bnd = jnp.sum(jnp.abs(a_bnd - jnp.diag(jnp.diag(a_bnd))), axis=1)
    # Unbounded violates diagonal dominance where div(F) < 0
    assert float(jnp.min(jnp.diag(a_unb) - off_sum_unb)) < -1e-3
    # Bounded restores exact M-matrix dominance everywhere (and non-positive off-diagonals)
    assert float(jnp.min(jnp.diag(a_bnd) - off_sum_bnd)) >= -1e-13
    assert bool(jnp.all(sys_bounded.upper <= 1e-15))
    assert bool(jnp.all(sys_bounded.lower <= 1e-15))
    # Constant field has exact zero residual for bounded convection even when div(F) != 0
    np.testing.assert_allclose(
        a_bnd @ const_field, sys_bounded.rhs, rtol=1e-13, atol=1e-13
    )

    # SuSp linearity: susp(c, scale=+1) + susp(c, scale=-1) == 0
    mixed_c = jnp.linspace(-2.5, 3.0, disc.cell_count, dtype=jnp.float64)
    field = jnp.linspace(0.5, 2.0, disc.cell_count, dtype=jnp.float64)
    sys_cancel = assemble_fv_system(
        plan,
        ops,
        field,
        bset,
        (
            FVLinearSourceTerm(mixed_c, mode="sign-split", scale=1.0),
            FVLinearSourceTerm(mixed_c, mode="sign-split", scale=-1.0),
        ),
    )
    np.testing.assert_allclose(sys_cancel.diag, 0.0, atol=1e-15)
    np.testing.assert_allclose(sys_cancel.rhs, 0.0, atol=1e-15)

    # SuSp diagonal positivity & fixed-point equivalence with implicit and explicit modes
    sys_susp = assemble_fv_system(
        plan, ops, field, bset, (FVLinearSourceTerm(mixed_c, mode="sign-split"),)
    )
    sys_imp = assemble_fv_system(
        plan, ops, field, bset, (FVLinearSourceTerm(mixed_c, mode="implicit"),)
    )
    sys_exp = assemble_fv_system(
        plan, ops, field, bset, (FVLinearSourceTerm(mixed_c, mode="explicit"),)
    )
    assert bool(jnp.all(sys_susp.diag >= 0.0))
    expected_residual = mixed_c * disc.cell_volumes * field
    np.testing.assert_allclose(
        sys_susp.diag * field - sys_susp.rhs, expected_residual, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        sys_imp.diag * field - sys_imp.rhs, expected_residual, rtol=1e-13, atol=1e-13
    )
    np.testing.assert_allclose(
        sys_exp.diag * field - sys_exp.rhs, expected_residual, rtol=1e-13, atol=1e-13
    )


def test_temporal_terms_bdf1_bdf2_steady_and_variable_density() -> None:
    disc, ops = _quad_mesh_with_patches(2, 2)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    bset = CollocatedFVBoundarySet(
        disc,
        {
            "left": ZeroGradientFVBoundary(),
            "right": ZeroGradientFVBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    vol = disc.cell_volumes
    phi = jnp.asarray((1.0, 2.0, 3.0, 4.0), dtype=jnp.float64)
    phi0 = jnp.asarray((0.5, 1.5, 2.5, 3.5), dtype=jnp.float64)
    phi00 = jnp.asarray((0.2, 1.1, 2.0, 2.9), dtype=jnp.float64)
    rho = jnp.asarray((1.0, 1.2, 1.4, 1.6), dtype=jnp.float64)
    rho0 = jnp.asarray((0.9, 1.1, 1.3, 1.5), dtype=jnp.float64)
    rho00 = jnp.asarray((0.8, 1.0, 1.2, 1.4), dtype=jnp.float64)
    dt = 0.25

    sys_ss = assemble_fv_system(
        plan, ops, phi, bset, (FVTemporalTerm(scheme="steady-state"),)
    )
    np.testing.assert_allclose(sys_ss.diag, 0.0, atol=1e-15)
    np.testing.assert_allclose(sys_ss.rhs, 0.0, atol=1e-15)

    sys_bdf1 = assemble_fv_system(
        plan,
        ops,
        phi,
        bset,
        (FVTemporalTerm("bdf1", dt, phi0, density=rho, previous_density=rho0),),
    )
    np.testing.assert_allclose(sys_bdf1.diag, rho * vol / dt, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        sys_bdf1.rhs, rho0 * vol * phi0 / dt, rtol=1e-14, atol=1e-14
    )

    # BDF2 startup fallback (history_depth=1) matches BDF1
    sys_bdf2_start = assemble_fv_system(
        plan,
        ops,
        phi,
        bset,
        (
            FVTemporalTerm(
                "bdf2",
                dt,
                phi0,
                phi00,
                history_depth=1,
                density=rho,
                previous_density=rho0,
                previous2_density=rho00,
            ),
        ),
    )
    np.testing.assert_allclose(sys_bdf2_start.diag, sys_bdf1.diag, atol=1e-15)
    np.testing.assert_allclose(sys_bdf2_start.rhs, sys_bdf1.rhs, atol=1e-15)

    # BDF2 active (history_depth=2)
    sys_bdf2 = assemble_fv_system(
        plan,
        ops,
        phi,
        bset,
        (
            FVTemporalTerm(
                "bdf2",
                dt,
                phi0,
                phi00,
                history_depth=2,
                density=rho,
                previous_density=rho0,
                previous2_density=rho00,
            ),
        ),
    )
    np.testing.assert_allclose(
        sys_bdf2.diag, 1.5 * rho * vol / dt, rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        sys_bdf2.rhs,
        vol / dt * (2.0 * rho0 * phi0 - 0.5 * rho00 * phi00),
        rtol=1e-14,
        atol=1e-14,
    )


def test_relax_matrix_and_relax_field_fixed_point_noop_and_sign_flip() -> None:
    disc, ops = _quad_mesh_with_patches(3, 3)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    bset = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(1.0),
            "right": FixedValueFVBoundary(2.0),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    field = jnp.linspace(0.5, 1.5, disc.cell_count, dtype=jnp.float64)
    sys_base = assemble_fv_system(
        plan,
        ops,
        field,
        bset,
        (
            FVDiffusionTerm(1.0, sn_grad="uncorrected"),
            FVExplicitSourceTerm(0.5),
        ),
    )
    a_orig = to_sparse_operator(sys_base).as_dense()
    x_star = jnp.linalg.solve(a_orig, sys_base.rhs)

    # Exact no-op at static alpha == 1.0 and alpha <= 0.0
    assert relax_matrix(sys_base, x_star, 1.0) is sys_base
    assert relax_matrix(sys_base, x_star, 0.0) is sys_base
    assert relax_matrix(sys_base, x_star, -0.5) is sys_base

    # Exact fixed-point preservation: A_rel x* = b_rel <=> A x* = b
    sys_rel = relax_matrix(sys_base, x_star, 0.65)
    a_rel = to_sparse_operator(sys_rel).as_dense()
    np.testing.assert_allclose(a_rel @ x_star, sys_rel.rhs, rtol=1e-13, atol=1e-13)
    x_rel = jnp.linalg.solve(a_rel, sys_rel.rhs)
    np.testing.assert_allclose(x_rel, x_star, rtol=1e-12, atol=1e-12)

    # Sign-flip recovery on convection-dominated negative-diagonal row
    neg_diag = sys_base.diag.at[4].set(-0.25)
    sys_neg = eqx.tree_at(lambda s: s.diag, sys_base, neg_diag)
    a_neg = to_sparse_operator(sys_neg).as_dense()
    x_neg_star = jnp.linalg.solve(a_neg, sys_neg.rhs)
    sys_neg_rel = relax_matrix(sys_neg, x_neg_star, 0.7)
    assert float(sys_neg_rel.diag[4]) > 0.0
    a_neg_rel = to_sparse_operator(sys_neg_rel).as_dense()
    off_sum_4 = float(jnp.sum(jnp.abs(a_neg_rel[4])) - abs(a_neg_rel[4, 4]))
    assert float(sys_neg_rel.diag[4]) >= off_sum_4 / 0.7 - 1e-12
    # Fixed point is STILL preserved after sign-flip recovery!
    np.testing.assert_allclose(
        a_neg_rel @ x_neg_star, sys_neg_rel.rhs, rtol=1e-12, atol=1e-12
    )

    # Traced alpha under jit & AD safety at boundaries 0.0, 0.5, 1.0
    @jax.jit
    def relaxed_loss(alpha_val: jax.Array) -> jax.Array:
        s = relax_matrix(sys_base, field, alpha_val)
        return jnp.sum(s.diag * s.diag) + jnp.sum(s.rhs * s.rhs)

    for a_val in (0.0, 0.5, 1.0):
        a_scalar = jnp.asarray(a_val, dtype=jnp.float64)
        g = jax.grad(relaxed_loss)(a_scalar)
        assert bool(jnp.isfinite(g))
    s_jit_one = jax.jit(lambda a: relax_matrix(sys_base, field, a))(
        jnp.asarray(1.0, dtype=jnp.float64)
    )
    np.testing.assert_allclose(s_jit_one.diag, sys_base.diag, atol=1e-15)
    np.testing.assert_allclose(s_jit_one.rhs, sys_base.rhs, atol=1e-15)

    # relax_field static & traced
    curr = jnp.asarray((2.0, 4.0, 6.0), dtype=jnp.float64)
    prev = jnp.asarray((1.0, 1.0, 1.0), dtype=jnp.float64)
    assert relax_field(curr, prev, 1.0) is curr
    assert relax_field(curr, prev, 0.0) is curr
    np.testing.assert_allclose(relax_field(curr, prev, 0.25), (1.25, 1.75, 2.25))
    traced_noop = jax.jit(lambda a: relax_field(curr, prev, a))(
        jnp.asarray(1.0, dtype=jnp.float64)
    )
    np.testing.assert_allclose(traced_noop, curr, atol=1e-15)


def test_pin_cells_row_col_cut_vs_naive_and_pin_reference_cell() -> None:
    disc, ops = _quad_mesh_with_patches(5, 5)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    bset_neumann = CollocatedFVBoundarySet(
        disc,
        {
            "left": ZeroGradientFVBoundary(),
            "right": ZeroGradientFVBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    centers = disc.cell_centers
    # Pure-Neumann Poisson with zero-mean compatible RHS -> pin_reference_cell
    raw_src = jnp.cos(np.pi * centers[:, 0]) * jnp.cos(np.pi * centers[:, 1])
    vol = disc.cell_volumes
    compat_src = raw_src - jnp.sum(raw_src * vol) / jnp.sum(vol)
    zero_field = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    sys_neumann = assemble_fv_system(
        plan,
        ops,
        zero_field,
        bset_neumann,
        (
            FVDiffusionTerm(1.0, sn_grad="uncorrected"),
            FVExplicitSourceTerm(compat_src),
        ),
    )
    sys_ref = pin_reference_cell(sys_neumann, 0, 3.75)
    a_ref = to_sparse_operator(sys_ref).as_dense()
    # Symmetry and strict positive definiteness preserved!
    np.testing.assert_allclose(a_ref, a_ref.T, atol=1e-15)
    eigvals = jnp.linalg.eigvalsh(a_ref)
    assert float(jnp.min(eigvals)) > 1e-6
    p_ref = jnp.linalg.solve(a_ref, sys_ref.rhs)
    np.testing.assert_allclose(p_ref[0], 3.75, rtol=1e-13, atol=1e-13)
    a_orig_neumann = to_sparse_operator(sys_neumann).as_dense()
    np.testing.assert_allclose(
        a_orig_neumann @ p_ref, sys_neumann.rhs, rtol=1e-11, atol=1e-11
    )

    # pin_cells with huge 1e12 pinned wall values vs naive row-only wipe
    bset_mixed = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(0.0),
            "right": FixedValueFVBoundary(1.0),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    sys_diff = assemble_fv_system(
        plan,
        ops,
        zero_field,
        bset_mixed,
        (
            FVDiffusionTerm(1.0, sn_grad="uncorrected"),
            FVExplicitSourceTerm(1.0),
        ),
    )
    mask = (
        jnp.zeros((disc.cell_count,), dtype=jnp.bool_)
        .at[jnp.asarray((0, 1, 2, 3, 4))]
        .set(True)
    )
    pin_values = jnp.where(mask, 1.0e12, 0.0)
    sys_pinned = pin_cells(sys_diff, mask, pin_values)
    a_pinned = to_sparse_operator(sys_pinned).as_dense()
    # Exact symmetry preserved (both row and column cut!)
    np.testing.assert_allclose(a_pinned, a_pinned.T, atol=1e-15)
    # Solve exact decoupled unpinned subproblem as ground truth
    a_orig = to_sparse_operator(sys_diff).as_dense()
    free = ~mask
    a_ff = a_orig[free][:, free]
    rhs_f = sys_diff.rhs[free] - a_orig[free][:, mask] @ pin_values[mask]
    x_exact_free = jnp.linalg.solve(a_ff, rhs_f)

    # Solve with iterative CG on the full row+col cut system (SPD!) vs GMRES on naive row-only wipe
    spd_props = phx.linalg.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={"self_adjoint": "construction", "positive_definite": "construction"},
    )
    op_pinned = to_sparse_operator(sys_pinned, properties=spd_props)
    res_cut = phx.linalg.solve(
        phx.linalg.LinearSystem(op_pinned),
        sys_pinned.rhs,
        policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.ConjugateGradient(),
            tolerance=phx.linalg.TolerancePolicy(
                relative=1e-12, absolute=1e-12, max_steps=200
            ),
        ),
    )
    sol_cut = res_cut.value
    np.testing.assert_allclose(sol_cut[mask], 1.0e12, rtol=1e-12, atol=0.0)
    err_cut = float(jnp.max(jnp.abs(sol_cut[free] - x_exact_free)))

    # Construct naive row-only wipe (leaves column entries A[free, mask] nonzero, breaking symmetry!)
    a_naive = a_orig.at[mask, :].set(0.0)
    a_naive = a_naive.at[mask, mask].set(sys_diff.diag[mask])
    rhs_naive = sys_diff.rhs.at[mask].set(sys_diff.diag[mask] * pin_values[mask])
    # Symmetry is destroyed on naive row-only wipe
    assert float(jnp.max(jnp.abs(a_naive - a_naive.T))) > 0.5
    # Verify exact row+col cut residual on unpinned equations is tiny
    free_res_cut = float(
        jnp.max(jnp.abs(a_ff @ sol_cut[free] - rhs_f)) / jnp.max(jnp.abs(rhs_f))
    )
    assert free_res_cut < 1e-9
    assert err_cut / float(jnp.max(jnp.abs(x_exact_free))) < 1e-9
    # Verify naive row-only wipe with a realistic 1e-8 Krylov relative residual on ||b_naive|| ~ 1e12
    # suffers catastrophic unpinned pollution if perturbed at 1e-8 * ||b_naive||, whereas cut system does not!
    sol_naive_perturbed = jnp.linalg.solve(
        a_naive,
        rhs_naive.at[mask].add(1.0e-8 * rhs_naive[mask]),
    )
    err_naive = float(jnp.max(jnp.abs(sol_naive_perturbed[free] - x_exact_free)))
    assert err_cut < 1e-1 * err_naive

    # Also test pin_cells on a zero-diagonal cell and on a vector system with diag_component_offset
    sys_zero_diag = eqx.tree_at(lambda s: s.diag, sys_diff, sys_diff.diag.at[0].set(0.0))
    sys_pinned_zero = pin_cells(sys_zero_diag, mask, pin_values)
    np.testing.assert_allclose(sys_pinned_zero.diag[0], 1.0, atol=1e-15)
    np.testing.assert_allclose(sys_pinned_zero.rhs[0], 1.0e12, rtol=1e-14)

    # Zero-diagonal safety in extract_momentum_coupling reverse-mode AD
    vec_zero = jnp.zeros((disc.cell_count, 2), dtype=jnp.float64)
    bset_slip = CollocatedFVBoundarySet(
        disc,
        {
            "left": SlipFVBoundary("implicit"),
            "right": ZeroGradientFVBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    sys_vec = assemble_fv_system(
        plan, ops, vec_zero, bset_slip, (FVDiffusionTerm(1.0, sn_grad="uncorrected"),)
    )
    assert sys_vec.diag_component_offset is not None
    sys_vec_pinned = pin_cells(sys_vec, mask, jnp.zeros((disc.cell_count, 2)))
    assert sys_vec_pinned.diag_component_offset is not None
    np.testing.assert_allclose(
        sys_vec_pinned.diag_component_offset[mask], 0.0, atol=1e-15
    )

    def coupling_loss(diag_val: jax.Array) -> jax.Array:
        s = eqx.tree_at(lambda x: x.diag, sys_vec, diag_val)
        c = extract_momentum_coupling(s, vec_zero + 1.0, vol)
        return jnp.sum(c.r_au) + jnp.sum(c.h_by_a * c.h_by_a)

    grad_zero = jax.grad(coupling_loss)(sys_vec.diag.at[0].set(0.0))
    assert bool(jnp.all(jnp.isfinite(grad_zero)))


@pytest.mark.parametrize(
    "sn_grad_scheme",
    [
        pytest.param("corrected", id="corrected"),
        pytest.param("limited-corrected", id="limited-corrected"),
    ],
)
def test_exact_discrete_conservation_on_60deg_tilted_skewed_mesh(
    sn_grad_scheme: FaceNormalGradientKind,
) -> None:
    shear = float(np.tan(np.radians(60.0)))
    disc, ops = _quad_mesh_with_patches(5, 5, shear=shear, distort=0.12)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    bset = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedGradientFVBoundary(0.4),
            "right": FixedValueFVBoundary(1.2),
            "bottom": ZeroGradientFVBoundary(),
            "top": RobinFVBoundary(0.5, -0.3, 0.2),
        },
    )
    rng = np.random.default_rng(99)
    n_faces = disc.face_measures.size
    # Spatially varying positive diffusivity and arbitrary non-solenoidal predicted face flux
    gamma = jnp.asarray(rng.uniform(0.5, 2.5, size=(n_faces,)), dtype=jnp.float64)
    phi_hbya = jnp.asarray(rng.uniform(-2.0, 2.0, size=(n_faces,)), dtype=jnp.float64)
    div_phi_hbya = _integrated_face_flux_divergence(ops, phi_hbya)

    # Start from a nontrivial previous pressure so non-orthogonal correction is genuinely active!
    p_prev = (
        0.8 * disc.cell_centers[:, 0]
        - 1.3 * disc.cell_centers[:, 1]
        + 0.2 * (disc.cell_centers[:, 0] ** 2)
    )
    sys_p = assemble_fv_system(
        plan,
        ops,
        p_prev,
        bset,
        (
            FVDiffusionTerm(
                gamma,
                sn_grad=sn_grad_scheme,
                limit_coeff=0.5,
                gradient_scheme="gauss-green",
                keep_face_flux_correction=True,
            ),
            FVExplicitSourceTerm(-div_phi_hbya, integrated=False),
        ),
    )
    assert sys_p.face_flux_correction is not None
    # Verify non-orthogonal correction is genuinely nonzero on the 60-degree tilted mesh
    assert float(jnp.max(jnp.abs(sys_p.face_flux_correction))) > 1e-2

    # Solve -div(gamma grad p) = -div(phi_HbyA) via sparse SPD CG
    spd_props = phx.linalg.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={"self_adjoint": "construction", "positive_definite": "construction"},
    )
    op_p = to_sparse_operator(sys_p, properties=spd_props)
    solve_result = phx.linalg.solve(
        phx.linalg.LinearSystem(op_p),
        sys_p.rhs,
        policy=phx.linalg.LinearSolvePolicy(
            phx.linalg.ConjugateGradient(),
            tolerance=phx.linalg.TolerancePolicy(
                relative=1e-13, absolute=1e-13, max_steps=400
            ),
        ),
    )
    p_sol = solve_result.value
    lin_res = float(jnp.linalg.norm(op_p.mv(p_sol) - sys_p.rhs))
    assert lin_res < 1e-11

    # Reconstruct conservative face pressure flux phi_p and verify EXACT discrete conservation
    # on BOTH interior and boundary cells: div(phi_HbyA - phi_p) == 0 to linear-solver tolerance!
    phi_p = reconstruct_pressure_face_flux(sys_p, p_sol, ops)
    div_corrected = _integrated_face_flux_divergence(ops, phi_hbya - phi_p)
    assert float(jnp.max(jnp.abs(div_corrected))) < 1e-11

    # Fault adequacy check: dropping face_flux_correction breaks discrete conservation badly!
    sys_no_corr = eqx.tree_at(lambda s: s.face_flux_correction, sys_p, None)
    phi_p_broken = reconstruct_pressure_face_flux(sys_no_corr, p_sol, ops)
    div_broken = _integrated_face_flux_divergence(ops, phi_hbya - phi_p_broken)
    assert float(jnp.max(jnp.abs(div_broken))) > 1e-2


def test_zero_face_patch_boundary_flags_and_fixed_flux_pressure_mask() -> None:
    vertices = np.asarray(
        ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), dtype=np.float64
    )
    quads = np.asarray(((0, 1, 2, 3),), dtype=np.int32)
    disc_with_empty = UnstructuredFiniteVolumePlan(
        vertices,
        quadrilaterals=quads,
        boundary_patches={
            "walls": np.asarray(((0, 1), (1, 2), (2, 3), (3, 0)), dtype=np.int32),
            "unused": np.empty((0, 2), dtype=np.int32),
        },
    ).prepare()

    # Zero-face patch with FixedValueFVBoundary must NOT poison has_fixed_value!
    bset_zero_fixed = CollocatedFVBoundarySet(
        disc_with_empty,
        {
            "walls": ZeroGradientFVBoundary(),
            "unused": FixedValueFVBoundary(1.0),
        },
    )
    assert not bset_zero_fixed.has_fixed_value
    assert not bset_zero_fixed.has_unconditional_fixed_value
    assert not bset_zero_fixed.has_implicit_normal_damping
    assert bset_zero_fixed.fixed_flux_pressure_mask.shape == (4,)
    assert bset_zero_fixed.fixed_flux_pressure_mask.dtype == jnp.bool_
    assert not bool(jnp.any(bset_zero_fixed.fixed_flux_pressure_mask))

    # Zero-face patch with SlipFVBoundary("implicit") must NOT trigger implicit damping!
    bset_zero_slip = CollocatedFVBoundarySet(
        disc_with_empty,
        {
            "walls": ZeroGradientFVBoundary(),
            "unused": SlipFVBoundary("implicit"),
        },
    )
    assert not bset_zero_slip.has_implicit_normal_damping

    # Non-empty conditional vs unconditional fixed value & implicit normal damping
    disc, _ = _quad_mesh_with_patches(2, 2)
    bset_cond = CollocatedFVBoundarySet(
        disc,
        {
            "left": InletOutletFVBoundary(1.0),
            "right": RobinFVBoundary(0.5, 2.0, 0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": SlipFVBoundary("deferred"),
        },
    )
    assert bset_cond.has_fixed_value
    assert not bset_cond.has_unconditional_fixed_value
    assert not bset_cond.has_implicit_normal_damping
    bottom_slots = bset_cond.patch_boundary_slots[bset_cond.patch_names.index("bottom")]
    expected_ffp = np.zeros((bset_cond.boundary_face_indices.shape[0],), dtype=np.bool_)
    expected_ffp[np.asarray(bottom_slots, dtype=np.int32)] = True
    np.testing.assert_array_equal(
        np.asarray(bset_cond.fixed_flux_pressure_mask), expected_ffp
    )

    bset_uncond = CollocatedFVBoundarySet(
        disc,
        {
            "left": TotalPressureFVBoundary(0.0),
            "right": ZeroGradientFVBoundary(),
            "bottom": SymmetryFVBoundary("implicit"),
            "top": ZeroGradientFVBoundary(),
        },
    )
    assert bset_uncond.has_fixed_value
    assert bset_uncond.has_unconditional_fixed_value
    assert bset_uncond.has_implicit_normal_damping

    # Fully periodic mesh with zero boundary faces produces empty (0,) mask
    periodic_disc = _two_cell_periodic_discretization()
    # Replace walls too by creating a fully periodic 2x2 quad mesh
    x_nodes = np.asarray((0.0, 0.5, 1.0), dtype=np.float64)
    y_nodes = np.asarray((0.0, 0.5, 1.0), dtype=np.float64)
    xs, ys = np.meshgrid(x_nodes, y_nodes, indexing="xy")
    p_verts = np.stack((xs.reshape((-1,)), ys.reshape((-1,))), axis=-1)
    p_quads = np.asarray(
        ((0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)), dtype=np.int32
    )
    base = UnstructuredFiniteVolumePlan(p_verts, quadrilaterals=p_quads).prepare()
    fc = np.asarray(base.face_centers, dtype=np.float64)
    bnd = np.flatnonzero(np.asarray(base.neighbor_cells) < 0)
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
    conn = base.connectivity
    assert isinstance(conn, PolygonalConnectivity)
    edges = np.asarray(conn.edges, dtype=np.int32)
    seam_plan = UnstructuredFiniteVolumePlan(
        p_verts,
        quadrilaterals=p_quads,
        boundary_patches={"__periodic_seam__": edges[np.sort(joins.reshape(-1))]},
    )
    full_periodic = UnstructuredFiniteVolumePlan._with_owner_local_joins(
        seam_plan, None, joins, translations
    ).prepare()
    bset_periodic = CollocatedFVBoundarySet(
        full_periodic,
        {name: ZeroGradientFVBoundary() for name in full_periodic.boundary_patch_names},
    )
    assert bset_periodic.fixed_flux_pressure_mask.shape == (0,)
    assert bset_periodic.fixed_flux_pressure_mask.dtype == jnp.bool_
    assert not bset_periodic.has_fixed_value
    assert not bset_periodic.has_unconditional_fixed_value
    assert not bset_periodic.has_implicit_normal_damping
    del periodic_disc


def test_evaluated_boundary_data_value_fraction_dtype_mismatch() -> None:
    ones64 = jnp.ones((3,), dtype=jnp.float64)
    zeros64 = jnp.zeros((3,), dtype=jnp.float64)
    frac32 = jnp.ones((3,), dtype=jnp.float32)
    false_mask = jnp.zeros((3,), dtype=jnp.bool_)
    with pytest.raises(TypeError, match="value_fraction"):
        EvaluatedFVBoundaryData(
            value=ones64,
            value_fraction=frac32,
            ref_value=ones64,
            ref_grad=zeros64,
            implicit_normal_damping=false_mask,
            fixes_value=false_mask,
            empty_face=false_mask,
        )


def test_custom_boundary_rank2_multispecies_and_implicit_damping_guard() -> None:
    @final
    class _CustomSpeciesBoundary(AbstractCollocatedFVBoundary):
        @property
        def may_fix_value(self) -> bool:
            return False

        def _fingerprint_payload(self) -> dict[str, object]:
            return {"kind": "custom-species"}

        def evaluate_patch(
            self,
            *,
            owner_values: jax.Array,
            unit_normals: jax.Array,
            delta_coeffs: jax.Array,
            patch_owners: jax.Array,
            patch_face_indices: jax.Array,
            patch_boundary_slots: jax.Array,
            n_faces: int,
            n_boundary: int,
            context: FVBoundaryContext | None,
        ) -> EvaluatedFVBoundaryData:
            del (
                unit_normals,
                delta_coeffs,
                patch_owners,
                patch_face_indices,
                patch_boundary_slots,
                n_faces,
                n_boundary,
                context,
            )
            n_patch = owner_values.shape[0]
            dtype = owner_values.dtype
            false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
            return EvaluatedFVBoundaryData(
                value=owner_values,
                value_fraction=jnp.zeros((n_patch,), dtype=dtype),
                ref_value=jnp.zeros_like(owner_values),
                ref_grad=jnp.zeros_like(owner_values),
                implicit_normal_damping=false_mask,
                fixes_value=false_mask,
                empty_face=false_mask,
            )

    @final
    class _CustomImplicitDampingBoundary(AbstractCollocatedFVBoundary):
        @property
        def may_fix_value(self) -> bool:
            return False

        @property
        def may_use_implicit_normal_damping(self) -> bool:
            return True

        def _fingerprint_payload(self) -> dict[str, object]:
            return {"kind": "custom-implicit-damping"}

        def evaluate_patch(
            self,
            *,
            owner_values: jax.Array,
            unit_normals: jax.Array,
            delta_coeffs: jax.Array,
            patch_owners: jax.Array,
            patch_face_indices: jax.Array,
            patch_boundary_slots: jax.Array,
            n_faces: int,
            n_boundary: int,
            context: FVBoundaryContext | None,
        ) -> EvaluatedFVBoundaryData:
            del (
                unit_normals,
                delta_coeffs,
                patch_owners,
                patch_face_indices,
                patch_boundary_slots,
                n_faces,
                n_boundary,
                context,
            )
            n_patch = owner_values.shape[0]
            dtype = owner_values.dtype
            false_mask = jnp.zeros((n_patch,), dtype=jnp.bool_)
            return EvaluatedFVBoundaryData(
                value=owner_values,
                value_fraction=jnp.zeros((n_patch,), dtype=dtype),
                ref_value=jnp.zeros_like(owner_values),
                ref_grad=jnp.zeros_like(owner_values),
                implicit_normal_damping=jnp.ones((n_patch,), dtype=jnp.bool_),
                fixes_value=false_mask,
                empty_face=false_mask,
            )

    disc, ops = _quad_mesh_with_patches(3, 2)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    species4 = jnp.ones((disc.cell_count, 4), dtype=jnp.float64)

    bset_custom = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(jnp.asarray((1.0, 2.0, 3.0, 4.0))),
            "right": _CustomSpeciesBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    assert not bset_custom.has_implicit_normal_damping
    sys_species = assemble_fv_system(
        plan,
        ops,
        species4,
        bset_custom,
        (FVDiffusionTerm(1.0, sn_grad="uncorrected"),),
    )
    assert sys_species.diag_component_offset is None
    assert sys_species.rhs.shape == (disc.cell_count, 4)

    bset_bad_damping = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(jnp.asarray((1.0, 2.0, 3.0, 4.0))),
            "right": _CustomImplicitDampingBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    assert bset_bad_damping.has_implicit_normal_damping
    with pytest.raises(ValueError, match="matching spatial dimension"):
        assemble_fv_system(
            plan,
            ops,
            species4,
            bset_bad_damping,
            (FVDiffusionTerm(1.0, sn_grad="uncorrected"),),
        )


def test_traced_relax_alpha_guards_and_zero_diag_pin_reference_cell() -> None:
    disc, ops = _quad_mesh_with_patches(2, 2)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    bset = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(1.0),
            "right": ZeroGradientFVBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    field = jnp.ones((disc.cell_count,), dtype=jnp.float64)
    sys_base = assemble_fv_system(
        plan, ops, field, bset, (FVDiffusionTerm(1.0, sn_grad="uncorrected"),)
    )

    @eqx.filter_jit
    def jit_relax_matrix(alpha: jax.Array) -> AssembledFVSystem:
        return relax_matrix(sys_base, field, alpha)

    for bad_alpha in (1.5, float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="Relaxation factor alpha"):
            jit_relax_matrix(
                jnp.asarray(bad_alpha, dtype=jnp.float64)
            ).diag.block_until_ready()

    curr = jnp.asarray((2.0, 4.0), dtype=jnp.float64)
    prev = jnp.asarray((1.0, 1.0), dtype=jnp.float64)

    @eqx.filter_jit
    def jit_relax_field(alpha: jax.Array) -> jax.Array:
        return relax_field(curr, prev, alpha)

    for bad_alpha in (float("nan"), float("inf")):
        with pytest.raises(RuntimeError, match="Relaxation factor alpha"):
            jit_relax_field(jnp.asarray(bad_alpha, dtype=jnp.float64)).block_until_ready()
    np.testing.assert_allclose(
        jit_relax_field(jnp.asarray(1.5, dtype=jnp.float64)),
        (2.5, 5.5),
        rtol=1e-14,
        atol=1e-14,
    )

    # Zero-diagonal pin_reference_cell on a single-cell pure-Neumann system
    single_disc = _single_cell_discretization()
    single_plan = PreparedFaceCSRAssemblyPlan.from_discretization(single_disc)
    single_sys = AssembledFVSystem(
        diag=jnp.zeros((1,), dtype=jnp.float64),
        upper=jnp.zeros((0,), dtype=jnp.float64),
        lower=jnp.zeros((0,), dtype=jnp.float64),
        rhs=jnp.zeros((1,), dtype=jnp.float64),
        diag_component_offset=None,
        face_flux_correction=None,
        boundary_diag=jnp.zeros((single_plan.boundary_face_count,), dtype=jnp.float64),
        boundary_rhs=jnp.zeros((single_plan.boundary_face_count,), dtype=jnp.float64),
        plan=single_plan,
    )
    pinned_single = pin_reference_cell(single_sys, 0, 2.5)
    np.testing.assert_allclose(pinned_single.diag, (1.0,), atol=1e-15)
    np.testing.assert_allclose(pinned_single.rhs, (2.5,), atol=1e-15)
    sol_single = jnp.linalg.solve(
        to_sparse_operator(pinned_single).as_dense(), pinned_single.rhs
    )
    np.testing.assert_allclose(sol_single, (2.5,), rtol=1e-14, atol=1e-14)

    # Also verify zero-diagonal pin on a multi-cell system (e.g. zero diffusivity)
    sys_zero_diff = assemble_fv_system(
        plan, ops, field, bset, (FVDiffusionTerm(0.0, sn_grad="uncorrected"),)
    )
    pinned_zero_cell = pin_reference_cell(sys_zero_diff, 0, 2.5)
    np.testing.assert_allclose(pinned_zero_cell.diag[0], 1.0, atol=1e-15)
    np.testing.assert_allclose(pinned_zero_cell.rhs[0], 2.5, atol=1e-15)

    def pin_loss(diag_val: jax.Array) -> jax.Array:
        s = eqx.tree_at(lambda x: x.diag, single_sys, diag_val)
        p = pin_reference_cell(s, 0, 2.5)
        return jnp.sum(p.diag) + jnp.sum(p.rhs)

    grad_at_zero = jax.grad(pin_loss)(jnp.zeros((1,), dtype=jnp.float64))
    assert bool(jnp.all(jnp.isfinite(grad_at_zero)))


def test_temporal_term_traced_history_depth_and_strict_bdf2_validation() -> None:
    disc, ops = _quad_mesh_with_patches(2, 2)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    bset = CollocatedFVBoundarySet(
        disc,
        {
            "left": ZeroGradientFVBoundary(),
            "right": ZeroGradientFVBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    vol = disc.cell_volumes
    phi = jnp.asarray((1.0, 2.0, 3.0, 4.0), dtype=jnp.float64)
    phi0 = jnp.asarray((0.5, 1.5, 2.5, 3.5), dtype=jnp.float64)
    phi00 = jnp.asarray((0.2, 1.1, 2.0, 2.9), dtype=jnp.float64)
    vec = jnp.stack((phi, -phi), axis=-1)
    vec0 = jnp.stack((phi0, -phi0), axis=-1)
    vec00 = jnp.stack((phi00, -phi00), axis=-1)
    dt = 0.25

    @eqx.filter_jit
    def assemble_traced(depth: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        sys_s = assemble_fv_system(
            plan,
            ops,
            phi,
            bset,
            (FVTemporalTerm("bdf2", dt, phi0, phi00, history_depth=depth),),
        )
        sys_v = assemble_fv_system(
            plan,
            ops,
            vec,
            bset,
            (FVTemporalTerm("bdf2", dt, vec0, vec00, history_depth=depth),),
        )
        return sys_s.diag, sys_s.rhs, sys_v.rhs

    d1, r1, rv1 = assemble_traced(jnp.asarray(1, dtype=jnp.int32))
    np.testing.assert_allclose(d1, vol / dt, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(r1, vol * phi0 / dt, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(rv1, (vol / dt)[:, None] * vec0, rtol=1e-14, atol=1e-14)

    d2, r2, rv2 = assemble_traced(jnp.asarray(2, dtype=jnp.int32))
    np.testing.assert_allclose(d2, 1.5 * vol / dt, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        r2, vol / dt * (2.0 * phi0 - 0.5 * phi00), rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(
        rv2, (vol / dt)[:, None] * (2.0 * vec0 - 0.5 * vec00), rtol=1e-14, atol=1e-14
    )

    with pytest.raises(RuntimeError, match="history_depth must be nonnegative"):
        assemble_traced(jnp.asarray(-1, dtype=jnp.int32))[0].block_until_ready()

    @eqx.filter_jit
    def assemble_steady_traced(depth: jax.Array) -> jax.Array:
        sys_ss = assemble_fv_system(
            plan,
            ops,
            phi,
            bset,
            (FVTemporalTerm("steady-state", history_depth=depth),),
        )
        return sys_ss.diag

    with pytest.raises(RuntimeError, match="history_depth must be nonnegative"):
        assemble_steady_traced(jnp.asarray(-1, dtype=jnp.int32)).block_until_ready()

    @eqx.filter_jit
    def assemble_missing_prev2(depth: jax.Array) -> jax.Array:
        sys_m = assemble_fv_system(
            plan,
            ops,
            phi,
            bset,
            (FVTemporalTerm("bdf2", dt, phi0, history_depth=depth),),
        )
        return sys_m.diag

    np.testing.assert_allclose(
        assemble_missing_prev2(jnp.asarray(1, dtype=jnp.int32)),
        vol / dt,
        rtol=1e-14,
        atol=1e-14,
    )
    with pytest.raises(RuntimeError, match="requires previous2"):
        assemble_missing_prev2(jnp.asarray(2, dtype=jnp.int32)).block_until_ready()

    with pytest.raises(ValueError, match="requires previous2"):
        FVTemporalTerm("bdf2", dt, phi0, history_depth=2)
    with pytest.raises(TypeError, match="history_depth"):
        FVTemporalTerm("bdf1", dt, phi0, history_depth=True)
    with pytest.raises(TypeError, match="history_depth"):
        FVTemporalTerm("bdf1", dt, phi0, history_depth=1.5)
    with pytest.raises(TypeError, match="history_depth"):
        FVTemporalTerm(
            "bdf1", dt, phi0, history_depth=jnp.asarray(2.0, dtype=jnp.float64)
        )
    with pytest.raises(ValueError, match="history_depth"):
        FVTemporalTerm(
            "bdf1", dt, phi0, history_depth=jnp.asarray((1, 2), dtype=jnp.int32)
        )


def test_build_sparse_operator_properties_zero_host_layout_rebuild(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    disc, ops = _quad_mesh_with_patches(3, 3, distort=0.08)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    rng = np.random.default_rng(7)
    diag = jnp.asarray(rng.uniform(2.0, 5.0, size=(plan.cell_count,)), dtype=jnp.float64)
    upper = jnp.asarray(
        rng.uniform(-1.0, 0.2, size=(plan.interior_face_count,)), dtype=jnp.float64
    )
    lower = upper
    ref = _reference_dense_matrix(plan, diag, upper, lower)
    x = jnp.asarray(rng.normal(size=(plan.cell_count,)), dtype=jnp.float64)

    def _forbid_host_rebuild(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("_row_gather_layouts must not be recomputed on bind.")

    monkeypatch.setattr(sparse_linear, "_row_gather_layouts", _forbid_host_rebuild)

    spd_props = phx.linalg.OperatorProperties(
        self_adjoint=True,
        positive_definite=True,
        evidence={"self_adjoint": "construction", "positive_definite": "construction"},
    )
    op_spd = plan.build_sparse_operator(diag, upper, lower, properties=spd_props)
    assert op_spd.properties == spd_props
    np.testing.assert_allclose(op_spd.mv(x), ref @ np.asarray(x), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        op_spd.transpose_mv(x), ref.T @ np.asarray(x), rtol=1e-13, atol=1e-13
    )

    op_custom = plan.build_sparse_operator(
        diag, upper, lower, properties=spd_props, operator_id="custom-fv-op"
    )
    assert op_custom.operator_id == "custom-fv-op"
    assert op_custom.properties == spd_props
    np.testing.assert_allclose(
        op_custom.mv(x), ref @ np.asarray(x), rtol=1e-13, atol=1e-13
    )

    op32 = plan.build_sparse_operator(
        diag.astype(jnp.float32),
        upper.astype(jnp.float32),
        lower.astype(jnp.float32),
        properties=spd_props,
    )
    assert op32.properties == spd_props
    np.testing.assert_allclose(
        op32.mv(x.astype(jnp.float32)),
        (ref @ np.asarray(x)).astype(np.float32),
        rtol=1e-5,
        atol=1e-5,
    )

    policy = phx.linalg.LinearSolvePolicy(
        phx.linalg.ConjugateGradient(),
        tolerance=phx.linalg.TolerancePolicy(relative=1e-11, absolute=1e-11),
    )
    prepared = phx.linalg.prepare(phx.linalg.LinearSystem(op_spd), policy)
    op_spd2 = plan.build_sparse_operator(diag * 1.5, upper, lower, properties=spd_props)
    refreshed = phx.linalg.refresh(prepared, phx.linalg.LinearSystem(op_spd2))
    res = phx.linalg.solve(refreshed, x)
    assert float(jnp.linalg.norm(op_spd2.mv(res.value) - x)) < 1e-10

    bad_props = phx.linalg.OperatorProperties(rank=plan.cell_count + 1)
    with pytest.raises(ValueError, match="rank"):
        plan.build_sparse_operator(diag, upper, lower, properties=bad_props)
    with pytest.raises(ValueError, match="operator_id"):
        plan.build_sparse_operator(diag, upper, lower, operator_id="")


def test_pin_cells_mask_dtype_and_bool_for_float_knobs() -> None:
    disc, ops = _quad_mesh_with_patches(2, 2)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    bset = CollocatedFVBoundarySet(
        disc,
        {
            "left": FixedValueFVBoundary(0.0),
            "right": FixedValueFVBoundary(1.0),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    zero_field = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    system = assemble_fv_system(
        plan, ops, zero_field, bset, (FVDiffusionTerm(1.0, sn_grad="uncorrected"),)
    )
    with pytest.raises(TypeError, match="boolean dtype"):
        pin_cells(system, jnp.zeros((disc.cell_count,), dtype=jnp.int32), 0.0)
    with pytest.raises(TypeError, match="boolean dtype"):
        pin_cells(system, jnp.ones((disc.cell_count,), dtype=jnp.float64), 0.0)

    flux = jnp.ones((disc.face_measures.size,), dtype=jnp.float64)
    with pytest.raises(TypeError, match="limiter_coeff"):
        FVConvectionTerm(flux, limiter_coeff=True)
    with pytest.raises(TypeError, match="limit_coeff"):
        FVDiffusionTerm(1.0, limit_coeff=True)
