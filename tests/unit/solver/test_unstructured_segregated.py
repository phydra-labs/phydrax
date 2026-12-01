#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Consumer-visible tests for segregated collocated unstructured CFD solvers."""

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax import config as pxconfig
from phydrax.discretization import (
    CellMesh,
    CellPolynomialReconstructionPlan,
    CollocatedFVBoundarySet,
    EmptyFVBoundary,
    FixedFluxPressureFVBoundary,
    FixedValueFVBoundary,
    FVLinearSourceTerm,
    FVTemporalTerm,
    InletOutletFVBoundary,
    PolyhedralConnectivity,
    PreparedFaceCSRAssemblyPlan,
    PreparedUnstructuredCollocatedOperators,
    SlipDampingMode,
    SlipFVBoundary,
    TotalPressureFVBoundary,
    UnstructuredFiniteVolumeDiscretization,
    UnstructuredFiniteVolumePlan,
    ZeroGradientFVBoundary,
)
from phydrax.interchange import (
    OpenFoamInteropPolicy,
    read_openfoam_polymesh,
    unstructured_fv_plan_from_openfoam,
    write_openfoam_polymesh,
)
from phydrax.linalg import (
    BiCGStab,
    FailurePolicy,
    FGMRES,
    GMRES,
    JacobiPreconditionerBuilder,
    LinearSolvePolicy,
    PairwiseAggregationHierarchyBuilder,
    PreconditioningPolicy,
    TolerancePolicy,
)
from phydrax.meshing import MeshingEntityKind, MeshingScope, MeshPatch
from phydrax.solver import (
    constrain_pressure_normal_gradient,
    UnstructuredPIMPLEPlan,
    UnstructuredScalarTransportPlan,
    UnstructuredSegregatedStatus,
    UnstructuredSegregatedStepState,
    UnstructuredSIMPLEPlan,
)


pytestmark = pytest.mark.strict_jax


# ---------------------------------------------------------------------------
# Reusable 2D / 3D unstructured mesh helpers
# ---------------------------------------------------------------------------


def _quad_channel_mesh(
    nx: int,
    ny: int,
    *,
    length: float = 2.0,
    height: float = 1.0,
) -> tuple[
    UnstructuredFiniteVolumeDiscretization,
    PreparedUnstructuredCollocatedOperators,
    PreparedFaceCSRAssemblyPlan,
]:
    x_nodes = np.linspace(0.0, length, nx + 1, dtype=np.float64)
    y_nodes = np.linspace(0.0, height, ny + 1, dtype=np.float64)
    xs, ys = np.meshgrid(x_nodes, y_nodes, indexing="xy")
    vertices = np.stack((xs.reshape((-1,)), ys.reshape((-1,))), axis=-1)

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
        "inlet": np.asarray(
            [(vid(0, j), vid(0, j + 1)) for j in range(ny)], dtype=np.int32
        ),
        "outlet": np.asarray(
            [(vid(nx, j), vid(nx, j + 1)) for j in range(ny)], dtype=np.int32
        ),
        "bottom": np.asarray(
            [(vid(i, 0), vid(i + 1, 0)) for i in range(nx)], dtype=np.int32
        ),
        "top": np.asarray(
            [(vid(i, ny), vid(i + 1, ny)) for i in range(nx)], dtype=np.int32
        ),
    }
    disc = UnstructuredFiniteVolumePlan(
        vertices, quadrilaterals=quads, boundary_patches=patches
    ).prepare()
    grad = CellPolynomialReconstructionPlan(1).prepare(disc)
    ops = PreparedUnstructuredCollocatedOperators(disc, grad)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    return disc, ops, plan


def _triangle_channel_mesh(
    nx: int,
    ny: int,
    *,
    length: float = 2.0,
    height: float = 1.0,
) -> tuple[
    UnstructuredFiniteVolumeDiscretization,
    PreparedUnstructuredCollocatedOperators,
    PreparedFaceCSRAssemblyPlan,
]:
    x_nodes = np.linspace(0.0, length, nx + 1, dtype=np.float64)
    y_nodes = np.linspace(0.0, height, ny + 1, dtype=np.float64)
    xs, ys = np.meshgrid(x_nodes, y_nodes, indexing="xy")
    vertices = np.stack((xs.reshape((-1,)), ys.reshape((-1,))), axis=-1)

    def vid(i: int, j: int) -> int:
        return j * (nx + 1) + i

    tris: list[tuple[int, int, int]] = []
    for j in range(ny):
        for i in range(nx):
            ll = vid(i, j)
            lr = vid(i + 1, j)
            ur = vid(i + 1, j + 1)
            ul = vid(i, j + 1)
            if (i + j) % 2 == 0:
                tris.append((ll, lr, ur))
                tris.append((ll, ur, ul))
            else:
                tris.append((ll, lr, ul))
                tris.append((lr, ur, ul))
    patches = {
        "inlet": np.asarray(
            [(vid(0, j), vid(0, j + 1)) for j in range(ny)], dtype=np.int32
        ),
        "outlet": np.asarray(
            [(vid(nx, j), vid(nx, j + 1)) for j in range(ny)], dtype=np.int32
        ),
        "bottom": np.asarray(
            [(vid(i, 0), vid(i + 1, 0)) for i in range(nx)], dtype=np.int32
        ),
        "top": np.asarray(
            [(vid(i, ny), vid(i + 1, ny)) for i in range(nx)], dtype=np.int32
        ),
    }
    disc = UnstructuredFiniteVolumePlan(
        vertices,
        triangles=np.asarray(tris, dtype=np.int32),
        boundary_patches=patches,
    ).prepare()
    grad = CellPolynomialReconstructionPlan(1).prepare(disc)
    ops = PreparedUnstructuredCollocatedOperators(disc, grad)
    plan = PreparedFaceCSRAssemblyPlan.from_operators(ops)
    return disc, ops, plan


def _polyhedral_hex_duct_mesh(
    nx: int,
    ny: int,
    nz: int,
    *,
    length: float = 2.0,
    height: float = 1.0,
    depth: float = 1.0,
    rotation_z_degrees: float = 0.0,
) -> tuple[CellMesh, dict[str, np.ndarray], tuple[MeshPatch, ...]]:
    """Build a 3D polyhedral hexahedral duct mesh with named boundary face sets."""
    x_nodes = np.linspace(0.0, length, nx + 1, dtype=np.float64)
    y_nodes = np.linspace(0.0, height, ny + 1, dtype=np.float64)
    z_nodes = np.linspace(0.0, depth, nz + 1, dtype=np.float64)
    xs, ys, zs = np.meshgrid(x_nodes, y_nodes, z_nodes, indexing="ij")
    coords = np.stack((xs.reshape((-1,)), ys.reshape((-1,)), zs.reshape((-1,))), axis=-1)
    if rotation_z_degrees != 0.0:
        theta = np.radians(rotation_z_degrees)
        rot = np.asarray(
            (
                (np.cos(theta), -np.sin(theta), 0.0),
                (np.sin(theta), np.cos(theta), 0.0),
                (0.0, 0.0, 1.0),
            ),
            dtype=np.float64,
        )
        coords = coords @ rot.T

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    cell_faces: list[list[np.ndarray]] = []
    patch_vertex_keys: dict[str, set[tuple[int, ...]]] = {
        "inlet": set(),
        "outlet": set(),
        "bottom": set(),
        "top": set(),
        "front": set(),
        "back": set(),
    }
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v000 = vid(i, j, k)
                v100 = vid(i + 1, j, k)
                v110 = vid(i + 1, j + 1, k)
                v010 = vid(i, j + 1, k)
                v001 = vid(i, j, k + 1)
                v101 = vid(i + 1, j, k + 1)
                v111 = vid(i + 1, j + 1, k + 1)
                v011 = vid(i, j + 1, k + 1)
                f_xm = np.asarray((v000, v001, v011, v010), dtype=np.int32)
                f_xp = np.asarray((v100, v110, v111, v101), dtype=np.int32)
                f_ym = np.asarray((v000, v100, v101, v001), dtype=np.int32)
                f_yp = np.asarray((v010, v011, v111, v110), dtype=np.int32)
                f_zm = np.asarray((v000, v010, v110, v100), dtype=np.int32)
                f_zp = np.asarray((v001, v101, v111, v011), dtype=np.int32)
                cell_faces.append([f_xm, f_xp, f_ym, f_yp, f_zm, f_zp])
                if i == 0:
                    patch_vertex_keys["inlet"].add(tuple(sorted(f_xm.tolist())))
                if i == nx - 1:
                    patch_vertex_keys["outlet"].add(tuple(sorted(f_xp.tolist())))
                if j == 0:
                    patch_vertex_keys["bottom"].add(tuple(sorted(f_ym.tolist())))
                if j == ny - 1:
                    patch_vertex_keys["top"].add(tuple(sorted(f_yp.tolist())))
                if k == 0:
                    patch_vertex_keys["front"].add(tuple(sorted(f_zm.tolist())))
                if k == nz - 1:
                    patch_vertex_keys["back"].add(tuple(sorted(f_zp.tolist())))

    mesh = CellMesh.from_polyhedra(coords, cell_faces, block_name="duct_hex")
    conn = mesh.connectivity
    assert isinstance(conn, PolyhedralConnectivity)
    f_off = np.asarray(conn.face_vertex_offsets, dtype=np.int64)
    f_val = np.asarray(conn.face_vertex_values, dtype=np.int32)
    f_gids = np.asarray(conn.face_global_ids, dtype=np.int64)
    bnd = np.asarray(conn.boundary_faces, dtype=np.bool_)

    local_rows: dict[str, list[int]] = {name: [] for name in patch_vertex_keys}
    global_ids: dict[str, list[int]] = {name: [] for name in patch_vertex_keys}
    for row in range(conn.face_count):
        if not bnd[row]:
            continue
        key = tuple(sorted(int(v) for v in f_val[int(f_off[row]) : int(f_off[row + 1])]))
        matched = [name for name, keys in patch_vertex_keys.items() if key in keys]
        assert len(matched) == 1
        local_rows[matched[0]].append(row)
        global_ids[matched[0]].append(int(f_gids[row]))

    face_set_id = mesh.entity_set(2).entity_set_id
    mesh_patches = tuple(
        MeshPatch(
            name,
            MeshingScope(
                mesh.mesh_id,
                mesh.numeric_version,
                MeshingEntityKind.MESH,
                2,
                face_set_id,
                np.asarray(global_ids[name], dtype=np.int64),
            ),
        )
        for name in patch_vertex_keys
    )
    local_groups = {
        name: np.sort(np.asarray(rows, dtype=np.int32))
        for name, rows in local_rows.items()
    }
    return mesh, local_groups, mesh_patches


# ---------------------------------------------------------------------------
# 1. Scalar Transport Plan tests
# ---------------------------------------------------------------------------


def test_scalar_transport_steady_advection_diffusion_second_order_convergence() -> None:
    """Verify 2nd-order spatial convergence of 1D/2D steady advection-diffusion."""
    u_adv = 2.0
    gamma = 0.5
    pe = u_adv / gamma  # L = 1.0 -> Pe = 4.0
    errors: list[float] = []
    for nx in (8, 16, 32):
        disc, ops, ap = _quad_channel_mesh(nx, 4, length=1.0, height=0.5)
        bcs = CollocatedFVBoundarySet(
            disc,
            {
                "inlet": FixedValueFVBoundary(0.0),
                "outlet": FixedValueFVBoundary(1.0),
                "bottom": ZeroGradientFVBoundary(),
                "top": ZeroGradientFVBoundary(),
            },
        )
        plan = UnstructuredScalarTransportPlan(
            ops,
            ap,
            bcs,
            convection_scheme="linear-upwind",
            gradient_limiter="none",
            bounded_convection=True,
        )
        area = ops.discretization.area_vectors
        phi_flux = area[:, 0] * jnp.asarray(u_adv, dtype=jnp.float64)
        field = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
        # Deferred correction converges in a few Picard sweeps.
        for _ in range(12):
            res = plan.solve(field, phi_flux, gamma)
            assert bool(res.successful)
            field = res.value
        xc = np.asarray(disc.cell_centers)[:, 0]
        exact = (np.exp(pe * xc) - 1.0) / (np.exp(pe) - 1.0)
        errors.append(float(np.max(np.abs(np.asarray(field) - exact))))
    rate_1 = np.log2(errors[0] / errors[1])
    rate_2 = np.log2(errors[1] / errors[2])
    assert rate_1 > 1.75
    assert rate_2 > 1.85


def test_scalar_transport_high_peclet_boundedness_transient_susp_and_pinning() -> None:
    """Verify high-Pe boundedness, BDF1 transient decay, SuSp reaction, and pinning."""
    disc, ops, ap = _quad_channel_mesh(20, 4, length=1.0, height=0.2)
    bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(1.0),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    plan = UnstructuredScalarTransportPlan(
        ops,
        ap,
        bcs,
        convection_scheme="linear-upwind",
        gradient_limiter="barth-jespersen",
        bounded_convection=True,
        linear_policy=LinearSolvePolicy(
            GMRES(restart=30),
            tolerance=TolerancePolicy(relative=1.0e-9, absolute=1.0e-11, max_steps=200),
            preconditioning=PreconditioningPolicy(
                JacobiPreconditionerBuilder(), side="right"
            ),
            failure=FailurePolicy("status"),
        ),
    )
    u_adv = 1.0
    gamma_small = 1.0e-3  # Pe = 1000
    phi_flux = ops.discretization.area_vectors[:, 0] * jnp.asarray(
        u_adv, dtype=jnp.float64
    )
    # Transient BDF1 step from 0 with high-Pe advection stays bounded in [0, 1].
    field = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    for _ in range(4):
        res_t = plan.solve(
            field,
            phi_flux,
            gamma_small,
            temporal=FVTemporalTerm(scheme="bdf1", dt=0.05, previous=field),
        )
        assert bool(res_t.successful)
        field = res_t.value
    vals = np.asarray(field)
    assert np.min(vals) >= -1.0e-7
    assert np.max(vals) <= 1.0 + 1.0e-7
    assert float(np.mean(vals)) > 0.1

    # SuSp linear reaction (positive damping) + pin_cells exact Dirichlet enforcement.
    pinned_mask = jnp.zeros((disc.cell_count,), dtype=jnp.bool_).at[5].set(True)
    pinned_vals = jnp.zeros((disc.cell_count,), dtype=jnp.float64).at[5].set(0.42)
    reaction = FVLinearSourceTerm(coeff=2.0, mode="sign-split")
    res_pin = plan.solve(
        field,
        phi_flux,
        0.1,
        linear_source=reaction,
        pinned_mask=pinned_mask,
        pinned_values=pinned_vals,
    )
    assert bool(res_pin.successful)
    assert np.isclose(float(res_pin.value[5]), 0.42, atol=1.0e-9)

    # Non-finite input returns fail-closed NONFINITE status without crashing.
    bad_field = field.at[0].set(jnp.nan)
    res_nan = plan.solve(bad_field, phi_flux, 0.1)
    assert not bool(res_nan.successful)
    assert int(res_nan.status) == int(UnstructuredSegregatedStatus.NONFINITE)


# ---------------------------------------------------------------------------
# 2. Steady SIMPLE tests
# ---------------------------------------------------------------------------


def test_simple_poiseuille_quads_and_triangles_exact_profile_and_conservation() -> None:
    """Verify exact parabolic Poiseuille u(y), linear p(x), and mass conservation."""
    nu = 0.1
    dp_dx = -0.8  # p(0) = 1.6, p(2) = 0.0 -> u_max = (-dp/dx) H^2 / (8 nu) = 1.0
    quad_errors: list[float] = []
    for n in (4, 8):
        disc, ops, ap = _quad_channel_mesh(n, n, length=2.0, height=1.0)
        u_bcs = CollocatedFVBoundarySet(
            disc,
            {
                "inlet": ZeroGradientFVBoundary(),
                "outlet": ZeroGradientFVBoundary(),
                "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
                "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            },
        )
        p_bcs = CollocatedFVBoundarySet(
            disc,
            {
                "inlet": FixedValueFVBoundary(-dp_dx * 2.0),
                "outlet": FixedValueFVBoundary(0.0),
                "bottom": FixedFluxPressureFVBoundary(),
                "top": FixedFluxPressureFVBoundary(),
            },
        )
        plan = UnstructuredSIMPLEPlan(
            ops,
            ap,
            u_bcs,
            p_bcs,
            maximum_iterations=350,
            momentum_tolerance=1.0e-9,
            pressure_tolerance=1.0e-9,
            continuity_tolerance=1.0e-9,
        )
        if n == 8:
            # Verify default PairwiseAggregationHierarchyBuilder(merge_levels=2) is active.
            assert plan.pressure_linear_policy.preconditioning is not None
            assert isinstance(
                plan.pressure_linear_policy.preconditioning.builder,
                PairwiseAggregationHierarchyBuilder,
            )
            assert (
                plan.pressure_linear_policy.tolerance.residual_scaling
                == "l1-mean-shifted"
            )
        u0 = jnp.zeros((disc.cell_count, 2), dtype=jnp.float64)
        p0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
        res = plan.solve(u0, p0, nu)
        assert bool(res.successful)
        assert float(res.continuity_residual) < 1.0e-9
        xc = np.asarray(disc.cell_centers)[:, 0]
        yc = np.asarray(disc.cell_centers)[:, 1]
        u_exact = 4.0 * yc * (1.0 - yc)
        p_exact = -dp_dx * (2.0 - xc)
        quad_errors.append(
            float(np.max(np.abs(np.asarray(res.velocity)[:, 0] - u_exact)))
        )
        assert float(np.max(np.abs(np.asarray(res.velocity)[:, 1]))) < 1.0e-8
        assert float(np.max(np.abs(np.asarray(res.pressure) - p_exact))) < 1.0e-7
    assert np.log2(quad_errors[0] / quad_errors[1]) > 1.95

    # Unstructured triangle channel with velocity inlet and fixed pressure outlet.
    disc_t, ops_t, ap_t = _triangle_channel_mesh(6, 6, length=2.0, height=1.0)
    inlet_idx = disc_t.boundary_patch_names.index("inlet")
    inlet_faces = np.flatnonzero(
        (np.asarray(disc_t.neighbor_cells) < 0)
        & (np.asarray(disc_t.boundary_patch_ids) == inlet_idx)
    )
    y_in = np.asarray(disc_t.face_centers)[inlet_faces, 1]
    u_in = np.stack((4.0 * y_in * (1.0 - y_in), np.zeros_like(y_in)), axis=-1)
    u_bcs_t = CollocatedFVBoundarySet(
        disc_t,
        {
            "inlet": FixedValueFVBoundary(u_in),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
        },
    )
    p_bcs_t = CollocatedFVBoundarySet(
        disc_t,
        {
            "inlet": FixedFluxPressureFVBoundary(),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    plan_t = UnstructuredSIMPLEPlan(
        ops_t,
        ap_t,
        u_bcs_t,
        p_bcs_t,
        nonorthogonal_correctors=2,
        maximum_iterations=350,
        momentum_tolerance=1.0e-8,
        pressure_tolerance=1.0e-8,
        continuity_tolerance=1.0e-8,
    )
    res_t = plan_t.solve(
        jnp.zeros((disc_t.cell_count, 2), dtype=jnp.float64),
        jnp.zeros((disc_t.cell_count,), dtype=jnp.float64),
        nu,
    )
    assert bool(res_t.successful)
    assert float(res_t.continuity_residual) < 1.0e-8
    yc_t = np.asarray(disc_t.cell_centers)[:, 1]
    u_exact_t = 4.0 * yc_t * (1.0 - yc_t)
    assert float(np.mean(np.abs(np.asarray(res_t.velocity)[:, 0] - u_exact_t))) < 0.05


def test_simple_lid_driven_cavity_pure_neumann_auto_reference_pin() -> None:
    """Verify 2D lid-driven cavity with automatic reference-cell gauge pinning."""
    disc, ops, ap = _quad_channel_mesh(8, 8, length=1.0, height=1.0)
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "outlet": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.asarray((1.0, 0.0), dtype=np.float64)),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedFluxPressureFVBoundary(),
            "outlet": FixedFluxPressureFVBoundary(),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    plan = UnstructuredSIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        reference_cell=None,
        reference_pressure=1.25,
        maximum_iterations=350,
        momentum_tolerance=1.0e-8,
        pressure_tolerance=1.0e-8,
        continuity_tolerance=1.0e-8,
    )
    assert plan.reference_cell == 0
    res = plan.solve(
        jnp.zeros((disc.cell_count, 2), dtype=jnp.float64),
        jnp.zeros((disc.cell_count,), dtype=jnp.float64),
        0.1,  # Re = 10
    )
    assert bool(res.successful)
    assert float(res.continuity_residual) < 1.0e-8
    assert np.isclose(float(res.pressure[0]), 1.25, atol=1.0e-5)
    yc = np.asarray(disc.cell_centers)[:, 1]
    ux = np.asarray(res.velocity)[:, 0]
    assert float(np.mean(ux[yc > 0.75])) > 0.1
    assert float(np.mean(ux[yc < 0.35])) < -0.02


@pytest.mark.parametrize("slip_mode", ["implicit", "deferred"])
def test_simple_3d_polyhedral_duct_rotated_slip_inlet_outlet_total_pressure(
    slip_mode: SlipDampingMode,
) -> None:
    """Verify 3D polyhedral duct rotated 45 deg with oblique slip, InletOutlet, TotalPressure."""
    mesh, groups, _ = _polyhedral_hex_duct_mesh(
        4, 3, 2, length=2.0, height=1.0, depth=1.0, rotation_z_degrees=45.0
    )
    disc = UnstructuredFiniteVolumePlan.from_cell_mesh(
        mesh, boundary_face_groups=groups
    ).prepare()
    grad = CellPolynomialReconstructionPlan(1).prepare(disc)
    ops = PreparedUnstructuredCollocatedOperators(disc, grad)
    ap = PreparedFaceCSRAssemblyPlan.from_operators(ops)

    # Bottom wall is no-slip; top/front/back are 45-degree rotated oblique slip walls.
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": ZeroGradientFVBoundary(),
            "outlet": InletOutletFVBoundary(np.zeros((3,), dtype=np.float64)),
            "bottom": FixedValueFVBoundary(np.zeros((3,), dtype=np.float64)),
            "top": SlipFVBoundary(mode=slip_mode),
            "front": SlipFVBoundary(mode=slip_mode),
            "back": SlipFVBoundary(mode=slip_mode),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": TotalPressureFVBoundary(1.0, density=1.0),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
            "front": FixedFluxPressureFVBoundary(),
            "back": FixedFluxPressureFVBoundary(),
        },
    )
    plan = UnstructuredSIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        maximum_iterations=300,
        momentum_tolerance=1.0e-7,
        pressure_tolerance=1.0e-7,
        continuity_tolerance=1.0e-7,
    )
    res = plan.solve(
        jnp.zeros((disc.cell_count, 3), dtype=jnp.float64),
        jnp.zeros((disc.cell_count,), dtype=jnp.float64),
        0.2,
    )
    assert bool(res.successful)
    assert float(res.continuity_residual) < 1.0e-7

    # Flow aligns along the 45-degree duct axis (+x + y)/sqrt(2).
    # Verify exact zero penetration through the 45-degree rotated oblique slip walls,
    # Bernoulli entrance pressure drop from TotalPressureFVBoundary, and decay of
    # entrance cross-flow toward the outlet.
    axis = np.asarray((np.cos(np.pi / 4.0), np.sin(np.pi / 4.0), 0.0), dtype=np.float64)
    normal_xy = np.asarray(
        (-np.sin(np.pi / 4.0), np.cos(np.pi / 4.0), 0.0), dtype=np.float64
    )
    vel = np.asarray(res.velocity)
    phi_arr = np.asarray(res.face_flux)
    u_along = vel @ axis
    u_cross = vel @ normal_xy
    assert float(np.mean(u_along)) > 0.1
    assert float(np.max(np.abs(vel[:, 2]))) < 1.0e-7
    patch_ids = np.asarray(disc.boundary_patch_ids)
    bnd_mask = np.asarray(disc.neighbor_cells) < 0
    for slip_name in ("top", "front", "back"):
        pid = disc.boundary_patch_names.index(slip_name)
        slip_faces = np.flatnonzero(bnd_mask & (patch_ids == pid))
        assert float(np.max(np.abs(phi_arr[slip_faces]))) < 1.0e-9
    # Near the outlet (last axial station), cross-duct velocity is < 1% of peak axial flow.
    along_coord = np.asarray(disc.cell_centers) @ axis
    outlet_cells = along_coord > 1.5
    assert float(np.max(np.abs(u_cross[outlet_cells]))) < 1.0e-2 * float(np.max(u_along))


def test_simple_viscosity_forms_and_fail_closed_statuses() -> None:
    """Verify scalar/cell/face viscosity equivalence and fail-closed statuses."""
    disc, ops, ap = _quad_channel_mesh(4, 4, length=2.0, height=1.0)
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": ZeroGradientFVBoundary(),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(1.6),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    plan = UnstructuredSIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        maximum_iterations=250,
        momentum_tolerance=1.0e-8,
        pressure_tolerance=1.0e-8,
        continuity_tolerance=1.0e-8,
    )
    u0 = jnp.zeros((disc.cell_count, 2), dtype=jnp.float64)
    p0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    r_scalar = plan.solve(u0, p0, 0.1)
    r_cell = plan.solve(u0, p0, jnp.full((disc.cell_count,), 0.1, dtype=jnp.float64))
    r_face = plan.solve(
        u0, p0, jnp.full((disc.face_measures.size,), 0.1, dtype=jnp.float64)
    )
    assert bool(r_scalar.successful)
    assert np.allclose(
        np.asarray(r_scalar.velocity), np.asarray(r_cell.velocity), atol=1e-9
    )
    assert np.allclose(
        np.asarray(r_scalar.velocity), np.asarray(r_face.velocity), atol=1e-9
    )

    # Tight maximum_iterations=1 returns MAXIMUM_ITERATIONS_REACHED.
    tight_plan = UnstructuredSIMPLEPlan(
        ops, ap, u_bcs, p_bcs, maximum_iterations=1, momentum_tolerance=1.0e-12
    )
    r_max = tight_plan.solve(u0, p0, 0.1)
    assert not bool(r_max.successful)
    assert int(r_max.status) == int(
        UnstructuredSegregatedStatus.MAXIMUM_ITERATIONS_REACHED
    )
    assert int(r_max.iterations) == 1

    # Non-finite input returns NONFINITE both eagerly and under jax.jit.
    bad_u0 = u0.at[0, 0].set(jnp.nan)
    r_nan = plan.solve(bad_u0, p0, 0.1)
    assert not bool(r_nan.successful)
    assert int(r_nan.status) == int(UnstructuredSegregatedStatus.NONFINITE)
    r_nan_jit = jax.jit(lambda u: plan.solve(u, p0, 0.1).status)(bad_u0)
    assert int(r_nan_jit) == int(UnstructuredSegregatedStatus.NONFINITE)


def test_constrain_pressure_normal_gradient_contract() -> None:
    """Verify exact prescribed snGrad(p), empty-face zeroing, and AD-safe denominators."""
    disc, ops, ap = _quad_channel_mesh(3, 3, length=1.0, height=1.0)
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(np.asarray((1.0, 0.0), dtype=np.float64)),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": EmptyFVBoundary(),
            "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
        },
    )
    u = jnp.ones((disc.cell_count, 2), dtype=jnp.float64)
    u_bdata = u_bcs.evaluate(u, ops)
    phi_hbya = jnp.full((disc.face_measures.size,), 0.5, dtype=jnp.float64)
    r_au_f = jnp.full((disc.face_measures.size,), 2.0, dtype=jnp.float64)
    sn = constrain_pressure_normal_gradient(ops, u_bdata, phi_hbya, r_au_f)
    bnd_idx = np.asarray(ap.boundary_face_indices)
    area_b = np.asarray(disc.area_vectors)[bnd_idx]
    mag_b = np.asarray(disc.face_measures)[bnd_idx]
    target = np.sum(area_b * np.asarray(u_bdata.value), axis=-1)
    expected = np.where(
        np.asarray(u_bdata.empty_face), 0.0, (0.5 - target) / (2.0 * mag_b)
    )
    assert np.allclose(np.asarray(sn), expected, atol=1.0e-12)

    # Zero r_au denominator stays finite under jax.grad.
    def loss(r_val: Array) -> Array:
        return jnp.sum(constrain_pressure_normal_gradient(ops, u_bdata, phi_hbya, r_val))

    g = jax.grad(loss)(jnp.zeros_like(r_au_f))
    assert bool(jnp.all(jnp.isfinite(g)))


# ---------------------------------------------------------------------------
# 3. Transient PISO / PIMPLE tests
# ---------------------------------------------------------------------------


def test_pimple_bdf1_and_bdf2_temporal_convergence_orders() -> None:
    """Verify BDF1 (~1st order) and BDF2 (~2nd order) on transient body-forced channel."""
    disc, ops, ap = _quad_channel_mesh(4, 8, length=1.0, height=1.0)
    nu = 0.25
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": ZeroGradientFVBoundary(),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(0.0),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    yc = np.asarray(disc.cell_centers)[:, 1]
    u_init = jnp.asarray(
        np.stack((np.sin(np.pi * yc), np.zeros_like(yc)), axis=-1), dtype=jnp.float64
    )
    p_init = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    state0 = UnstructuredSegregatedStepState.initialize(ops, u_init, p_init, u_bcs)
    t_end = 0.2

    # Reference solution with tiny dt (BDF2, PIMPLE outer_correctors=2).
    ref_plan = UnstructuredPIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        outer_correctors=2,
        pressure_correctors=2,
        temporal_scheme="bdf2",
    )
    ref_res = ref_plan.integrate(state0, t_end / 64.0, 64, nu, checkpointing="none")
    assert bool(ref_res.successful)
    u_ref = np.asarray(ref_res.state.velocity)[:, 0]

    for scheme, outer_c, min_order in (("bdf1", 1, 0.85), ("bdf2", 3, 1.75)):
        plan = UnstructuredPIMPLEPlan(
            ops,
            ap,
            u_bcs,
            p_bcs,
            outer_correctors=outer_c,
            pressure_correctors=2,
            temporal_scheme=scheme,
        )
        errs: list[float] = []
        for n_steps in (4, 8, 16):
            res = plan.integrate(
                state0, t_end / float(n_steps), n_steps, nu, checkpointing="none"
            )
            assert bool(res.successful)
            assert float(res.continuity_residual) < 1.0e-8
            errs.append(
                float(np.max(np.abs(np.asarray(res.state.velocity)[:, 0] - u_ref)))
            )
        order = float(np.log2(errs[1] / errs[2]))
        assert order > min_order


def test_pimple_ddt_flux_correction_small_dt_suppresses_checkerboard() -> None:
    """Verify use_ddt_flux_correction=True suppresses small-dt pressure oscillations."""
    disc, ops, ap = _quad_channel_mesh(8, 4, length=2.0, height=1.0)
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": ZeroGradientFVBoundary(),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(1.6),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    # Start from a steady Poiseuille state with a small odd-even pressure perturbation.
    xc = np.asarray(disc.cell_centers)[:, 0]
    yc = np.asarray(disc.cell_centers)[:, 1]
    u_steady = jnp.asarray(
        np.stack((4.0 * yc * (1.0 - yc), np.zeros_like(yc)), axis=-1), dtype=jnp.float64
    )
    p_linear = jnp.asarray(0.8 * (2.0 - xc), dtype=jnp.float64)
    checker = jnp.asarray(
        0.05 * (((np.arange(disc.cell_count) % 2) * 2) - 1), dtype=jnp.float64
    )
    state0 = UnstructuredSegregatedStepState.initialize(
        ops, u_steady, p_linear + checker, u_bcs
    )
    dt_small = 1.0e-3

    plan_with = UnstructuredPIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        outer_correctors=1,
        pressure_correctors=2,
        use_ddt_flux_correction=True,
    )
    plan_without = UnstructuredPIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        outer_correctors=1,
        pressure_correctors=2,
        use_ddt_flux_correction=False,
    )
    res_with = plan_with.integrate(state0, dt_small, 3, 0.1, checkpointing="none")
    res_without = plan_without.integrate(state0, dt_small, 3, 0.1, checkpointing="none")
    assert bool(res_with.successful)
    assert bool(res_without.successful)

    # Compare pressure smoothness / error relative to exact linear pressure.
    err_with = float(
        np.linalg.norm(np.asarray(res_with.state.pressure) - np.asarray(p_linear))
    )
    err_without = float(
        np.linalg.norm(np.asarray(res_without.state.pressure) - np.asarray(p_linear))
    )
    assert np.isfinite(err_with)
    assert err_with <= err_without + 1.0e-6
    assert float(res_with.continuity_residual) < 1.0e-8


def test_pimple_rollback_on_linear_failure_courant_and_checkpointed_grad() -> None:
    """Verify state rollback on inner failure, Courant reporting, and AD through integrate."""
    disc, ops, ap = _quad_channel_mesh(4, 4, length=2.0, height=1.0)
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": ZeroGradientFVBoundary(),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(1.0),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    u0 = jnp.zeros((disc.cell_count, 2), dtype=jnp.float64)
    p0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    state0 = UnstructuredSegregatedStepState.initialize(ops, u0, p0, u_bcs)

    # Force immediate pressure linear failure via impossible tolerance with max_steps=1
    # on unpreconditioned FGMRES (residual cannot reach 1e-16 in 1 step).
    impossible_p_policy = LinearSolvePolicy(
        FGMRES(restart=1),
        tolerance=TolerancePolicy(relative=1.0e-15, absolute=1.0e-15, max_steps=1),
        failure=FailurePolicy("status"),
    )
    fail_plan = UnstructuredPIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        outer_correctors=1,
        pressure_correctors=1,
        pressure_linear_policy=impossible_p_policy,
        final_pressure_linear_policy=impossible_p_policy,
    )
    fail_res = fail_plan.step(state0, 0.05, 0.1)
    assert not bool(fail_res.successful)
    assert int(fail_res.status) == int(
        UnstructuredSegregatedStatus.PRESSURE_LINEAR_FAILED
    )
    # State must roll back completely untouched.
    assert np.array_equal(
        np.asarray(fail_res.state.velocity), np.asarray(state0.velocity)
    )
    assert np.array_equal(
        np.asarray(fail_res.state.pressure), np.asarray(state0.pressure)
    )
    assert np.array_equal(
        np.asarray(fail_res.state.face_flux), np.asarray(state0.face_flux)
    )
    assert int(fail_res.state.accepted_steps) == 0
    assert int(fail_res.state.history_depth) == 1
    assert float(fail_res.state.time) == 0.0

    # Successful checkpointed rollout ("step" and "block") + Courant numbers + jax.grad.
    ok_plan = UnstructuredPIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        outer_correctors=2,
        pressure_correctors=2,
        temporal_scheme="bdf2",
    )
    body_f = np.asarray((0.5, 0.0), dtype=np.float64)
    res_step = ok_plan.integrate(
        state0, 0.05, 4, 0.2, body_force=body_f, checkpointing="step"
    )
    res_block = ok_plan.integrate(
        state0, 0.05, 4, 0.2, body_force=body_f, checkpointing="block", block_size=2
    )
    assert bool(res_step.successful)
    assert int(res_step.state.accepted_steps) == 4
    assert int(res_step.state.history_depth) == 2
    assert np.isclose(float(res_step.state.time), 0.2, atol=1.0e-12)
    assert float(res_step.max_courant) >= float(res_step.mean_courant) > 0.0
    assert np.allclose(
        np.asarray(res_step.state.velocity),
        np.asarray(res_block.state.velocity),
        atol=1.0e-12,
    )

    ad_plan = UnstructuredPIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        outer_correctors=2,
        pressure_correctors=2,
        temporal_scheme="bdf2",
        gradient_limiter="venkatakrishnan",
        momentum_linear_policy=LinearSolvePolicy(
            BiCGStab(),
            tolerance=TolerancePolicy(relative=1.0e-10, absolute=1.0e-12, max_steps=200),
            preconditioning=PreconditioningPolicy(
                JacobiPreconditionerBuilder(), side="right"
            ),
            failure=FailurePolicy("status"),
        ),
        pressure_linear_policy=LinearSolvePolicy(
            FGMRES(restart=30),
            tolerance=TolerancePolicy(relative=1.0e-10, absolute=1.0e-12, max_steps=200),
            preconditioning=PreconditioningPolicy(
                JacobiPreconditionerBuilder(), side="right"
            ),
            failure=FailurePolicy("status"),
        ),
    )

    def rollout_ke(force_x: Array) -> Array:
        force = jnp.stack((force_x, jnp.asarray(0.0, dtype=jnp.float64)))
        out = ad_plan.integrate(
            state0, 0.05, 3, 0.2, body_force=force, checkpointing="step"
        )
        return 0.5 * jnp.mean(jnp.sum(out.state.velocity**2, axis=-1))

    fx = jnp.asarray(0.5, dtype=jnp.float64)
    g_ad = float(jax.grad(rollout_ke)(fx))
    eps = 1.0e-5
    g_fd = (float(rollout_ke(fx + eps)) - float(rollout_ke(fx - eps))) / (2.0 * eps)
    assert np.isfinite(g_ad)
    assert abs(g_ad - g_fd) / max(abs(g_fd), 1.0e-12) < 1.0e-5


# ---------------------------------------------------------------------------
# 4. Discrete Implicit Adjoint tests (`UnstructuredSIMPLEPlan.solve_differentiable`)
# ---------------------------------------------------------------------------


def test_simple_discrete_implicit_adjoint_grad_and_jvp_against_fd() -> None:
    """Verify exact jax.grad & jax.jvp of solve_differentiable wrt nu, darcy_drag, body_force."""
    disc, ops, ap = _quad_channel_mesh(6, 5, length=2.0, height=1.0)
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": ZeroGradientFVBoundary(),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(1.2),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    plan = UnstructuredSIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        gradient_limiter="venkatakrishnan",
        maximum_iterations=400,
        momentum_tolerance=1.0e-10,
        pressure_tolerance=1.0e-10,
        continuity_tolerance=1.0e-10,
    )
    u0 = jnp.zeros((disc.cell_count, 2), dtype=jnp.float64)
    p0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    xc = np.asarray(disc.cell_centers)[:, 0]
    drag0 = jnp.asarray(0.5 + 0.3 * xc, dtype=jnp.float64)
    force0 = jnp.asarray((0.4, 0.0), dtype=jnp.float64)
    nu0 = jnp.asarray(0.15, dtype=jnp.float64)

    def objective(nu_val: Array, drag_val: Array, force_val: Array) -> Array:
        res, obj = plan.solve_differentiable(
            u0,
            p0,
            nu_val,
            body_force=force_val,
            darcy_drag=drag_val,
            observable=lambda u, p, phi: (
                jnp.mean(p)
                + 0.5 * jnp.mean(jnp.sum(u * u, axis=-1))
                + 0.2 * jnp.mean(phi * phi)
            ),
        )
        assert res.velocity.shape == u0.shape
        return obj

    g_nu, g_drag, g_force = jax.grad(objective, argnums=(0, 1, 2))(nu0, drag0, force0)
    assert bool(jnp.isfinite(g_nu))
    assert bool(jnp.all(jnp.isfinite(g_drag)))
    assert bool(jnp.all(jnp.isfinite(g_force)))

    eps = 1.0e-6
    # 1. Viscosity scalar gradient
    fd_nu = (
        float(objective(nu0 + eps, drag0, force0))
        - float(objective(nu0 - eps, drag0, force0))
    ) / (2.0 * eps)
    assert abs(float(g_nu) - fd_nu) / max(abs(fd_nu), 1.0e-12) < 1.0e-5

    # 2. Spatially varying Darcy drag directional derivative & per-cell gradient
    direction = jnp.asarray(np.cos(np.pi * xc), dtype=jnp.float64)
    fd_drag_dir = (
        float(objective(nu0, drag0 + eps * direction, force0))
        - float(objective(nu0, drag0 - eps * direction, force0))
    ) / (2.0 * eps)
    ad_drag_dir = float(jnp.sum(g_drag * direction))
    assert abs(ad_drag_dir - fd_drag_dir) / max(abs(fd_drag_dir), 1.0e-12) < 1.0e-5

    # 3. Forward-mode JVP check wrt (nu, drag, force)
    t_nu = jnp.asarray(0.7, dtype=jnp.float64)
    t_drag = 0.5 * direction
    t_force = jnp.asarray((0.3, -0.2), dtype=jnp.float64)
    _, jvp_val = jax.jvp(objective, (nu0, drag0, force0), (t_nu, t_drag, t_force))
    vjp_dot = float(g_nu * t_nu + jnp.sum(g_drag * t_drag) + jnp.sum(g_force * t_force))
    assert abs(float(jvp_val) - vjp_dot) / max(abs(vjp_dot), 1.0e-12) < 1.0e-7

    # 4. Body force gradient
    fd_fx = (
        float(objective(nu0, drag0, force0 + jnp.asarray((eps, 0.0), dtype=jnp.float64)))
        - float(
            objective(nu0, drag0, force0 - jnp.asarray((eps, 0.0), dtype=jnp.float64))
        )
    ) / (2.0 * eps)
    assert abs(float(g_force[0]) - fd_fx) / max(abs(fd_fx), 1.0e-12) < 1.0e-5


def test_simple_implicit_adjoint_default_cavity_observable_none() -> None:
    """Verify solve_differentiable(observable=None) on pure-Neumann 2D lid-driven cavity."""
    disc, ops, ap = _quad_channel_mesh(5, 5, length=1.0, height=1.0)
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "outlet": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.asarray((1.0, 0.0), dtype=np.float64)),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedFluxPressureFVBoundary(),
            "outlet": FixedFluxPressureFVBoundary(),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    plan = UnstructuredSIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        gradient_limiter="venkatakrishnan",
        maximum_iterations=400,
        momentum_tolerance=1.0e-10,
        pressure_tolerance=1.0e-10,
        continuity_tolerance=1.0e-10,
    )
    u0 = jnp.zeros((disc.cell_count, 2), dtype=jnp.float64)
    p0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    nu0 = jnp.asarray(0.1, dtype=jnp.float64)

    def cavity_ke(nu_val: Array) -> Array:
        res, (u, p, phi) = plan.solve_differentiable(u0, p0, nu_val)
        assert res.velocity.shape == u0.shape
        return (
            0.5 * jnp.mean(jnp.sum(u * u, axis=-1))
            + 0.1 * jnp.mean(p * p)
            + 0.05 * jnp.mean(phi * phi)
        )

    g_ad = float(jax.grad(cavity_ke)(nu0))
    eps = 1.0e-6
    g_fd = (float(cavity_ke(nu0 + eps)) - float(cavity_ke(nu0 - eps))) / (2.0 * eps)
    assert np.isfinite(g_ad)
    assert abs(g_ad - g_fd) / max(abs(g_fd), 1.0e-12) < 1.0e-5


# ---------------------------------------------------------------------------
# 5. End-to-End OpenFOAM -> Phydrax Segregated CFD + MG + Adjoint Integration
# ---------------------------------------------------------------------------


def test_openfoam_polymesh_end_to_end_simple_mg_and_adjoint(tmp_path: Path) -> None:
    """Write 3D OpenFOAM polyMesh -> import -> bridge -> SIMPLE(MG) -> implicit adjoint."""
    mesh, _, patches = _polyhedral_hex_duct_mesh(
        4, 3, 2, length=2.0, height=1.0, depth=1.0
    )
    policy = OpenFoamInteropPolicy()
    case_dir = tmp_path / "openfoam_duct_polymesh"
    write_openfoam_polymesh(
        case_dir,
        mesh,
        policy,
        patches=patches,
        patch_types={
            "inlet": "patch",
            "outlet": "patch",
            "bottom": "wall",
            "top": "wall",
            "front": "symmetry",
            "back": "symmetry",
        },
        file_format="ascii",
    )
    imported = read_openfoam_polymesh(case_dir, policy, trusted_root=tmp_path)
    bridge = unstructured_fv_plan_from_openfoam(
        imported, field_name="velocity", component_names=("ux", "uy", "uz")
    )
    disc = bridge.plan.prepare()
    grad = CellPolynomialReconstructionPlan(1).prepare(disc)
    ops = PreparedUnstructuredCollocatedOperators(disc, grad)
    ap = PreparedFaceCSRAssemblyPlan.from_operators(ops)

    # 24 cells > 8 -> default PairwiseAggregationHierarchyBuilder(merge_levels=2) is active.
    assert disc.cell_count == 24
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": ZeroGradientFVBoundary(),
            "outlet": InletOutletFVBoundary(np.zeros((3,), dtype=np.float64)),
            "bottom": FixedValueFVBoundary(np.zeros((3,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.zeros((3,), dtype=np.float64)),
            "front": SlipFVBoundary(mode="implicit"),
            "back": SlipFVBoundary(mode="implicit"),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(1.6),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
            "front": FixedFluxPressureFVBoundary(),
            "back": FixedFluxPressureFVBoundary(),
        },
    )
    plan = UnstructuredSIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        gradient_limiter="venkatakrishnan",
        maximum_iterations=350,
        momentum_tolerance=1.0e-10,
        pressure_tolerance=1.0e-10,
        continuity_tolerance=1.0e-10,
    )
    assert plan.pressure_linear_policy.preconditioning is not None
    assert isinstance(
        plan.pressure_linear_policy.preconditioning.builder,
        PairwiseAggregationHierarchyBuilder,
    )
    assert plan.pressure_linear_policy.tolerance.residual_scaling == "l1-mean-shifted"

    u0 = jnp.zeros((disc.cell_count, 3), dtype=jnp.float64)
    p0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    nu = jnp.asarray(0.15, dtype=jnp.float64)

    res = plan.solve(u0, p0, nu)
    assert bool(res.successful)
    assert float(res.continuity_residual) < 1.0e-9
    yc = np.asarray(disc.cell_centers)[:, 1]
    xc = np.asarray(disc.cell_centers)[:, 0]
    p_exact = 0.8 * (2.0 - xc)
    assert float(np.max(np.abs(np.asarray(res.pressure) - p_exact))) < 1.0e-6
    assert float(np.max(np.abs(np.asarray(res.velocity)[:, 1]))) < 1.0e-7
    assert float(np.max(np.abs(np.asarray(res.velocity)[:, 2]))) < 1.0e-7
    assert float(np.mean(np.asarray(res.velocity)[:, 0][np.abs(yc - 0.5) < 0.25])) > 0.3

    # Verify exact implicit adjoint gradient through the OpenFOAM-imported 3D mesh!
    def dissipation_obj(nu_val: Array) -> Array:
        _, val = plan.solve_differentiable(
            u0,
            p0,
            nu_val,
            observable=lambda u, p, phi: (
                0.5 * jnp.mean(jnp.sum(u * u, axis=-1)) + 0.1 * jnp.mean(p)
            ),
        )
        return val

    g_ad = float(jax.grad(dissipation_obj)(nu))
    eps = 1.0e-6
    g_fd = (float(dissipation_obj(nu + eps)) - float(dissipation_obj(nu - eps))) / (
        2.0 * eps
    )
    assert np.isfinite(g_ad)
    assert abs(g_ad - g_fd) / max(abs(g_fd), 1.0e-12) < 1.0e-5


def test_segregated_constructor_validation() -> None:
    """Verify invalid selectors, bounds, and mismatched discretizations fail closed."""
    disc1, ops1, ap1 = _quad_channel_mesh(2, 2, length=1.0, height=1.0)
    disc2, _, _ = _quad_channel_mesh(3, 2, length=1.0, height=1.0)
    bcs1 = CollocatedFVBoundarySet(
        disc1,
        {
            "inlet": FixedValueFVBoundary(0.0),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    bcs2 = CollocatedFVBoundarySet(
        disc2,
        {
            "inlet": FixedValueFVBoundary(0.0),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    with pytest.raises(ValueError, match="different discretization"):
        UnstructuredScalarTransportPlan(ops1, ap1, bcs2)
    with pytest.raises(ValueError, match="relaxation"):
        UnstructuredScalarTransportPlan(ops1, ap1, bcs1, relaxation=0.0)
    with pytest.raises(ValueError, match="velocity_relaxation"):
        UnstructuredSIMPLEPlan(ops1, ap1, bcs1, bcs1, velocity_relaxation=1.5)
    with pytest.raises(ValueError, match="temporal_scheme"):
        UnstructuredPIMPLEPlan(
            ops1,
            ap1,
            bcs1,
            bcs1,
            temporal_scheme="rk4",  # ty: ignore[invalid-argument-type]
        )
    # Tight 1-step linear policies fail closed with MOMENTUM_LINEAR_FAILED /
    # PRESSURE_LINEAR_FAILED in SIMPLE.
    disc4, ops4, ap4 = _quad_channel_mesh(4, 4, length=2.0, height=1.0)
    u_bcs4 = CollocatedFVBoundarySet(
        disc4,
        {
            "inlet": FixedValueFVBoundary(np.asarray((1.0, 0.0), dtype=np.float64)),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
        },
    )
    p_bcs4 = CollocatedFVBoundarySet(
        disc4,
        {
            "inlet": FixedFluxPressureFVBoundary(),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    bad_mom_policy = LinearSolvePolicy(
        GMRES(restart=1),
        tolerance=TolerancePolicy(relative=1.0e-15, absolute=1.0e-15, max_steps=1),
        failure=FailurePolicy("status"),
    )
    plan_bad_mom = UnstructuredSIMPLEPlan(
        ops4, ap4, u_bcs4, p_bcs4, momentum_linear_policy=bad_mom_policy
    )
    assert plan_bad_mom.momentum_linear_policy is bad_mom_policy
    u0_4 = jnp.zeros((disc4.cell_count, 2), dtype=jnp.float64)
    p0_4 = jnp.zeros((disc4.cell_count,), dtype=jnp.float64)
    res_bad_mom = plan_bad_mom.solve(u0_4, p0_4, 0.1)
    assert not bool(res_bad_mom.successful)
    assert int(res_bad_mom.status) == int(
        UnstructuredSegregatedStatus.MOMENTUM_LINEAR_FAILED
    )

    bad_pres_policy = LinearSolvePolicy(
        FGMRES(restart=1),
        tolerance=TolerancePolicy(relative=1.0e-15, absolute=1.0e-15, max_steps=1),
        failure=FailurePolicy("status"),
    )
    plan_bad_pres = UnstructuredSIMPLEPlan(
        ops4, ap4, u_bcs4, p_bcs4, pressure_linear_policy=bad_pres_policy
    )
    res_bad_pres = plan_bad_pres.solve(u0_4, p0_4, 0.1)
    assert not bool(res_bad_pres.successful)
    assert int(res_bad_pres.status) == int(
        UnstructuredSegregatedStatus.PRESSURE_LINEAR_FAILED
    )


# ---------------------------------------------------------------------------
# 6. Targeted Audit Regression Tests (C-1 through C-21)
# ---------------------------------------------------------------------------


def test_scalar_transport_pin_cells_under_relaxation_and_validation() -> None:
    """Verify pin_cells holds exact values under relaxation<1, plus validation rules."""
    disc, ops, ap = _quad_channel_mesh(6, 4, length=1.0, height=0.5)
    bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(1.0),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": ZeroGradientFVBoundary(),
            "top": ZeroGradientFVBoundary(),
        },
    )
    plan = UnstructuredScalarTransportPlan(ops, ap, bcs, relaxation=0.5)
    field0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    phi_flux = ops.discretization.area_vectors[:, 0]
    pinned_mask = jnp.zeros((disc.cell_count,), dtype=jnp.bool_).at[5].set(True)
    pinned_vals = jnp.zeros((disc.cell_count,), dtype=jnp.float64).at[5].set(0.42)
    res = plan.solve(
        field0,
        phi_flux,
        0.1,
        pinned_mask=pinned_mask,
        pinned_values=pinned_vals,
        relaxation=0.5,
    )
    assert bool(res.successful)
    assert np.isclose(float(res.value[5]), 0.42, atol=1.0e-10)

    # Eager invalid relaxation / negative diffusivity / zero-component fields raise ValueError.
    with pytest.raises(ValueError, match="relaxation"):
        plan.solve(field0, phi_flux, 0.1, relaxation=1.5)
    with pytest.raises(ValueError, match="relaxation"):
        plan.solve(field0, phi_flux, 0.1, relaxation=0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        plan.solve(field0, phi_flux, -1.0e-4)
    with pytest.raises(ValueError, match=">= 1 component"):
        plan.solve(jnp.zeros((disc.cell_count, 0), dtype=jnp.float64), phi_flux, 0.1)

    # Traced invalid relaxation and traced negative diffusivity return STEP_REJECTED.
    solve_jit = jax.jit(
        lambda diff, alpha: plan.solve(field0, phi_flux, diff, relaxation=alpha)
    )
    for bad_alpha in (0.0, 1.5):
        r_bad = solve_jit(
            jnp.asarray(0.1, dtype=jnp.float64),
            jnp.asarray(bad_alpha, dtype=jnp.float64),
        )
        assert not bool(r_bad.successful)
        assert int(r_bad.status) == int(UnstructuredSegregatedStatus.STEP_REJECTED)
        assert np.array_equal(np.asarray(r_bad.value), np.asarray(field0))
    r_neg_diff = solve_jit(
        jnp.asarray(-1.0e-4, dtype=jnp.float64), jnp.asarray(0.5, dtype=jnp.float64)
    )
    assert not bool(r_neg_diff.successful)
    assert int(r_neg_diff.status) == int(UnstructuredSegregatedStatus.STEP_REJECTED)
    assert np.array_equal(np.asarray(r_neg_diff.value), np.asarray(field0))


def test_hydrostatic_gravity_box_fixed_flux_pressure_simple_and_pimple() -> None:
    """Verify FixedFluxPressureFVBoundary recovers exact hydrostatic dp/dy = -1, U = 0."""
    disc, ops, ap = _quad_channel_mesh(4, 4, length=1.0, height=1.0)
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            name: FixedValueFVBoundary(np.zeros((2,), dtype=np.float64))
            for name in ("inlet", "outlet", "bottom", "top")
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            name: FixedFluxPressureFVBoundary()
            for name in ("inlet", "outlet", "bottom", "top")
        },
    )
    gravity = np.asarray((0.0, -1.0), dtype=np.float64)
    yc = np.asarray(disc.cell_centers)[:, 1]
    p_exact = -(yc - yc[0])

    simple_plan = UnstructuredSIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        reference_cell=0,
        reference_pressure=0.0,
        maximum_iterations=250,
        momentum_tolerance=1.0e-10,
        pressure_tolerance=1.0e-10,
        continuity_tolerance=1.0e-10,
    )
    u0 = jnp.zeros((disc.cell_count, 2), dtype=jnp.float64)
    p0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    res_simple = simple_plan.solve(u0, p0, 0.1, body_force=gravity)
    assert bool(res_simple.successful)
    assert int(res_simple.status) == int(UnstructuredSegregatedStatus.SUCCESS)
    assert float(np.max(np.abs(np.asarray(res_simple.velocity)))) < 1.0e-10
    assert float(np.max(np.abs(np.asarray(res_simple.pressure) - p_exact))) < 1.0e-9

    # Transient PIMPLE with outer_correctors=2 threads prescribed_sn_grad across
    # outer correctors, suppressing spurious wall velocity by >10x vs outer_correctors=1.
    pimple_oc1 = UnstructuredPIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        outer_correctors=1,
        pressure_correctors=2,
        reference_cell=0,
        reference_pressure=0.0,
    )
    pimple_oc2 = UnstructuredPIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        outer_correctors=2,
        pressure_correctors=2,
        reference_cell=0,
        reference_pressure=0.0,
    )
    st0 = UnstructuredSegregatedStepState.initialize(
        ops, u0, jnp.asarray(p_exact, dtype=jnp.float64), u_bcs
    )
    res_oc1 = pimple_oc1.step(st0, 0.05, 0.1, body_force=gravity)
    res_oc2 = pimple_oc2.step(st0, 0.05, 0.1, body_force=gravity)
    assert bool(res_oc1.successful)
    assert bool(res_oc2.successful)
    max_u_oc1 = float(np.max(np.abs(np.asarray(res_oc1.state.velocity))))
    max_u_oc2 = float(np.max(np.abs(np.asarray(res_oc2.state.velocity))))
    assert max_u_oc2 < 1.0e-6
    assert max_u_oc2 < 0.1 * max_u_oc1
    assert float(np.max(np.abs(np.asarray(res_oc2.state.pressure) - p_exact))) < 1.0e-5


def test_segregated_solvers_float32_default_flows() -> None:
    """Verify all 4 default segregated flows succeed cleanly on a float32 mesh."""
    with pxconfig.context(pxconfig.NumericsConfig(enable_x64=False)):
        x_nodes = np.linspace(0.0, 2.0, 5, dtype=np.float32)
        y_nodes = np.linspace(0.0, 1.0, 5, dtype=np.float32)
        xs, ys = np.meshgrid(x_nodes, y_nodes, indexing="xy")
        verts = np.stack((xs.reshape((-1,)), ys.reshape((-1,))), axis=-1)

        def vid(i: int, j: int) -> int:
            return j * 5 + i

        quads = np.asarray(
            [
                (vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1))
                for j in range(4)
                for i in range(4)
            ],
            dtype=np.int32,
        )
        patches = {
            "inlet": np.asarray(
                [(vid(0, j), vid(0, j + 1)) for j in range(4)], dtype=np.int32
            ),
            "outlet": np.asarray(
                [(vid(4, j), vid(4, j + 1)) for j in range(4)], dtype=np.int32
            ),
            "bottom": np.asarray(
                [(vid(i, 0), vid(i + 1, 0)) for i in range(4)], dtype=np.int32
            ),
            "top": np.asarray(
                [(vid(i, 4), vid(i + 1, 4)) for i in range(4)], dtype=np.int32
            ),
        }
        disc = UnstructuredFiniteVolumePlan(
            verts, quadrilaterals=quads, boundary_patches=patches
        ).prepare()
        grad = CellPolynomialReconstructionPlan(1).prepare(disc)
        ops = PreparedUnstructuredCollocatedOperators(disc, grad)
        ap = PreparedFaceCSRAssemblyPlan.from_operators(ops)
        assert disc.cell_centers.dtype == jnp.float32
        assert ap.template_operator.coefficients.dtype == jnp.float32

        # 1. Default scalar transport in float32.
        scalar_bcs = CollocatedFVBoundarySet(
            disc,
            {
                "inlet": FixedValueFVBoundary(jnp.asarray(0.0, dtype=jnp.float32)),
                "outlet": FixedValueFVBoundary(jnp.asarray(1.0, dtype=jnp.float32)),
                "bottom": ZeroGradientFVBoundary(),
                "top": ZeroGradientFVBoundary(),
            },
        )
        scalar_plan = UnstructuredScalarTransportPlan(ops, ap, scalar_bcs)
        scalar_res = scalar_plan.solve(
            jnp.zeros((disc.cell_count,), dtype=jnp.float32),
            ops.discretization.area_vectors[:, 0],
            jnp.asarray(0.5, dtype=jnp.float32),
        )
        assert bool(scalar_res.successful)
        assert scalar_res.value.dtype == jnp.float32

        # 2. Default steady SIMPLE in float32.
        u_bcs = CollocatedFVBoundarySet(
            disc,
            {
                "inlet": ZeroGradientFVBoundary(),
                "outlet": ZeroGradientFVBoundary(),
                "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float32)),
                "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float32)),
            },
        )
        p_bcs = CollocatedFVBoundarySet(
            disc,
            {
                "inlet": FixedValueFVBoundary(jnp.asarray(1.6, dtype=jnp.float32)),
                "outlet": FixedValueFVBoundary(jnp.asarray(0.0, dtype=jnp.float32)),
                "bottom": FixedFluxPressureFVBoundary(),
                "top": FixedFluxPressureFVBoundary(),
            },
        )
        simple_plan = UnstructuredSIMPLEPlan(
            ops, ap, u_bcs, p_bcs, gradient_limiter="venkatakrishnan"
        )
        u0 = jnp.zeros((disc.cell_count, 2), dtype=jnp.float32)
        p0 = jnp.zeros((disc.cell_count,), dtype=jnp.float32)
        nu32 = jnp.asarray(0.1, dtype=jnp.float32)
        simple_res = simple_plan.solve(u0, p0, nu32)
        assert bool(simple_res.successful)
        assert simple_res.velocity.dtype == jnp.float32

        # 3. Default differentiable SIMPLE + implicit adjoint in float32.
        def obj32(nu_val: Array) -> Array:
            res_d, val_d = simple_plan.solve_differentiable(
                u0,
                p0,
                nu_val,
                observable=lambda u, p, _phi: (
                    0.5 * jnp.mean(jnp.sum(u * u, axis=-1)) + 0.1 * jnp.mean(p * p)
                ),
            )
            assert res_d.velocity.dtype == jnp.float32
            return val_d

        diff_res, _ = simple_plan.solve_differentiable(u0, p0, nu32)
        assert bool(diff_res.successful)
        g_nu32 = jax.grad(obj32)(nu32)
        assert g_nu32.dtype == jnp.float32
        assert bool(jnp.isfinite(g_nu32))

        # 4. Default transient PIMPLE step in float32.
        pimple_plan = UnstructuredPIMPLEPlan(ops, ap, u_bcs, p_bcs)
        st32 = UnstructuredSegregatedStepState.initialize(ops, u0, p0, u_bcs)
        step_res = pimple_plan.step(st32, jnp.asarray(0.05, dtype=jnp.float32), nu32)
        assert bool(step_res.successful)
        assert step_res.state.velocity.dtype == jnp.float32


def test_simple_solve_differentiable_nonfinite_fails_closed() -> None:
    """Verify solve_differentiable returns NONFINITE forward and fails closed under grad."""
    disc, ops, ap = _quad_channel_mesh(4, 4, length=2.0, height=1.0)
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": ZeroGradientFVBoundary(),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(1.2),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    plan = UnstructuredSIMPLEPlan(ops, ap, u_bcs, p_bcs)
    u0 = jnp.zeros((disc.cell_count, 2), dtype=jnp.float64)
    p0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    nan_nu = jnp.asarray(jnp.nan, dtype=jnp.float64)

    # Eager forward call returns NONFINITE cleanly without crashing.
    primal_eager, _ = plan.solve_differentiable(u0, p0, nan_nu)
    assert not bool(primal_eager.successful)
    assert int(primal_eager.status) == int(UnstructuredSegregatedStatus.NONFINITE)

    # Jitted forward call also returns NONFINITE cleanly.
    primal_jit, _ = jax.jit(lambda v: plan.solve_differentiable(u0, p0, v))(nan_nu)
    assert not bool(primal_jit.successful)
    assert int(primal_jit.status) == int(UnstructuredSegregatedStatus.NONFINITE)

    # Differentiation through a non-finite failed primal root must fail closed.
    def obj(nu_val: Array) -> Array:
        _, out = plan.solve_differentiable(
            u0,
            p0,
            nu_val,
            observable=lambda u, p, _phi: jnp.mean(p) + jnp.mean(u * u),
        )
        return out

    with pytest.raises(Exception, match="Implicit nonlinear root solve failed"):
        _ = jax.grad(obj)(nan_nu)


def test_pimple_mixed_dtype_traced_domain_rejection_and_outer_count() -> None:
    """Verify mixed-dtype state, traced domain rejection, history2 check, and outer count."""
    disc, ops, ap = _quad_channel_mesh(4, 4, length=2.0, height=1.0)
    u_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": ZeroGradientFVBoundary(),
            "outlet": ZeroGradientFVBoundary(),
            "bottom": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
            "top": FixedValueFVBoundary(np.zeros((2,), dtype=np.float64)),
        },
    )
    p_bcs = CollocatedFVBoundarySet(
        disc,
        {
            "inlet": FixedValueFVBoundary(1.0),
            "outlet": FixedValueFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    pimple_plan = UnstructuredPIMPLEPlan(
        ops, ap, u_bcs, p_bcs, outer_correctors=2, pressure_correctors=2
    )
    u0 = jnp.zeros((disc.cell_count, 2), dtype=jnp.float64)
    p0 = jnp.zeros((disc.cell_count,), dtype=jnp.float64)
    state0 = UnstructuredSegregatedStepState.initialize(ops, u0, p0, u_bcs)

    # C-5: float32 UnstructuredSegregatedStepState into float64 PIMPLE step & integrate.
    state_f32 = UnstructuredSegregatedStepState(
        time=state0.time.astype(jnp.float32),
        velocity=state0.velocity.astype(jnp.float32),
        pressure=state0.pressure.astype(jnp.float32),
        face_flux=state0.face_flux.astype(jnp.float32),
        previous_velocity=state0.previous_velocity.astype(jnp.float32),
        previous_face_flux=state0.previous_face_flux.astype(jnp.float32),
        previous2_velocity=state0.previous2_velocity.astype(jnp.float32),
        previous2_face_flux=state0.previous2_face_flux.astype(jnp.float32),
        history_depth=state0.history_depth,
        accepted_steps=state0.accepted_steps,
    )
    mixed_res = pimple_plan.step(state_f32, 0.05, 0.1)
    assert bool(mixed_res.successful)
    assert mixed_res.state.velocity.dtype == jnp.float64
    mixed_int = pimple_plan.integrate(state_f32, 0.05, 2, 0.1, checkpointing="none")
    assert bool(mixed_int.successful)
    assert mixed_int.state.velocity.dtype == jnp.float64

    # C-6: Traced dt <= 0 and traced negative viscosity return STEP_REJECTED with rollback.
    with pytest.raises(ValueError, match="strictly positive"):
        pimple_plan.step(state0, -0.05, 0.1)
    with pytest.raises(ValueError, match="nonnegative"):
        pimple_plan.step(state0, 0.05, -1.0e-4)

    step_jit = jax.jit(lambda dt_v, nu_v: pimple_plan.step(state0, dt_v, nu_v))
    res_bad_dt = step_jit(
        jnp.asarray(-0.05, dtype=jnp.float64), jnp.asarray(0.1, dtype=jnp.float64)
    )
    assert not bool(res_bad_dt.successful)
    assert int(res_bad_dt.status) == int(UnstructuredSegregatedStatus.STEP_REJECTED)
    assert int(res_bad_dt.state.accepted_steps) == 0
    assert float(res_bad_dt.state.time) == 0.0
    assert np.array_equal(
        np.asarray(res_bad_dt.state.velocity), np.asarray(state0.velocity)
    )

    res_bad_nu = step_jit(
        jnp.asarray(0.05, dtype=jnp.float64), jnp.asarray(-1.0e-4, dtype=jnp.float64)
    )
    assert not bool(res_bad_nu.successful)
    assert int(res_bad_nu.status) == int(UnstructuredSegregatedStatus.STEP_REJECTED)
    assert int(res_bad_nu.state.accepted_steps) == 0
    assert np.array_equal(
        np.asarray(res_bad_nu.state.velocity), np.asarray(state0.velocity)
    )

    simple_plan = UnstructuredSIMPLEPlan(ops, ap, u_bcs, p_bcs)
    res_simple_neg = jax.jit(lambda nu_v: simple_plan.solve(u0, p0, nu_v))(
        jnp.asarray(-1.0e-4, dtype=jnp.float64)
    )
    assert not bool(res_simple_neg.successful)
    assert int(res_simple_neg.status) == int(UnstructuredSegregatedStatus.STEP_REJECTED)

    # C-21: Non-finite previous2_velocity / previous2_face_flux returns NONFINITE.
    bad_hist2 = eqx.tree_at(
        lambda s: s.previous2_velocity,
        state0,
        state0.previous2_velocity.at[0, 0].set(jnp.nan),
    )
    res_hist2 = pimple_plan.step(bad_hist2, 0.05, 0.1)
    assert not bool(res_hist2.successful)
    assert int(res_hist2.status) == int(UnstructuredSegregatedStatus.NONFINITE)

    # C-12: Early outer corrector failure reports exact executed outer_iterations == 1.
    impossible_p = LinearSolvePolicy(
        FGMRES(restart=1),
        tolerance=TolerancePolicy(relative=1.0e-15, absolute=1.0e-15, max_steps=1),
        failure=FailurePolicy("status"),
    )
    fail_outer_plan = UnstructuredPIMPLEPlan(
        ops,
        ap,
        u_bcs,
        p_bcs,
        outer_correctors=3,
        pressure_correctors=1,
        pressure_linear_policy=impossible_p,
        final_pressure_linear_policy=impossible_p,
    )
    fail_outer_res = fail_outer_plan.step(state0, 0.05, 0.1)
    assert not bool(fail_outer_res.successful)
    assert int(fail_outer_res.status) == int(
        UnstructuredSegregatedStatus.PRESSURE_LINEAR_FAILED
    )
    assert int(fail_outer_res.outer_iterations) == 1


def test_constrain_pressure_normal_gradient_validation_and_reference_pinning() -> None:
    """Verify boundary count/dtype checks and conditional/empty-patch reference pinning."""
    disc1, ops1, ap1 = _quad_channel_mesh(2, 2, length=1.0, height=1.0)
    disc2, ops2, _ = _quad_channel_mesh(3, 3, length=1.0, height=1.0)
    u_bcs2 = CollocatedFVBoundarySet(
        disc2,
        {
            name: FixedValueFVBoundary(np.zeros((2,), dtype=np.float64))
            for name in ("inlet", "outlet", "bottom", "top")
        },
    )
    bdata2 = u_bcs2.evaluate(jnp.zeros((disc2.cell_count, 2), dtype=jnp.float64), ops2)
    phi1 = jnp.zeros((disc1.face_measures.size,), dtype=jnp.float64)
    rau1 = jnp.ones((disc1.face_measures.size,), dtype=jnp.float64)

    # C-8: Mismatched boundary face count raises ValueError; integer r_au raises TypeError.
    with pytest.raises(ValueError, match="boundary face count"):
        constrain_pressure_normal_gradient(ops1, bdata2, phi1, rau1)

    u_bcs1 = CollocatedFVBoundarySet(
        disc1,
        {
            name: FixedValueFVBoundary(np.zeros((2,), dtype=np.float64))
            for name in ("inlet", "outlet", "bottom", "top")
        },
    )
    bdata1 = u_bcs1.evaluate(jnp.zeros((disc1.cell_count, 2), dtype=jnp.float64), ops1)
    with pytest.raises(TypeError, match="r_au_face must have a floating dtype"):
        constrain_pressure_normal_gradient(
            ops1, bdata1, phi1, jnp.ones((disc1.face_measures.size,), dtype=jnp.int32)
        )
    with pytest.raises(
        TypeError, match="target_boundary_flux must have a floating dtype"
    ):
        constrain_pressure_normal_gradient(
            ops1,
            bdata1,
            phi1,
            rau1,
            target_boundary_flux=jnp.zeros((disc1.face_measures.size,), dtype=jnp.int32),
        )

    # C-11: InletOutletFVBoundary on pressure is conditional -> auto-pins reference_cell=0.
    p_bcs_io = CollocatedFVBoundarySet(
        disc1,
        {
            "inlet": FixedFluxPressureFVBoundary(),
            "outlet": InletOutletFVBoundary(0.0),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
        },
    )
    plan_io = UnstructuredSIMPLEPlan(ops1, ap1, u_bcs1, p_bcs_io, reference_cell=None)
    assert plan_io.reference_cell == 0

    # C-11: Zero-face FixedValueFVBoundary patch does not fix pressure -> auto-pins 0.
    xn = np.linspace(0.0, 1.0, 3, dtype=np.float64)
    yn = np.linspace(0.0, 1.0, 3, dtype=np.float64)
    xs, ys = np.meshgrid(xn, yn, indexing="xy")
    verts = np.stack((xs.reshape((-1,)), ys.reshape((-1,))), axis=-1)

    def vid(i: int, j: int) -> int:
        return j * 3 + i

    quads = np.asarray(
        [
            (vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1))
            for j in range(2)
            for i in range(2)
        ],
        dtype=np.int32,
    )
    patches_empty = {
        "inlet": np.asarray(
            [(vid(0, j), vid(0, j + 1)) for j in range(2)], dtype=np.int32
        ),
        "outlet": np.asarray(
            [(vid(2, j), vid(2, j + 1)) for j in range(2)], dtype=np.int32
        ),
        "bottom": np.asarray(
            [(vid(i, 0), vid(i + 1, 0)) for i in range(2)], dtype=np.int32
        ),
        "top": np.asarray([(vid(i, 2), vid(i + 1, 2)) for i in range(2)], dtype=np.int32),
        "empty_dirichlet": np.empty((0, 2), dtype=np.int32),
    }
    disc_e = UnstructuredFiniteVolumePlan(
        verts, quadrilaterals=quads, boundary_patches=patches_empty
    ).prepare()
    grad_e = CellPolynomialReconstructionPlan(1).prepare(disc_e)
    ops_e = PreparedUnstructuredCollocatedOperators(disc_e, grad_e)
    ap_e = PreparedFaceCSRAssemblyPlan.from_operators(ops_e)
    u_bcs_e = CollocatedFVBoundarySet(
        disc_e,
        {
            name: FixedValueFVBoundary(np.zeros((2,), dtype=np.float64))
            for name in ("inlet", "outlet", "bottom", "top", "empty_dirichlet")
        },
    )
    p_bcs_e = CollocatedFVBoundarySet(
        disc_e,
        {
            "inlet": FixedFluxPressureFVBoundary(),
            "outlet": FixedFluxPressureFVBoundary(),
            "bottom": FixedFluxPressureFVBoundary(),
            "top": FixedFluxPressureFVBoundary(),
            "empty_dirichlet": FixedValueFVBoundary(0.0),
        },
    )
    plan_e = UnstructuredSIMPLEPlan(ops_e, ap_e, u_bcs_e, p_bcs_e, reference_cell=None)
    assert plan_e.reference_cell == 0
