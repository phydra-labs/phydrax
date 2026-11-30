#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
import phydrax.ein as ein
from phydrax.applications.solid_mechanics import neo_hookean_form, NeoHookeanParameters
from phydrax.discretization.fem import FiniteElementDiscretization
from phydrax.equations import (
    CellResidualAction,
    coefficient,
    compile_finite_element_problem,
    FiniteElementExecutionContext,
    FiniteElementExecutionPolicy,
    FiniteElementForm,
)
from phydrax.equations._variational import _rule_id
from phydrax.equations.fem import (
    b_bar_elasticity_cell_stiffness,
    b_bar_elasticity_stress_and_residual,
    b_bar_modified_basis_gradients,
    b_bar_strain_gradient,
    cell_averaged_basis_gradients,
    f_bar_deformation_gradient,
    FBarHyperelasticKernel,
    FiniteElementVolumetricStabilizationKind,
    FiniteElementVolumetricStabilizationPlan,
    linear_elasticity_form,
    NeoHookeanSecondModulusKind,
    SpatialNeoHookeanModuli,
)
from phydrax.operators.mechanics import (
    finite_strain_kinematics,
    NeoHookeanFormulation,
    plane_strain_embedding,
)
from phydrax.typing import parse


def _quad_grid_mesh(
    nx: int,
    ny: int,
    *,
    length_x: float = 1.0,
    length_y: float = 1.0,
    distort_interior: bool = False,
) -> phx.discretization.CellMesh:
    xs = np.linspace(0.0, length_x, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, length_y, ny + 1, dtype=np.float64)
    vertices = np.zeros(((nx + 1) * (ny + 1), 2), dtype=np.float64)
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            node = iy * (nx + 1) + ix
            px = xs[ix]
            py = ys[iy]
            if distort_interior and 0 < ix < nx and 0 < iy < ny:
                px += 0.17 * (length_x / nx) * np.sin(np.pi * iy / ny)
                py -= 0.13 * (length_y / ny) * np.sin(np.pi * ix / nx)
            vertices[node] = (px, py)
    cells = np.zeros((nx * ny, 4), dtype=np.int32)
    cell_id = 0
    for iy in range(ny):
        for ix in range(nx):
            n00 = iy * (nx + 1) + ix
            n10 = n00 + 1
            n11 = n00 + (nx + 1) + 1
            n01 = n00 + (nx + 1)
            cells[cell_id] = (n00, n10, n11, n01)
            cell_id += 1
    return phx.discretization.CellMesh(
        jnp.asarray(vertices, dtype=jnp.float64),
        (
            phx.discretization.CellBlock(
                "quads",
                "quadrilateral",
                jnp.asarray(cells, dtype=jnp.int32),
            ),
        ),
    )


def _cooks_membrane_mesh(nx: int, ny: int) -> phx.discretization.CellMesh:
    # Scaled Cook's membrane trapezoid: (0,0)-(4.8,4.4)-(4.8,6.0)-(0,4.4).
    vertices = np.zeros(((nx + 1) * (ny + 1), 2), dtype=np.float64)
    for iy in range(ny + 1):
        eta = iy / ny
        for ix in range(nx + 1):
            xi = ix / nx
            x = 4.8 * xi
            y_bot = 4.4 * xi
            y_top = 4.4 + (6.0 - 4.4) * xi
            y = (1.0 - eta) * y_bot + eta * y_top
            vertices[iy * (nx + 1) + ix] = (x, y)
    cells = np.zeros((nx * ny, 4), dtype=np.int32)
    cell_id = 0
    for iy in range(ny):
        for ix in range(nx):
            n00 = iy * (nx + 1) + ix
            n10 = n00 + 1
            n11 = n00 + (nx + 1) + 1
            n01 = n00 + (nx + 1)
            cells[cell_id] = (n00, n10, n11, n01)
            cell_id += 1
    return phx.discretization.CellMesh(
        jnp.asarray(vertices, dtype=jnp.float64),
        (
            phx.discretization.CellBlock(
                "quads",
                "quadrilateral",
                jnp.asarray(cells, dtype=jnp.int32),
            ),
        ),
    )


def _hex_grid_mesh(
    nx: int,
    ny: int,
    nz: int,
    *,
    distort_interior: bool = False,
) -> phx.discretization.CellMesh:
    xs = np.linspace(0.0, 1.0, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, 1.0, ny + 1, dtype=np.float64)
    zs = np.linspace(0.0, 1.0, nz + 1, dtype=np.float64)
    vertices = np.zeros(((nx + 1) * (ny + 1) * (nz + 1), 3), dtype=np.float64)

    def node_index(ix: int, iy: int, iz: int) -> int:
        return (iz * (ny + 1) + iy) * (nx + 1) + ix

    for iz in range(nz + 1):
        for iy in range(ny + 1):
            for ix in range(nx + 1):
                px, py, pz = xs[ix], ys[iy], zs[iz]
                if distort_interior and 0 < ix < nx and 0 < iy < ny and 0 < iz < nz:
                    px += 0.14 / nx
                    py -= 0.11 / ny
                    pz += 0.09 / nz
                vertices[node_index(ix, iy, iz)] = (px, py, pz)
    cells = np.zeros((nx * ny * nz, 8), dtype=np.int32)
    cell_id = 0
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                cells[cell_id] = (
                    node_index(ix, iy, iz),
                    node_index(ix + 1, iy, iz),
                    node_index(ix + 1, iy + 1, iz),
                    node_index(ix, iy + 1, iz),
                    node_index(ix, iy, iz + 1),
                    node_index(ix + 1, iy, iz + 1),
                    node_index(ix + 1, iy + 1, iz + 1),
                    node_index(ix, iy + 1, iz + 1),
                )
                cell_id += 1
    return phx.discretization.CellMesh(
        jnp.asarray(vertices, dtype=jnp.float64),
        (
            phx.discretization.CellBlock(
                "hexes",
                "hexahedron",
                jnp.asarray(cells, dtype=jnp.int32),
            ),
        ),
    )


def _vector_discretization(
    mesh: phx.discretization.CellMesh,
    *,
    degree: int = 1,
) -> FiniteElementDiscretization:
    dimension = mesh.ambient_dimension
    cell_kind = mesh.blocks[0].cell_kind
    field = phx.discretization.FiniteElementFieldSpec(
        "u",
        phx.discretization.lagrange_element(cell_kind, degree),
        component_shape=(dimension,),
    )
    return phx.discretization.FiniteElementPlan(mesh, field).prepare()


def _assemble_dense_from_cell_stiffness(
    discretization: FiniteElementDiscretization,
    local_stiffness: Array,
) -> np.ndarray:
    dimension = discretization.mesh.ambient_dimension
    dof_map = discretization.dof_maps[0]
    total_dofs = dof_map.global_dof_count * dimension
    cell_nodes = np.asarray(dof_map.cell_dofs[0], dtype=np.int32)
    local = np.asarray(local_stiffness, dtype=np.float64)
    matrix = np.zeros((total_dofs, total_dofs), dtype=np.float64)
    for cell_idx in range(cell_nodes.shape[0]):
        nodes = cell_nodes[cell_idx]
        dofs = np.empty((nodes.size * dimension,), dtype=np.int32)
        for i, node in enumerate(nodes):
            for a in range(dimension):
                dofs[i * dimension + a] = node * dimension + a
        matrix[np.ix_(dofs, dofs)] += local[cell_idx]
    return matrix


def _standard_elasticity_cell_stiffness(
    lame_lambda: float,
    shear_modulus: float,
    weights: Array,
    gradients: Array,
) -> Array:
    dimension = gradients.shape[-1]
    eye = jnp.eye(dimension, dtype=gradients.dtype)
    volumetric = lame_lambda * ein.contract(
        "cq,cqia,cqjb->ciajb", weights, gradients, gradients
    )
    laplacian = shear_modulus * ein.contract(
        "cq,cqid,cqjd->cij", weights, gradients, gradients
    )
    shear_iso = ein.contract("ab,cij->ciajb", eye, laplacian)
    shear_cross = shear_modulus * ein.contract(
        "cq,cqib,cqja->ciajb", weights, gradients, gradients
    )
    local = volumetric + shear_iso + shear_cross
    width = local.shape[1] * dimension
    return local.reshape((local.shape[0], width, width))


def _solve_free_newton(
    residual_fn: phx.equations.CompiledFiniteElementProblem,
    free_mask: np.ndarray,
    external_force: np.ndarray,
    *,
    load_steps: int = 4,
    max_iterations: int = 15,
    tolerance: float = 1e-10,
) -> tuple[np.ndarray, float]:
    free_indices = np.flatnonzero(free_mask)
    total_shape = residual_fn.state_space.zeros().shape
    flat_size = int(np.prod(total_shape))

    def internal_residual(u_free: Array) -> Array:
        full = jnp.zeros((flat_size,), dtype=jnp.float64).at[free_indices].set(u_free)
        res = residual_fn.residual(full.reshape(total_shape)).reshape((flat_size,))
        return res[free_indices]

    res_jit = jax.jit(internal_residual)
    jac_jit = jax.jit(jax.jacfwd(internal_residual))
    u_free = jnp.zeros((free_indices.size,), dtype=jnp.float64)
    res_norm = float("inf")
    for step_idx in range(1, load_steps + 1):
        load_fraction = step_idx / load_steps
        f_ext = jnp.asarray(
            load_fraction * external_force[free_indices], dtype=jnp.float64
        )
        for _ in range(max_iterations):
            res = res_jit(u_free) - f_ext
            res_norm = float(jnp.linalg.norm(res))
            if res_norm < tolerance:
                break
            jac = np.asarray(jac_jit(u_free), dtype=np.float64)
            step = np.linalg.solve(jac, -np.asarray(res, dtype=np.float64))
            # Accept full Newton step whenever kinematically admissible; backtrack
            # only if a trial increment leaves the orientation-preserving domain.
            alpha = 1.0
            for _ in range(10):
                candidate = u_free + jnp.asarray(alpha * step, dtype=jnp.float64)
                cand_norm = float(jnp.linalg.norm(res_jit(candidate) - f_ext))
                if np.isfinite(cand_norm):
                    u_free = candidate
                    res_norm = cand_norm
                    break
                alpha *= 0.5
            else:
                u_free = u_free + jnp.asarray(alpha * step, dtype=jnp.float64)
    full_u = np.zeros((flat_size,), dtype=np.float64)
    full_u[free_indices] = np.asarray(u_free, dtype=np.float64)
    return full_u.reshape(total_shape), res_norm


def test_volumetric_stabilization_plan_and_selectors() -> None:
    assert parse("none", FiniteElementVolumetricStabilizationKind, "kind") == "none"
    assert parse("b_bar", FiniteElementVolumetricStabilizationKind, "kind") == "b_bar"
    assert parse("f_bar", FiniteElementVolumetricStabilizationKind, "kind") == "f_bar"
    assert (
        parse("lame_lambda", NeoHookeanSecondModulusKind, "second_kind") == "lame_lambda"
    )
    assert (
        parse("bulk_modulus", NeoHookeanSecondModulusKind, "second_kind")
        == "bulk_modulus"
    )
    with pytest.raises(ValueError, match="kind"):
        parse("selective", FiniteElementVolumetricStabilizationKind, "kind")
    with pytest.raises(ValueError, match="second_kind"):
        parse("young_modulus", NeoHookeanSecondModulusKind, "second_kind")

    plan_none = FiniteElementVolumetricStabilizationPlan()
    plan_bbar = FiniteElementVolumetricStabilizationPlan("b_bar")
    plan_fbar = FiniteElementVolumetricStabilizationPlan("f_bar")
    plan_fbar_half = FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=0.5)
    plan_fbar_zero = FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=0.0)

    assert plan_none.kind == "none"
    assert plan_none.f_bar_blend == 1.0
    assert (
        len(
            {
                plan_none.plan_id,
                plan_bbar.plan_id,
                plan_fbar.plan_id,
                plan_fbar_half.plan_id,
                plan_fbar_zero.plan_id,
            }
        )
        == 5
    )
    assert plan_fbar.plan_id == FiniteElementVolumetricStabilizationPlan("f_bar").plan_id

    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=-0.01)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=1.01)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=float("nan"))
    with pytest.raises(TypeError, match="real number"):
        FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=True)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["q1-2d", "q1-3d"])
def test_b_bar_operator_invariants_stiffness_and_residual(dimension: int) -> None:
    mesh = (
        _quad_grid_mesh(2, 2, distort_interior=True)
        if dimension == 2
        else _hex_grid_mesh(2, 2, 2, distort_interior=True)
    )
    discretization = _vector_discretization(mesh, degree=1)
    geometry = discretization.block_geometries[0][0]
    phys_grad = geometry.physical_gradients
    phys_weights = geometry.physical_weights
    cells, quadrature, width, _ = phys_grad.shape

    avg_grad = cell_averaged_basis_gradients(phys_grad, phys_weights)
    assert avg_grad.shape == (cells, width, dimension)
    np.testing.assert_allclose(
        jnp.sum(avg_grad, axis=1),
        jnp.zeros((cells, dimension), dtype=jnp.float64),
        atol=1e-13,
    )

    g_bar = b_bar_modified_basis_gradients(phys_grad, avg_grad)
    assert g_bar.shape == (cells, quadrature, width, dimension, dimension, dimension)

    rng = np.random.default_rng(42 + dimension)
    u_local = jnp.asarray(
        rng.normal(scale=0.1, size=(cells, width, dimension)),
        dtype=jnp.float64,
    )
    h_comp_coord = ein.contract("cqis,cir->cqrs", phys_grad, u_local)
    h_coord_comp = jnp.swapaxes(h_comp_coord, -1, -2)

    h_bar_direct = b_bar_strain_gradient(h_comp_coord, phys_weights)
    h_bar_swapped = b_bar_strain_gradient(h_coord_comp, phys_weights)
    h_bar_from_g = ein.contract("cqiars,cia->cqrs", g_bar, u_local)

    np.testing.assert_allclose(h_bar_from_g, h_bar_direct, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(
        jnp.swapaxes(h_bar_swapped, -1, -2), h_bar_direct, rtol=1e-13, atol=1e-14
    )

    eps_local = 0.5 * (h_comp_coord + jnp.swapaxes(h_comp_coord, -1, -2))
    eps_bar = 0.5 * (h_bar_from_g + jnp.swapaxes(h_bar_from_g, -1, -2))
    tr_bar = jnp.trace(eps_bar, axis1=-2, axis2=-1)
    div_avg = ein.contract("cia,cia->c", avg_grad, u_local)
    np.testing.assert_allclose(
        tr_bar,
        jnp.broadcast_to(div_avg[:, None], (cells, quadrature)),
        rtol=1e-13,
        atol=1e-14,
    )

    eye = jnp.broadcast_to(jnp.eye(dimension, dtype=jnp.float64), eps_local.shape)
    dev_local = (
        eps_local
        - (jnp.trace(eps_local, axis1=-2, axis2=-1) / dimension)[..., None, None] * eye
    )
    dev_bar = eps_bar - (tr_bar / dimension)[..., None, None] * eye
    np.testing.assert_allclose(dev_bar, dev_local, rtol=1e-13, atol=1e-14)

    # Scalar and spatially varying moduli: stiffness symmetry, PSD, and K_e @ u_e == residual.
    lam_scalar = jnp.asarray(120.0, dtype=jnp.float64)
    mu_scalar = jnp.asarray(4.5, dtype=jnp.float64)
    k_scalar = b_bar_elasticity_cell_stiffness(
        lam_scalar, mu_scalar, phys_weights, phys_grad, avg_grad
    )
    assert k_scalar.shape == (cells, width * dimension, width * dimension)
    np.testing.assert_allclose(
        k_scalar, jnp.swapaxes(k_scalar, -1, -2), rtol=1e-13, atol=1e-13
    )

    # PSD with exact rigid-body nullspace (3 modes in 2D, 6 modes in 3D).
    rigid_modes = 3 if dimension == 2 else 6
    eigvals = np.linalg.eigvalsh(np.asarray(k_scalar, dtype=np.float64))
    assert np.all(eigvals[:, 0] >= -1e-11 * eigvals[:, -1])
    np.testing.assert_allclose(eigvals[:, :rigid_modes], 0.0, atol=1e-10)
    assert np.all(eigvals[:, rigid_modes] > 1e-6)

    # Verify closed-form stiffness matches explicit int B_bar^T C B_bar dV via G_bar.
    eps_g = 0.5 * (g_bar + jnp.swapaxes(g_bar, -1, -2))
    tr_g = jnp.trace(eps_g, axis1=-2, axis2=-1)
    k_from_g = (
        lam_scalar * ein.contract("cq,cqia,cqjb->ciajb", phys_weights, tr_g, tr_g)
        + 2.0
        * mu_scalar
        * ein.contract("cq,cqiars,cqjbrs->ciajb", phys_weights, eps_g, eps_g)
    ).reshape((cells, width * dimension, width * dimension))
    np.testing.assert_allclose(k_scalar, k_from_g, rtol=1e-13, atol=1e-13)

    # Exact match between K_e @ u_e and residual for both scalar and per-quadrature moduli.
    lam_spatial = jnp.asarray(
        80.0 + 15.0 * rng.uniform(size=(cells, quadrature)), dtype=jnp.float64
    )
    mu_spatial = jnp.asarray(
        3.0 + 1.5 * rng.uniform(size=(cells, quadrature)), dtype=jnp.float64
    )
    for lam_val, mu_val in ((lam_scalar, mu_scalar), (lam_spatial, mu_spatial)):
        k_mat = b_bar_elasticity_cell_stiffness(
            lam_val, mu_val, phys_weights, phys_grad, avg_grad
        )
        stress, residual = b_bar_elasticity_stress_and_residual(
            h_coord_comp, lam_val, mu_val, phys_weights, phys_grad, avg_grad
        )
        assert stress.shape == (cells, quadrature, dimension, dimension)
        np.testing.assert_allclose(
            stress, jnp.swapaxes(stress, -1, -2), rtol=1e-13, atol=1e-14
        )
        k_times_u = ein.contract(
            "cab,cb->ca", k_mat, u_local.reshape((cells, width * dimension))
        ).reshape((cells, width, dimension))
        np.testing.assert_allclose(residual, k_times_u, rtol=1e-12, atol=1e-12)

        # AD Jacobian of cell-0 residual matches K_e[0].
        def cell0_residual(u0: Array) -> Array:
            grad0 = ein.contract("qis,ir->qsr", phys_grad[0], u0)[None]
            _, res0 = b_bar_elasticity_stress_and_residual(
                grad0,
                lam_val if lam_val.ndim == 0 else lam_val[:1],
                mu_val if mu_val.ndim == 0 else mu_val[:1],
                phys_weights[:1],
                phys_grad[:1],
                avg_grad[:1],
            )
            return res0[0].reshape((width * dimension,))

        jac0 = jax.jacfwd(lambda flat: cell0_residual(flat.reshape((width, dimension))))(
            u_local[0].reshape((width * dimension,))
        )
        np.testing.assert_allclose(jac0, k_mat[0], rtol=1e-12, atol=1e-12)

    # Zero-volume cell triggers eqx.error_if guard.
    with pytest.raises(RuntimeError, match="positive finite cell volumes"):
        cell_averaged_basis_gradients(phys_grad[:1], jnp.zeros_like(phys_weights[:1]))


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["patch-2d", "patch-3d"])
def test_b_bar_constant_strain_patch_test(dimension: int) -> None:
    mesh = (
        _quad_grid_mesh(2, 2, distort_interior=True)
        if dimension == 2
        else _hex_grid_mesh(2, 2, 2, distort_interior=True)
    )
    discretization = _vector_discretization(mesh, degree=1)
    geometry = discretization.block_geometries[0][0]
    phys_grad = geometry.physical_gradients
    phys_weights = geometry.physical_weights
    avg_grad = cell_averaged_basis_gradients(phys_grad, phys_weights)

    lame_lambda = 500.0
    shear_modulus = 2.5
    local_k = b_bar_elasticity_cell_stiffness(
        lame_lambda, shear_modulus, phys_weights, phys_grad, avg_grad
    )
    global_k = _assemble_dense_from_cell_stiffness(discretization, local_k)

    coords = np.asarray(mesh.coordinates, dtype=np.float64)
    affine = (
        np.asarray([[0.04, -0.02], [0.03, -0.015]], dtype=np.float64)
        if dimension == 2
        else np.asarray(
            [[0.04, -0.02, 0.01], [0.03, -0.015, 0.02], [-0.01, 0.025, 0.02]],
            dtype=np.float64,
        )
    )
    shift = np.linspace(0.01, 0.01 * dimension, dimension, dtype=np.float64)
    u_exact = coords @ affine.T + shift[None, :]

    is_boundary = np.any((coords <= 1e-12) | (coords >= 1.0 - 1e-12), axis=1)
    interior_nodes = np.flatnonzero(~is_boundary)
    assert interior_nodes.size >= 1

    dof_boundary_mask = np.repeat(is_boundary, dimension)
    free_dofs = np.flatnonzero(~dof_boundary_mask)
    fixed_dofs = np.flatnonzero(dof_boundary_mask)

    u_exact_flat = u_exact.reshape((-1,))
    rhs = -global_k[np.ix_(free_dofs, fixed_dofs)] @ u_exact_flat[fixed_dofs]
    u_solved_flat = u_exact_flat.copy()
    u_solved_flat[free_dofs] = np.linalg.solve(
        global_k[np.ix_(free_dofs, free_dofs)], rhs
    )
    np.testing.assert_allclose(u_solved_flat, u_exact_flat, rtol=1e-13, atol=1e-13)

    # Constant stress and vanishing interior residual via b_bar_elasticity_stress_and_residual.
    cell_dofs = discretization.dof_maps[0].cell_dofs[0]
    u_cell = jnp.asarray(u_exact, dtype=jnp.float64)[cell_dofs]
    grad_coord_comp = ein.contract("cqid,cia->cqda", phys_grad, u_cell)
    stress, cell_res = b_bar_elasticity_stress_and_residual(
        grad_coord_comp,
        lame_lambda,
        shear_modulus,
        phys_weights,
        phys_grad,
        avg_grad,
    )
    strain_exact = 0.5 * (affine + affine.T)
    stress_exact = (
        lame_lambda * np.trace(strain_exact) * np.eye(dimension, dtype=np.float64)
        + 2.0 * shear_modulus * strain_exact
    )
    np.testing.assert_allclose(
        stress,
        np.broadcast_to(stress_exact, stress.shape),
        rtol=1e-13,
        atol=1e-13,
    )
    global_res = np.zeros_like(u_exact)
    np.add.at(
        global_res,
        np.asarray(cell_dofs, dtype=np.int32),
        np.asarray(cell_res, dtype=np.float64),
    )
    np.testing.assert_allclose(global_res[interior_nodes], 0.0, atol=1e-13)


@pytest.mark.strict_jax
def test_b_bar_near_incompressible_q1_bending_beam_lock_free() -> None:
    length = 4.0
    height = 1.0
    nx, ny = 8, 2
    mesh = _quad_grid_mesh(nx, ny, length_x=length, length_y=height)
    discretization = _vector_discretization(mesh, degree=1)
    geometry = discretization.block_geometries[0][0]
    phys_grad = geometry.physical_gradients
    phys_weights = geometry.physical_weights
    avg_grad = cell_averaged_basis_gradients(phys_grad, phys_weights)

    young = 100.0
    poisson = 0.4999
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))

    k_std = _assemble_dense_from_cell_stiffness(
        discretization,
        _standard_elasticity_cell_stiffness(lam, mu, phys_weights, phys_grad),
    )
    k_bbar = _assemble_dense_from_cell_stiffness(
        discretization,
        b_bar_elasticity_cell_stiffness(lam, mu, phys_weights, phys_grad, avg_grad),
    )

    coords = np.asarray(mesh.coordinates, dtype=np.float64)
    clamped = coords[:, 0] <= 1e-12
    tip_nodes = np.flatnonzero(coords[:, 0] >= length - 1e-12)
    free_dofs = np.flatnonzero(~np.repeat(clamped, 2))

    # Consistent trapezoidal nodal forces for uniform downward tip traction sum = -1.0.
    total_load = -1.0
    tip_y_coords = coords[tip_nodes, 1]
    order = np.argsort(tip_y_coords)
    ordered_tip = tip_nodes[order]
    tip_weights = np.zeros((ordered_tip.size,), dtype=np.float64)
    for k in range(ordered_tip.size - 1):
        dy = tip_y_coords[order[k + 1]] - tip_y_coords[order[k]]
        tip_weights[k] += 0.5 * dy
        tip_weights[k + 1] += 0.5 * dy
    force = np.zeros((coords.shape[0] * 2,), dtype=np.float64)
    for node, weight in zip(ordered_tip, tip_weights, strict=True):
        force[2 * node + 1] = total_load * (weight / height)

    u_std = np.zeros_like(force)
    u_std[free_dofs] = np.linalg.solve(
        k_std[np.ix_(free_dofs, free_dofs)], force[free_dofs]
    )
    u_bbar = np.zeros_like(force)
    u_bbar[free_dofs] = np.linalg.solve(
        k_bbar[np.ix_(free_dofs, free_dofs)], force[free_dofs]
    )

    mid_tip_node = int(ordered_tip[ordered_tip.size // 2])
    disp_std = abs(float(u_std[2 * mid_tip_node + 1]))
    disp_bbar = abs(float(u_bbar[2 * mid_tip_node + 1]))

    # Independent plane-strain Timoshenko cantilever reference deflection.
    e_plane_strain = young / (1.0 - poisson**2)
    inertia = (height**3) / 12.0
    shear_kappa = 5.0 / 6.0
    disp_timoshenko = abs(total_load) * (length**3) / (
        3.0 * e_plane_strain * inertia
    ) + abs(total_load) * length / (shear_kappa * mu * height)

    # Standard Q1 locks severely (>90% stiffened); B-bar recovers lock-free bending.
    assert disp_std < 0.10 * disp_timoshenko
    assert disp_bbar > 0.80 * disp_timoshenko
    assert disp_bbar < 1.05 * disp_timoshenko
    assert disp_bbar / disp_std > 12.0

    # Verify B-bar residual equilibrium on solved displacement through CellResidualAction.
    def bbar_kernel(
        values: tuple[Array, ...],
        gradients: tuple[Array, ...],
        points: Array,
        weights: Array,
        test_basis: Array,
        test_gradients: Array,
        context: FiniteElementExecutionContext,
    ) -> Array:
        del values, points, test_basis, context
        avg = cell_averaged_basis_gradients(test_gradients, weights)
        _, cell_res = b_bar_elasticity_stress_and_residual(
            gradients[0], lam, mu, weights, test_gradients, avg
        )
        return cell_res

    bbar_form = FiniteElementForm(
        "b-bar-beam",
        ("u",),
        (CellResidualAction("u", ("u",), bbar_kernel, action_id="b-bar-elasticity"),),
    )
    compiled = compile_finite_element_problem(
        bbar_form,
        discretization,
        execution_policy=FiniteElementExecutionPolicy(realization="matrix_free"),
    )
    res = np.asarray(
        compiled.residual(jnp.asarray(u_bbar.reshape((-1, 2)), dtype=jnp.float64)),
        dtype=np.float64,
    ).reshape((-1,))
    np.testing.assert_allclose(res[free_dofs], force[free_dofs], rtol=1e-9, atol=1e-9)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["plane-strain-2d", "3d"])
@pytest.mark.parametrize(
    "formulation",
    ["coupled_log", "decoupled_isochoric"],
    ids=["coupled-log", "decoupled-isochoric"],
)
def test_f_bar_zero_blend_matches_local_functional_residual_and_tangent(
    dimension: int,
    formulation: NeoHookeanFormulation,
) -> None:
    mesh = (
        _quad_grid_mesh(2, 2, distort_interior=True)
        if dimension == 2
        else _hex_grid_mesh(1, 1, 1)
    )
    discretization = _vector_discretization(mesh, degree=1)
    parameters = NeoHookeanParameters.from_shear_bulk(3.2, 14.5)
    zero_blend_plan = FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=0.0)
    policy = FiniteElementExecutionPolicy(realization="matrix_free")

    form_func = neo_hookean_form("u", parameters, formulation=formulation)
    form_fbar0 = neo_hookean_form(
        "u", parameters, formulation=formulation, stabilization=zero_blend_plan
    )
    compiled_func = compile_finite_element_problem(
        form_func, discretization, execution_policy=policy
    )
    compiled_fbar0 = compile_finite_element_problem(
        form_fbar0, discretization, execution_policy=policy
    )

    rng = np.random.default_rng(100 + dimension)
    state = jnp.asarray(
        rng.normal(scale=0.06, size=compiled_func.state_space.zeros().shape),
        dtype=jnp.float64,
    )
    res_func = compiled_func.residual(state)
    res_fbar0 = compiled_fbar0.residual(state)
    np.testing.assert_allclose(res_fbar0, res_func, rtol=1e-12, atol=1e-12)

    jac_func = jax.jacfwd(compiled_func.residual)(state)
    jac_fbar0 = jax.jacfwd(compiled_fbar0.residual)(state)
    np.testing.assert_allclose(jac_fbar0, jac_func, rtol=1e-11, atol=1e-11)

    # Also verify point-callable SpatialNeoHookeanModuli through FBarHyperelasticKernel.
    def mu_field(points: Array, args: object) -> Array:
        scale = (
            jnp.asarray(1.0, dtype=points.dtype)
            if args is None
            else jnp.asarray(args, dtype=points.dtype)
        )
        return scale * (2.5 + 0.4 * points[..., 0])

    def bulk_field(points: Array, args: object) -> Array:
        del args
        return 12.0 + 1.5 * points[..., 1]

    spatial = SpatialNeoHookeanModuli(
        mu_field,
        bulk_field,
        second_kind="bulk_modulus",
        shear_coefficient_id="spatial-mu",
        second_coefficient_id="spatial-bulk",
    )
    spatial_func = compile_finite_element_problem(
        neo_hookean_form("u", spatial, formulation=formulation),
        discretization,
        execution_policy=policy,
    )
    spatial_fbar0 = compile_finite_element_problem(
        neo_hookean_form(
            "u", spatial, formulation=formulation, stabilization=zero_blend_plan
        ),
        discretization,
        execution_policy=policy,
    )
    user_scale = jnp.asarray(1.25, dtype=jnp.float64)
    np.testing.assert_allclose(
        spatial_fbar0.residual(state, user_scale),
        spatial_func.residual(state, user_scale),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["plane-strain-2d", "3d"])
def test_f_bar_plane_strain_determinant_and_constant_gradient_patch_test(
    dimension: int,
) -> None:
    rng = np.random.default_rng(700 + dimension)
    cells, quadrature = 2, 4
    eye = jnp.broadcast_to(
        jnp.eye(dimension, dtype=jnp.float64), (cells, quadrature, dimension, dimension)
    )
    deformation = eye + jnp.asarray(
        rng.normal(scale=0.08, size=(cells, quadrature, dimension, dimension)),
        dtype=jnp.float64,
    )
    weights = jnp.asarray(0.5 + rng.uniform(size=(cells, quadrature)), dtype=jnp.float64)
    j_q = jnp.linalg.det(deformation)
    j_0 = jnp.sum(weights * j_q, axis=-1) / jnp.sum(weights, axis=-1)

    for blend in (0.0, 0.4, 1.0):
        f_bar, admissible = f_bar_deformation_gradient(deformation, weights, blend=blend)
        assert bool(jnp.all(admissible))
        j_bar_expected = blend * j_0[:, None] + (1.0 - blend) * j_q
        np.testing.assert_allclose(
            jnp.linalg.det(f_bar), j_bar_expected, rtol=1e-14, atol=1e-14
        )
        if dimension == 2:
            embedded = plane_strain_embedding(f_bar)
            np.testing.assert_allclose(
                embedded[..., 2, 2],
                jnp.ones((cells, quadrature), dtype=jnp.float64),
                rtol=0.0,
                atol=0.0,
            )
            kin = finite_strain_kinematics(f_bar)
            np.testing.assert_allclose(
                kin.jacobian, j_bar_expected, rtol=1e-14, atol=1e-14
            )

    # Constant-deformation-gradient finite-strain patch test on distorted Q1 mesh.
    mesh = (
        _quad_grid_mesh(2, 2, distort_interior=True)
        if dimension == 2
        else _hex_grid_mesh(2, 2, 2, distort_interior=True)
    )
    discretization = _vector_discretization(mesh, degree=1)
    coords = np.asarray(mesh.coordinates, dtype=np.float64)
    is_boundary = np.any((coords <= 1e-12) | (coords >= 1.0 - 1e-12), axis=1)
    interior_nodes = np.flatnonzero(~is_boundary)
    assert interior_nodes.size >= 1

    f0 = (
        np.asarray([[1.14, 0.11], [-0.07, 0.93]], dtype=np.float64)
        if dimension == 2
        else np.asarray(
            [[1.12, 0.08, -0.03], [-0.05, 0.95, 0.06], [0.02, -0.04, 1.07]],
            dtype=np.float64,
        )
    )
    u_patch = jnp.asarray(
        coords @ (f0 - np.eye(dimension, dtype=np.float64)).T, dtype=jnp.float64
    )
    geometry = discretization.block_geometries[0][0]
    cell_dofs = np.asarray(discretization.dof_maps[0].cell_dofs[0], dtype=np.int32)
    f0_arr = jnp.asarray(f0, dtype=jnp.float64)
    parameters = NeoHookeanParameters.from_shear_bulk(2.0, 200.0)
    policy = FiniteElementExecutionPolicy(realization="matrix_free")
    for formulation, piola_fn in (
        ("coupled_log", phx.operators.mechanics.neo_hookean_first_piola),
        (
            "decoupled_isochoric",
            phx.operators.mechanics.decoupled_neo_hookean_first_piola,
        ),
    ):
        form_fbar = neo_hookean_form(
            "u",
            parameters,
            formulation=formulation,
            stabilization=FiniteElementVolumetricStabilizationPlan("f_bar"),
        )
        compiled_fbar = compile_finite_element_problem(
            form_fbar, discretization, execution_policy=policy
        )
        res_fbar = compiled_fbar.residual(u_patch)
        piola_exact = piola_fn(f0_arr, parameters)[:dimension, :dimension]
        expected_cell_res = ein.contract(
            "cq,ij,cqaj->cai",
            geometry.physical_weights,
            piola_exact,
            geometry.physical_gradients,
        )
        expected_global_res = np.zeros_like(coords)
        np.add.at(
            expected_global_res,
            cell_dofs,
            np.asarray(expected_cell_res, dtype=np.float64),
        )
        np.testing.assert_allclose(res_fbar, expected_global_res, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(res_fbar[interior_nodes], 0.0, atol=1e-13)


@pytest.mark.strict_jax
def test_f_bar_inadmissibility_never_repaired_and_b_bar_refused() -> None:
    weights = jnp.asarray([[0.25, 0.25, 0.25, 0.25]], dtype=jnp.float64)
    pos_f = jnp.asarray([[1.2, 0.0], [0.0, 1.2]], dtype=jnp.float64)
    neg_f = jnp.asarray([[-0.3, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    zero_f = jnp.asarray([[0.0, 0.0], [0.0, 1.0]], dtype=jnp.float64)

    # Case A: one point inverted (J_q < 0) while cell average J_0 > 0 -> never repaired!
    f_one_bad = jnp.stack((pos_f, pos_f, pos_f, neg_f), axis=0)[None]
    f_bar_a, adm_a = f_bar_deformation_gradient(f_one_bad, weights, blend=1.0)
    assert bool(adm_a[0, 0])
    assert not bool(adm_a[0, 3])
    assert bool(jnp.all(jnp.isfinite(f_bar_a[0, :3])))
    assert bool(jnp.all(jnp.isnan(f_bar_a[0, 3])))

    # Zero-determinant point is also inadmissible.
    f_zero_pt = jnp.stack((pos_f, pos_f, pos_f, zero_f), axis=0)[None]
    f_bar_zero, adm_zero = f_bar_deformation_gradient(f_zero_pt, weights, blend=1.0)
    assert not bool(adm_zero[0, 3])
    assert bool(jnp.all(jnp.isnan(f_bar_zero[0, 3])))

    # Case B: cell average J_0 <= 0 even though point 0 has J_q > 0 -> entire cell inadmissible!
    strong_neg = jnp.asarray([[-2.0, 0.0], [0.0, 1.0]], dtype=jnp.float64)
    f_bad_cell = jnp.stack((pos_f, strong_neg, strong_neg, strong_neg), axis=0)[None]
    f_bar_b, adm_b = f_bar_deformation_gradient(f_bad_cell, weights, blend=1.0)
    assert not bool(jnp.any(adm_b))
    assert bool(jnp.all(jnp.isnan(f_bar_b)))

    # Case C: mixed valid cell + inverted cell preserves finite AD tangent on valid cell.
    valid_cell = jnp.broadcast_to(pos_f[None, None], (1, 4, 2, 2))
    mixed_f = jnp.concatenate((valid_cell, f_bad_cell), axis=0)
    mixed_w = jnp.concatenate((weights, weights), axis=0)
    mixed_fbar, mixed_adm = f_bar_deformation_gradient(mixed_f, mixed_w, blend=1.0)
    assert bool(jnp.all(mixed_adm[0]))
    assert not bool(jnp.any(mixed_adm[1]))
    assert bool(jnp.all(jnp.isfinite(mixed_fbar[0])))
    assert bool(jnp.all(jnp.isnan(mixed_fbar[1])))

    jac_valid_cell = jax.jacfwd(
        lambda val: f_bar_deformation_gradient(val, mixed_w, blend=1.0)[0][0]
    )(mixed_f)
    assert bool(jnp.all(jnp.isfinite(jac_valid_cell[:, :, :, :, 0])))

    # Inverted element produces NaN residual through FBarHyperelasticKernel.
    parameters = NeoHookeanParameters.from_shear_bulk(3.0, 12.0)
    kernel = FBarHyperelasticKernel(
        parameters,
        formulation="decoupled_isochoric",
        stabilization=FiniteElementVolumetricStabilizationPlan("f_bar"),
    )
    eye_cell = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (1, 4, 2, 2))
    bad_grad_coord_comp = jnp.swapaxes(f_one_bad - eye_cell, -1, -2)
    dummy_points = jnp.zeros((1, 4, 2), dtype=jnp.float64)
    dummy_basis = jnp.ones((4, 4), dtype=jnp.float64) * 0.25
    dummy_test_grad = jnp.ones((1, 4, 4, 2), dtype=jnp.float64) * 0.5
    residual = kernel(
        (jnp.zeros((1, 4, 2), dtype=jnp.float64),),
        (bad_grad_coord_comp,),
        dummy_points,
        weights,
        dummy_basis,
        dummy_test_grad,
        FiniteElementExecutionContext(None),
    )
    assert bool(jnp.all(jnp.isnan(residual)))

    # B-bar stabilization is refused for finite-strain neo-Hookean hyperelasticity.
    bbar_plan = FiniteElementVolumetricStabilizationPlan("b_bar")
    with pytest.raises(ValueError, match="B-bar"):
        neo_hookean_form("u", parameters, stabilization=bbar_plan)
    with pytest.raises(ValueError, match="B-bar"):
        FBarHyperelasticKernel(parameters, stabilization=bbar_plan)
    with pytest.raises(ValueError, match="F-bar"):
        FBarHyperelasticKernel(
            parameters,
            stabilization=FiniteElementVolumetricStabilizationPlan("none"),
        )


@pytest.mark.strict_jax
def test_f_bar_near_incompressible_q1_bending_lock_free() -> None:
    # Cook's membrane finite-strain near-incompressible bending benchmark (kappa / mu = 500).
    mesh_q1 = _cooks_membrane_mesh(4, 4)
    mesh_q2 = _cooks_membrane_mesh(3, 3)
    disc_q1 = _vector_discretization(mesh_q1, degree=1)
    disc_q2 = _vector_discretization(mesh_q2, degree=2)

    parameters = NeoHookeanParameters.from_shear_bulk(1.0, 500.0)
    policy = FiniteElementExecutionPolicy(realization="matrix_free")
    compiled_q1_std = compile_finite_element_problem(
        neo_hookean_form("u", parameters, formulation="decoupled_isochoric"),
        disc_q1,
        execution_policy=policy,
    )
    compiled_q1_fbar = compile_finite_element_problem(
        neo_hookean_form(
            "u",
            parameters,
            formulation="decoupled_isochoric",
            stabilization=FiniteElementVolumetricStabilizationPlan("f_bar"),
        ),
        disc_q1,
        execution_policy=policy,
    )
    compiled_q2_ref = compile_finite_element_problem(
        neo_hookean_form("u", parameters, formulation="decoupled_isochoric"),
        disc_q2,
        execution_policy=policy,
    )

    def build_load_and_free_mask(
        discretization: FiniteElementDiscretization,
        total_shear: float,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        node_coords = np.asarray(
            discretization.dof_maps[0].dof_coordinates, dtype=np.float64
        )
        clamped = node_coords[:, 0] <= 1e-12
        free_mask = ~np.repeat(clamped, 2)
        right_nodes = np.flatnonzero(node_coords[:, 0] >= 4.8 - 1e-12)
        order = np.argsort(node_coords[right_nodes, 1])
        ordered = right_nodes[order]
        y_vals = node_coords[ordered, 1]
        edge_len = float(y_vals[-1] - y_vals[0])
        nodal_weights = np.zeros((ordered.size,), dtype=np.float64)
        for idx in range(ordered.size - 1):
            dy = float(y_vals[idx + 1] - y_vals[idx])
            nodal_weights[idx] += 0.5 * dy
            nodal_weights[idx + 1] += 0.5 * dy
        force = np.zeros((node_coords.shape[0] * 2,), dtype=np.float64)
        for node, weight in zip(ordered, nodal_weights, strict=True):
            force[2 * node + 1] = total_shear * (weight / edge_len)
        top_right_node = int(ordered[-1])
        return free_mask, force, top_right_node

    total_shear = 0.25
    free_q1, force_q1, tip_q1 = build_load_and_free_mask(disc_q1, total_shear)
    free_q2, force_q2, tip_q2 = build_load_and_free_mask(disc_q2, total_shear)

    u_q1_std, res_std = _solve_free_newton(compiled_q1_std, free_q1, force_q1)
    u_q1_fbar, res_fbar = _solve_free_newton(compiled_q1_fbar, free_q1, force_q1)
    u_q2_ref, res_ref = _solve_free_newton(compiled_q2_ref, free_q2, force_q2)

    assert res_std < 1e-10
    assert res_fbar < 1e-10
    assert res_ref < 1e-10

    disp_std = float(u_q1_std[tip_q1, 1])
    disp_fbar = float(u_q1_fbar[tip_q1, 1])
    disp_ref = float(u_q2_ref[tip_q2, 1])

    # Standard Q1 locks severely under kappa/mu = 500; F-bar Q1 unlocks and approaches Q2.
    assert disp_ref > 0.8
    assert disp_std < 0.55 * disp_ref
    assert disp_fbar > 0.85 * disp_ref
    assert disp_fbar < 1.15 * disp_ref
    assert abs(disp_fbar - disp_ref) < 0.25 * abs(disp_std - disp_ref)


@pytest.mark.parametrize("dimension", [2, 3], ids=["bbar-form-2d", "bbar-form-3d"])
def test_linear_elasticity_form_b_bar_patch_test_and_sparse_residual_parity(
    dimension: int,
) -> None:
    mesh = (
        _quad_grid_mesh(2, 2, distort_interior=True)
        if dimension == 2
        else _hex_grid_mesh(2, 2, 2, distort_interior=True)
    )
    discretization = _vector_discretization(mesh, degree=1)
    lam, mu = 400.0, 2.5
    bbar_plan = FiniteElementVolumetricStabilizationPlan("b_bar")
    form = linear_elasticity_form("u", lam, mu, stabilization=bbar_plan)

    # Constant-strain patch test via sparse linear_system + Dirichlet elimination.
    coords = np.asarray(discretization.dof_maps[0].dof_coordinates, dtype=np.float64)
    affine = (
        np.asarray([[0.04, -0.02], [0.03, -0.015]], dtype=np.float64)
        if dimension == 2
        else np.asarray(
            [[0.04, -0.02, 0.01], [0.03, -0.015, 0.02], [-0.01, 0.025, 0.02]],
            dtype=np.float64,
        )
    )
    shift = np.linspace(0.01, 0.01 * dimension, dimension, dtype=np.float64)
    u_exact = coords @ affine.T + shift[None, :]
    boundary = np.any((coords <= 1e-12) | (coords >= 1.0 - 1e-12), axis=1)
    assert int(np.count_nonzero(~boundary)) >= 1

    constrained = compile_finite_element_problem(
        form,
        discretization,
        constraint=phx.discretization.dirichlet_constraint(
            discretization, "u", boundary_mask=boundary
        ),
        dirichlet_values=np.where(boundary[:, None], u_exact, 0.0),
    )
    system, rhs = constrained.linear_system(storage="sparse")
    assert isinstance(system.operator, phx.sparse.SparseCoordinateOperator)
    k_free = constrained.to_scipy_csr().toarray()
    np.testing.assert_allclose(k_free, k_free.T, rtol=1e-12, atol=1e-12)
    u_free = np.linalg.solve(k_free, np.asarray(rhs, dtype=np.float64).reshape((-1,)))
    u_solved = np.asarray(
        constrained.expand(
            jnp.asarray(u_free, dtype=jnp.float64).reshape(
                constrained.state_space.zeros().shape
            )
        ),
        dtype=np.float64,
    )
    np.testing.assert_allclose(u_solved, u_exact, rtol=1e-12, atol=1e-12)
    res_free = constrained.residual(
        jnp.asarray(u_free, dtype=jnp.float64).reshape(
            constrained.state_space.zeros().shape
        )
    )
    np.testing.assert_allclose(res_free, 0.0, atol=1e-11)

    # Exact matrix-free residual == sparse K @ u on unconstrained problem.
    compiled_sparse = compile_finite_element_problem(
        form,
        discretization,
        execution_policy=FiniteElementExecutionPolicy(realization="sparse"),
    )
    compiled_mf = compile_finite_element_problem(
        form,
        discretization,
        execution_policy=FiniteElementExecutionPolicy(realization="matrix_free"),
    )
    rng = np.random.default_rng(314 + dimension)
    u_rand = jnp.asarray(
        rng.normal(scale=0.1, size=compiled_mf.state_space.zeros().shape),
        dtype=jnp.float64,
    )
    res_mf = compiled_mf.residual(u_rand)
    res_sparse_mv = compiled_sparse.affine_operator().mv(u_rand)
    k_csr = compiled_sparse.to_scipy_csr()
    res_csr = (k_csr @ np.asarray(u_rand, dtype=np.float64).reshape((-1,))).reshape(
        u_rand.shape
    )
    np.testing.assert_allclose(res_mf, res_sparse_mv, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_mf, res_csr, rtol=1e-12, atol=1e-12)


def test_linear_elasticity_form_b_bar_bending_lock_free_and_refusals() -> None:
    length = 4.0
    height = 1.0
    mesh = _quad_grid_mesh(8, 2, length_x=length, length_y=height)
    discretization = _vector_discretization(mesh, degree=1)

    young = 100.0
    poisson = 0.4999
    mu = young / (2.0 * (1.0 + poisson))
    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))

    # F-bar stabilization is refused on linear_elasticity_form.
    with pytest.raises(ValueError, match="F-bar"):
        linear_elasticity_form(
            "u",
            lam,
            mu,
            stabilization=FiniteElementVolumetricStabilizationPlan("f_bar"),
        )
    with pytest.raises(TypeError, match="FiniteElementVolumetricStabilizationPlan"):
        linear_elasticity_form(
            "u",
            lam,
            mu,
            stabilization="b_bar",  # ty: ignore[invalid-argument-type]
        )
    bad_mu_prob = compile_finite_element_problem(
        linear_elasticity_form("u", 10.0, -1.0),
        discretization,
        execution_policy=FiniteElementExecutionPolicy(realization="matrix_free"),
    )
    with pytest.raises(RuntimeError, match="shear_modulus > 0"):
        bad_mu_prob.residual(bad_mu_prob.state_space.zeros())
    bad_bulk_prob = compile_finite_element_problem(
        linear_elasticity_form("u", -2.5, 1.0),
        discretization,
        execution_policy=FiniteElementExecutionPolicy(realization="matrix_free"),
    )
    with pytest.raises(RuntimeError, match="shear_modulus > 0"):
        bad_bulk_prob.residual(bad_bulk_prob.state_space.zeros())

    coords = np.asarray(discretization.dof_maps[0].dof_coordinates, dtype=np.float64)
    clamped = coords[:, 0] <= 1e-12
    tip_nodes = np.flatnonzero(coords[:, 0] >= length - 1e-12)
    order = np.argsort(coords[tip_nodes, 1])
    ordered_tip = tip_nodes[order]
    tip_y = coords[ordered_tip, 1]
    tip_weights = np.zeros((ordered_tip.size,), dtype=np.float64)
    for idx in range(ordered_tip.size - 1):
        dy = float(tip_y[idx + 1] - tip_y[idx])
        tip_weights[idx] += 0.5 * dy
        tip_weights[idx + 1] += 0.5 * dy

    total_load = -1.0
    force_full = np.zeros((coords.shape[0], 2), dtype=np.float64)
    for node, weight in zip(ordered_tip, tip_weights, strict=True):
        force_full[node, 1] = total_load * (weight / height)
    free_dofs = np.flatnonzero(~np.repeat(clamped, 2))
    force_free = force_full.reshape((-1,))[free_dofs]

    constraint = phx.discretization.dirichlet_constraint(
        discretization, "u", boundary_mask=clamped
    )
    prob_std = compile_finite_element_problem(
        linear_elasticity_form("u", lam, mu),
        discretization,
        constraint=constraint,
        dirichlet_values=0.0,
    )
    prob_bbar = compile_finite_element_problem(
        linear_elasticity_form(
            "u",
            lam,
            mu,
            stabilization=FiniteElementVolumetricStabilizationPlan("b_bar"),
        ),
        discretization,
        constraint=constraint,
        dirichlet_values=0.0,
    )

    u_std_free = np.linalg.solve(prob_std.to_scipy_csr().toarray(), force_free)
    u_bbar_free = np.linalg.solve(prob_bbar.to_scipy_csr().toarray(), force_free)
    u_std_full = np.asarray(
        prob_std.expand(
            jnp.asarray(u_std_free, dtype=jnp.float64).reshape(
                prob_std.state_space.zeros().shape
            )
        ),
        dtype=np.float64,
    )
    u_bbar_full = np.asarray(
        prob_bbar.expand(
            jnp.asarray(u_bbar_free, dtype=jnp.float64).reshape(
                prob_bbar.state_space.zeros().shape
            )
        ),
        dtype=np.float64,
    )

    mid_tip_node = int(ordered_tip[ordered_tip.size // 2])
    disp_std = abs(float(u_std_full[mid_tip_node, 1]))
    disp_bbar = abs(float(u_bbar_full[mid_tip_node, 1]))

    e_plane_strain = young / (1.0 - poisson**2)
    inertia = (height**3) / 12.0
    disp_timoshenko = abs(total_load) * (length**3) / (
        3.0 * e_plane_strain * inertia
    ) + abs(total_load) * length / ((5.0 / 6.0) * mu * height)

    assert disp_std < 0.10 * disp_timoshenko
    assert disp_bbar > 0.80 * disp_timoshenko
    assert disp_bbar < 1.05 * disp_timoshenko
    assert disp_bbar / disp_std > 12.0

    # Matrix-free residual on the solved displacement reproduces applied tip load.
    res_bbar = np.asarray(
        prob_bbar.residual(
            jnp.asarray(u_bbar_free, dtype=jnp.float64).reshape(
                prob_bbar.state_space.zeros().shape
            )
        ),
        dtype=np.float64,
    ).reshape((-1,))
    np.testing.assert_allclose(res_bbar, force_free, rtol=1e-9, atol=1e-9)


def test_spatially_varying_linear_elasticity_residual_sparse_and_identity() -> None:
    mesh = _quad_grid_mesh(3, 2, distort_interior=True)
    field_u = phx.discretization.FiniteElementFieldSpec(
        "u",
        phx.discretization.lagrange_element("quadrilateral", 1),
        component_shape=(2,),
    )
    field_rho = phx.discretization.FiniteElementFieldSpec(
        "rho",
        phx.discretization.lagrange_element("quadrilateral", 1),
        component_shape=(),
    )
    discretization = phx.discretization.FiniteElementPlan(
        mesh, (field_u, field_rho)
    ).prepare()

    geometry = discretization.block_geometries[0][0]
    n_cells = geometry.physical_weights.shape[0]
    support_id = discretization.support.support_id
    entity_set_id = discretization.cell_domain.entity_set_id
    rho_space_id = discretization.field_spaces[1].field_space_id
    default_quad_rule = phx.integration.ReferenceQuadrilateralRule()
    n_quad = default_quad_rule.materialize().weights.shape[0]

    rng = np.random.default_rng(2026)
    u_rand = jnp.asarray(
        rng.normal(scale=0.1, size=(discretization.dof_maps[0].global_dof_count, 2)),
        dtype=jnp.float64,
    )

    def lam_point_fn(points: Array, ctx: object) -> Array:
        del ctx
        return 12.0 + 3.5 * points[..., 0] + 1.5 * points[..., 1]

    def mu_point_fn(points: Array, ctx: object) -> Array:
        del ctx
        return 2.0 + 0.8 * points[..., 0] + 0.4 * points[..., 1]

    lam_cell_arr = jnp.asarray(
        10.0 + 4.0 * rng.uniform(size=(n_cells,)), dtype=jnp.float64
    )
    mu_cell_arr = jnp.asarray(1.5 + 1.2 * rng.uniform(size=(n_cells,)), dtype=jnp.float64)
    lam_quad_arr = jnp.asarray(
        15.0 + 5.0 * rng.uniform(size=(n_cells, n_quad)), dtype=jnp.float64
    )
    mu_quad_arr = jnp.asarray(
        2.0 + 1.0 * rng.uniform(size=(n_cells, n_quad)), dtype=jnp.float64
    )
    lam_dof_arr = jnp.asarray(
        11.0 + 3.0 * rng.uniform(size=(discretization.dof_maps[1].global_dof_count,)),
        dtype=jnp.float64,
    )
    mu_dof_arr = jnp.asarray(
        1.8 + 0.9 * rng.uniform(size=(discretization.dof_maps[1].global_dof_count,)),
        dtype=jnp.float64,
    )

    cases = (
        (
            "point-callable",
            coefficient(lam_point_fn, coefficient_id="lam-point-a"),
            coefficient(mu_point_fn, coefficient_id="mu-point-a"),
        ),
        (
            "cell-array",
            coefficient(
                lam_cell_arr,
                location="cell",
                support_id=support_id,
                entity_set_id=entity_set_id,
            ),
            coefficient(
                mu_cell_arr,
                location="cell",
                support_id=support_id,
                entity_set_id=entity_set_id,
            ),
        ),
        (
            "quadrature-array",
            coefficient(
                lam_quad_arr,
                location="quadrature",
                support_id=support_id,
                entity_set_id=entity_set_id,
                rule_id=_rule_id(default_quad_rule),
            ),
            coefficient(
                mu_quad_arr,
                location="quadrature",
                support_id=support_id,
                entity_set_id=entity_set_id,
                rule_id=_rule_id(default_quad_rule),
            ),
        ),
        (
            "dof-array",
            coefficient(
                lam_dof_arr,
                location="dof",
                support_id=support_id,
                field_space_id=rho_space_id,
            ),
            coefficient(
                mu_dof_arr,
                location="dof",
                support_id=support_id,
                field_space_id=rho_space_id,
            ),
        ),
    )

    bbar_plan = FiniteElementVolumetricStabilizationPlan("b_bar")
    for _, lam_coeff, mu_coeff in cases:
        for plan in (None, bbar_plan):
            form = linear_elasticity_form("u", lam_coeff, mu_coeff, stabilization=plan)
            prob_sparse = compile_finite_element_problem(
                form,
                discretization,
                execution_policy=FiniteElementExecutionPolicy(realization="sparse"),
            )
            prob_mf = compile_finite_element_problem(
                form,
                discretization,
                execution_policy=FiniteElementExecutionPolicy(realization="matrix_free"),
            )
            res_mf = prob_mf.residual(u_rand)
            sparse_op = prob_sparse.affine_operator()
            res_sparse_mv = sparse_op.mv(u_rand)
            k_dense = prob_sparse.to_scipy_csr().toarray()
            res_csr = (
                k_dense @ np.asarray(u_rand, dtype=np.float64).reshape((-1,))
            ).reshape(u_rand.shape)

            np.testing.assert_allclose(res_mf, res_sparse_mv, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(res_mf, res_csr, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(k_dense, k_dense.T, rtol=1e-12, atol=1e-12)
            eigvals = np.linalg.eigvalsh(k_dense)
            assert float(eigvals[0]) >= -1e-11 * float(eigvals[-1])

    # Identity sensitivity: changing moduli or stabilization changes form_id & operator_id.
    form_base = linear_elasticity_form("u", 10.0, 2.0)
    form_explicit_none = linear_elasticity_form(
        "u", 10.0, 2.0, stabilization=FiniteElementVolumetricStabilizationPlan("none")
    )
    form_diff_lam = linear_elasticity_form("u", 12.0, 2.0)
    form_diff_mu = linear_elasticity_form("u", 10.0, 2.5)
    form_bbar = linear_elasticity_form("u", 10.0, 2.0, stabilization=bbar_plan)
    form_point_a = linear_elasticity_form(
        "u",
        coefficient(lam_point_fn, coefficient_id="lam-point-a"),
        coefficient(mu_point_fn, coefficient_id="mu-point-a"),
    )
    form_point_b = linear_elasticity_form(
        "u",
        coefficient(lam_point_fn, coefficient_id="lam-point-b"),
        coefficient(mu_point_fn, coefficient_id="mu-point-a"),
    )

    assert form_base.form_id == form_explicit_none.form_id
    sparse_base = compile_finite_element_problem(form_base, discretization)
    sparse_none = compile_finite_element_problem(form_explicit_none, discretization)
    assert (
        sparse_base.affine_operator().operator_id
        == sparse_none.affine_operator().operator_id
    )

    distinct_forms = (
        form_base,
        form_diff_lam,
        form_diff_mu,
        form_bbar,
        form_point_a,
        form_point_b,
    )
    form_ids = [item.form_id for item in distinct_forms]
    assert len(set(form_ids)) == len(distinct_forms)
    op_ids = [
        compile_finite_element_problem(item, discretization).affine_operator().operator_id
        for item in distinct_forms
    ]
    assert len(set(op_ids)) == len(distinct_forms)

    # FBarHyperelasticKernel form_id also reflects moduli and f_bar_blend changes.
    fbar_form_a = neo_hookean_form(
        "u",
        NeoHookeanParameters.from_shear_bulk(2.0, 20.0),
        stabilization=FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=1.0),
    )
    fbar_form_b = neo_hookean_form(
        "u",
        NeoHookeanParameters.from_shear_bulk(2.0, 20.0),
        stabilization=FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=0.5),
    )
    fbar_form_c = neo_hookean_form(
        "u",
        NeoHookeanParameters.from_shear_bulk(3.0, 20.0),
        stabilization=FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=1.0),
    )
    assert len({fbar_form_a.form_id, fbar_form_b.form_id, fbar_form_c.form_id}) == 3


@pytest.mark.strict_jax
def test_local_functional_hyperelastic_residual_under_strict_jax() -> None:
    mesh = _quad_grid_mesh(2, 2, distort_interior=True)
    discretization = _vector_discretization(mesh, degree=1)
    parameters = NeoHookeanParameters.from_shear_bulk(3.0, 15.0)
    policy = FiniteElementExecutionPolicy(realization="matrix_free")
    rng = np.random.default_rng(99)
    state = jnp.asarray(
        rng.normal(scale=0.05, size=(discretization.dof_maps[0].global_dof_count, 2)),
        dtype=jnp.float64,
    )

    for formulation in ("coupled_log", "decoupled_isochoric"):
        form = neo_hookean_form("u", parameters, formulation=formulation)
        compiled = compile_finite_element_problem(
            form, discretization, execution_policy=policy
        )
        energy = compiled.potential(state)
        val, val_res = compiled.value_and_residual(state)
        res = compiled.residual(state)
        jac = jax.jacfwd(compiled.residual)(state)

        assert bool(jnp.isfinite(energy))
        np.testing.assert_allclose(val, energy, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(val_res, res, rtol=1e-13, atol=1e-13)
        assert bool(jnp.all(jnp.isfinite(jac)))

    # Matrix-free spatially varying B-bar linear elasticity also passes strict_jax.
    bbar_spatial = linear_elasticity_form(
        "u",
        coefficient(
            lambda pts, ctx: 25.0 + 3.0 * pts[..., 0], coefficient_id="strict-lam"
        ),
        coefficient(lambda pts, ctx: 2.0 + 0.5 * pts[..., 1], coefficient_id="strict-mu"),
        stabilization=FiniteElementVolumetricStabilizationPlan("b_bar"),
    )
    compiled_bbar = compile_finite_element_problem(
        bbar_spatial, discretization, execution_policy=policy
    )
    bbar_res = compiled_bbar.residual(state)
    assert bool(jnp.all(jnp.isfinite(bbar_res)))


def test_wave2_fem_public_exports_match_between_equations_and_fem() -> None:
    expected = (
        "ExteriorNitscheAction",
        "ExteriorNitscheVariant",
        "GhostPenaltyFacetAction",
        "NitscheGeometryMode",
        "NitscheNormalProjector",
        "NitscheProjectorMode",
        "NitscheSymmetryTangentMode",
        "diffusion_nitsche_flux",
        "linear_elasticity_nitsche_flux",
        "normal_projector",
        "PreparedFiniteElementTangent",
        "assemble_finite_element_tangent",
        "plan_finite_element_tangent",
        "refresh_finite_element_tangent",
        "FBarHyperelasticKernel",
        "FiniteElementVolumetricStabilizationKind",
        "FiniteElementVolumetricStabilizationPlan",
        "NeoHookeanSecondModulusKind",
        "SpatialNeoHookeanModuli",
        "b_bar_elasticity_cell_stiffness",
        "b_bar_elasticity_stress_and_residual",
        "b_bar_modified_basis_gradients",
        "b_bar_strain_gradient",
        "cell_averaged_basis_gradients",
        "f_bar_deformation_gradient",
    )
    for name in expected:
        assert name in phx.equations.__all__
        assert name in phx.equations.fem.__all__
        assert getattr(phx.equations, name) is getattr(phx.equations.fem, name)


def test_cutfem_padded_invalid_quad_slots_with_nan_or_negative_moduli_are_masked() -> (
    None
):
    """Padded invalid EmbeddedQuadrature slots with NaN/negative moduli never fail or poison results."""
    from phydrax.discretization.fem._unfitted import prepare_cut_finite_element_plan

    mesh = _quad_grid_mesh(2, 2)
    discretization = _vector_discretization(mesh, degree=1)
    cut_plan = prepare_cut_finite_element_plan(
        discretization,
        lambda pts: pts[..., 0] + 0.3 * pts[..., 1] - 0.65,
        quadrature_order=2,
    )
    quad_rule = cut_plan.volume_quadrature
    valid_np = np.asarray(quad_rule.valid, dtype=np.bool_)
    assert np.any(valid_np) and np.any(~valid_np)

    lam_clean = np.full(valid_np.shape, 14.0, dtype=np.float64)
    mu_clean = np.full(valid_np.shape, 2.5, dtype=np.float64)
    lam_poisoned = np.where(valid_np, lam_clean, np.nan)
    mu_poisoned = np.where(valid_np, mu_clean, -999.0)

    support_id = discretization.support.support_id
    entity_set_id = discretization.cell_domain.entity_set_id
    rule_id = _rule_id(quad_rule)
    block = mesh.blocks[0].name
    rng = np.random.default_rng(77)
    u = jnp.asarray(
        rng.normal(scale=0.05, size=(discretization.dof_maps[0].global_dof_count, 2)),
        dtype=jnp.float64,
    )

    for plan in (None, FiniteElementVolumetricStabilizationPlan("b_bar")):
        k_clean = phx.equations._finite_element_variational.LinearElasticityKernel(
            coefficient(
                jnp.asarray(lam_clean, dtype=jnp.float64),
                location="quadrature",
                support_id=support_id,
                entity_set_id=entity_set_id,
                rule_id=rule_id,
            ),
            coefficient(
                jnp.asarray(mu_clean, dtype=jnp.float64),
                location="quadrature",
                support_id=support_id,
                entity_set_id=entity_set_id,
                rule_id=rule_id,
            ),
            stabilization=plan,
        )
        k_poisoned = phx.equations._finite_element_variational.LinearElasticityKernel(
            coefficient(
                jnp.asarray(lam_poisoned, dtype=jnp.float64),
                location="quadrature",
                support_id=support_id,
                entity_set_id=entity_set_id,
                rule_id=rule_id,
            ),
            coefficient(
                jnp.asarray(mu_poisoned, dtype=jnp.float64),
                location="quadrature",
                support_id=support_id,
                entity_set_id=entity_set_id,
                rule_id=rule_id,
            ),
            stabilization=plan,
        )
        p_clean = compile_finite_element_problem(
            FiniteElementForm(
                "clean-cut-quad",
                "u",
                (
                    CellResidualAction(
                        "u",
                        ("u",),
                        k_clean,
                        rules={block: quad_rule},
                        action_id="elast-clean",
                    ),
                ),
            ),
            discretization,
        )
        p_poisoned = compile_finite_element_problem(
            FiniteElementForm(
                "poisoned-cut-quad",
                "u",
                (
                    CellResidualAction(
                        "u",
                        ("u",),
                        k_poisoned,
                        rules={block: quad_rule},
                        action_id="elast-poisoned",
                    ),
                ),
            ),
            discretization,
        )
        res_clean = p_clean.residual(u)
        res_poisoned = p_poisoned.residual(u)
        assert bool(jnp.all(jnp.isfinite(res_poisoned)))
        np.testing.assert_allclose(res_poisoned, res_clean, rtol=1e-13, atol=1e-13)

        csr_clean = p_clean.to_scipy_csr(state=u).toarray()
        csr_poisoned = p_poisoned.to_scipy_csr(state=u).toarray()
        assert bool(np.all(np.isfinite(csr_poisoned)))
        np.testing.assert_allclose(csr_poisoned, csr_clean, rtol=1e-13, atol=1e-13)
