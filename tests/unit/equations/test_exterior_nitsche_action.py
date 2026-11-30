#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for H1 ExteriorNitscheAction and GhostPenaltyFacetAction."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.discretization import EntitySelection, FacetTraceRule, IntegrationDomain
from phydrax.discretization._cell_mesh import CellBlock, CellMesh
from phydrax.discretization.fem._unfitted import (
    DiffuseDomainPlan,
    prepare_cut_finite_element_plan,
)
from phydrax.equations.fem._exterior_nitsche import (
    diffusion_nitsche_flux,
    ExteriorNitscheAction,
    ExteriorNitscheVariant,
    GhostPenaltyFacetAction,
    linear_elasticity_nitsche_flux,
    normal_projector,
)
from phydrax.equations.fem._tangent_assembly import assemble_finite_element_tangent


la = phx.linalg


def _tri_mesh(n: int) -> CellMesh:
    xs = np.linspace(0.0, 1.0, n + 1)
    pts = np.stack(np.meshgrid(xs, xs, indexing="ij"), axis=-1).reshape((-1, 2))
    idx = np.arange((n + 1) ** 2, dtype=np.int32).reshape((n + 1, n + 1))
    a = idx[:-1, :-1].ravel()
    b = idx[1:, :-1].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[:-1, 1:].ravel()
    cells = np.concatenate((np.stack((a, b, c), -1), np.stack((a, c, d), -1)), axis=0)
    return CellMesh.from_triangles(jnp.asarray(pts), jnp.asarray(cells, dtype=np.int32))


def _quad_mesh(n: int) -> CellMesh:
    xs = np.linspace(0.0, 1.0, n + 1)
    pts = np.stack(np.meshgrid(xs, xs, indexing="ij"), axis=-1).reshape((-1, 2))
    idx = np.arange((n + 1) ** 2, dtype=np.int32).reshape((n + 1, n + 1))
    a = idx[:-1, :-1].ravel()
    b = idx[1:, :-1].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[:-1, 1:].ravel()
    cells = np.stack((a, b, c, d), axis=-1)
    return CellMesh(
        pts,
        (CellBlock("cells", "quadrilateral", cells.astype(np.int32)),),
    )


def _tet_mesh(n: int) -> CellMesh:
    xs = np.linspace(0.0, 1.0, n + 1)
    pts = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), axis=-1).reshape((-1, 3))
    idx = np.arange((n + 1) ** 3, dtype=np.int32).reshape((n + 1, n + 1, n + 1))
    tets: list[tuple[int, int, int, int]] = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                v000 = int(idx[i, j, k])
                v100 = int(idx[i + 1, j, k])
                v110 = int(idx[i + 1, j + 1, k])
                v010 = int(idx[i, j + 1, k])
                v001 = int(idx[i, j, k + 1])
                v101 = int(idx[i + 1, j, k + 1])
                v111 = int(idx[i + 1, j + 1, k + 1])
                v011 = int(idx[i, j + 1, k + 1])
                # 6-tet Kuhn decomposition of the unit cube (positive orientation).
                tets.extend(
                    (
                        (v000, v100, v110, v111),
                        (v000, v110, v010, v111),
                        (v000, v010, v011, v111),
                        (v000, v011, v001, v111),
                        (v000, v001, v101, v111),
                        (v000, v101, v100, v111),
                    )
                )
    return CellMesh(
        pts,
        (CellBlock("cells", "tetrahedron", np.asarray(tets, dtype=np.int32)),),
    )


def _hex_mesh(n: int) -> CellMesh:
    xs = np.linspace(0.0, 1.0, n + 1)
    pts = np.stack(np.meshgrid(xs, xs, xs, indexing="ij"), axis=-1).reshape((-1, 3))
    idx = np.arange((n + 1) ** 3, dtype=np.int32).reshape((n + 1, n + 1, n + 1))
    hexes: list[tuple[int, ...]] = []
    for i in range(n):
        for j in range(n):
            for k in range(n):
                hexes.append(
                    (
                        int(idx[i, j, k]),
                        int(idx[i + 1, j, k]),
                        int(idx[i + 1, j + 1, k]),
                        int(idx[i, j + 1, k]),
                        int(idx[i, j, k + 1]),
                        int(idx[i + 1, j, k + 1]),
                        int(idx[i + 1, j + 1, k + 1]),
                        int(idx[i, j + 1, k + 1]),
                    )
                )
    return CellMesh(
        pts,
        (CellBlock("cells", "hexahedron", np.asarray(hexes, dtype=np.int32)),),
    )


def _fe_space(
    mesh: CellMesh,
    kind: str,
    degree: int = 1,
    component_shape: tuple[int, ...] = (),
) -> phx.discretization.FiniteElementDiscretization:
    return phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u",
            phx.discretization.lagrange_element(kind, degree),
            component_shape=component_shape,
        ),
    ).prepare()


def _select_exterior_facets(
    space: phx.discretization.FiniteElementDiscretization,
    predicate: Callable[[np.ndarray], np.ndarray],
) -> IntegrationDomain:
    exterior = space.exterior_facet_domain
    dim = space.mesh.topological_dimension
    facet_entity_set = space.mesh.topology.entity_sets[dim - 1]
    probe = space.prepare_side_trace("u", exterior, rule=FacetTraceRule(points=2))
    sites = np.asarray(probe.sites)
    selected = np.all(predicate(sites), axis=1)
    mask = np.zeros((facet_entity_set.count,), dtype=np.bool_)
    mask[np.asarray(exterior.entity_indices, dtype=np.int32)[selected]] = True
    return space.integration_domain(
        "exterior_facet", EntitySelection(facet_entity_set, mask)
    )


def _dense_jacobian(
    problem: phx.equations.CompiledFiniteElementProblem,
    state: Array,
) -> np.ndarray:
    flat0 = state.reshape((-1,))
    return np.asarray(
        jax.jacfwd(
            lambda flat: problem.residual(flat.reshape(state.shape)).reshape((-1,))
        )(flat0)
    )


def test_exterior_nitsche_and_ghost_penalty_validation() -> None:
    space = _fe_space(_tri_mesh(2), "triangle")
    flux = diffusion_nitsche_flux(1.0)
    plan = prepare_cut_finite_element_plan(
        space, lambda pts: pts[..., 0] - 0.5, quadrature_order=2
    )
    diffuse = DiffuseDomainPlan(0.1)
    sdf = np.asarray(space.mesh.coordinates)[:, 0] - 0.5

    # Mutually exclusive modes must fail closed.
    with pytest.raises(ValueError, match="cannot combine"):
        ExteriorNitscheAction(
            "u",
            0.0,
            flux,
            10.0,
            flux_id="diff",
            surface_quadrature=plan.surface_quadrature,
            diffuse_plan=diffuse,
            diffuse_sdf=sdf,
            action_id="bad-both",
        )
    with pytest.raises(ValueError, match="requires diffuse_sdf"):
        ExteriorNitscheAction(
            "u",
            0.0,
            flux,
            10.0,
            flux_id="diff",
            diffuse_plan=diffuse,
            action_id="bad-no-sdf",
        )
    with pytest.raises(ValueError, match="requires diffuse_plan"):
        ExteriorNitscheAction(
            "u",
            0.0,
            flux,
            10.0,
            flux_id="diff",
            diffuse_sdf=sdf,
            action_id="bad-no-plan",
        )
    with pytest.raises(ValueError, match="exterior_facet domain"):
        ExteriorNitscheAction(
            "u",
            0.0,
            flux,
            10.0,
            flux_id="diff",
            domain=space.cell_domain,
            action_id="bad-domain",
        )
    with pytest.raises(ValueError, match="variant"):
        ExteriorNitscheAction(
            "u",
            0.0,
            flux,
            10.0,
            flux_id="diff",
            variant="invalid",  # ty: ignore[invalid-argument-type]
            action_id="bad-variant",
        )
    with pytest.raises(ValueError, match="symmetry_tangent"):
        ExteriorNitscheAction(
            "u",
            0.0,
            flux,
            10.0,
            flux_id="diff",
            symmetry_tangent="approx",  # ty: ignore[invalid-argument-type]
            action_id="bad-sym",
        )
    with pytest.raises(ValueError, match="interior_facet"):
        GhostPenaltyFacetAction(
            "u",
            0.1,
            space.exterior_facet_domain,
            action_id="bad-ghost-domain",
        )
    with pytest.raises(ValueError, match="order must be an integer >= 1"):
        GhostPenaltyFacetAction(
            "u",
            0.1,
            space.interior_facet_domain,
            order=0,
            action_id="bad-ghost-order",
        )
    high_order = GhostPenaltyFacetAction(
        "u",
        0.1,
        space.interior_facet_domain,
        order=2,
        action_id="high-order-ghost",
    )
    compiled_high = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("ghost-ho", "u", (high_order,)),
        space,
    )
    with pytest.raises(ValueError, match="order=1"):
        compiled_high.residual(compiled_high.state_space.zeros())


@pytest.mark.parametrize(
    ("cell_kind", "mesh_fn"),
    (
        ("triangle", lambda: _tri_mesh(3)),
        ("quadrilateral", lambda: _quad_mesh(3)),
        ("tetrahedron", lambda: _tet_mesh(2)),
        ("hexahedron", lambda: _hex_mesh(2)),
    ),
)
@pytest.mark.parametrize("variant", ("symmetric", "incomplete", "nonsymmetric"))
def test_scalar_diffusion_nitsche_2d_and_3d_patch_test_and_symmetry(
    cell_kind: str,
    mesh_fn: Callable[[], CellMesh],
    variant: ExteriorNitscheVariant,
) -> None:
    """Affine patch test across 2D/3D tri/quad/tet/hex and all 3 Nitsche variants."""
    mesh = mesh_fn()
    space = _fe_space(mesh, cell_kind, degree=1)
    dim = mesh.ambient_dimension
    kappa = 2.3

    def affine_target(points: Array, context: object) -> Array:
        del context
        if dim == 2:
            return 1.5 * points[..., 0] - 0.8 * points[..., 1] + 0.4
        return 1.5 * points[..., 0] - 0.8 * points[..., 1] + 0.6 * points[..., 2] + 0.4

    nitsche = ExteriorNitscheAction(
        "u",
        phx.equations.coefficient(affine_target, coefficient_id="affine-u"),
        diffusion_nitsche_flux(kappa),
        80.0 * kappa,
        flux_id="diff-kappa",
        variant=variant,
        action_id=f"nitsche-{variant}",
    )
    form = phx.equations.FiniteElementForm(
        f"poisson-{cell_kind}-{variant}",
        "u",
        (phx.equations.DiffusionAction("u", kappa), nitsche),
    )
    problem = phx.equations.compile_finite_element_problem(form, space)
    zero = problem.state_space.zeros()
    csr = problem.to_scipy_csr()
    dense = csr.toarray()
    exact_jac = _dense_jacobian(problem, zero)
    np.testing.assert_allclose(dense, exact_jac, rtol=0.0, atol=1e-11)

    if variant == "symmetric":
        np.testing.assert_allclose(dense, dense.T, rtol=0.0, atol=1e-12)
        eigvals = np.linalg.eigvalsh(dense)
        assert float(np.min(eigvals)) > 0.0
    else:
        assert float(np.max(np.abs(dense - dense.T))) > 1e-4

    rhs = np.asarray(problem.right_hand_side())
    sol = np.linalg.solve(dense, rhs)
    coords = np.asarray(space.dof_maps[0].dof_coordinates)
    expected = np.asarray(affine_target(jnp.asarray(coords), None))
    np.testing.assert_allclose(sol, expected, rtol=0.0, atol=1e-11)


def test_scalar_nitsche_manufactured_solution_optimal_l2_convergence() -> None:
    """Manufactured 2D Poisson u = sin(pi x) sin(pi y) achieves O(h^2) L2 rate."""
    errors: list[float] = []
    hs: list[float] = []
    for n in (8, 16, 32):
        mesh = _tri_mesh(n)
        space = _fe_space(mesh, "triangle", degree=1)
        h = 1.0 / n

        def exact_fn(pts: Array, ctx: object) -> Array:
            del ctx
            return jnp.sin(jnp.pi * pts[..., 0]) * jnp.sin(jnp.pi * pts[..., 1])

        def source_fn(pts: Array, ctx: object) -> Array:
            del ctx
            return 2.0 * (jnp.pi**2) * exact_fn(pts, None)

        form = phx.equations.FiniteElementForm(
            f"poisson-conv-{n}",
            "u",
            (
                phx.equations.DiffusionAction("u", 1.0),
                phx.equations.SourceAction(
                    "u", phx.equations.coefficient(source_fn, coefficient_id="rhs")
                ),
                ExteriorNitscheAction(
                    "u",
                    phx.equations.coefficient(exact_fn, coefficient_id="u-d"),
                    diffusion_nitsche_flux(1.0),
                    20.0 / h,
                    flux_id="diff-1",
                    variant="symmetric",
                    action_id="nitsche-dirichlet",
                ),
            ),
        )
        problem = phx.equations.compile_finite_element_problem(form, space)
        k_mat = problem.to_scipy_csr().toarray()
        rhs = np.asarray(problem.right_hand_side())
        sol = jnp.asarray(np.linalg.solve(k_mat, rhs))
        coords = np.asarray(space.dof_maps[0].dof_coordinates)
        exact_nodal = exact_fn(jnp.asarray(coords), None)
        err = sol - exact_nodal
        l2 = float(jnp.sqrt(jnp.dot(err, space.mass.mv(err))))
        errors.append(l2)
        hs.append(h)

    rate_1 = float(np.log(errors[0] / errors[1]) / np.log(hs[0] / hs[1]))
    rate_2 = float(np.log(errors[1] / errors[2]) / np.log(hs[1] / hs[2]))
    assert rate_1 > 1.85
    assert rate_2 > 1.93


@pytest.mark.parametrize(
    ("dim", "cell_kind", "mesh_fn"),
    (
        (2, "quadrilateral", lambda: _quad_mesh(3)),
        (3, "tetrahedron", lambda: _tet_mesh(2)),
    ),
)
def test_vector_linear_elasticity_nitsche_full_clamp_patch_test(
    dim: int,
    cell_kind: str,
    mesh_fn: Callable[[], CellMesh],
) -> None:
    """2D & 3D vector linear elasticity with full Nitsche clamp passes affine patch test."""
    mesh = mesh_fn()
    space = _fe_space(mesh, cell_kind, degree=1, component_shape=(dim,))
    lam, mu = 1.4, 0.9
    elasticity = phx.equations.fem.linear_elasticity_form("u", lam, mu)
    grad_mat = (
        np.asarray([[0.05, -0.02], [0.03, 0.04]])
        if dim == 2
        else np.asarray([[0.04, -0.02, 0.01], [0.03, 0.05, -0.01], [-0.02, 0.01, 0.03]])
    )
    shift = np.asarray([0.1, -0.2] if dim == 2 else [0.1, -0.2, 0.05])

    def affine_disp(pts: Array, ctx: object) -> Array:
        del ctx
        return pts @ jnp.asarray(grad_mat.T) + jnp.asarray(shift)

    nitsche = ExteriorNitscheAction(
        "u",
        phx.equations.coefficient(affine_disp, coefficient_id="affine-disp"),
        linear_elasticity_nitsche_flux(lam, mu),
        200.0 * (lam + 2.0 * mu),
        flux_id="hooke-traction",
        variant="symmetric",
        action_id="nitsche-clamp",
    )
    form = phx.equations.FiniteElementForm(
        f"elast-clamp-{dim}d",
        "u",
        elasticity.actions + (nitsche,),
    )
    problem = phx.equations.compile_finite_element_problem(form, space)
    k_mat = problem.to_scipy_csr().toarray()
    np.testing.assert_allclose(k_mat, k_mat.T, rtol=0.0, atol=1e-11)
    assert float(np.min(np.linalg.eigvalsh(k_mat))) > 0.0
    rhs = np.asarray(problem.right_hand_side()).reshape((-1,))
    sol = np.linalg.solve(k_mat, rhs).reshape((-1, dim))
    coords = np.asarray(space.dof_maps[0].dof_coordinates)
    expected = coords @ grad_mat.T + shift
    np.testing.assert_allclose(sol, expected, rtol=0.0, atol=1e-11)


def test_vector_elasticity_nitsche_axis_sliding_oblique_roller_and_tangential_slip() -> (
    None
):
    """Verify axis-aligned sliding, oblique roller (n outer n), tangential slip (I - n outer n), and tensor penalty."""
    # Rotate unit square by 30 degrees so normals are genuinely oblique!
    base = _quad_mesh(3)
    theta = np.pi / 6.0
    rot = np.asarray([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    rot_pts = np.asarray(base.coordinates) @ rot.T
    mesh = CellMesh(
        rot_pts,
        (
            CellBlock(
                "cells",
                "quadrilateral",
                np.asarray(base.blocks[0].vertices, dtype=np.int32),
            ),
        ),
    )
    space = _fe_space(mesh, "quadrilateral", degree=1, component_shape=(2,))
    lam, mu = 1.2, 0.8
    elasticity = phx.equations.fem.linear_elasticity_form("u", lam, mu)
    flux = linear_elasticity_nitsche_flux(lam, mu)

    # Identify the rotated x'=0 (left) and x'=1 (right) faces via unrotated coordinates.
    left_domain = _select_exterior_facets(
        space, lambda pts: np.isclose((pts @ rot)[..., 0], 0.0, atol=1e-10)
    )
    right_domain = _select_exterior_facets(
        space, lambda pts: np.isclose((pts @ rot)[..., 0], 1.0, atol=1e-10)
    )
    bottom_domain = _select_exterior_facets(
        space, lambda pts: np.isclose((pts @ rot)[..., 1], 0.0, atol=1e-10)
    )

    # Uniform uniaxial stretch along rotated x'-axis:
    # u'(x', y') = (eps_x * x', -nu * eps_x * y'), where nu = lam / (2*(lam+mu)) in 2D plane strain
    # wait: in 2D Hooke law sigma = lam (exx+eyy) I + 2 mu eps, sigma_yy = 0 => eyy = -(lam / (lam + 2 mu)) exx.
    eps_x = 0.05
    eps_y = -(lam / (lam + 2.0 * mu)) * eps_x
    e_x = rot[:, 0]
    e_y = rot[:, 1]

    def exact_uniaxial(pts: Array, ctx: object) -> Array:
        del ctx
        local = pts @ jnp.asarray(rot)
        u_local = jnp.stack((eps_x * local[..., 0], eps_y * local[..., 1]), axis=-1)
        return u_local @ jnp.asarray(rot.T)

    # Left face (x'=0): oblique roller P_D = n outer n enforcing u . n = 0 (tangential free!).
    # Bottom face (y'=0): oblique roller P_D = n outer n enforcing u . n = 0 (allows axial stretch!).
    # Right face (x'=1): oblique roller P_D = n outer n enforcing u . n = eps_x (tangential free!).
    # Exact uniaxial state has zero shear traction on ALL faces and zero normal traction on top!
    gamma = 250.0 * (lam + 2.0 * mu)
    gamma_tensor = jnp.asarray([[gamma, 0.0], [0.0, gamma]], dtype=jnp.float64)
    form = phx.equations.FiniteElementForm(
        "oblique-roller-patch",
        "u",
        elasticity.actions
        + (
            ExteriorNitscheAction(
                "u",
                0.0,
                flux,
                gamma_tensor,
                flux_id="hooke",
                projector=normal_projector("normal"),
                domain=left_domain,
                action_id="roller-left",
            ),
            ExteriorNitscheAction(
                "u",
                0.0,
                flux,
                gamma,
                flux_id="hooke",
                projector=normal_projector("normal"),
                domain=bottom_domain,
                action_id="roller-bottom",
            ),
            ExteriorNitscheAction(
                "u",
                phx.equations.coefficient(exact_uniaxial, coefficient_id="u-right"),
                flux,
                gamma,
                flux_id="hooke",
                projector=normal_projector("normal"),
                domain=right_domain,
                action_id="roller-right",
            ),
        ),
    )
    problem = phx.equations.compile_finite_element_problem(form, space)
    k_mat = problem.to_scipy_csr().toarray()
    np.testing.assert_allclose(k_mat, k_mat.T, rtol=0.0, atol=1e-11)
    assert float(np.min(np.linalg.eigvalsh(k_mat))) > 0.0
    sol = np.linalg.solve(
        k_mat, np.asarray(problem.right_hand_side()).reshape((-1,))
    ).reshape((-1, 2))
    coords = np.asarray(space.dof_maps[0].dof_coordinates)
    expected = np.asarray(exact_uniaxial(jnp.asarray(coords), None))
    np.testing.assert_allclose(sol, expected, rtol=0.0, atol=1e-11)

    # Also verify tangential slip (I - n outer n) and constant axis-aligned diagonal projector
    # on a standard axis-aligned mesh.
    axis_space = _fe_space(_quad_mesh(2), "quadrilateral", degree=1, component_shape=(2,))
    axis_left = _select_exterior_facets(
        axis_space, lambda pts: np.isclose(pts[..., 0], 0.0)
    )
    axis_bottom = _select_exterior_facets(
        axis_space, lambda pts: np.isclose(pts[..., 1], 0.0)
    )
    axis_right = _select_exterior_facets(
        axis_space, lambda pts: np.isclose(pts[..., 0], 1.0)
    )

    # Tangential slip on left/right (clamps u_y = 0) + axis-aligned diagonal projector on bottom
    # (clamps u_x = 0) + normal roller on left (clamps u_x = 0) -> pure x-stretch with u_y = 0!
    form_axis = phx.equations.FiniteElementForm(
        "axis-and-tangential",
        "u",
        elasticity.actions
        + (
            ExteriorNitscheAction(
                "u",
                0.0,
                flux,
                gamma,
                flux_id="hooke",
                projector=jnp.diag(jnp.asarray([1.0, 0.0], dtype=jnp.float64)),
                domain=axis_left,
                action_id="axis-left-x",
            ),
            ExteriorNitscheAction(
                "u",
                0.0,
                flux,
                gamma,
                flux_id="hooke",
                projector=normal_projector("tangential"),
                domain=axis_left,
                action_id="tangential-left-y",
            ),
            ExteriorNitscheAction(
                "u",
                0.0,
                flux,
                gamma,
                flux_id="hooke",
                projector=jnp.diag(jnp.asarray([0.0, 1.0], dtype=jnp.float64)),
                domain=axis_bottom,
                action_id="axis-bottom-y",
            ),
            ExteriorNitscheAction(
                "u",
                jnp.asarray([0.05, 0.0], dtype=jnp.float64),
                flux,
                gamma,
                flux_id="hooke",
                projector=normal_projector("full"),
                domain=axis_right,
                action_id="full-right",
            ),
        ),
    )
    prob_axis = phx.equations.compile_finite_element_problem(form_axis, axis_space)
    k_axis = prob_axis.to_scipy_csr().toarray()
    np.testing.assert_allclose(
        k_axis, _dense_jacobian(prob_axis, prob_axis.state_space.zeros()), atol=1e-11
    )
    sol_axis = np.linalg.solve(
        k_axis, np.asarray(prob_axis.right_hand_side()).reshape((-1,))
    ).reshape((-1, 2))
    # On left face x=0: both u_x and u_y clamped to 0; on right x=1: u_x=0.05, u_y=0.
    axis_coords = np.asarray(axis_space.dof_maps[0].dof_coordinates)
    np.testing.assert_allclose(sol_axis[axis_coords[:, 0] < 1e-12], 0.0, atol=1e-3)
    np.testing.assert_allclose(
        sol_axis[axis_coords[:, 0] > 1.0 - 1e-12, 0], 0.05, atol=1e-3
    )
    # Suppress unused variable lint for e_x, e_y check.
    assert np.isclose(float(e_x @ e_y), 0.0, atol=1e-15)


def test_nonlinear_nitsche_exact_vs_stop_gradient_symmetry_tangent() -> None:
    """Verify exact vs stop_gradient Nitsche symmetry tangent on nonlinear flux."""
    space = _fe_space(_tri_mesh(3), "triangle", degree=1)

    def nonlinear_flux(
        values: Array,
        gradients: Array,
        points: Array,
        normals: Array,
        context: object,
    ) -> Array:
        del points, context
        return (1.0 + values**2) * jnp.sum(gradients * normals, axis=-1)

    def make_problem(sym_mode: Any) -> phx.equations.CompiledFiniteElementProblem:
        form = phx.equations.FiniteElementForm(
            f"nl-nitsche-{sym_mode}",
            "u",
            (
                ExteriorNitscheAction(
                    "u",
                    0.5,
                    nonlinear_flux,
                    25.0,
                    flux_id="nl-diff",
                    variant="symmetric",
                    symmetry_tangent=sym_mode,
                    action_id="nitsche-nl",
                ),
            ),
        )
        return phx.equations.compile_finite_element_problem(form, space)

    p_exact = make_problem("exact")
    p_stop = make_problem("stop_gradient")
    rng = np.random.default_rng(42)
    u_away = jnp.asarray(rng.uniform(0.1, 1.4, size=p_exact.state_space.size))
    u_on_bc = jnp.full((p_exact.state_space.size,), 0.5)

    # Residuals are identical in both modes.
    np.testing.assert_allclose(
        np.asarray(p_exact.residual(u_away)),
        np.asarray(p_stop.residual(u_away)),
        rtol=0.0,
        atol=1e-14,
    )
    # Sparse assembled tangents match dense AD Jacobians in BOTH modes!
    k_exact_sparse = p_exact.to_scipy_csr(state=u_away).toarray()
    k_exact_ad = _dense_jacobian(p_exact, u_away)
    np.testing.assert_allclose(k_exact_sparse, k_exact_ad, rtol=0.0, atol=1e-12)

    k_stop_sparse = p_stop.to_scipy_csr(state=u_away).toarray()
    k_stop_ad = _dense_jacobian(p_stop, u_away)
    np.testing.assert_allclose(k_stop_sparse, k_stop_ad, rtol=0.0, atol=1e-12)

    # Away from u = u_D, exact includes d^2t(u) term while stop_gradient drops it.
    assert float(np.max(np.abs(k_exact_sparse - k_stop_sparse))) > 1e-3
    # When u == u_D everywhere on boundary, P_D(u - u_D) = 0, so d^2t term vanishes!
    np.testing.assert_allclose(
        p_exact.to_scipy_csr(state=u_on_bc).toarray(),
        p_stop.to_scipy_csr(state=u_on_bc).toarray(),
        rtol=0.0,
        atol=1e-12,
    )


def test_nitsche_embedded_surface_and_diffuse_domain_modes_match_ad_tangent() -> None:
    """Verify embedded surface and diffuse-domain Nitsche residuals and sparse tangents."""
    space = _fe_space(_tri_mesh(4), "triangle", degree=1)
    cut_plan = prepare_cut_finite_element_plan(
        space, lambda pts: pts[..., 0] - 0.55, quadrature_order=2
    )
    nitsche_cut = ExteriorNitscheAction(
        "u",
        1.0,
        diffusion_nitsche_flux(1.0),
        40.0,
        flux_id="diff-1",
        surface_quadrature=cut_plan.surface_quadrature,
        action_id="nitsche-cut",
    )
    prob_cut = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("cut-nitsche", "u", (nitsche_cut,)),
        space,
    )
    rng = np.random.default_rng(7)
    u = jnp.asarray(rng.normal(size=prob_cut.state_space.size))
    k_cut = prob_cut.to_scipy_csr(state=u).toarray()
    np.testing.assert_allclose(k_cut, _dense_jacobian(prob_cut, u), atol=1e-12)
    np.testing.assert_allclose(k_cut, k_cut.T, atol=1e-12)

    # Diffuse-domain Nitsche with support_weight patch restricting Nitsche to y < 0.5.
    diffuse_plan = DiffuseDomainPlan(0.15, profile="tanh")
    nodal_sdf = np.asarray(space.mesh.coordinates)[:, 0] - 0.55

    def patch_indicator(pts: Array, ctx: object) -> Array:
        del ctx
        return jnp.where(pts[..., 1] < 0.5, 1.0, 0.0)

    nitsche_diff = ExteriorNitscheAction(
        "u",
        1.0,
        diffusion_nitsche_flux(1.0),
        40.0,
        flux_id="diff-1",
        diffuse_plan=diffuse_plan,
        diffuse_sdf=nodal_sdf,
        support_weight=phx.equations.coefficient(
            patch_indicator, coefficient_id="lower-half"
        ),
        action_id="nitsche-diffuse",
    )
    prob_diff = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("diffuse-nitsche", "u", (nitsche_diff,)),
        space,
    )
    k_diff = prob_diff.to_scipy_csr(state=u).toarray()
    np.testing.assert_allclose(k_diff, _dense_jacobian(prob_diff, u), atol=1e-12)
    np.testing.assert_allclose(k_diff, k_diff.T, atol=1e-12)
    # Upper-half DOFs (y > 0.75) should have zero Nitsche sensitivity due to support_weight.
    coords = np.asarray(space.dof_maps[0].dof_coordinates)
    upper = coords[:, 1] > 0.76
    np.testing.assert_allclose(k_diff[upper, :], 0.0, atol=1e-13)


@pytest.mark.strict_jax
def test_nitsche_boundary_impositions_and_pointwise_flux_compatibility() -> None:
    """ExteriorNitscheAction reports 'weak' imposition, detects overlap, and is flux-free."""
    space = _fe_space(_tri_mesh(3), "triangle", degree=1)
    left = _select_exterior_facets(space, lambda pts: np.isclose(pts[..., 0], 0.0))
    right = _select_exterior_facets(space, lambda pts: np.isclose(pts[..., 0], 1.0))
    nitsche = ExteriorNitscheAction(
        "u",
        0.0,
        diffusion_nitsche_flux(1.0),
        30.0,
        flux_id="diff-1",
        domain=left,
        action_id="nitsche-left",
    )
    ghost = GhostPenaltyFacetAction(
        "u",
        0.05,
        space.interior_facet_domain,
        action_id="ghost-int",
    )
    problem = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "imposition-check",
            "u",
            (phx.equations.DiffusionAction("u", 1.0), nitsche, ghost),
        ),
        space,
    )
    impositions = problem.boundary_impositions()
    assert len(impositions) == 1
    assert impositions[0].kind == "weak"
    assert impositions[0].source_id == "nitsche-left"

    trace_left = space.prepare_side_trace("u", left, rule=FacetTraceRule(points=2))
    trace_right = space.prepare_side_trace("u", right, rule=FacetTraceRule(points=2))
    assert impositions[0].overlaps(trace_left)
    assert not impositions[0].overlaps(trace_right)

    # Pointwise conormal flux remains publishable because Nitsche and ghost are flux-free.
    flux_right = problem.prepare_pointwise_flux(trace_right)
    u_linear = jnp.asarray(np.asarray(space.dof_maps[0].dof_coordinates)[:, 0])
    np.testing.assert_allclose(np.asarray(flux_right.evaluate(u_linear)), 1.0, atol=1e-12)


@pytest.mark.strict_jax
@pytest.mark.parametrize(
    ("cell_kind", "mesh_fn", "comp_shape"),
    (
        ("triangle", lambda: _tri_mesh(3), ()),
        ("quadrilateral", lambda: _quad_mesh(3), (2,)),
        ("tetrahedron", lambda: _tet_mesh(2), ()),
        ("hexahedron", lambda: _hex_mesh(2), (3,)),
    ),
)
def test_ghost_penalty_consistency_symmetry_psd_and_exact_tangent(
    cell_kind: str,
    mesh_fn: Callable[[], CellMesh],
    comp_shape: tuple[int, ...],
) -> None:
    """Ghost penalty vanishes on affine fields, is symmetric PSD, and matches AD Jacobian."""
    mesh = mesh_fn()
    space = _fe_space(mesh, cell_kind, degree=1, component_shape=comp_shape)
    ghost = GhostPenaltyFacetAction(
        "u",
        0.25,
        space.interior_facet_domain,
        action_id="ghost-1",
    )
    problem = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(f"ghost-{cell_kind}", "u", (ghost,)),
        space,
    )
    coords = np.asarray(space.dof_maps[0].dof_coordinates)
    dim = mesh.ambient_dimension
    if not comp_shape:
        affine = jnp.asarray(coords @ np.arange(1.0, dim + 1.0) + 0.3, dtype=jnp.float64)
    else:
        weights = np.arange(1.0, dim * comp_shape[0] + 1.0).reshape((dim, comp_shape[0]))
        affine = jnp.asarray(coords @ weights + 0.2, dtype=jnp.float64)

    # Exact consistency: zero residual on any global affine field.
    np.testing.assert_allclose(np.asarray(problem.residual(affine)), 0.0, atol=1e-12)

    rng = np.random.default_rng(123)
    state = jnp.asarray(rng.normal(size=problem.state_space.structure().shape))
    tangent_op = assemble_finite_element_tangent(problem, state)
    csr = problem.to_scipy_csr(state=state)
    dense = csr.toarray()
    exact = _dense_jacobian(problem, state)
    np.testing.assert_allclose(dense, exact, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(dense, dense.T, rtol=0.0, atol=1e-12)
    eigvals = np.linalg.eigvalsh(dense)
    assert float(np.min(eigvals)) >= -1e-12
    # Must be strictly nonzero on rough non-affine fields.
    assert float(np.max(eigvals)) > 1e-3
    assert tangent_op.source.compatible(problem.state_space)
    assert tangent_op.target.compatible(problem.residual_space)


@pytest.mark.strict_jax
def test_callable_nitsche_projector_and_penalty_avoid_shape_collision_when_f_eq_q_eq_d() -> (
    None
):
    """Callable (d, d) projector/penalty on F=2, Q=2 (point_shape == (2, 2)) must not collide."""
    space = _fe_space(_quad_mesh(2), "quadrilateral", degree=1, component_shape=(2,))
    left_domain = _select_exterior_facets(space, lambda pts: np.isclose(pts[..., 0], 0.0))
    assert int(left_domain.entity_indices.shape[0]) == 2  # F == 2, Q == 2, d == 2!

    def x_only_projector(pts: Array, ctx: object) -> Array:
        del pts, ctx
        return jnp.diag(jnp.asarray([1.0, 0.0], dtype=jnp.float64))

    def diag_penalty(pts: Array, ctx: object) -> Array:
        del pts, ctx
        return jnp.diag(jnp.asarray([100.0, 50.0], dtype=jnp.float64))

    def scalar_penalty(pts: Array, ctx: object) -> Array:
        del ctx
        return 100.0 + 0.0 * pts[..., 0]

    flux = diffusion_nitsche_flux(1.0)
    coords = np.asarray(space.dof_maps[0].dof_coordinates, dtype=np.float64)
    left_nodes = coords[:, 0] < 1e-12
    u_x = jnp.broadcast_to(jnp.asarray([1.0, 0.0], dtype=jnp.float64), coords.shape)
    u_y = jnp.broadcast_to(jnp.asarray([0.0, 1.0], dtype=jnp.float64), coords.shape)
    block = space.mesh.blocks[0].name
    two_pt_rule = phx.integration.ReferenceIntervalRule(
        phx.integration.GaussLegendreRule(2)
    )

    for pen_id, pen_fn in (("diag-pen", diag_penalty), ("scalar-pen", scalar_penalty)):
        nitsche = ExteriorNitscheAction(
            "u",
            0.0,
            flux,
            phx.equations.coefficient(pen_fn, coefficient_id=pen_id),
            flux_id="diff-vec",
            projector=phx.equations.coefficient(
                x_only_projector, coefficient_id="x-proj"
            ),
            domain=left_domain,
            rules={block: two_pt_rule},
            action_id=f"nitsche-collision-{pen_id}",
        )
        prob = phx.equations.compile_finite_element_problem(
            phx.equations.FiniteElementForm(f"collision-{pen_id}", "u", (nitsche,)),
            space,
            execution_policy=phx.equations.FiniteElementExecutionPolicy(
                realization="matrix_free"
            ),
        )
        res_y = np.asarray(prob.residual(u_y), dtype=np.float64)
        np.testing.assert_allclose(res_y, 0.0, rtol=0.0, atol=1e-13)

        res_x = np.asarray(prob.residual(u_x), dtype=np.float64)
        np.testing.assert_allclose(res_x[:, 1], 0.0, rtol=0.0, atol=1e-13)
        # Partition of unity across all nodes cancels the symmetry normal-derivative term,
        # leaving exact integrated penalty reaction int_{x=0} 100 * 1 dy = 100.0.
        np.testing.assert_allclose(
            float(np.sum(res_x[:, 0])), 100.0, rtol=0.0, atol=1e-12
        )
        # Verify exact AD Jacobian is symmetric and matches the x-only projection.
        jac = _dense_jacobian(prob, u_x)
        np.testing.assert_allclose(jac, jac.T, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(jac[1::2, :], 0.0, rtol=0.0, atol=1e-13)
        assert np.count_nonzero(left_nodes) == 3


@pytest.mark.strict_jax
def test_ghost_penalty_periodic_interior_facet_uses_trace_permutations_and_fails_closed() -> (
    None
):
    """Ghost penalty honors neighbor_trace_permutations on periodic seams and fails closed without them."""
    xs = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    ys = np.asarray([0.0, 1.0], dtype=np.float64)
    pts = np.stack(np.meshgrid(xs, ys, indexing="ij"), axis=-1).reshape((-1, 2))
    idx = np.arange(10, dtype=np.int32).reshape((5, 2))
    cells = np.stack(
        (
            idx[:-1, 0],
            idx[1:, 0],
            idx[1:, 1],
            idx[:-1, 1],
        ),
        axis=-1,
    )
    mesh = CellMesh(
        jnp.asarray(pts, dtype=jnp.float64),
        (CellBlock("cells", "quadrilateral", cells.astype(np.int32)),),
    )
    space = _fe_space(mesh, "quadrilateral", degree=1)
    exterior = space.exterior_facet_domain
    facet_entity_set_id = exterior.entity_set_id
    # Pair cell 3 right face (local facet 1, x=1, y: 0->1) with cell 0 left face (local facet 3, x=0, y: 1->0).
    owner_pos = int(
        np.flatnonzero(
            (np.asarray(exterior.owner_cells) == 3)
            & (np.asarray(exterior.owner_local_entities) == 1)
        )[0]
    )
    seam_entity = int(np.asarray(exterior.entity_indices)[owner_pos])
    periodic_domain = IntegrationDomain(
        "interior_facet",
        np.asarray([seam_entity], dtype=np.int32),
        space.support.support_id,
        facet_entity_set_id,
        owner_cells=np.asarray([3], dtype=np.int32),
        neighbor_cells=np.asarray([0], dtype=np.int32),
        owner_local_entities=np.asarray([1], dtype=np.int32),
        neighbor_local_entities=np.asarray([3], dtype=np.int32),
        neighbor_trace_permutations=np.asarray([[1, 0]], dtype=np.int32),
        periodic_face_mask=np.asarray([True], dtype=np.bool_),
        selection_id="periodic-x-seam",
    )
    block = space.mesh.blocks[0].name
    two_pt_rule = phx.integration.ReferenceIntervalRule(
        phx.integration.GaussLegendreRule(2)
    )
    ghost = GhostPenaltyFacetAction(
        "u",
        0.5,
        periodic_domain,
        rules={block: two_pt_rule},
        action_id="ghost-periodic",
    )
    prob = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("periodic-ghost", "u", (ghost,)),
        space,
    )

    # Smooth periodic field with non-constant normal derivative du/dx = 4*y across x=1 ~ x=0:
    # cell 0: u = 4*x*y -> du/dx = 4*y; cell 3: u = 4*(x-1)*y -> du/dx = 4*y.
    coords = np.asarray(space.dof_maps[0].dof_coordinates, dtype=np.float64)
    u_smooth_periodic = np.zeros((coords.shape[0],), dtype=np.float64)
    for node_id in range(coords.shape[0]):
        px = float(coords[node_id, 0])
        py = float(coords[node_id, 1])
        if np.isclose(px, 0.25):
            u_smooth_periodic[node_id] = py
        elif np.isclose(px, 0.75):
            u_smooth_periodic[node_id] = -py
    res_smooth = np.asarray(
        prob.residual(jnp.asarray(u_smooth_periodic, dtype=jnp.float64)),
        dtype=np.float64,
    )
    np.testing.assert_allclose(res_smooth, 0.0, rtol=0.0, atol=1e-13)

    # Flipping cell 3 creates a genuine jump [[du/dx]] = 8*y -> strictly nonzero residual & exact tangent.
    u_jump = u_smooth_periodic.copy()
    u_jump[np.isclose(coords[:, 0], 0.75)] *= -1.0
    u_jump_arr = jnp.asarray(u_jump, dtype=jnp.float64)
    assert float(jnp.linalg.norm(prob.residual(u_jump_arr))) > 1.0
    np.testing.assert_allclose(
        prob.to_scipy_csr(state=u_jump_arr).toarray(),
        _dense_jacobian(prob, u_jump_arr),
        rtol=0.0,
        atol=1e-12,
    )

    # Without neighbor_trace_permutations, disjoint periodic vertices must fail closed (not collapse to corner 0).
    unmapped_periodic = IntegrationDomain(
        "interior_facet",
        np.asarray([seam_entity], dtype=np.int32),
        space.support.support_id,
        facet_entity_set_id,
        owner_cells=np.asarray([3], dtype=np.int32),
        neighbor_cells=np.asarray([0], dtype=np.int32),
        owner_local_entities=np.asarray([1], dtype=np.int32),
        neighbor_local_entities=np.asarray([3], dtype=np.int32),
        periodic_face_mask=np.asarray([True], dtype=np.bool_),
        selection_id="periodic-x-seam-unmapped",
    )
    bad_prob = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "periodic-ghost-unmapped",
            "u",
            (GhostPenaltyFacetAction("u", 0.5, unmapped_periodic, action_id="bad"),),
        ),
        space,
    )
    with pytest.raises(RuntimeError, match="neighbor_trace_permutations"):
        bad_prob.residual(u_jump_arr)


@pytest.mark.strict_jax
def test_nitsche_and_ghost_rule_identity_negative_penalty_and_nonlinear_affine_refusals() -> (
    None
):
    """Wrong rule_id, negative ghost penalty, and nonlinear Nitsche affine bypass fail closed."""
    space = _fe_space(_tri_mesh(2), "triangle", degree=1)
    bad_rule_coeff = phx.equations.coefficient(10.0, rule_id="WRONG-RULE-ID")

    nitsche_bad_rule = ExteriorNitscheAction(
        "u",
        0.0,
        diffusion_nitsche_flux(1.0),
        bad_rule_coeff,
        flux_id="diff-1",
        action_id="nitsche-bad-rule",
    )
    prob_nitsche_bad = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("bad-rule-nitsche", "u", (nitsche_bad_rule,)),
        space,
    )
    with pytest.raises(ValueError, match="quadrature rule identity"):
        prob_nitsche_bad.residual(prob_nitsche_bad.state_space.zeros())

    ghost_bad_rule = GhostPenaltyFacetAction(
        "u",
        bad_rule_coeff,
        space.interior_facet_domain,
        action_id="ghost-bad-rule",
    )
    prob_ghost_bad = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("bad-rule-ghost", "u", (ghost_bad_rule,)),
        space,
    )
    with pytest.raises(ValueError, match="quadrature rule identity"):
        prob_ghost_bad.residual(prob_ghost_bad.state_space.zeros())

    # Negative constant ghost penalty fails eagerly; negative callable fails at runtime.
    with pytest.raises(ValueError, match="non-negative"):
        GhostPenaltyFacetAction(
            "u",
            -10.0,
            space.interior_facet_domain,
            action_id="ghost-neg-const",
        )
    ghost_neg_callable = GhostPenaltyFacetAction(
        "u",
        phx.equations.coefficient(
            lambda pts, ctx: jnp.full(pts.shape[:-1], -10.0, dtype=pts.dtype),
            coefficient_id="neg-gamma",
        ),
        space.interior_facet_domain,
        action_id="ghost-neg-call",
    )
    prob_neg = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm("ghost-neg", "u", (ghost_neg_callable,)),
        space,
    )
    with pytest.raises(RuntimeError, match="non-negative"):
        prob_neg.residual(prob_neg.state_space.zeros())

    # Nonlinear Nitsche flux is NOT treated as an affine tangent form.
    def nl_flux(
        values: Array, gradients: Array, points: Array, normals: Array, context: object
    ) -> Array:
        del points, context
        return (1.0 + values**2) * jnp.sum(gradients * normals, axis=-1)

    nl_prob = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "nl-nitsche-affine-check",
            "u",
            (
                ExteriorNitscheAction(
                    "u",
                    0.5,
                    nl_flux,
                    25.0,
                    flux_id="nl-diff",
                    action_id="nl-nitsche",
                ),
            ),
        ),
        space,
    )
    assert not nl_prob._is_sparse_affine_tangent_form()
    with pytest.raises(ValueError, match="structural sparse actions"):
        nl_prob.linear_system(storage="sparse")
