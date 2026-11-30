#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""End-to-end unfitted FEM tests: sharp CutFEM (2D/3D Poisson & elasticity, sliver conditioning) and diffuse-domain Nitsche."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax.discretization._cell_mesh import CellBlock, CellMesh
from phydrax.discretization.fem._unfitted import (
    CutCellStatus,
    CutFiniteElementPlan,
    DiffuseDomainPlan,
    evaluate_diffuse_fields_at_points,
    prepare_cut_finite_element_plan,
    trim_inactive_cells,
)
from phydrax.equations.fem._exterior_nitsche import (
    diffusion_nitsche_flux,
    ExteriorNitscheAction,
    GhostPenaltyFacetAction,
    linear_elasticity_nitsche_flux,
    normal_projector,
)


la = phx.linalg


def _tri_box_mesh(n: int, low: float = -1.0, high: float = 1.0) -> CellMesh:
    xs = np.linspace(low, high, n + 1)
    pts = np.stack(np.meshgrid(xs, xs, indexing="ij"), axis=-1).reshape((-1, 2))
    idx = np.arange((n + 1) ** 2, dtype=np.int32).reshape((n + 1, n + 1))
    a = idx[:-1, :-1].ravel()
    b = idx[1:, :-1].ravel()
    c = idx[1:, 1:].ravel()
    d = idx[:-1, 1:].ravel()
    cells = np.concatenate((np.stack((a, b, c), -1), np.stack((a, c, d), -1)), axis=0)
    return CellMesh.from_triangles(jnp.asarray(pts), jnp.asarray(cells, dtype=np.int32))


def _quad_box_mesh(n: int, low: float = 0.0, high: float = 1.0) -> CellMesh:
    xs = np.linspace(low, high, n + 1)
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


def _tet_box_mesh(n: int, low: float = -1.0, high: float = 1.0) -> CellMesh:
    xs = np.linspace(low, high, n + 1)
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


def _trimmed_cut_space(
    bg_mesh: CellMesh,
    cell_kind: str,
    level_set_fn: Callable[[Array], Array],
    *,
    component_shape: tuple[int, ...] = (),
    quadrature_order: int = 2,
    nodal_level_set: bool = False,
) -> tuple[phx.discretization.FiniteElementDiscretization, CutFiniteElementPlan]:
    """Trim inactive exterior cells and prepare a CutFiniteElementPlan on the active mesh."""
    bg_space = phx.discretization.FiniteElementPlan(
        bg_mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u",
            phx.discretization.lagrange_element(cell_kind, 1),
            component_shape=component_shape,
        ),
    ).prepare()
    bg_ls: Array | Callable[[Array], Array] = (
        level_set_fn(bg_mesh.coordinates) if nodal_level_set else level_set_fn
    )
    bg_plan = prepare_cut_finite_element_plan(
        bg_space, bg_ls, quadrature_order=quadrature_order
    )
    active_mask = np.asarray(bg_plan.cell_status) != int(CutCellStatus.EXTERIOR)
    trimmed = trim_inactive_cells(bg_mesh, active_mask).trimmed_mesh
    space = phx.discretization.FiniteElementPlan(
        trimmed,
        phx.discretization.FiniteElementFieldSpec(
            "u",
            phx.discretization.lagrange_element(cell_kind, 1),
            component_shape=component_shape,
        ),
    ).prepare()
    ls: Array | Callable[[Array], Array] = (
        level_set_fn(trimmed.coordinates) if nodal_level_set else level_set_fn
    )
    plan = prepare_cut_finite_element_plan(space, ls, quadrature_order=quadrature_order)
    return space, plan


def test_sharp_cutfem_2d_disk_poisson_patch_test_and_optimal_convergence() -> None:
    """2D unfitted CutFEM Poisson on a disk passes affine patch test and achieves O(h^2) L2."""
    radius = 0.65

    def disk_sdf(pts: Array) -> Array:
        return jnp.sqrt(pts[..., 0] ** 2 + pts[..., 1] ** 2) - radius

    # 1. Affine patch test on the unfitted disk.
    space0, plan0 = _trimmed_cut_space(_tri_box_mesh(8), "triangle", disk_sdf)
    block0 = space0.mesh.blocks[0].name
    assert plan0.ghost_facet_domain is not None
    h0 = 2.0 / 8

    def affine(pts: Array, ctx: object) -> Array:
        del ctx
        return 1.3 * pts[..., 0] - 0.7 * pts[..., 1] + 0.5

    patch_form = phx.equations.FiniteElementForm(
        "cutfem-disk-patch",
        "u",
        (
            phx.equations.DiffusionAction(
                "u", 1.0, rules={block0: plan0.volume_quadrature}
            ),
            ExteriorNitscheAction(
                "u",
                phx.equations.coefficient(affine, coefficient_id="affine"),
                diffusion_nitsche_flux(1.0),
                20.0 / h0,
                flux_id="diff-1",
                surface_quadrature=plan0.surface_quadrature,
                action_id="cut-nitsche",
            ),
            GhostPenaltyFacetAction(
                "u",
                0.05,
                plan0.ghost_facet_domain,
                action_id="cut-ghost",
            ),
        ),
    )
    patch_prob = phx.equations.compile_finite_element_problem(patch_form, space0)
    system, rhs = patch_prob.linear_system(storage="sparse")
    sol = np.linalg.solve(patch_prob.to_scipy_csr().toarray(), np.asarray(rhs))
    coords0 = np.asarray(space0.dof_maps[0].dof_coordinates)
    expected0 = np.asarray(affine(jnp.asarray(coords0), None))
    np.testing.assert_allclose(sol, expected0, rtol=0.0, atol=1e-11)
    assert isinstance(system.operator, phx.sparse.SparseCoordinateOperator)

    # 2. Manufactured Poisson u = R^2 - r^2 (-Delta u = 4, u = 0 on r = R) -> O(h^2) L2.
    errors: list[float] = []
    hs: list[float] = []
    for n in (6, 12, 24):
        space, plan = _trimmed_cut_space(_tri_box_mesh(n), "triangle", disk_sdf)
        block = space.mesh.blocks[0].name
        assert plan.ghost_facet_domain is not None
        h = 2.0 / n
        form = phx.equations.FiniteElementForm(
            f"cutfem-disk-conv-{n}",
            "u",
            (
                phx.equations.DiffusionAction(
                    "u", 1.0, rules={block: plan.volume_quadrature}
                ),
                phx.equations.SourceAction(
                    "u", 4.0, rules={block: plan.volume_quadrature}
                ),
                ExteriorNitscheAction(
                    "u",
                    0.0,
                    diffusion_nitsche_flux(1.0),
                    25.0 / h,
                    flux_id="diff-1",
                    surface_quadrature=plan.surface_quadrature,
                    action_id="cut-nitsche",
                ),
                GhostPenaltyFacetAction(
                    "u",
                    0.05,
                    plan.ghost_facet_domain,
                    action_id="cut-ghost",
                ),
            ),
        )
        prob = phx.equations.compile_finite_element_problem(form, space)
        k_mat = prob.to_scipy_csr().toarray()
        u_sol = np.linalg.solve(k_mat, np.asarray(prob.right_hand_side()))
        # Measure L2 error over the active cut domain using the embedded mass matrix!
        mass_prob = phx.equations.compile_finite_element_problem(
            phx.equations.FiniteElementForm(
                f"cut-mass-{n}",
                "u",
                (
                    phx.equations.MassAction(
                        "u", 1.0, rules={block: plan.volume_quadrature}
                    ),
                ),
            ),
            space,
        )
        m_cut = mass_prob.to_scipy_csr().toarray()
        coords = np.asarray(space.dof_maps[0].dof_coordinates)
        u_exact = radius**2 - (coords[:, 0] ** 2 + coords[:, 1] ** 2)
        diff = u_sol - u_exact
        l2 = float(np.sqrt(max(diff @ m_cut @ diff, 0.0)))
        errors.append(l2)
        hs.append(h)

    rate_1 = float(np.log(errors[0] / errors[1]) / np.log(hs[0] / hs[1]))
    rate_2 = float(np.log(errors[1] / errors[2]) / np.log(hs[1] / hs[2]))
    assert rate_1 > 1.75
    assert rate_2 > 1.85


def test_sharp_cutfem_3d_sphere_poisson_patch_test() -> None:
    """3D sharp CutFEM Poisson on a sphere embedded in a tetrahedral grid reproduces affine fields."""
    radius = 0.68

    def sphere_sdf(pts: Array) -> Array:
        return jnp.sqrt(jnp.sum(pts**2, axis=-1)) - radius

    space, plan = _trimmed_cut_space(_tet_box_mesh(4), "tetrahedron", sphere_sdf)
    block = space.mesh.blocks[0].name
    assert plan.ghost_facet_domain is not None
    h = 2.0 / 4

    def affine_3d(pts: Array, ctx: object) -> Array:
        del ctx
        return 0.9 * pts[..., 0] - 0.5 * pts[..., 1] + 0.7 * pts[..., 2] + 0.2

    form = phx.equations.FiniteElementForm(
        "cutfem-3d-sphere",
        "u",
        (
            phx.equations.DiffusionAction(
                "u", 1.0, rules={block: plan.volume_quadrature}
            ),
            ExteriorNitscheAction(
                "u",
                phx.equations.coefficient(affine_3d, coefficient_id="affine-3d"),
                diffusion_nitsche_flux(1.0),
                30.0 / h,
                flux_id="diff-1",
                surface_quadrature=plan.surface_quadrature,
                action_id="cut-nitsche-3d",
            ),
            GhostPenaltyFacetAction(
                "u",
                0.05,
                plan.ghost_facet_domain,
                action_id="cut-ghost-3d",
            ),
        ),
    )
    prob = phx.equations.compile_finite_element_problem(form, space)
    k_mat = prob.to_scipy_csr().toarray()
    np.testing.assert_allclose(k_mat, k_mat.T, atol=1e-11)
    assert float(np.min(np.linalg.eigvalsh(k_mat))) > 0.0
    sol = np.linalg.solve(k_mat, np.asarray(prob.right_hand_side()))
    coords = np.asarray(space.dof_maps[0].dof_coordinates)
    expected = np.asarray(affine_3d(jnp.asarray(coords), None))
    np.testing.assert_allclose(sol, expected, rtol=0.0, atol=1e-11)


def test_cutfem_sliver_conditioning_bound_with_vs_without_ghost_penalty() -> None:
    """As cut volume fraction -> 1e-5, unstabilized kappa explodes while ghost penalty bounds it."""
    # 4x4 quad mesh on [0, 1]^2 (h = 0.25). Vertical cut at x_cut = 0.75 + delta * h
    # creates a sliver column with exact volume fraction = delta in the 4th column of quads!
    # Clamp x=0 strongly (left boundary) and impose Nitsche on the cut line x = x_cut.
    n = 4
    h = 1.0 / n
    bg_mesh = _quad_box_mesh(n, 0.0, 1.0)
    bg_space = phx.discretization.FiniteElementPlan(
        bg_mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.lagrange_element("quadrilateral", 1)
        ),
    ).prepare()
    block = bg_mesh.blocks[0].name
    coords = np.asarray(bg_space.dof_maps[0].dof_coordinates)
    left_mask = coords[:, 0] < 1e-12
    bc_left = phx.discretization.dirichlet_constraint(
        bg_space, "u", boundary_mask=left_mask
    )

    cond_neumann_raw: list[float] = []
    cond_neumann_ghost: list[float] = []
    min_ev_nitsche_raw: list[float] = []
    min_ev_nitsche_ghost: list[float] = []
    cond_nitsche_ghost: list[float] = []
    sliver_fractions = (0.5, 1e-2, 1e-4, 1e-5)

    for eta in sliver_fractions:
        x_cut = 0.75 + eta * h
        plan = prepare_cut_finite_element_plan(
            bg_space,
            lambda pts, xc=x_cut: pts[..., 0] - xc,
            quadrature_order=2,
            predicate_tolerance=1e-14,
        )
        min_frac = float(np.min(np.asarray(plan.volume_fractions)))
        assert min_frac == pytest.approx(eta, rel=1e-2)
        assert plan.ghost_facet_domain is not None

        def linear_u(pts: Array, ctx: object) -> Array:
            del ctx
            return 2.0 * pts[..., 0] + 0.3

        bulk = phx.equations.DiffusionAction(
            "u", 1.0, rules={block: plan.volume_quadrature}
        )
        ghost = GhostPenaltyFacetAction(
            "u",
            0.1,
            plan.ghost_facet_domain,
            action_id="ghost",
        )
        nitsche = ExteriorNitscheAction(
            "u",
            phx.equations.coefficient(linear_u, coefficient_id="u-cut"),
            diffusion_nitsche_flux(1.0),
            20.0 / h,
            flux_id="diff-1",
            surface_quadrature=plan.surface_quadrature,
            action_id="cut-nitsche",
        )

        # 1) Neumann-cut stiffness: unstabilized kappa explodes as O(1/eta), ghost keeps O(1).
        neu_raw = phx.equations.compile_finite_element_problem(
            phx.equations.FiniteElementForm("neu-raw", "u", (bulk,)),
            bg_space,
            constraint=bc_left,
            dirichlet_values=0.0,
        )
        neu_ghost = phx.equations.compile_finite_element_problem(
            phx.equations.FiniteElementForm("neu-ghost", "u", (bulk, ghost)),
            bg_space,
            constraint=bc_left,
            dirichlet_values=0.0,
        )
        cond_neumann_raw.append(float(np.linalg.cond(neu_raw.to_scipy_csr().toarray())))
        cond_neumann_ghost.append(
            float(np.linalg.cond(neu_ghost.to_scipy_csr().toarray()))
        )

        # 2) Nitsche-cut stiffness: unstabilized loses SPD (min_ev < 0), ghost preserves SPD + exactness.
        prob_no_ghost = phx.equations.compile_finite_element_problem(
            phx.equations.FiniteElementForm("no-ghost", "u", (bulk, nitsche)),
            bg_space,
            constraint=bc_left,
            dirichlet_values=lambda pts: 2.0 * pts[..., 0] + 0.3,
        )
        prob_ghost = phx.equations.compile_finite_element_problem(
            phx.equations.FiniteElementForm("with-ghost", "u", (bulk, nitsche, ghost)),
            bg_space,
            constraint=bc_left,
            dirichlet_values=lambda pts: 2.0 * pts[..., 0] + 0.3,
        )
        k_raw = prob_no_ghost.to_scipy_csr().toarray()
        k_stab = prob_ghost.to_scipy_csr().toarray()
        min_ev_nitsche_raw.append(
            float(np.min(np.linalg.eigvalsh(0.5 * (k_raw + k_raw.T))))
        )
        min_ev_nitsche_ghost.append(
            float(np.min(np.linalg.eigvalsh(0.5 * (k_stab + k_stab.T))))
        )
        cond_nitsche_ghost.append(float(np.linalg.cond(k_stab)))

        # Stabilized solution remains exact even at eta = 1e-5!
        sol_stab = np.linalg.solve(k_stab, np.asarray(prob_ghost.right_hand_side()))
        u_full = np.asarray(prob_ghost.expand(jnp.asarray(sol_stab)))
        expected = 2.0 * coords[:, 0] + 0.3
        np.testing.assert_allclose(u_full, expected, rtol=0.0, atol=1e-9)

    # Without ghost penalty, Neumann-cut condition number explodes O(1/eta) > 1e5 at eta=1e-5,
    # and Nitsche-cut stiffness loses coercivity (negative eigenvalue)!
    assert cond_neumann_raw[-1] > 1e5
    assert cond_neumann_raw[-1] > 1e3 * cond_neumann_raw[0]
    assert min_ev_nitsche_raw[-1] < 0.0
    # With ghost penalty, both remain uniformly SPD and bounded independent of eta -> 0!
    assert cond_neumann_ghost[-1] < 5.0 * cond_neumann_ghost[0]
    assert all(ev > 0.0 for ev in min_ev_nitsche_ghost)
    assert cond_nitsche_ghost[-1] < 2.0e3


def test_sharp_cutfem_2d_elasticity_patch_test_and_oblique_cut_roller() -> None:
    """2D unfitted CutFEM linear elasticity reproduces affine displacement and supports oblique roller."""
    radius = 0.65

    def disk_sdf(pts: Array) -> Array:
        return jnp.sqrt(pts[..., 0] ** 2 + pts[..., 1] ** 2) - radius

    space, plan = _trimmed_cut_space(
        _tri_box_mesh(6), "triangle", disk_sdf, component_shape=(2,)
    )
    block = space.mesh.blocks[0].name
    assert plan.ghost_facet_domain is not None
    lam, mu = 1.5, 1.0
    h = 2.0 / 6
    grad_mat = np.asarray([[0.04, -0.02], [0.01, 0.03]])
    shift = np.asarray([0.05, -0.02])

    def affine_disp(pts: Array, ctx: object) -> Array:
        del ctx
        return pts @ jnp.asarray(grad_mat.T) + jnp.asarray(shift)

    kernel = phx.equations._finite_element_variational.LinearElasticityKernel(lam, mu)
    form = phx.equations.FiniteElementForm(
        "cutfem-elast-2d",
        "u",
        (
            phx.equations.CellResidualAction(
                "u",
                ("u",),
                kernel,
                rules={block: plan.volume_quadrature},
                action_id="elasticity",
            ),
            ExteriorNitscheAction(
                "u",
                phx.equations.coefficient(affine_disp, coefficient_id="affine-disp"),
                linear_elasticity_nitsche_flux(lam, mu),
                50.0 * (lam + 2.0 * mu) / h,
                flux_id="hooke-traction",
                surface_quadrature=plan.surface_quadrature,
                action_id="cut-elast-nitsche",
            ),
            GhostPenaltyFacetAction(
                "u",
                0.1 * (lam + 2.0 * mu),
                plan.ghost_facet_domain,
                action_id="cut-elast-ghost",
            ),
        ),
    )
    prob = phx.equations.compile_finite_element_problem(form, space)
    k_mat = prob.to_scipy_csr().toarray()
    np.testing.assert_allclose(k_mat, k_mat.T, atol=1e-11)
    assert float(np.min(np.linalg.eigvalsh(k_mat))) > 0.0
    sol = np.linalg.solve(
        k_mat, np.asarray(prob.right_hand_side()).reshape((-1,))
    ).reshape((-1, 2))
    coords = np.asarray(space.dof_maps[0].dof_coordinates)
    expected = coords @ grad_mat.T + shift
    np.testing.assert_allclose(sol, expected, rtol=0.0, atol=1e-10)

    # Also verify oblique normal roller projector on the circular embedded interface!
    roller_form = phx.equations.FiniteElementForm(
        "cutfem-elast-roller",
        "u",
        (
            phx.equations.CellResidualAction(
                "u",
                ("u",),
                kernel,
                rules={block: plan.volume_quadrature},
                action_id="elasticity",
            ),
            ExteriorNitscheAction(
                "u",
                phx.equations.coefficient(
                    lambda pts, ctx: 0.02 * pts, coefficient_id="radial-expand"
                ),
                linear_elasticity_nitsche_flux(lam, mu),
                50.0 * (lam + 2.0 * mu) / h,
                flux_id="hooke-traction",
                projector=normal_projector("normal"),
                surface_quadrature=plan.surface_quadrature,
                action_id="cut-elast-roller",
            ),
            GhostPenaltyFacetAction(
                "u",
                0.1 * (lam + 2.0 * mu),
                plan.ghost_facet_domain,
                action_id="cut-elast-ghost",
            ),
        ),
    )
    roller_prob = phx.equations.compile_finite_element_problem(roller_form, space)
    u_rad = jnp.asarray(0.02 * coords)
    # Pure isotropic dilation u = 0.02 * x has purely normal traction sigma n = (2(lam+mu)*0.02) n
    # and zero tangential traction, so residual vanishes identically under normal roller!
    np.testing.assert_allclose(np.asarray(roller_prob.residual(u_rad)), 0.0, atol=1e-11)


def test_embedded_quadrature_on_cell_energy_and_local_functional_matches_ad() -> None:
    """EmbeddedQuadrature works on CellEnergyAction and LocalFunctionalAction (value, grad, CSR Hessian)."""
    space, plan = _trimmed_cut_space(
        _tri_box_mesh(4), "triangle", lambda pts: pts[..., 0] - 0.35
    )
    block = space.mesh.blocks[0].name

    def quartic_energy(
        values: Array, gradients: Array, points: Array, context: object
    ) -> Array:
        del points, context
        return 0.5 * jnp.sum(gradients**2, axis=-1) + 0.25 * (values**4)

    p_eng = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "emb-energy",
            "u",
            (
                phx.equations.CellEnergyAction(
                    "u",
                    quartic_energy,
                    rules={block: plan.volume_quadrature},
                    action_id="emb-e",
                ),
            ),
        ),
        space,
    )

    def func_density(
        jets: Mapping[str, phx.variational.LocalFieldJet],
        geometry: phx.variational.LocalGeometry,
        context: phx.variational.FunctionalContext,
    ) -> Array:
        del geometry, context
        val = jets["u"].value
        grd = jets["u"].gradient
        assert val is not None and grd is not None
        return 0.5 * jnp.sum(grd**2, axis=-1) + 0.25 * (val**4)

    functional = phx.variational.Functional(
        "emb-func",
        (
            phx.variational.LocalIntegralTerm(
                "bulk",
                region="omega",
                fields=(phx.variational.FieldJetSpec("u", value=True, gradient=True),),
                density=func_density,
                density_id="emb-func-density",
            ),
        ),
        variable_fields=("u",),
    )
    p_func = phx.equations.compile_finite_element_functional(
        functional,
        space,
        fields={"u": "u"},
        regions={"omega": None},
        rules={"omega": {block: plan.volume_quadrature}},
    )

    rng = np.random.default_rng(99)
    u = jnp.asarray(rng.uniform(-0.5, 0.5, size=p_eng.state_space.size))
    val, grad_res = p_func.value_and_residual(u)
    assert np.isfinite(float(val))
    np.testing.assert_allclose(
        np.asarray(p_eng.residual(u)), np.asarray(grad_res), atol=1e-12
    )
    ad_jac = np.asarray(jax.jacfwd(p_eng.residual)(u))
    np.testing.assert_allclose(p_eng.to_scipy_csr(state=u).toarray(), ad_jac, atol=1e-12)
    np.testing.assert_allclose(p_func.to_scipy_csr(state=u).toarray(), ad_jac, atol=1e-12)


def test_diffuse_domain_nitsche_end_to_end_solve() -> None:
    """End-to-end diffuse-domain Poisson with DiffuseDomainPlan + ExteriorNitscheAction."""
    mesh = _tri_box_mesh(12, -1.0, 1.0)
    space = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.lagrange_element("triangle", 1)
        ),
    ).prepare()
    radius = 0.65
    coords = np.asarray(mesh.coordinates, dtype=np.float64)
    nodal_sdf = jnp.asarray(
        np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2) - radius, dtype=jnp.float64
    )
    diffuse_plan = DiffuseDomainPlan(0.08, minimum_density=1e-4, profile="tanh")

    def heaviside_coeff(pts: Array, ctx: object) -> Array:
        del ctx
        r = jnp.sqrt(pts[..., 0] ** 2 + pts[..., 1] ** 2)
        sdf_vals = r - radius
        sdf_grads = pts / jnp.maximum(r, 1e-12)[..., None]
        return evaluate_diffuse_fields_at_points(
            diffuse_plan, sdf_vals, sdf_grads
        ).heaviside

    def affine_target(pts: Array, ctx: object) -> Array:
        del ctx
        return 1.2 * pts[..., 0] - 0.5 * pts[..., 1] + 0.4

    # Bulk diffuse diffusion int H_eps(s) grad u . grad v dV + diffuse Nitsche boundary band!
    form = phx.equations.FiniteElementForm(
        "diffuse-poisson",
        "u",
        (
            phx.equations.DiffusionAction(
                "u",
                phx.equations.coefficient(heaviside_coeff, coefficient_id="H-eps"),
            ),
            ExteriorNitscheAction(
                "u",
                phx.equations.coefficient(affine_target, coefficient_id="u-d"),
                diffusion_nitsche_flux(1.0),
                60.0,
                flux_id="diff-1",
                variant="symmetric",
                diffuse_plan=diffuse_plan,
                diffuse_sdf=nodal_sdf,
                action_id="diffuse-nitsche",
            ),
        ),
    )
    prob = phx.equations.compile_finite_element_problem(form, space)
    system, rhs = prob.linear_system(storage="sparse")
    k_mat = prob.to_scipy_csr().toarray()
    np.testing.assert_allclose(k_mat, k_mat.T, atol=1e-11)
    assert float(np.min(np.linalg.eigvalsh(k_mat))) > 0.0
    sol = np.linalg.solve(k_mat, np.asarray(rhs))
    expected = np.asarray(affine_target(jnp.asarray(coords), None))
    # Inside the core interior (r < radius - 2*bandwidth), diffuse solution matches exact affine field closely!
    interior = np.sqrt(coords[:, 0] ** 2 + coords[:, 1] ** 2) < (
        radius - 2.0 * diffuse_plan.bandwidth
    )
    assert np.count_nonzero(interior) > 10
    np.testing.assert_allclose(sol[interior], expected[interior], rtol=0.0, atol=5e-2)
    assert isinstance(system.operator, phx.sparse.SparseCoordinateOperator)


@pytest.mark.strict_jax
def test_unfitted_cutfem_and_diffuse_nitsche_residuals_pass_strict_jax() -> None:
    """Sharp CutFEM (embedded volume + surface Nitsche + ghost) and diffuse Nitsche pass strict_jax."""
    radius = 0.65

    def disk_sdf(pts: Array) -> Array:
        return jnp.sqrt(pts[..., 0] ** 2 + pts[..., 1] ** 2) - radius

    space, plan = _trimmed_cut_space(_tri_box_mesh(4), "triangle", disk_sdf)
    block = space.mesh.blocks[0].name
    assert plan.ghost_facet_domain is not None
    policy = phx.equations.FiniteElementExecutionPolicy(realization="matrix_free")

    def affine(pts: Array, ctx: object) -> Array:
        del ctx
        return 1.3 * pts[..., 0] - 0.7 * pts[..., 1] + 0.5

    cut_form = phx.equations.FiniteElementForm(
        "cutfem-strict-jax",
        "u",
        (
            phx.equations.DiffusionAction(
                "u", 1.0, rules={block: plan.volume_quadrature}
            ),
            ExteriorNitscheAction(
                "u",
                phx.equations.coefficient(affine, coefficient_id="affine"),
                diffusion_nitsche_flux(1.0),
                40.0,
                flux_id="diff-1",
                surface_quadrature=plan.surface_quadrature,
                action_id="cut-nitsche",
            ),
            GhostPenaltyFacetAction(
                "u",
                0.05,
                plan.ghost_facet_domain,
                action_id="cut-ghost",
            ),
        ),
    )
    cut_prob = phx.equations.compile_finite_element_problem(
        cut_form, space, execution_policy=policy
    )
    coords = jnp.asarray(space.dof_maps[0].dof_coordinates, dtype=jnp.float64)
    u_exact = affine(coords, None)
    np.testing.assert_allclose(
        np.asarray(cut_prob.residual(u_exact), dtype=jnp.float64),
        0.0,
        rtol=0.0,
        atol=1e-11,
    )

    diffuse_plan = DiffuseDomainPlan(0.12, minimum_density=1e-4, profile="tanh")
    nodal_sdf = disk_sdf(jnp.asarray(space.mesh.coordinates, dtype=jnp.float64))
    diffuse_form = phx.equations.FiniteElementForm(
        "diffuse-strict-jax",
        "u",
        (
            ExteriorNitscheAction(
                "u",
                phx.equations.coefficient(affine, coefficient_id="affine"),
                diffusion_nitsche_flux(1.0),
                40.0,
                flux_id="diff-1",
                diffuse_plan=diffuse_plan,
                diffuse_sdf=nodal_sdf,
                action_id="diffuse-nitsche",
            ),
        ),
    )
    diffuse_prob = phx.equations.compile_finite_element_problem(
        diffuse_form, space, execution_policy=policy
    )
    res_diff = diffuse_prob.residual(u_exact)
    assert bool(jnp.all(jnp.isfinite(res_diff)))
    jac_diff = jax.jacfwd(diffuse_prob.residual)(u_exact)
    assert bool(jnp.all(jnp.isfinite(jac_diff)))
    np.testing.assert_allclose(jac_diff, jac_diff.T, rtol=0.0, atol=1e-12)
