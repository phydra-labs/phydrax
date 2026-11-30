#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for nonlinear FEM CSR tangent assembly and general sparse MPC lowering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
import phydrax.ein as ein
from phydrax.applications.solid_mechanics import neo_hookean_form, NeoHookeanParameters
from phydrax.discretization._cell_mesh import CellBlock, CellMesh
from phydrax.equations.fem._exterior_nitsche import (
    diffusion_nitsche_flux,
    ExteriorNitscheAction,
    GhostPenaltyFacetAction,
)
from phydrax.equations.fem._tangent_assembly import (
    assemble_finite_element_tangent,
    plan_finite_element_tangent,
    PreparedFiniteElementTangent,
    refresh_finite_element_tangent,
)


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


def _annulus(parameters: np.ndarray) -> np.ndarray:
    radius = 1.0 + parameters[..., 0]
    angle = 0.5 * np.pi * parameters[..., 1]
    return np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1)


def _curved_p2_space(
    n: int = 2, component_shape: tuple[int, ...] = ()
) -> phx.discretization.FiniteElementDiscretization:
    base = _tri_mesh(n)
    p2 = phx.discretization.lagrange_element("triangle", 2)
    nodes = phx.discretization.FiniteElementDofMap(base, (p2,))
    curved = CellMesh.from_triangles(
        jnp.asarray(_annulus(np.asarray(base.coordinates))),
        jnp.asarray(base.blocks[0].vertices, dtype=np.int32),
    )
    coord_spec = phx.discretization.CellGeometrySpec(
        {curved.blocks[0].name: p2},
        {curved.blocks[0].name: np.asarray(nodes.cell_dofs[0])},
        _annulus(np.asarray(nodes.dof_coordinates)),
    )
    return phx.discretization.FiniteElementPlan(
        curved,
        phx.discretization.FiniteElementFieldSpec(
            "u", p2, component_shape=component_shape
        ),
        coordinate_spec=coord_spec,
    ).prepare()


def _dense_ad_jacobian(
    problem: phx.equations.CompiledFiniteElementProblem,
    state: Any,
) -> np.ndarray:
    flat0 = problem.state_space.flatten(state)

    def flat_res(flat_val: Array) -> Array:
        st = problem.state_space.unflatten(flat_val)
        return problem.residual_space.flatten(problem.residual(st))

    return np.asarray(jax.jacfwd(flat_res)(flat0))


def test_nonlinear_cell_residual_and_energy_csr_tangent_matches_ad() -> None:
    """Nonlinear p-Laplacian CellResidualAction and quartic CellEnergyAction match AD."""
    mesh = _tri_mesh(3)
    space = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.lagrange_element("triangle", 1)
        ),
    ).prepare()

    def p_laplacian_kernel(
        values: tuple[Array, ...],
        gradients: tuple[Array, ...],
        points: Array,
        weights: Array,
        test_basis: Array,
        test_gradients: Array,
        context: object,
    ) -> Array:
        del points, context
        u = values[0]
        g = gradients[0]
        coeff = 1.0 + jnp.sum(g * g, axis=-1)
        diff_term = ein.contract("cq,cq,cqid,cqd->ci", weights, coeff, test_gradients, g)
        react_term = ein.contract("cq,cq,qi->ci", weights, u**3, test_basis)
        return diff_term + react_term

    def energy_density(
        values: Array,
        gradients: Array,
        points: Array,
        context: object,
    ) -> Array:
        del points, context
        g2 = jnp.sum(gradients * gradients, axis=-1)
        return 0.5 * g2 + 0.25 * (g2**2) + 0.25 * (values**4)

    constraint = phx.discretization.dirichlet_constraint(space, "u")
    p_res = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "nl-cell-res",
            "u",
            (
                phx.equations.CellResidualAction(
                    "u", ("u",), p_laplacian_kernel, action_id="p-lap"
                ),
            ),
        ),
        space,
        constraint=constraint,
        dirichlet_values=lambda pts: 0.2 * pts[..., 0],
    )
    p_eng = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "nl-cell-eng",
            "u",
            (phx.equations.CellEnergyAction("u", energy_density, action_id="quartic-e"),),
        ),
        space,
        constraint=constraint,
        dirichlet_values=lambda pts: 0.2 * pts[..., 0],
    )
    rng = np.random.default_rng(11)
    u0 = jnp.asarray(rng.uniform(-0.8, 0.9, size=p_res.state_space.size))

    for prob in (p_res, p_eng):
        direct_op = assemble_finite_element_tangent(prob, u0)
        assert isinstance(direct_op, phx.sparse.SparseCoordinateOperator)
        csr = prob.to_scipy_csr(state=u0)
        ad_jac = _dense_ad_jacobian(prob, u0)
        np.testing.assert_allclose(csr.toarray(), ad_jac, rtol=0.0, atol=1e-12)
        op = prob.operator_function(u0, None)
        assert isinstance(op, phx.sparse.SparseCoordinateOperator)
        lin_op = prob.linearization_operator(u0, None)
        assert isinstance(lin_op, la.FunctionLinearOperator)

    # Both formulations represent the exact same variational PDE!
    np.testing.assert_allclose(
        p_res.to_scipy_csr(state=u0).toarray(),
        p_eng.to_scipy_csr(state=u0).toarray(),
        rtol=0.0,
        atol=1e-12,
    )


def test_local_functional_neo_hookean_and_curved_p2_cell_transforms_invariant() -> None:
    """Nonlinear Neo-Hookean LocalFunctionalAction on curved P2 mesh preserves cell_transforms."""
    space = _curved_p2_space(n=2, component_shape=(2,))
    params = NeoHookeanParameters.from_shear_bulk(2.5, 9.0)
    form = neo_hookean_form("u", params)
    constraint = phx.discretization.dirichlet_constraint(space, "u")
    problem = phx.equations.compile_finite_element_problem(
        form,
        space,
        constraint=constraint,
        dirichlet_values=lambda pts: 0.04 * pts,
    )
    rng = np.random.default_rng(23)
    state = jnp.asarray(
        rng.uniform(-0.03, 0.03, size=problem.state_space.structure().shape)
    )
    csr = problem.to_scipy_csr(state=state)
    ad_jac = _dense_ad_jacobian(problem, state)
    scale = max(float(np.max(np.abs(ad_jac))), 1.0)
    np.testing.assert_allclose(csr.toarray(), ad_jac, rtol=0.0, atol=1e-12 * scale)
    np.testing.assert_allclose(
        csr.toarray(), csr.toarray().T, rtol=0.0, atol=1e-12 * scale
    )


def test_multifield_coupled_residual_and_functional_sparse_tangents() -> None:
    """Multi-field coupled CellResidualAction and LocalFunctionalAction assemble exact CSR."""
    mesh = _tri_mesh(3)
    space = phx.discretization.FiniteElementPlan(
        mesh,
        (
            phx.discretization.FiniteElementFieldSpec(
                "u",
                phx.discretization.lagrange_element("triangle", 2),
                component_shape=(2,),
            ),
            phx.discretization.FiniteElementFieldSpec(
                "p", phx.discretization.lagrange_element("triangle", 1)
            ),
        ),
    ).prepare()

    def coupled_momentum(
        values: tuple[Array, ...],
        gradients: tuple[Array, ...],
        points: Array,
        weights: Array,
        test_basis: Array,
        test_gradients: Array,
        context: object,
    ) -> Array:
        del points, test_basis, context
        p_val = values[1]  # (c, q)
        u_grad = gradients[0]  # (c, q, d, comp)
        visc = 1.0 + 0.5 * jnp.sum(u_grad**2, axis=(-2, -1))
        stress_part = ein.contract(
            "cq,cq,cqid,cqdk->cik", weights, visc, test_gradients, u_grad
        )
        pressure_part = -ein.contract("cq,cq,cqik->cik", weights, p_val, test_gradients)
        return stress_part + pressure_part

    def continuity(
        values: tuple[Array, ...],
        gradients: tuple[Array, ...],
        points: Array,
        weights: Array,
        test_basis: Array,
        test_gradients: Array,
        context: object,
    ) -> Array:
        del points, test_gradients, context
        u_grad = gradients[0]  # (c, q, d, comp)
        p_val = values[1]
        div_u = u_grad[..., 0, 0] + u_grad[..., 1, 1]
        return ein.contract("cq,cq,qi->ci", weights, -div_u - 0.1 * p_val**3, test_basis)

    form = phx.equations.FiniteElementForm(
        "coupled-mixed-nl",
        ("u", "p"),
        (
            phx.equations.CellResidualAction(
                "u", ("u", "p"), coupled_momentum, action_id="momentum"
            ),
            phx.equations.CellResidualAction(
                "p", ("u", "p"), continuity, action_id="continuity"
            ),
        ),
    )
    u_bc = phx.discretization.dirichlet_constraint(space, "u")
    problem = phx.equations.compile_finite_element_problem(
        form,
        space,
        constraints={"u": u_bc},
        dirichlet_values_by_field={"u": 0.0},
    )
    rng = np.random.default_rng(77)
    assert isinstance(problem.state_space, la.BlockSpace)
    u_space, p_space = problem.state_space.spaces
    state = (
        jnp.asarray(rng.uniform(-0.3, 0.3, size=u_space.structure().shape)),
        jnp.asarray(rng.uniform(-0.3, 0.3, size=p_space.structure().shape)),
    )
    csr = problem.to_scipy_csr(state=state)
    ad_jac = _dense_ad_jacobian(problem, state)
    scale = max(float(np.max(np.abs(ad_jac))), 1.0)
    np.testing.assert_allclose(csr.toarray(), ad_jac, rtol=0.0, atol=1e-12 * scale)

    # Also test multi-field coupled LocalFunctionalAction!
    def coupled_density(
        jets: Mapping[str, phx.variational.LocalFieldJet],
        geometry: phx.variational.LocalGeometry,
        context: phx.variational.FunctionalContext,
    ) -> Array:
        del geometry, context
        u_g = jets["disp"].gradient
        p_v = jets["pres"].value
        assert u_g is not None and p_v is not None
        div_u = u_g[..., 0, 0] + u_g[..., 1, 1]
        return 0.5 * jnp.sum(u_g**2, axis=(-2, -1)) - p_v * div_u - 0.25 * p_v**4

    functional = phx.variational.Functional(
        "coupled-energy",
        (
            phx.variational.LocalIntegralTerm(
                "bulk",
                region="omega",
                fields=(
                    phx.variational.FieldJetSpec("disp", value=False, gradient=True),
                    phx.variational.FieldJetSpec("pres", value=True, gradient=False),
                ),
                density=coupled_density,
                density_id="coupled-density",
            ),
        ),
        variable_fields=("disp", "pres"),
    )
    func_problem = phx.equations.compile_finite_element_functional(
        functional,
        space,
        fields={"disp": "u", "pres": "p"},
        regions={"omega": None},
    )
    u_full = jnp.asarray(
        rng.uniform(-0.2, 0.2, size=space.field_spaces[0].vector_space.structure().shape)
    )
    p_full = jnp.asarray(
        rng.uniform(-0.2, 0.2, size=space.field_spaces[1].vector_space.structure().shape)
    )
    func_csr = func_problem.to_scipy_csr(state=(u_full, p_full))
    func_ad = _dense_ad_jacobian(func_problem, (u_full, p_full))
    np.testing.assert_allclose(func_csr.toarray(), func_ad, rtol=0.0, atol=1e-12)


def test_plan_and_refresh_tangent_pattern_invariance_and_newton_solve() -> None:
    """PreparedFiniteElementTangent refreshes CSR values in O(nnz) across Newton steps."""
    mesh = _tri_mesh(4)
    space = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.lagrange_element("triangle", 1)
        ),
    ).prepare()

    def nonlinear_density(
        values: Array,
        gradients: Array,
        points: Array,
        context: object,
    ) -> Array:
        del points, context
        g2 = jnp.sum(gradients * gradients, axis=-1)
        return 0.5 * g2 + 0.15 * (g2**2) + 0.25 * (values**4)

    nitsche = ExteriorNitscheAction(
        "u",
        0.3,
        diffusion_nitsche_flux(1.0),
        40.0,
        flux_id="diff-1",
        action_id="nitsche-bc",
    )
    ghost = GhostPenaltyFacetAction(
        "u",
        0.05,
        space.interior_facet_domain,
        action_id="ghost-stab",
    )
    problem = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "nl-refresh-newton",
            "u",
            (
                phx.equations.CellEnergyAction("u", nonlinear_density, action_id="nl-e"),
                phx.equations.SourceAction("u", 2.0),
                nitsche,
                ghost,
            ),
        ),
        space,
    )
    u = problem.state_space.zeros()
    prepared = plan_finite_element_tangent(problem, u)
    assert isinstance(prepared, PreparedFiniteElementTangent)
    assert int(prepared.numeric_version) == 0
    s0 = prepared.operator.sparse_storage()

    # Run Newton steps using cached symbolic plan + O(nnz) refresh inside jit!
    refresh_jit = jax.jit(
        lambda prep, st: refresh_finite_element_tangent(prep, problem, st)
    )
    lu_policy = la.SparseFactorizationPolicy("lu", ordering="nested-dissection")
    for step in range(8):
        res = problem.residual(u)
        res_norm = float(jnp.linalg.norm(res))
        if res_norm < 1e-12:
            break
        if step > 0:
            prepared = refresh_jit(prepared, u)
            assert int(prepared.numeric_version) == step
            sk = prepared.operator.sparse_storage()
            assert jnp.array_equal(s0.indptr, sk.indptr)
            assert jnp.array_equal(s0.indices, sk.indices)
        factor = la.factorize_sparse(prepared.operator, lu_policy)
        solved = factor.solve(-res)
        assert bool(solved.success)
        u = u + solved.value

    assert float(jnp.linalg.norm(problem.residual(u))) < 1e-12
    # Final tangent matches AD exactly.
    final_prepared = refresh_jit(prepared, u)
    np.testing.assert_allclose(
        problem.to_scipy_csr(state=u).toarray(),
        _dense_ad_jacobian(problem, u),
        rtol=0.0,
        atol=1e-11,
    )
    assert final_prepared.assembly_plan.plan_id == prepared.assembly_plan.plan_id


def test_general_hanging_node_mpc_sparse_lowering_and_nonlinear_newton() -> None:
    """General hanging-node MPC P^T K(u) P works in linear_system(storage='sparse') and nonlinear Newton."""
    # 2x2 quad mesh (9 vertices, 4 cells): enforce vertex 4 (center) = 0.5*v3 + 0.5*v5 (hanging-node-like MPC)
    # and strongly clamp boundary vertices (0, 1, 2, 3, 5, 6, 7, 8) except keep 3, 4, 5 coupled!
    xs = np.linspace(0.0, 1.0, 4)  # 4x4 grid = 16 vertices, 9 quads
    pts = np.stack(np.meshgrid(xs, xs, indexing="ij"), axis=-1).reshape((-1, 2))
    idx = np.arange(16, dtype=np.int32).reshape((4, 4))
    cells = np.stack(
        (
            idx[:-1, :-1].ravel(),
            idx[1:, :-1].ravel(),
            idx[1:, 1:].ravel(),
            idx[:-1, 1:].ravel(),
        ),
        axis=-1,
    )
    mesh = CellMesh(pts, (CellBlock("cells", "quadrilateral", cells.astype(np.int32)),))
    space = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.lagrange_element("quadrilateral", 1)
        ),
    ).prepare()

    # Interior vertices are (1,1)=5, (1,2)=6, (2,1)=9, (2,2)=10.
    # Clamp all boundary vertices to 0, and tie interior vertex 10 = 0.5 * v5 + 0.5 * v6 (general weighted MPC!).
    masters = (5, 6, 9)
    slave = 10
    full_space = space.field_spaces[0].vector_space
    reduced_space = la.ArraySpace((len(masters),), dtype=jnp.float64)
    # P maps reduced [z0, z1, z2] -> full: u[5]=z0, u[6]=z1, u[9]=z2, u[10]=0.5*z0 + 0.5*z1, rest 0.
    src_cols = np.asarray([0, 1, 2, 0, 1], dtype=np.int32)
    tgt_rows = np.asarray([5, 6, 9, slave, slave], dtype=np.int32)
    weights = jnp.asarray([1.0, 1.0, 1.0, 0.5, 0.5], dtype=jnp.float64)
    prolongation = phx.sparse.SparseCoordinateOperator(
        phx.sparse.EdgeRelation(src_cols, tgt_rows, source_size=3, target_size=16),
        weights,
        source=reduced_space,
        target=full_space,
    )
    mpc = la.ConstraintMap(full_space, reduced_space, prolongation)
    assert mpc.coordinate_selection() is None

    # 1. Linear problem: linear_system(storage="sparse") and to_scipy_csr() work via P^T K P!
    lin_form = phx.equations.FiniteElementForm(
        "mpc-poisson",
        "u",
        (phx.equations.DiffusionAction("u", 1.0), phx.equations.SourceAction("u", 4.0)),
        properties=la.OperatorProperties(
            self_adjoint=True,
            positive_definite=True,
            evidence={"self_adjoint": "asserted", "positive_definite": "asserted"},
        ),
    )
    lin_prob = phx.equations.compile_finite_element_problem(
        lin_form, space, constraint=mpc
    )
    system, rhs = lin_prob.linear_system(storage="sparse")
    assert isinstance(system.operator, phx.sparse.SparseCoordinateOperator)
    lin_csr = lin_prob.to_scipy_csr().toarray()
    np.testing.assert_allclose(
        lin_csr, _dense_ad_jacobian(lin_prob, lin_prob.state_space.zeros()), atol=1e-12
    )
    lin_sol = la.solve(
        system,
        rhs,
        policy=la.LinearSolvePolicy(
            la.PCG(),
            preconditioning=la.PreconditioningPolicy(
                la.SparseFactorizationPreconditionerBuilder(
                    la.SparseFactorizationPolicy("cholesky", ordering="nested-dissection")
                )
            ),
        ),
    )
    assert bool(lin_sol.successful)
    expanded = np.asarray(lin_prob.expand(lin_sol.value))
    assert np.isclose(expanded[slave], 0.5 * (expanded[5] + expanded[6]), atol=1e-13)

    # 2. Nonlinear problem under general MPC: cached refresh + Newton convergence!
    def nl_density(
        values: Array,
        gradients: Array,
        points: Array,
        context: object,
    ) -> Array:
        del points, context
        g2 = jnp.sum(gradients * gradients, axis=-1)
        return 0.5 * g2 + 0.2 * (g2**2) + 0.25 * (values**4)

    nl_prob = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "mpc-nl-newton",
            "u",
            (
                phx.equations.CellEnergyAction("u", nl_density, action_id="nl-e"),
                phx.equations.SourceAction("u", 6.0),
            ),
        ),
        space,
        constraint=mpc,
    )
    z = nl_prob.state_space.zeros()
    prepared = nl_prob.plan_tangent_assembly(z)
    assert prepared.constraint_reduction is not None
    s0 = prepared.operator.sparse_storage()
    lu_policy = la.SparseFactorizationPolicy("lu")

    for step in range(8):
        res = nl_prob.residual(z)
        if float(jnp.linalg.norm(res)) < 1e-12:
            break
        if step > 0:
            prepared = nl_prob.refresh_tangent_assembly(prepared, z)
            assert int(prepared.numeric_version) == step
            sk = prepared.operator.sparse_storage()
            assert jnp.array_equal(s0.indptr, sk.indptr)
            assert jnp.array_equal(s0.indices, sk.indices)
        np.testing.assert_allclose(
            nl_prob.to_scipy_csr(state=z).toarray(),
            _dense_ad_jacobian(nl_prob, z),
            rtol=0.0,
            atol=1e-12,
        )
        factor = la.factorize_sparse(prepared.operator, lu_policy)
        solved = factor.solve(-res)
        assert bool(solved.success)
        z = z + solved.value

    assert float(jnp.linalg.norm(nl_prob.residual(z))) < 1e-12
    u_full = np.asarray(nl_prob.expand(z))
    assert np.isclose(u_full[slave], 0.5 * (u_full[5] + u_full[6]), atol=1e-13)
    assert float(np.max(np.abs(u_full))) > 1e-2

    # 3. Verify opaque matrix-free prolongation still fails closed in linear_system(storage='sparse').
    opaque_p = la.FunctionLinearOperator(
        lambda v: prolongation.mv(v),
        source=reduced_space,
        target=full_space,
        transpose_action=lambda v: prolongation.transpose_mv(v),
    )
    opaque_prob = phx.equations.compile_finite_element_problem(
        lin_form, space, constraint=la.ConstraintMap(full_space, reduced_space, opaque_p)
    )
    with pytest.raises(ValueError, match="structural sparse actions"):
        opaque_prob.linear_system(storage="sparse")


def test_operator_function_under_jit_and_sparse_capability_propagation() -> None:
    """operator_function works inside jax.jit and does not swallow SparseAssemblyPolicy refusals."""
    mesh = _tri_mesh(3)
    space = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.lagrange_element("triangle", 1)
        ),
    ).prepare()

    def energy_density(
        values: Array, gradients: Array, points: Array, context: object
    ) -> Array:
        del points, context
        g2 = jnp.sum(gradients * gradients, axis=-1)
        return 0.5 * g2 + 0.25 * (g2**2) + 0.25 * (values**4)

    constraint = phx.discretization.dirichlet_constraint(space, "u")
    prob = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "jit-op-fn",
            "u",
            (phx.equations.CellEnergyAction("u", energy_density, action_id="quartic"),),
        ),
        space,
        constraint=constraint,
        dirichlet_values=lambda pts: 0.2 * pts[..., 0],
    )
    rng = np.random.default_rng(19)
    z = jnp.asarray(rng.uniform(-0.5, 0.5, size=prob.state_space.size), dtype=jnp.float64)
    jitted_mv = jax.jit(lambda state: prob.operator_function(state, None).mv(state))(z)
    eager_mv = prob.operator_function(z, None).mv(z)
    np.testing.assert_allclose(jitted_mv, eager_mv, rtol=0.0, atol=1e-12)

    with pytest.raises(la.LinearCapabilityError, match="nonzeros|contributions"):
        prob.assemble_tangent(z, policy=la.SparseAssemblyPolicy(max_nnz=1))


def test_spatial_linear_elasticity_and_cutfem_b_bar_f_bar_tangent_assembly() -> None:
    """Cell-located LinearElasticityKernel and CutFEM B-bar/F-bar assemble exact CSR tangents."""
    xs = np.linspace(0.0, 1.0, 3, dtype=np.float64)
    pts = np.stack(np.meshgrid(xs, xs, indexing="ij"), axis=-1).reshape((-1, 2))
    idx = np.arange(9, dtype=np.int32).reshape((3, 3))
    cells = np.stack(
        (
            idx[:-1, :-1].ravel(),
            idx[1:, :-1].ravel(),
            idx[1:, 1:].ravel(),
            idx[:-1, 1:].ravel(),
        ),
        axis=-1,
    )
    mesh = CellMesh(
        jnp.asarray(pts, dtype=jnp.float64),
        (CellBlock("quads", "quadrilateral", cells.astype(np.int32)),),
    )
    space = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u",
            phx.discretization.lagrange_element("quadrilateral", 1),
            component_shape=(2,),
        ),
    ).prepare()
    rng = np.random.default_rng(303)
    u = jnp.asarray(
        rng.uniform(
            -0.04, 0.04, size=space.field_spaces[0].vector_space.structure().shape
        ),
        dtype=jnp.float64,
    )

    # 1. Cell-located LinearElasticityKernel (Hooke + B-bar) in assemble_tangent and linear_system(storage="sparse").
    lam_cell = phx.equations.coefficient(
        jnp.asarray([8.0, 12.0, 16.0, 20.0], dtype=jnp.float64),
        location="cell",
        support_id=space.support.support_id,
        entity_set_id=space.cell_domain.entity_set_id,
    )
    mu_cell = phx.equations.coefficient(
        jnp.asarray([1.5, 2.0, 2.5, 3.0], dtype=jnp.float64),
        location="cell",
        support_id=space.support.support_id,
        entity_set_id=space.cell_domain.entity_set_id,
    )
    for plan in (
        None,
        phx.equations.fem.FiniteElementVolumetricStabilizationPlan("b_bar"),
    ):
        form = phx.equations.fem.linear_elasticity_form(
            "u", lam_cell, mu_cell, stabilization=plan
        )
        prob = phx.equations.compile_finite_element_problem(form, space)
        tangent_op = assemble_finite_element_tangent(prob, u)
        assert isinstance(tangent_op, phx.sparse.SparseCoordinateOperator)
        system, _ = prob.linear_system(storage="sparse")
        assert isinstance(system.operator, phx.sparse.SparseCoordinateOperator)
        ad_jac = _dense_ad_jacobian(prob, u)
        np.testing.assert_allclose(prob.to_scipy_csr().toarray(), ad_jac, atol=1e-11)
        np.testing.assert_allclose(
            prob.to_scipy_csr(state=u).toarray(), ad_jac, atol=1e-11
        )

    # 2. CutFEM (untrimmed mesh with empty exterior cells) + B-bar AND + F-bar.
    from phydrax.discretization.fem._unfitted import (
        CutCellStatus,
        prepare_cut_finite_element_plan,
    )

    cut_plan = prepare_cut_finite_element_plan(
        space, lambda p: p[..., 0] - 0.35, quadrature_order=2
    )
    statuses = np.asarray(cut_plan.cell_status)
    assert np.any(statuses == int(CutCellStatus.EXTERIOR))
    assert np.any(statuses == int(CutCellStatus.CUT))
    block = space.mesh.blocks[0].name

    bbar_cut_kernel = phx.equations._finite_element_variational.LinearElasticityKernel(
        15.0,
        2.0,
        stabilization=phx.equations.fem.FiniteElementVolumetricStabilizationPlan("b_bar"),
    )
    bbar_cut_prob = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "cutfem-bbar",
            "u",
            (
                phx.equations.CellResidualAction(
                    "u",
                    ("u",),
                    bbar_cut_kernel,
                    rules={block: cut_plan.volume_quadrature},
                    action_id="cut-bbar",
                ),
            ),
        ),
        space,
    )
    bbar_res = bbar_cut_prob.residual(u)
    assert bool(jnp.all(jnp.isfinite(bbar_res)))
    bbar_ad = _dense_ad_jacobian(bbar_cut_prob, u)
    np.testing.assert_allclose(
        bbar_cut_prob.to_scipy_csr().toarray(), bbar_ad, atol=1e-11
    )
    np.testing.assert_allclose(
        bbar_cut_prob.to_scipy_csr(state=u).toarray(), bbar_ad, atol=1e-11
    )

    fbar_cut_kernel = phx.equations.fem.FBarHyperelasticKernel(
        NeoHookeanParameters.from_shear_bulk(2.0, 20.0),
        formulation="decoupled_isochoric",
        stabilization=phx.equations.fem.FiniteElementVolumetricStabilizationPlan("f_bar"),
    )
    fbar_cut_prob = phx.equations.compile_finite_element_problem(
        phx.equations.FiniteElementForm(
            "cutfem-fbar",
            "u",
            (
                phx.equations.CellResidualAction(
                    "u",
                    ("u",),
                    fbar_cut_kernel,
                    rules={block: cut_plan.volume_quadrature},
                    action_id="cut-fbar",
                ),
            ),
        ),
        space,
    )
    fbar_res = fbar_cut_prob.residual(u)
    assert bool(jnp.all(jnp.isfinite(fbar_res)))
    fbar_ad = _dense_ad_jacobian(fbar_cut_prob, u)
    np.testing.assert_allclose(
        fbar_cut_prob.to_scipy_csr(state=u).toarray(), fbar_ad, atol=1e-11
    )


def test_refresh_finite_element_tangent_local_functional_under_filter_jit() -> None:
    """JIT-compiled tangent refresh on LocalFunctionalAction evaluates _rule_id safely."""
    import equinox as eqx

    mesh = _tri_mesh(2)
    space = phx.discretization.FiniteElementPlan(
        mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u",
            phx.discretization.lagrange_element("triangle", 1),
            component_shape=(2,),
        ),
    ).prepare()
    params = NeoHookeanParameters.from_shear_bulk(2.0, 10.0)
    form = neo_hookean_form("u", params, form_id="jit-refresh-nh")
    constraint = phx.discretization.dirichlet_constraint(space, "u")
    prob = phx.equations.compile_finite_element_problem(
        form,
        space,
        constraint=constraint,
        dirichlet_values=lambda pts: jnp.zeros_like(pts),
    )
    u0 = prob.state_space.zeros()
    prepared = plan_finite_element_tangent(prob, u0)

    @eqx.filter_jit
    def refresh_step(
        state_prep: PreparedFiniteElementTangent, u_val: Array
    ) -> PreparedFiniteElementTangent:
        return refresh_finite_element_tangent(state_prep, prob, u_val)

    u1 = jnp.linspace(0.0, 0.03, u0.size, dtype=jnp.float64).reshape(u0.shape)
    refreshed = refresh_step(prepared, u1)
    assert refreshed.assembly_plan.plan_id == prepared.assembly_plan.plan_id
    assert isinstance(refreshed.operator, phx.sparse.SparseCoordinateOperator)
    dense_refreshed = np.asarray(
        jax.vmap(refreshed.operator.mv)(jnp.eye(u0.size, dtype=jnp.float64))
    ).T
    np.testing.assert_allclose(
        dense_refreshed,
        _dense_ad_jacobian(prob, u1),
        atol=1e-11,
    )
