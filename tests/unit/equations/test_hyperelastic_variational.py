#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax._fingerprint import canonical_fingerprint
from phydrax.applications.solid_mechanics import (
    neo_hookean_form,
    neo_hookean_functional,
    NeoHookeanParameters,
)
from phydrax.equations.fem._volumetric import (
    FiniteElementVolumetricStabilizationPlan,
    SpatialNeoHookeanModuli,
)
from phydrax.operators.mechanics import (
    decoupled_neo_hookean_first_piola,
    decoupled_neo_hookean_reference_energy,
    decoupled_neo_hookean_reference_energy_from_moduli,
    decoupled_neo_hookean_tangent,
    neo_hookean_reference_energy_from_moduli,
)


def _parameters() -> Any:
    return phx.applications.solid_mechanics.NeoHookeanParameters.from_shear_bulk(
        3.0, 11.0
    )


def _embedded(deformation: Any) -> Any:
    if deformation.shape[-2:] == (3, 3):
        return deformation
    return jnp.eye(3, dtype=deformation.dtype).at[:2, :2].set(deformation)


def test_neo_hookean_form_density_and_ad_residual_match_constitutive_model() -> None:
    for dimension in [2, 3]:
        parameters = _parameters()
        form = phx.applications.solid_mechanics.neo_hookean_form("u", parameters)
        action = form.actions[0]
        assert isinstance(action, phx.equations.LocalFunctionalAction)

        displacement_gradient = (
            jnp.asarray([[0.08, 0.02], [0.05, -0.04]])
            if dimension == 2
            else jnp.asarray([[0.08, 0.02, 0.01], [0.05, -0.04, 0.03], [0.0, 0.02, 0.06]])
        )
        points = jnp.zeros((1, 1, dimension))

        def total_energy(gradient: Any) -> Any:
            return jnp.sum(
                action.term.density(
                    {"u": phx.variational.LocalFieldJet(gradient=gradient[None, None])},
                    phx.variational.LocalGeometry(points),
                    phx.variational.FunctionalContext(),
                )
            )

        actual_energy = total_energy(displacement_gradient)
        actual_derivative = jax.grad(total_energy)(displacement_gradient)
        actual_tangent = jax.hessian(total_energy)(displacement_gradient)
        deformation = jnp.eye(dimension) + displacement_gradient
        deformation_3d = _embedded(deformation)
        expected_energy = phx.applications.solid_mechanics.neo_hookean_reference_energy(
            deformation_3d, parameters
        )
        expected_piola = phx.applications.solid_mechanics.neo_hookean_first_piola(
            deformation_3d, parameters
        )[:dimension, :dimension]
        expected_tangent = phx.operators.mechanics.neo_hookean_tangent(
            deformation, parameters
        )[:dimension, :dimension, :dimension, :dimension]

        np.testing.assert_allclose(actual_energy, expected_energy, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(
            actual_derivative, expected_piola, rtol=2e-11, atol=2e-11
        )
        np.testing.assert_allclose(
            actual_tangent, expected_tangent, rtol=3e-11, atol=3e-11
        )


def test_neo_hookean_contracts() -> None:
    vertices = jnp.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    cells = jnp.asarray([[0, 1, 3], [1, 2, 3]], dtype=jnp.int32)
    mesh = phx.discretization.CellMesh.from_triangles(vertices, cells)
    field = phx.discretization.FiniteElementFieldSpec(
        "u",
        phx.discretization.lagrange_element("triangle", 1),
        component_shape=(2,),
    )
    discretization = phx.discretization.FiniteElementPlan(mesh, field).prepare()
    form = phx.applications.solid_mechanics.neo_hookean_form("u", _parameters())
    compiled = phx.equations.compile_finite_element_problem(form, discretization)
    residual = compiled.residual(compiled.state_space.zeros())

    for leaf in jax.tree.leaves(residual):
        np.testing.assert_allclose(leaf, 0.0, atol=2e-12)
    form = phx.applications.solid_mechanics.neo_hookean_form("u", _parameters())
    action = form.actions[0]
    gradients = jnp.zeros((1, 1, 2, 3))
    points = jnp.zeros((1, 1, 2))

    with pytest.raises(ValueError, match="square matrix"):
        # ty: ignore[missing-union-attribute]
        action.term.density(
            {"u": phx.variational.LocalFieldJet(gradient=gradients)},
            phx.variational.LocalGeometry(points),
            phx.variational.FunctionalContext(),
        )


@pytest.mark.strict_jax
def test_neo_hookean_density_id_invariance_and_sensitivity() -> None:
    parameters = NeoHookeanParameters.from_shear_bulk(3.0, 11.0)
    expected_legacy_density_id = canonical_fingerprint(
        {
            "kind": "neo-hookean-reference-energy",
            "shear_modulus": float(parameters.shear_modulus),
            "lame_lambda": float(parameters.lame_lambda),
        }
    )

    func_default = neo_hookean_functional("u", parameters)
    func_coupled = neo_hookean_functional("u", parameters, formulation="coupled_log")
    func_decoupled = neo_hookean_functional(
        "u", parameters, formulation="decoupled_isochoric"
    )
    assert func_default.terms[0].density_id == expected_legacy_density_id
    assert func_coupled.terms[0].density_id == expected_legacy_density_id
    assert func_decoupled.terms[0].density_id != expected_legacy_density_id

    form_default = neo_hookean_form("u", parameters)
    form_explicit_none = neo_hookean_form(
        "u",
        parameters,
        formulation="coupled_log",
        stabilization=FiniteElementVolumetricStabilizationPlan("none"),
    )
    assert form_default.form_id == form_explicit_none.form_id

    spatial_lame = SpatialNeoHookeanModuli(3.0, 9.0, second_kind="lame_lambda")
    spatial_lame_changed = SpatialNeoHookeanModuli(3.5, 9.0, second_kind="lame_lambda")
    spatial_bulk = SpatialNeoHookeanModuli(3.0, 11.0, second_kind="bulk_modulus")
    spatial_callable_a = SpatialNeoHookeanModuli(
        lambda pts, args: 3.0 + 0.1 * pts[..., 0],
        lambda pts, args: 11.0 + 0.0 * pts[..., 0],
        second_kind="bulk_modulus",
        shear_coefficient_id="mu-a",
        second_coefficient_id="kappa-a",
    )
    spatial_callable_b = SpatialNeoHookeanModuli(
        lambda pts, args: 3.0 + 0.1 * pts[..., 0],
        lambda pts, args: 11.0 + 0.0 * pts[..., 0],
        second_kind="bulk_modulus",
        shear_coefficient_id="mu-b",
        second_coefficient_id="kappa-a",
    )

    ids = [
        func_coupled.terms[0].density_id,
        func_decoupled.terms[0].density_id,
        neo_hookean_functional("u", spatial_lame, formulation="coupled_log")
        .terms[0]
        .density_id,
        neo_hookean_functional("u", spatial_lame, formulation="decoupled_isochoric")
        .terms[0]
        .density_id,
        neo_hookean_functional("u", spatial_lame_changed, formulation="coupled_log")
        .terms[0]
        .density_id,
        neo_hookean_functional("u", spatial_bulk, formulation="coupled_log")
        .terms[0]
        .density_id,
        neo_hookean_functional("u", spatial_callable_a, formulation="decoupled_isochoric")
        .terms[0]
        .density_id,
        neo_hookean_functional("u", spatial_callable_b, formulation="decoupled_isochoric")
        .terms[0]
        .density_id,
    ]
    assert len(set(ids)) == len(ids)


@pytest.mark.strict_jax
@pytest.mark.parametrize("dimension", [2, 3], ids=["plane-strain-2d", "3d"])
def test_neo_hookean_decoupled_isochoric_density_and_ad_residual(
    dimension: int,
) -> None:
    parameters = NeoHookeanParameters.from_shear_bulk(3.0, 11.0)
    form = neo_hookean_form("u", parameters, formulation="decoupled_isochoric")
    action = form.actions[0]
    assert isinstance(action, phx.equations.LocalFunctionalAction)

    displacement_gradient = (
        jnp.asarray([[0.08, 0.02], [0.05, -0.04]], dtype=jnp.float64)
        if dimension == 2
        else jnp.asarray(
            [[0.08, 0.02, 0.01], [0.05, -0.04, 0.03], [0.0, 0.02, 0.06]],
            dtype=jnp.float64,
        )
    )
    points = jnp.zeros((1, 1, dimension), dtype=jnp.float64)

    def total_energy(gradient: Array) -> Array:
        return jnp.sum(
            action.term.density(
                {"u": phx.variational.LocalFieldJet(gradient=gradient[None, None])},
                phx.variational.LocalGeometry(points),
                phx.variational.FunctionalContext(),
            )
        )

    actual_energy = total_energy(displacement_gradient)
    actual_derivative = jax.grad(total_energy)(displacement_gradient)
    actual_tangent = jax.hessian(total_energy)(displacement_gradient)

    deformation = jnp.eye(dimension, dtype=jnp.float64) + displacement_gradient
    deformation_3d = _embedded(deformation)
    expected_energy = decoupled_neo_hookean_reference_energy(deformation_3d, parameters)
    expected_piola = decoupled_neo_hookean_first_piola(deformation_3d, parameters)[
        :dimension, :dimension
    ]
    expected_tangent = decoupled_neo_hookean_tangent(deformation, parameters)[
        :dimension, :dimension, :dimension, :dimension
    ]

    np.testing.assert_allclose(actual_energy, expected_energy, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(actual_derivative, expected_piola, rtol=2e-11, atol=2e-11)
    np.testing.assert_allclose(actual_tangent, expected_tangent, rtol=3e-11, atol=3e-11)


def test_spatial_neo_hookean_moduli_compiled_fem_residual() -> None:
    vertices = jnp.asarray(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=jnp.float64
    )
    cells = jnp.asarray([[0, 1, 3], [1, 2, 3]], dtype=jnp.int32)
    mesh = phx.discretization.CellMesh.from_triangles(vertices, cells)
    field = phx.discretization.FiniteElementFieldSpec(
        "u",
        phx.discretization.lagrange_element("triangle", 1),
        component_shape=(2,),
    )
    discretization = phx.discretization.FiniteElementPlan(mesh, field).prepare()
    policy = phx.equations.FiniteElementExecutionPolicy(realization="matrix_free")
    state = jnp.asarray(
        [[0.0, 0.0], [0.06, -0.02], [0.09, 0.05], [-0.01, 0.04]], dtype=jnp.float64
    )

    # 1. Point-constant SpatialNeoHookeanModuli matches scalar NeoHookeanParameters.
    scalar_params = NeoHookeanParameters.from_shear_bulk(3.0, 11.0)
    point_lame = SpatialNeoHookeanModuli(
        scalar_params.shear_modulus,
        scalar_params.lame_lambda,
        second_kind="lame_lambda",
    )
    point_bulk = SpatialNeoHookeanModuli(3.0, 11.0, second_kind="bulk_modulus")
    for formulation in ("coupled_log", "decoupled_isochoric"):
        ref_compiled = phx.equations.compile_finite_element_problem(
            neo_hookean_form("u", scalar_params, formulation=formulation),
            discretization,
            execution_policy=policy,
        )
        ref_res = ref_compiled.residual(state)
        for spatial_const in (point_lame, point_bulk):
            spatial_compiled = phx.equations.compile_finite_element_problem(
                neo_hookean_form("u", spatial_const, formulation=formulation),
                discretization,
                execution_policy=policy,
            )
            np.testing.assert_allclose(
                spatial_compiled.residual(state), ref_res, rtol=1e-13, atol=1e-13
            )

    # 2. Cell-wise SpatialNeoHookeanModuli matches per-cell scalar reference.
    support_id = discretization.support.support_id
    entity_set_id = discretization.cell_domain.entity_set_id
    cell_shear = phx.equations.coefficient(
        jnp.asarray([2.0, 5.0], dtype=jnp.float64),
        location="cell",
        support_id=support_id,
        entity_set_id=entity_set_id,
    )
    cell_bulk = phx.equations.coefficient(
        jnp.asarray([9.0, 22.0], dtype=jnp.float64),
        location="cell",
        support_id=support_id,
        entity_set_id=entity_set_id,
    )
    cell_moduli = SpatialNeoHookeanModuli(
        cell_shear, cell_bulk, second_kind="bulk_modulus"
    )
    cell_compiled = phx.equations.compile_finite_element_problem(
        neo_hookean_form("u", cell_moduli, formulation="decoupled_isochoric"),
        discretization,
        execution_policy=policy,
    )
    cell_residual = cell_compiled.residual(state)

    # Independent single-cell meshes with matching scalar parameters sum to the same residual.
    expected_cell_residual = np.zeros_like(np.asarray(state, dtype=np.float64))
    for cell_idx, (mu_c, bulk_c) in enumerate(((2.0, 9.0), (5.0, 22.0))):
        cell_verts = np.asarray(cells[cell_idx], dtype=np.int32)
        sub_mesh = phx.discretization.CellMesh.from_triangles(
            vertices[cell_verts],
            jnp.asarray([[0, 1, 2]], dtype=jnp.int32),
        )
        sub_disc = phx.discretization.FiniteElementPlan(sub_mesh, field).prepare()
        sub_compiled = phx.equations.compile_finite_element_problem(
            neo_hookean_form(
                "u",
                NeoHookeanParameters.from_shear_bulk(mu_c, bulk_c),
                formulation="decoupled_isochoric",
            ),
            sub_disc,
            execution_policy=policy,
        )
        expected_cell_residual[cell_verts] += np.asarray(
            sub_compiled.residual(state[cell_verts]), dtype=np.float64
        )
    np.testing.assert_allclose(
        cell_residual, expected_cell_residual, rtol=1e-12, atol=1e-12
    )

    # 3. Point-callable SpatialNeoHookeanModuli responds to user_args in compiled FEM.
    def mu_callable(points: Array, args: object) -> Array:
        scale = (
            jnp.asarray(1.0, dtype=points.dtype)
            if args is None
            else jnp.asarray(args, dtype=points.dtype)
        )
        return scale * (2.5 + 0.8 * points[..., 0])

    def lambda_callable(points: Array, args: object) -> Array:
        del args
        return 6.0 + 1.2 * points[..., 1]

    callable_moduli = SpatialNeoHookeanModuli(
        mu_callable,
        lambda_callable,
        second_kind="lame_lambda",
        shear_coefficient_id="callable-mu",
        second_coefficient_id="callable-lambda",
    )
    callable_compiled = phx.equations.compile_finite_element_problem(
        neo_hookean_form("u", callable_moduli, formulation="coupled_log"),
        discretization,
        execution_policy=policy,
    )
    res_scale_1 = callable_compiled.residual(state, jnp.asarray(1.0, dtype=jnp.float64))
    res_scale_2 = callable_compiled.residual(state, jnp.asarray(2.0, dtype=jnp.float64))
    assert not bool(jnp.allclose(res_scale_1, res_scale_2))


@pytest.mark.strict_jax
def test_spatial_neo_hookean_moduli_density_and_contracts() -> None:
    scalar_params = NeoHookeanParameters.from_shear_bulk(3.0, 11.0)
    support_id = "unit-support"
    entity_set_id = "unit-cells"
    cell_shear = phx.equations.coefficient(
        jnp.asarray([2.0, 5.0], dtype=jnp.float64),
        location="cell",
        support_id=support_id,
        entity_set_id=entity_set_id,
    )
    cell_bulk = phx.equations.coefficient(
        jnp.asarray([9.0, 22.0], dtype=jnp.float64),
        location="cell",
        support_id=support_id,
        entity_set_id=entity_set_id,
    )
    cell_moduli = SpatialNeoHookeanModuli(
        cell_shear, cell_bulk, second_kind="bulk_modulus"
    )

    # Cell-wise evaluation under strict_jax requires matching support/entity identities.
    cell_points = jnp.zeros((2, 2, 2), dtype=jnp.float64)
    cell_entities = jnp.asarray([0, 1], dtype=jnp.int32)
    cell_grad = jnp.broadcast_to(
        jnp.asarray([[0.05, 0.02], [-0.01, 0.04]], dtype=jnp.float64)[None, None],
        (2, 2, 2, 2),
    )
    cell_def = jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (2, 2, 2, 2)) + cell_grad
    shear_c, lam_c, bulk_c = cell_moduli.evaluate_lame_and_bulk(
        cell_points,
        entity_indices=cell_entities,
        support_id=support_id,
        entity_set_id=entity_set_id,
    )
    np.testing.assert_allclose(
        lam_c, bulk_c - (2.0 / 3.0) * shear_c, rtol=1e-14, atol=1e-14
    )
    with pytest.raises(ValueError, match="support identity"):
        cell_moduli.evaluate_lame_and_bulk(cell_points, entity_indices=cell_entities)
    with pytest.raises(ValueError, match="support identity"):
        cell_moduli.evaluate_lame_and_bulk(
            cell_points,
            entity_indices=cell_entities,
            support_id="WRONG-SUPPORT-ID",
            entity_set_id=entity_set_id,
        )
    cell_func = neo_hookean_functional(
        "u", cell_moduli, formulation="decoupled_isochoric"
    )
    with pytest.raises(ValueError, match="support identity"):
        cell_func.terms[0].density(
            {"u": phx.variational.LocalFieldJet(gradient=cell_grad)},
            phx.variational.LocalGeometry(cell_points, entity_indices=cell_entities),
            phx.variational.FunctionalContext(),
        )
    # Direct evaluation of the decoupled energy using the validated cell moduli.
    np.testing.assert_allclose(
        decoupled_neo_hookean_reference_energy_from_moduli(
            cell_def, shear_c, bulk_c
        ).shape,
        (2, 2),
    )

    # Point-callable evaluation under strict_jax.
    def mu_callable(points: Array, args: object) -> Array:
        scale = (
            jnp.asarray(1.0, dtype=points.dtype)
            if args is None
            else jnp.asarray(args, dtype=points.dtype)
        )
        return scale * (2.5 + 0.8 * points[..., 0])

    def lambda_callable(points: Array, args: object) -> Array:
        del args
        return 6.0 + 1.2 * points[..., 1]

    callable_moduli = SpatialNeoHookeanModuli(
        mu_callable,
        lambda_callable,
        second_kind="lame_lambda",
        shear_coefficient_id="callable-mu",
        second_coefficient_id="callable-lambda",
    )
    sample_points = jnp.asarray([[[0.25, 0.5], [0.75, 0.2]]], dtype=jnp.float64)
    sample_grad = jnp.broadcast_to(
        jnp.asarray([[0.05, 0.02], [-0.01, 0.04]], dtype=jnp.float64)[None, None],
        (1, 2, 2, 2),
    )
    sample_def = (
        jnp.broadcast_to(jnp.eye(2, dtype=jnp.float64), (1, 2, 2, 2)) + sample_grad
    )
    user_scale = jnp.asarray(1.5, dtype=jnp.float64)
    shear_ev, lambda_ev, bulk_ev = callable_moduli.evaluate_lame_and_bulk(
        sample_points, user_scale
    )
    np.testing.assert_allclose(
        bulk_ev, lambda_ev + (2.0 / 3.0) * shear_ev, rtol=1e-14, atol=1e-14
    )
    for formulation, expected_fn in (
        (
            "coupled_log",
            neo_hookean_reference_energy_from_moduli(sample_def, shear_ev, lambda_ev),
        ),
        (
            "decoupled_isochoric",
            decoupled_neo_hookean_reference_energy_from_moduli(
                sample_def, shear_ev, bulk_ev
            ),
        ),
    ):
        func = neo_hookean_functional("u", callable_moduli, formulation=formulation)
        actual_density = func.terms[0].density(
            {"u": phx.variational.LocalFieldJet(gradient=sample_grad)},
            phx.variational.LocalGeometry(sample_points),
            phx.variational.FunctionalContext(user_args=user_scale),
        )
        np.testing.assert_allclose(actual_density, expected_fn, rtol=1e-13, atol=1e-13)

    # Validation and refusal contracts.
    with pytest.raises(ValueError, match="formulation"):
        neo_hookean_functional("u", scalar_params, formulation="unknown")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="NeoHookeanParameters"):
        neo_hookean_form("u", "bad")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="second_kind"):
        SpatialNeoHookeanModuli(3.0, 5.0, second_kind="bad")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="location"):
        SpatialNeoHookeanModuli(
            phx.equations.coefficient(
                jnp.asarray([1.0], dtype=jnp.float64),
                location="facet",
                support_id=support_id,
                entity_set_id=entity_set_id,
            ),
            5.0,
        )
    with pytest.raises(ValueError, match="support_id"):
        SpatialNeoHookeanModuli(
            cell_shear,
            phx.equations.coefficient(
                jnp.asarray([9.0, 22.0], dtype=jnp.float64),
                location="cell",
                support_id="other-support",
                entity_set_id=entity_set_id,
            ),
        )
    with pytest.raises(ValueError, match="point-located"):
        neo_hookean_form(
            "u",
            cell_moduli,
            stabilization=FiniteElementVolumetricStabilizationPlan("f_bar"),
        )


def test_spatial_neo_hookean_moduli_wrong_support_id_fails_closed_in_neo_hookean_form() -> (
    None
):
    """SpatialNeoHookeanModuli tagged with a mismatched support_id fails closed in FEM execution."""
    vertices = jnp.asarray(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=jnp.float64
    )
    cells = jnp.asarray([[0, 1, 3], [1, 2, 3]], dtype=jnp.int32)
    mesh = phx.discretization.CellMesh.from_triangles(vertices, cells)
    field = phx.discretization.FiniteElementFieldSpec(
        "u",
        phx.discretization.lagrange_element("triangle", 1),
        component_shape=(2,),
    )
    discretization = phx.discretization.FiniteElementPlan(mesh, field).prepare()
    state = jnp.asarray(
        [[0.0, 0.0], [0.05, -0.01], [0.07, 0.03], [-0.01, 0.02]], dtype=jnp.float64
    )

    # 1. Cell-located moduli with wrong support_id fail closed in residual() and to_scipy_csr(state=).
    wrong_cell_moduli = SpatialNeoHookeanModuli(
        phx.equations.coefficient(
            jnp.asarray([2.0, 4.0], dtype=jnp.float64),
            location="cell",
            support_id="WRONG-SUPPORT-ID",
            entity_set_id=discretization.cell_domain.entity_set_id,
        ),
        phx.equations.coefficient(
            jnp.asarray([10.0, 18.0], dtype=jnp.float64),
            location="cell",
            support_id="WRONG-SUPPORT-ID",
            entity_set_id=discretization.cell_domain.entity_set_id,
        ),
        second_kind="bulk_modulus",
    )
    bad_prob = phx.equations.compile_finite_element_problem(
        neo_hookean_form("u", wrong_cell_moduli, formulation="decoupled_isochoric"),
        discretization,
    )
    with pytest.raises(ValueError, match="support identity"):
        bad_prob.residual(state)
    with pytest.raises(ValueError, match="support identity"):
        bad_prob.to_scipy_csr(state=state)

    # 2. Point-located moduli with wrong support_id also fail closed in F-bar residual() and tangent!
    wrong_point_moduli = SpatialNeoHookeanModuli(
        phx.equations.coefficient(2.5, support_id="WRONG-SUPPORT-ID"),
        phx.equations.coefficient(12.0, support_id="WRONG-SUPPORT-ID"),
        second_kind="bulk_modulus",
    )
    bad_fbar_prob = phx.equations.compile_finite_element_problem(
        neo_hookean_form(
            "u",
            wrong_point_moduli,
            formulation="decoupled_isochoric",
            stabilization=FiniteElementVolumetricStabilizationPlan("f_bar"),
        ),
        discretization,
    )
    with pytest.raises(ValueError, match="support identity"):
        bad_fbar_prob.residual(state)
    with pytest.raises(ValueError, match="support identity"):
        bad_fbar_prob.to_scipy_csr(state=state)

    # 3. Matching cell-located moduli succeed in both residual() and sparse tangent assembly!
    good_cell_moduli = SpatialNeoHookeanModuli(
        phx.equations.coefficient(
            jnp.asarray([2.0, 4.0], dtype=jnp.float64),
            location="cell",
            support_id=discretization.support.support_id,
            entity_set_id=discretization.cell_domain.entity_set_id,
        ),
        phx.equations.coefficient(
            jnp.asarray([10.0, 18.0], dtype=jnp.float64),
            location="cell",
            support_id=discretization.support.support_id,
            entity_set_id=discretization.cell_domain.entity_set_id,
        ),
        second_kind="bulk_modulus",
    )
    good_prob = phx.equations.compile_finite_element_problem(
        neo_hookean_form("u", good_cell_moduli, formulation="decoupled_isochoric"),
        discretization,
    )
    ad_jac = np.asarray(
        jax.jacfwd(
            lambda flat: good_prob.residual(flat.reshape(state.shape)).reshape((-1,))
        )(state.reshape((-1,)))
    )
    np.testing.assert_allclose(
        good_prob.to_scipy_csr(state=state).toarray(), ad_jac, rtol=0.0, atol=1e-12
    )
