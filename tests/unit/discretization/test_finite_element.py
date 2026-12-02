#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _square_mesh() -> Any:
    vertices = jnp.asarray(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.5],
        ]
    )
    cells = jnp.asarray(
        [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        dtype=jnp.int32,
    )
    return phx.discretization.CellMesh.from_triangles(vertices, cells)


def _square_discretization(*, degree: Any = 1) -> Any:
    mesh = _square_mesh()
    field = phx.discretization.FiniteElementFieldSpec(
        "u",
        phx.discretization.lagrange_element("triangle", degree),
    )
    return phx.discretization.FiniteElementPlan(mesh, field).prepare()


@pytest.mark.parametrize("kind", ["mass", "stiffness"])
def test_requested_operator_matches_independent_triangle_integrals(kind: str) -> None:
    space = _square_discretization()
    paired = space.assemble_field_operators("u", space.default_runtime)
    operator = space.mass if kind == "mass" else space.stiffness
    reference = np.zeros((5, 5), dtype=np.float64)
    coordinates = np.asarray(space.vertices)
    cells = np.asarray([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.intp)
    for cell in cells:
        points = coordinates[cell]
        jacobian = (points[1:] - points[0]).T
        area = abs(np.linalg.det(jacobian)) / 2
        if kind == "mass":
            local = area * (np.ones((3, 3), dtype=np.float64) + np.eye(3)) / 12
        else:
            gradients = np.asarray(
                [[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]
            ) @ np.linalg.inv(jacobian)
            local = area * gradients @ gradients.T
        reference[np.ix_(cell, cell)] += local
    value = jnp.linspace(-0.7, 1.1, 5, dtype=jnp.float64)
    np.testing.assert_allclose(
        operator.mv(value), reference @ np.asarray(value), atol=2e-12
    )
    partner = paired[0 if kind == "mass" else 1]
    np.testing.assert_allclose(operator.mv(value), partner.mv(value), atol=2e-12)
    assert operator.operator_id == partner.operator_id


def test_moved_geometry_assembly_is_not_cached() -> None:
    space = _square_discretization()
    mass, stiffness = space.assemble_field_operators("u", space.default_runtime)
    moved = space.prepare_runtime(2.0 * space.vertices, numeric_version="scaled")
    moved_mass, moved_stiffness = space.assemble_field_operators("u", moved)
    value = jnp.linspace(-0.2, 0.8, 5, dtype=jnp.float64)
    np.testing.assert_allclose(moved_mass.mv(value), 4.0 * mass.mv(value), atol=2e-12)
    np.testing.assert_allclose(moved_stiffness.mv(value), stiffness.mv(value), atol=2e-12)


@pytest.mark.parametrize("runtime", ["default", "moved"])
def test_assembled_field_operators_admit_sparse_cost_estimation_and_solves(
    runtime: str,
) -> None:
    space = _square_discretization()
    selected = (
        space.default_runtime
        if runtime == "default"
        else space.prepare_runtime(2.0 * space.vertices, numeric_version="scaled")
    )
    mass, stiffness = space.assemble_field_operators("u", selected)
    for operator in (mass, stiffness):
        assert phx.linalg.estimate_operator_action_cost(operator).storage_bytes > 0
    rhs = jnp.linspace(-0.4, 0.9, 5, dtype=jnp.float64)
    solved = phx.linalg.solve(phx.linalg.LinearSystem(mass), rhs)
    assert bool(solved.successful)
    np.testing.assert_allclose(
        np.asarray(mass.as_dense()) @ np.asarray(solved.value), rhs, atol=1e-10
    )


def test_reference_elements_partition_unity_and_reproduce_coordinates() -> None:
    cases = (
        ("triangle", 1, jnp.asarray([[0.2, 0.3]])),
        ("triangle", 2, jnp.asarray([[0.2, 0.3]])),
        ("quadrilateral", 1, jnp.asarray([[0.2, 0.3]])),
        ("tetrahedron", 1, jnp.asarray([[0.1, 0.2, 0.3]])),
    )
    for cell, degree, points in cases:
        element = phx.discretization.lagrange_element(cell, degree)
        values, gradients = element.tabulate(points)
        reconstructed = values @ element.reference_nodes

        assert jnp.allclose(jnp.sum(values, axis=-1), 1.0)
        assert jnp.allclose(jnp.sum(gradients, axis=1), 0.0)
        assert jnp.allclose(reconstructed, points)


def test_generic_preparation_assembles_mass_stiffness_and_p2_dofs() -> None:
    p1 = _square_discretization()
    p2 = _square_discretization(degree=2)
    ones = jnp.ones((p1.dof_maps[0].global_dof_count,))

    assert p1.field_spaces[0].conformity == "H1"
    assert jnp.allclose(jnp.sum(p1.measures[0].weights), 1.0)
    assert jnp.allclose(jnp.sum(p1.mass.mv(ones)), 1.0)
    assert jnp.allclose(p1.stiffness.mv(ones), 0.0, atol=1e-12)
    assert p1.mass.sparse_storage().nnz > 0
    assert p2.dof_maps[0].global_dof_count == 13
    assert jnp.count_nonzero(p2.boundary_dof_mask) == 8


def test_variational_compiler_reproduces_affine_dirichlet_solution() -> None:
    discretization = _square_discretization()
    constraint = phx.discretization.dirichlet_constraint(discretization, "u")
    form = phx.equations.FiniteElementForm(
        "affine-laplace",
        "u",
        (
            phx.equations.DiffusionAction("u"),
            phx.equations.SourceAction("u", 0.0),
        ),
    )
    compiled = phx.equations.compile_finite_element_problem(
        form,
        discretization,
        constraint=constraint,
        dirichlet_values=lambda points: points[..., 0] + points[..., 1],
    )
    system, right_hand_side = compiled.linear_system()
    result = phx.linalg.solve(system, right_hand_side)
    solution = compiled.expand(result.value)
    expected = discretization.vertices[:, 0] + discretization.vertices[:, 1]

    assert jnp.all(result.successful)
    assert jnp.allclose(solution, expected, rtol=1e-10, atol=1e-10)
    assert (
        compiled.discretization_bundle.record(discretization.key).artifact_id
        == discretization.prepared_id
    )
    assert isinstance(compiled.residual_space, phx.linalg.DualSpace)


def test_auxiliary_evaluator_receives_constraint_expanded_full_state() -> None:
    discretization = _square_discretization()
    constraint = phx.discretization.dirichlet_constraint(discretization, "u")

    def auxiliary(state: Any, context: Any) -> Any:
        del context
        return phx.equations.fem.FiniteElementAuxiliaryEvaluation(state)

    form = phx.equations.FiniteElementForm(
        "constrained-auxiliary",
        "u",
        (phx.equations.DiffusionAction("u"),),
        auxiliary_evaluator=auxiliary,
        auxiliary_id="constraint-expanded-state",
    )
    compiled = phx.equations.compile_finite_element_problem(
        form,
        discretization,
        constraint=constraint,
        dirichlet_values=lambda points: points[..., 0] + points[..., 1],
    )
    reduced = compiled.state_space.zeros()
    _, evaluation = compiled.residual_with_auxiliary(reduced)

    expected = compiled.expand(reduced)
    # ty: ignore[missing-attribute]
    assert evaluation.trial_state.shape == expected.shape
    # ty: ignore[invalid-argument-type]
    assert jnp.allclose(evaluation.trial_state, expected)


def test_boundary_loading_reconstruction_and_functional_preserve_integrals() -> None:
    discretization = _square_discretization()
    form = phx.equations.FiniteElementForm(
        "boundary-load",
        "u",
        (phx.equations.BoundaryLoadAction("u", 1.0),),
    )
    compiled = phx.equations.compile_finite_element_problem(form, discretization)
    load = -compiled.full_residual(jnp.zeros((5,)), None)
    field = discretization.vertices[:, 0] - 2.0 * discretization.vertices[:, 1]
    reconstructed = discretization.reconstruct(
        "u", field, "triangles", jnp.asarray([[1.0 / 3.0, 1.0 / 3.0]])
    )
    centroids = jnp.mean(
        discretization.vertices[discretization.mesh.blocks[0].vertices], axis=1
    )
    functional = phx.variational.Functional(
        "integral-u",
        (
            phx.variational.LocalIntegralTerm(
                "integral-u",
                region="body",
                fields=(phx.variational.FieldJetSpec("u", value=True),),
                density=lambda fields, geometry, context: fields["u"].value,
                density_id="identity-density",
            ),
        ),
        variable_fields=("u",),
    )
    compiled_functional = phx.equations.compile_finite_element_functional(
        functional,
        discretization,
        fields={"u": "u"},
        regions={"body": None},
    )

    assert jnp.allclose(jnp.sum(load), 4.0)
    assert jnp.allclose(
        reconstructed[:, 0],
        centroids[:, 0] - 2.0 * centroids[:, 1],
    )
    assert jnp.allclose(compiled_functional.potential(jnp.ones((5,))), 1.0)


def test_fixed_topology_geometry_is_differentiable() -> None:
    discretization = _square_discretization()
    direction = jnp.zeros_like(discretization.vertices).at[2, 0].set(1.0)

    area, tangent = jax.jvp(
        lambda vertices: jnp.sum(
            discretization.evaluate_geometry("u", vertices)[0].measure
        ),
        (discretization.vertices,),
        (direction,),
    )

    assert jnp.allclose(area, 1.0)
    assert jnp.isfinite(tangent)
    assert tangent != 0.0


def test_native_dae_adapter_preserves_constant_heat_state() -> None:
    discretization = _square_discretization()
    form = phx.equations.FiniteElementForm(
        "heat",
        "u",
        (phx.equations.DiffusionAction("u", 0.25),),
    )
    dae = phx.equations.compile_finite_element_problem(
        form, discretization
    ).as_dae_system()

    residual = dae(
        jnp.asarray(0.0),
        jnp.ones((5,)),
        jnp.zeros((5,)),
        None,
    )

    assert jnp.allclose(residual, 0.0, atol=1e-10)


def test_finite_elements_reject_degenerate_and_unconstrained_components() -> None:
    degenerate = phx.discretization.CellMesh.from_triangles(
        jnp.asarray([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]]),
        jnp.asarray([[0, 1, 2]], dtype=jnp.int32),
    )
    with pytest.raises(ValueError, match="positive finite metric determinant"):
        phx.discretization.FiniteElementPlan(
            degenerate,
            phx.discretization.FiniteElementFieldSpec(
                "u", phx.discretization.lagrange_element("triangle", 1)
            ),
        ).prepare()

    disconnected_mesh = phx.discretization.CellMesh.from_triangles(
        jnp.asarray(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [3.0, 0.0],
                [4.0, 0.0],
                [3.0, 1.0],
            ]
        ),
        jnp.asarray([[0, 1, 2], [3, 4, 5]], dtype=jnp.int32),
    )
    disconnected = phx.discretization.FiniteElementPlan(
        disconnected_mesh,
        phx.discretization.FiniteElementFieldSpec(
            "u", phx.discretization.lagrange_element("triangle", 1)
        ),
    ).prepare()
    with pytest.raises(ValueError, match="connected mesh component"):
        phx.discretization.dirichlet_constraint(
            disconnected,
            "u",
            boundary_mask=jnp.asarray([True, False, False, False, False, False]),
        )

    with pytest.raises(ValueError, match="proper subset"):
        phx.discretization.dirichlet_constraint(
            _square_discretization(),
            "u",
            boundary_mask=jnp.ones((5,), dtype="bool"),
        )
