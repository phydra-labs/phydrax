#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _cell_grid(points: Any = 64, *, periodic: Any = False) -> Any:
    return phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(
                points,
                periodic=periodic,
            ),
        ),
        axis_names=("x",),
    ).prepare(jnp.asarray([[0.0], [1.0]]))


def _dirichlet_boundaries() -> Any:
    return {"x": ("dirichlet", "dirichlet")}


def test_harmonic_face_interpolation_preserves_discontinuous_material_flux() -> None:
    grid = _cell_grid(64)
    x = grid.axes[0].nodes
    coefficient = jnp.where(x < 0.5, 1.0, 10.0)
    operator = phx.discretization.ConservativeDiffusionPlan(
        grid,
        boundaries=_dirichlet_boundaries(),
        interpolation="harmonic",
    ).prepare(coefficient)
    flux = 1.0 / (0.5 / 1.0 + 0.5 / 10.0)
    exact = jnp.where(
        x < 0.5,
        flux * x,
        flux * 0.5 + flux * (x - 0.5) / 10.0,
    )

    action = operator.apply(exact, boundary_values={"x": (0.0, 1.0)})
    face_flux = operator.fluxes(
        exact,
        coefficient,
        {"x": (0.0, 1.0)},
    )[0]

    np.testing.assert_allclose(action, 0.0, rtol=0.0, atol=3e-11)
    np.testing.assert_allclose(face_flux, flux, rtol=2e-12, atol=2e-12)


def test_neumann_diffusion_is_globally_conservative_and_has_weighted_adjoint() -> None:
    grid = _cell_grid(47)
    x = grid.axes[0].nodes
    coefficient = 1.0 + x**2
    operator = phx.discretization.ConservativeDiffusionPlan(grid).prepare(coefficient)
    state = jnp.sin(3.0 * jnp.pi * x) + 0.2 * jnp.cos(5.0 * jnp.pi * x)
    probe = jnp.cos(2.0 * jnp.pi * x)

    action = operator.mv(state)
    left = jnp.sum(grid.quadrature_weights * probe * action)
    right = jnp.sum(grid.quadrature_weights * operator.adjoint_mv(probe) * state)

    assert operator.conservation_report.conservative
    assert operator.stability_report.passed
    np.testing.assert_allclose(
        jnp.sum(grid.quadrature_weights * action),
        0.0,
        rtol=0.0,
        atol=2e-11,
    )
    np.testing.assert_allclose(left, right, rtol=2e-10, atol=2e-10)


def test_full_anisotropic_tensor_diffusion_preserves_conservative_flux_balance() -> None:
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(24),
            phx.discretization.UniformCellAxisSpec(20),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    tensor = jnp.broadcast_to(
        jnp.asarray([[2.0, 0.5], [0.5, 3.0]]),
        grid.shape + (2, 2),
    )
    operator = phx.discretization.ConservativeDiffusionPlan(grid).prepare(tensor)
    x = grid.axes[0].nodes[:, None]
    y = grid.axes[1].nodes[None, :]
    state = jnp.sin(jnp.pi * x) * jnp.sin(jnp.pi * y)

    action = operator.mv(state)

    np.testing.assert_allclose(
        jnp.sum(grid.quadrature_weights * action),
        0.0,
        rtol=0.0,
        atol=2e-10,
    )
    assert operator.stability_report.passed is None


def test_anisotropic_tensor_diffusion_is_linear_with_an_exact_transpose() -> None:
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(12),
            phx.discretization.UniformCellAxisSpec(10),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    x = grid.axes[0].nodes[:, None]
    y = grid.axes[1].nodes[None, :]
    cross = 0.4 * jnp.sin(jnp.pi * x) * jnp.cos(jnp.pi * y)
    tensor = jnp.stack(
        (
            jnp.stack((2.0 + x + 0.0 * y, cross), axis=-1),
            jnp.stack((cross, 3.0 + y + 0.0 * x), axis=-1),
        ),
        axis=-2,
    )
    # The default harmonic coefficient interpolation must not leak into the
    # tangential cell gradients of the cross terms.
    operator = phx.discretization.ConservativeDiffusionPlan(
        grid, boundaries={"x": ("dirichlet", "neumann"), "y": ("neumann", "dirichlet")}
    ).prepare(tensor)
    first = jnp.sin(2.0 * jnp.pi * x) * jnp.exp(y)
    second = (x - 0.3) * (y + 0.2) ** 2
    combined = operator.mv(first) - 2.5 * operator.mv(second)
    scale = float(
        jnp.max(jnp.abs(operator.mv(first))) + 2.5 * jnp.max(jnp.abs(operator.mv(second)))
    )
    np.testing.assert_allclose(
        operator.mv(first - 2.5 * second), combined, rtol=0.0, atol=1e-13 * scale
    )
    probe = jnp.cos(3.0 * x) + y**2
    pairing = float(jnp.sum(jnp.abs(probe * operator.mv(first))))
    np.testing.assert_allclose(
        jnp.sum(probe * operator.mv(first)),
        jnp.sum(operator.transpose_mv(probe) * first),
        rtol=0.0,
        atol=1e-13 * pairing,
    )


def test_periodic_conservative_and_skew_advection_preserve_mass_and_energy() -> None:
    grid = _cell_grid(96, periodic=True)
    velocity = (jnp.ones(grid.faces("x").shape),)
    x = grid.axes[0].nodes
    state = 0.4 + jnp.sin(2.0 * jnp.pi * x) + 0.2 * jnp.cos(6.0 * jnp.pi * x)
    conservative = phx.discretization.ConservativeAdvectionPlan(
        grid,
        form="conservative",
        reconstruction="upwind",
    ).prepare(velocity)
    skew = phx.discretization.ConservativeAdvectionPlan(
        grid,
        form="skew",
        reconstruction="arithmetic",
    ).prepare(velocity)

    conservative_action = conservative.apply(state)
    skew_action = skew.apply(state)

    np.testing.assert_allclose(
        jnp.sum(grid.quadrature_weights * conservative_action),
        0.0,
        rtol=0.0,
        atol=2e-12,
    )
    np.testing.assert_allclose(
        jnp.sum(grid.quadrature_weights * state * skew_action),
        0.0,
        rtol=0.0,
        atol=2e-12,
    )
    assert conservative.plan.plan_id != skew.plan.plan_id


def test_native_compiler_preserves_conservative_diffusion_expression_form() -> None:
    grid = _cell_grid(32)
    u = phx.equations.PDEExpression.field("u")
    coefficient_expression = phx.equations.PDEExpression.parameter("a")
    rhs = (coefficient_expression * u.gradient("x")).divergence("x")
    problem = _conservative_problem(
        rhs,
        parameters=(phx.equations.PDEParameter("a", functional=True),),
    )
    compiled = phx.equations.compile_finite_difference_pde(problem, grid)
    x = grid.axes[0].nodes
    coefficient = 1.0 + x
    state = x**2
    explicit = phx.discretization.ConservativeDiffusionPlan(
        grid,
        boundaries=_dirichlet_boundaries(),
    ).prepare(coefficient)

    # ty: ignore[invalid-argument-type]
    compiled_action = compiled(0.0, state, {"a": coefficient})
    explicit_action = explicit.apply(
        state,
        boundary_values={"x": (0.0, 1.0)},
    )

    np.testing.assert_allclose(
        compiled_action,
        explicit_action,
        rtol=2e-12,
        atol=2e-12,
    )


def test_native_compiler_preserves_conservative_advection_expression_form() -> None:
    grid = _cell_grid(48)
    u = phx.equations.PDEExpression.field("u")
    velocity_expression = phx.equations.PDEExpression.parameter("velocity")
    rhs = (velocity_expression * u).divergence("x")
    problem = _conservative_problem(
        rhs,
        parameters=(
            phx.equations.PDEParameter(
                "velocity", functional=True, representation="vector"
            ),
        ),
    )
    problem = phx.equations.pde_ir_from_json(phx.equations.pde_ir_to_json(problem))
    assert problem.parameters[0].representation == "vector"
    compiled = phx.equations.compile_finite_difference_pde(problem, grid)
    x = grid.axes[0].nodes
    state = x * (1.0 - x)
    velocity = jnp.ones(grid.shape + (1,))
    explicit = phx.discretization.ConservativeAdvectionPlan(
        grid,
        form="conservative",
        boundaries=_dirichlet_boundaries(),
    ).prepare(velocity)

    # ty: ignore[invalid-argument-type]
    compiled_action = compiled(0.0, state, {"velocity": velocity})
    explicit_action = explicit.apply(
        state,
        boundary_values={"x": (0.0, 1.0)},
    )

    np.testing.assert_allclose(
        compiled_action,
        explicit_action,
        rtol=2e-12,
        atol=2e-12,
    )


def _conservative_problem(rhs: Any, *, parameters: Any) -> Any:
    x = phx.equations.PDECoordinate("x", "space", bounds=(0.0, 1.0))
    t = phx.equations.PDECoordinate("t", "time", bounds=(0.0, 1.0))
    u_field = phx.equations.PDEField("u", coordinates=("x", "t"))
    u = phx.equations.PDEExpression.field("u")
    return phx.equations.PDEProblemIR(
        coordinates=(x, t),
        fields=(u_field,),
        parameters=parameters,
        equations=(phx.equations.PDEEquation("evolution", u.derivative("t"), rhs),),
        conditions=(
            phx.equations.PDECondition(
                "lower",
                "boundary",
                u,
                target=phx.equations.PDEExpression.constant(0.0),
                region="lower",
                coordinate="x",
            ),
            phx.equations.PDECondition(
                "upper",
                "boundary",
                u,
                target=phx.equations.PDEExpression.constant(1.0),
                region="upper",
                coordinate="x",
            ),
        ),
        regions=(
            phx.equations.PDERegion(
                "lower",
                "boundary",
                ("x",),
                component="lower",
            ),
            phx.equations.PDERegion(
                "upper",
                "boundary",
                ("x",),
                component="upper",
            ),
        ),
    )


@pytest.mark.strict_jax
@pytest.mark.parametrize("form", ("scalar", "cell-scalar", "cell-diagonal"))
def test_reduced_coefficient_forms_equal_the_full_tensor_under_strict_promotion(
    form: str,
) -> None:
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(6),
            phx.discretization.UniformCellAxisSpec(5),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray([[0.0, 0.0], [1.0, 1.0]]))
    x = grid.axes[0].nodes[:, None]
    y = grid.axes[1].nodes[None, :]
    scalar = 1.0 + x * x + 0.0 * y
    diagonal = jnp.stack((scalar, 2.0 + 0.5 * y + 0.0 * x), axis=-1)
    match form:
        case "scalar":
            coefficient = jnp.asarray(1.5)
            tensor = jnp.broadcast_to(1.5 * jnp.eye(2), grid.shape + (2, 2))
        case "cell-scalar":
            coefficient = scalar
            tensor = scalar[..., None, None] * jnp.eye(2).reshape((1, 1, 2, 2))
        case _:
            coefficient = diagonal
            tensor = diagonal[..., :, None] * jnp.eye(2).reshape((1, 1, 2, 2))
    state = jnp.sin(jnp.pi * x) * jnp.cos(0.5 * jnp.pi * y)
    plan = phx.discretization.ConservativeDiffusionPlan(grid)

    reduced = plan.prepare(coefficient).mv(state)
    full = plan.prepare(tensor).mv(state)

    np.testing.assert_allclose(reduced, full, rtol=1e-14, atol=1e-14)


def test_nonuniform_two_material_constant_flux() -> None:
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.NonuniformCellAxisSpec(
                np.asarray([0.0, 0.1, 0.5, 0.7, 1.0], dtype=np.float64)
            ),
        ),
        axis_names=("x",),
    ).prepare(jnp.asarray([[0.0], [1.0]], dtype=jnp.float64))
    x = grid.structured_axes[0].interval_centers
    coefficient = jnp.where(x < 0.5, 1.0, 10.0)
    flux = 1.0 / (0.5 + 0.5 / 10.0)
    exact = jnp.where(x < 0.5, flux * x, flux * (0.5 + (x - 0.5) / 10.0))
    operator = phx.discretization.ConservativeDiffusionPlan(
        grid, boundaries={"x": ("dirichlet", "dirichlet")}, interpolation="harmonic"
    ).prepare(coefficient)
    np.testing.assert_allclose(
        operator.fluxes(exact, coefficient, {"x": (0.0, 1.0)})[0],
        flux,
        rtol=1e-12,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        operator.apply(exact, boundary_values={"x": (0.0, 1.0)}),
        0.0,
        atol=1e-11,
    )
