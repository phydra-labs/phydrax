#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phydrax as phx


opt = phx.optim


def _policy() -> Any:
    return opt.StateAcceptancePolicy(
        state_relative_tolerance=0.0,
        state_absolute_tolerance=1e-6,
        adjoint_relative_tolerance=0.0,
        adjoint_absolute_tolerance=1e-6,
    )


def test_response_pytree_cotangent_includes_direct_and_implicit_design_paths() -> None:
    problem = opt.StateDesignProblem(
        lambda state, design, _: (
            state - jnp.array([design[0] ** 2, design[0] + design[1]])
        ),
        lambda state, design, _: jnp.sum(state) + jnp.sum(design),
        acceptance_policy=_policy(),
    )
    point = opt.prepare_state_design_linearization(
        problem, jnp.array([2.0, 3.0]), jnp.zeros(2)
    )
    response = lambda state, design, _: {
        "outputs": jnp.array([state[0] * state[1], design[1] ** 2]),
        "direct": design[0],
    }
    pull = eqx.filter_jit(opt.state_design_response_vjp)(
        point,
        response,
        {"outputs": jnp.array([1.0, -0.5]), "direct": jnp.array(0.25)},
    )
    assert bool(pull.accepted)
    np.testing.assert_allclose(pull.values["outputs"], [20.0, 9.0], atol=1e-6)
    np.testing.assert_allclose(pull.design_cotangent, [24.25, 1.0], atol=1e-6)


def test_design_only_response_remains_valid_at_singular_state_linearization() -> None:
    problem = opt.StateDesignProblem(
        lambda state, design, _: (state - design) ** 3,
        lambda state, design, _: jnp.sum(design**2),
        acceptance_policy=_policy(),
    )
    design = jnp.array([2.0, 3.0])
    point = opt.prepare_state_design_linearization(problem, design, design)
    pull = opt.state_design_response_vjp(point, depends_on_state=False)
    assert bool(pull.accepted)
    np.testing.assert_allclose(pull.design_cotangent, [4.0, 6.0], atol=1e-6)


def test_changed_realization_cannot_reuse_an_accepted_response_derivative() -> None:
    problem = opt.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: jnp.sum(state**2),
        acceptance_policy=_policy(),
        state_realization=lambda state, design, valid: valid,
    )
    point = opt.prepare_state_design_linearization(
        problem, jnp.array([2.0]), jnp.zeros(1), args=jnp.asarray(True)
    )
    assert bool(opt.state_design_response_vjp(point).accepted)
    stale = eqx.tree_at(lambda value: value.args, point, jnp.asarray(False))
    assert not bool(opt.state_design_response_vjp(stale).accepted)


def test_blockwise_acceptance_cannot_hide_failed_small_scale_equation() -> None:
    policy = opt.StateAcceptancePolicy(
        state_relative_tolerance=0.0, state_absolute_tolerance=1e-8
    )
    failed = policy.state_evidence(
        jnp.array([1.0]),
        jnp.array([2e-8]),
        opt.OptimizationStatus.SUCCESS,
        reference_norm=1.0,
        admissible=True,
        realization_matches=True,
    )
    exact_policy = opt.StateAcceptancePolicy(
        state_relative_tolerance=0.0, state_absolute_tolerance=0.0
    )
    exact = exact_policy.state_evidence(
        jnp.array([1e8]),
        jnp.zeros(1),
        opt.OptimizationStatus.SUCCESS,
        reference_norm=1e8,
        admissible=True,
        realization_matches=True,
    )
    combined = opt.StateAcceptanceEvidence.from_blocks(
        ("small-equation", "large-equation"), (failed, exact)
    )
    assert not bool(combined.accepted)
    assert bool(combined.blocks[1].accepted)
    np.testing.assert_allclose(combined.normalized_residual, 2.0)


def test_all_at_once_success_requires_final_physical_admissibility() -> None:
    problem = opt.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: jnp.sum((state - 1.0) ** 2) + 0.1 * jnp.sum(design**2),
        acceptance_policy=_policy(),
        state_admissibility=lambda state, design, _: jnp.all(state < 0.5),
    )
    compiled = opt.compile_structured_state_design(problem, jnp.zeros(1), jnp.zeros(1))
    result = opt.solve_structured_state_design(
        compiled,
        method=opt.PrimalDualInteriorPoint(mode="dense-filter", max_dense_dimension=16),
        termination=opt.OptimizationTermination(
            absolute_optimality=1e-6, relative_optimality=0.0, maximum_steps=80
        ),
    )
    assert bool(result.optimization.successful)
    assert not bool(result.successful)
    assert not bool(result.state_acceptance.admissible)
    assert int(result.status) == int(opt.OptimizationStatus.CERTIFICATION_FAILED)


def test_component_admission_design_refuses_a_binding_other_than_the_admitted_one() -> (
    None
):
    surrogate = phx.bind_component(
        phx.nn.models.InputConvexNetwork(
            in_size="scalar", width_size=8, depth=2, key=jr.key(0)
        ),
        phx.ComponentAuthority.SURROGATE,
    )
    accelerator = phx.bind_component(
        phx.nn.models.InputConvexNetwork(
            in_size="scalar", width_size=8, depth=2, key=jr.key(1)
        ),
        phx.ComponentAuthority.ACCELERATOR,
    )
    admission = opt.StateDesignComponentAdmission(
        surrogate, kind=phx.ObjectiveKind.PHYSICAL_RESIDUAL
    )

    design = admission.design(surrogate)
    expected, _, _ = phx.partition_parameters(surrogate.model)
    for leaf, reference in zip(
        jax.tree.leaves(design), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_array_equal(leaf, reference)
    # The accelerator's lane has the admitted layout, but its authority does not
    # admit this design; the admission must not transfer to it.
    with pytest.raises(ValueError, match="accelerator authority"):
        admission.design(accelerator)


def test_nonlinear_state_design_actions_follow_each_prepared_point() -> None:
    problem = opt.StateDesignProblem(
        lambda state, design, _: state**2 - design,
        lambda state, design, _: jnp.sum(state),
        acceptance_policy=_policy(),
        problem_id="nonlinear-point-action-reuse",
    )
    state = jnp.asarray([2.0, 3.0], dtype=jnp.float64)
    point = opt.prepare_state_design_linearization(problem, state**2, state)
    shifted_state = jnp.asarray([4.0, 5.0], dtype=jnp.float64)
    shifted = opt.prepare_state_design_linearization(
        problem, shifted_state**2, shifted_state
    )
    tangent = jnp.asarray([0.3, -0.2], dtype=jnp.float64)
    cotangent = jnp.asarray([-0.7, 0.4], dtype=jnp.float64)
    # Analytic derivatives of the independent scalar equations. Using the
    # previous point's tape gives [1.2,-1.2], not [2.4,-2.0].
    np.testing.assert_allclose(
        shifted.state_jacobian.mv(tangent), 2.0 * shifted_state * tangent
    )
    np.testing.assert_allclose(
        shifted.state_jacobian.transpose_mv(cotangent),
        2.0 * shifted_state * cotangent,
    )
    np.testing.assert_allclose(shifted.design_pullback(cotangent)[0], -cotangent)
    np.testing.assert_allclose(
        jnp.vdot(cotangent, shifted.state_jacobian.mv(tangent)),
        jnp.vdot(shifted.state_jacobian.transpose_mv(cotangent), tangent),
    )
    response = opt.state_design_response_vjp(shifted)
    assert bool(response.accepted)
    np.testing.assert_allclose(response.design_cotangent, 1.0 / (2.0 * shifted_state))
    # Preparing another point never invalidates the original immutable action.
    np.testing.assert_allclose(point.state_jacobian.mv(tangent), 2.0 * state * tangent)
