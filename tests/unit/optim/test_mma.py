from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _problem(coefficients: Any, volume: Any, *, extra: Any = None) -> Any:
    coefficients = jnp.asarray(coefficients)
    constraints = [
        phx.optim.NonlinearConstraint(
            lambda value, _: jnp.sum(value),
            upper=volume,
            constraint_id="volume",
        )
    ]
    if extra is not None:
        weights, budget = extra
        constraints.append(
            phx.optim.NonlinearConstraint(
                lambda value, _, weights=jnp.asarray(weights): jnp.sum(weights * value),
                upper=budget,
                constraint_id="weighted-volume",
            )
        )
    return phx.optim.MinimizationProblem(
        lambda value, _: jnp.sum(coefficients / value),
        bounds=phx.optim.Bounds(0.05, 5.0),
        constraints=tuple(constraints),
        problem_id="analytic-mma",
    )


def _solve(problem: Any, initial: Any, *, steps: Any = 180) -> Any:
    return phx.optim.minimize(
        problem,
        initial,
        method=phx.optim.MethodOfMovingAsymptotes(),
        termination=phx.optim.OptimizationTermination(
            absolute_optimality=2.0e-6,
            relative_optimality=0.0,
            absolute_step=1.0e-12,
            relative_step=0.0,
            maximum_steps=steps,
        ),
    )


def test_mma_contracts() -> None:
    coefficients = jnp.asarray((0.5, 1.0, 2.0, 3.0, 4.0, 1.5))
    volume = 3.0
    expected = jnp.sqrt(coefficients)
    expected = expected / jnp.sum(expected) * volume
    result = _solve(_problem(coefficients, volume), jnp.full((6,), volume / 6))

    assert result.successful
    np.testing.assert_allclose(result.parameters, expected, rtol=2.0e-4, atol=2.0e-5)
    assert float(jnp.sum(result.parameters)) <= volume + 2.0e-6
    assert result.certificate is not None
    assert result.optimality_certificate is not None
    assert result.optimality_certificate.certified
    assert result.diagnostics.primal_feasibility <= 2.0e-6
    assert isinstance(result.method_evidence, phx.optim.MMAEvidence)
    coefficients = jnp.asarray((1.0, 1.5, 2.0, 2.5))
    initial = {"density": jnp.asarray((0.3, 0.3, 0.7, 0.7))}
    weights = jnp.asarray((1.0, 1.0, 0.0, 0.0))
    problem = phx.optim.MinimizationProblem(
        lambda value, _: jnp.sum(coefficients / value["density"]),
        bounds=phx.optim.Bounds(
            {"density": jnp.full((4,), 0.05)}, {"density": jnp.ones((4,))}
        ),
        constraints=(
            phx.optim.NonlinearConstraint(
                lambda value, _: jnp.sum(value["density"]),
                upper=2.0,
                constraint_id="volume",
            ),
            phx.optim.NonlinearConstraint(
                lambda value, _: jnp.sum(weights * value["density"]),
                upper=0.7,
                constraint_id="partial-volume",
            ),
        ),
        problem_id="pytree-mma",
    )
    result = _solve(problem, initial, steps=240)

    assert result.successful
    assert float(jnp.sum(result.parameters["density"])) <= 2.0 + 3.0e-6
    assert float(jnp.sum(weights * result.parameters["density"])) <= 0.7 + 3.0e-6
    assert result.certificate is not None
    assert result.certificate.inequality_sources == (
        "constraint:0:0:upper",
        "constraint:1:0:upper",
    )
    coefficients = jnp.asarray((1.0, 2.0, 3.0))
    problem = _problem(coefficients, 1.5)
    solve = eqx.filter_jit(lambda initial: _solve(problem, initial, steps=80).parameters)
    result = solve(jnp.full((3,), 0.5))
    assert bool(jnp.all(jnp.isfinite(result)))
    assert float(jnp.sum(result)) <= 1.5 + 5.0e-5
    constraint = phx.optim.NonlinearConstraint(
        lambda value, _: jnp.sum(value),
        upper=1.0,
        constraint_id="volume",
    )
    method = phx.optim.MethodOfMovingAsymptotes()
    termination = phx.optim.OptimizationTermination(maximum_steps=2)

    with pytest.raises(ValueError, match="explicit finite"):
        method.solve(
            phx.optim.MinimizationProblem(
                lambda value, _: jnp.sum(value**2), constraints=(constraint,)
            ),
            jnp.asarray((0.2, 0.2)),
            termination=termination,
            args=None,
        )
    with pytest.raises(ValueError, match="finite parameter bounds"):
        method.solve(
            phx.optim.MinimizationProblem(
                lambda value, _: jnp.sum(value**2),
                bounds=phx.optim.Bounds(0.0, jnp.inf),
                constraints=(constraint,),
            ),
            jnp.asarray((0.2, 0.2)),
            termination=termination,
            args=None,
        )
    with pytest.raises(ValueError, match="not equalities"):
        method.solve(
            phx.optim.MinimizationProblem(
                lambda value, _: jnp.sum(value**2),
                bounds=phx.optim.Bounds(0.0, 1.0),
                constraints=(
                    phx.optim.NonlinearConstraint(
                        lambda value, _: jnp.sum(value),
                        lower=1.0,
                        upper=1.0,
                    ),
                ),
            ),
            jnp.asarray((0.5, 0.5)),
            termination=termination,
            args=None,
        )

    result = method.solve(
        phx.optim.MinimizationProblem(
            lambda value, _: jnp.sum(value**2),
            bounds=phx.optim.Bounds(0.0, 1.0),
            constraints=(constraint,),
        ),
        jnp.asarray((0.8, 0.8)),
        termination=termination,
        args=None,
    )
    assert int(result.status) == int(phx.optim.OptimizationStatus.INFEASIBLE)
    result = phx.optim.minimize(
        _problem(jnp.asarray((1.0, 2.0)), 1.0),
        jnp.asarray((0.5, 0.5)),
        method=phx.optim.MethodOfMovingAsymptotes(),
        termination=phx.optim.OptimizationTermination(
            absolute_optimality=0.0,
            relative_optimality=0.0,
            maximum_steps=20,
            maximum_evaluations=1,
        ),
    )

    assert int(result.status) == int(
        phx.optim.OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED
    )
    assert int(result.diagnostics.iterations) == 0


def test_gcmma_policy_identity_and_validation() -> None:
    default_policy = phx.optim.MMAPolicy()
    none_custom = phx.optim.MMAPolicy(
        globalization="none",
        rho_initial=1.0e-3,
        rho_minimum=1.0e-4,
        rho_scale_factor=2.0,
        max_inner_steps=20,
        conservatism_tolerance=1.0e-6,
    )
    assert default_policy.policy_id == none_custom.policy_id

    gcmma_policy = phx.optim.MMAPolicy(globalization="gcmma")
    assert gcmma_policy.policy_id != default_policy.policy_id
    assert (
        gcmma_policy.policy_id
        != phx.optim.MMAPolicy(globalization="gcmma", rho_initial=1.0e-4).policy_id
    )
    assert (
        gcmma_policy.policy_id
        != phx.optim.MMAPolicy(globalization="gcmma", max_inner_steps=5).policy_id
    )

    with pytest.raises(ValueError, match="globalization"):
        # ty: ignore[invalid-argument-type]
        phx.optim.MMAPolicy(globalization="invalid")
    with pytest.raises(ValueError, match="rho_initial"):
        phx.optim.MMAPolicy(rho_initial=0.0)
    with pytest.raises(ValueError, match="rho_minimum"):
        phx.optim.MMAPolicy(rho_initial=1.0e-4, rho_minimum=1.0e-3)
    with pytest.raises(ValueError, match="rho_scale_factor"):
        phx.optim.MMAPolicy(rho_scale_factor=1.0)
    with pytest.raises(TypeError, match="max_inner_steps"):
        phx.optim.MMAPolicy(max_inner_steps=True)
    with pytest.raises(ValueError, match="max_inner_steps"):
        phx.optim.MMAPolicy(max_inner_steps=0)
    with pytest.raises(ValueError, match="conservatism_tolerance"):
        phx.optim.MMAPolicy(conservatism_tolerance=-1.0e-9)


@pytest.mark.parametrize("globalization", ("none", "gcmma"))
def test_mma_zero_constraints_box_constrained_both_globalizations(
    globalization: phx.optim.MMAGlobalization,
) -> None:
    target = jnp.asarray((0.4, 1.5, 3.0), dtype=jnp.float64)
    problem = phx.optim.MinimizationProblem(
        lambda value, _: 0.5 * jnp.sum((value - target) ** 2),
        bounds=phx.optim.Bounds(0.1, 2.0),
        constraints=(),
        problem_id=f"box-only-{globalization}",
    )
    policy = phx.optim.MMAPolicy(
        globalization=globalization,
        move_limit=0.2,
        move_decay=0.92,
        minimum_move=1.0e-7,
        max_inner_steps=8,
    )
    termination = phx.optim.OptimizationTermination(
        absolute_optimality=1.0e-5,
        relative_optimality=0.0,
        absolute_step=1.0e-12,
        relative_step=0.0,
        maximum_steps=200,
    )
    initial = jnp.asarray((1.2, 0.5, 0.8), dtype=jnp.float64)
    result = phx.optim.minimize(
        problem,
        initial,
        method=phx.optim.MethodOfMovingAsymptotes(policy),
        termination=termination,
    )
    expected = jnp.clip(target, 0.1, 2.0)

    assert result.successful
    assert result.certificate is not None
    assert result.optimality_certificate is not None
    assert result.optimality_certificate.certified
    assert result.certificate.inequality_multipliers.shape == (0,)
    assert isinstance(result.method_evidence, phx.optim.MMAEvidence)
    assert float(result.method_evidence.subproblem_residual) == 0.0
    np.testing.assert_allclose(result.parameters, expected, rtol=1.0e-4, atol=1.0e-5)

    jitted = eqx.filter_jit(
        lambda x0: (
            phx.optim.minimize(
                problem,
                x0,
                method=phx.optim.MethodOfMovingAsymptotes(policy),
                termination=termination,
            ).parameters
        )
    )
    jitted_params = jitted(initial)
    np.testing.assert_allclose(jitted_params, expected, rtol=1.0e-4, atol=1.0e-5)
    np.testing.assert_allclose(jitted_params, result.parameters, rtol=1.0e-7, atol=1.0e-8)


@pytest.mark.parametrize("globalization", ("none", "gcmma"))
def test_mma_rejected_nonfinite_step_preserves_accepted_multipliers(
    globalization: phx.optim.MMAGlobalization,
) -> None:
    coefficients = jnp.asarray((1.0, 3.0), dtype=jnp.float64)
    constraint = phx.optim.NonlinearConstraint(
        lambda value, _: jnp.sum(value),
        upper=1.0,
        constraint_id="volume",
    )
    initial = jnp.asarray((0.5, 0.5), dtype=jnp.float64)
    base_problem = phx.optim.MinimizationProblem(
        lambda value, _: jnp.sum(coefficients / value),
        bounds=phx.optim.Bounds(0.05, 1.0),
        constraints=(constraint,),
        problem_id=f"base-mult-{globalization}",
    )
    policy = phx.optim.MMAPolicy(
        globalization=globalization,
        move_limit=0.12,
        max_inner_steps=2,
    )
    step1_result = phx.optim.minimize(
        base_problem,
        initial,
        method=phx.optim.MethodOfMovingAsymptotes(policy),
        termination=phx.optim.OptimizationTermination(
            absolute_optimality=0.0,
            relative_optimality=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=1,
        ),
    )
    assert step1_result.certificate is not None
    assert float(step1_result.certificate.inequality_multipliers[0]) > 0.0
    step1_x1 = float(step1_result.parameters[1])

    # Trigger NaN on the second step's trial candidate (x[1] moves further above step1_x1).
    cutoff = step1_x1 + 1.0e-4
    nan_problem = phx.optim.MinimizationProblem(
        lambda value, _: jnp.where(
            value[1] > cutoff,
            jnp.asarray(jnp.nan, dtype=value.dtype),
            jnp.sum(coefficients / value),
        ),
        bounds=phx.optim.Bounds(0.05, 1.0),
        constraints=(constraint,),
        problem_id=f"nan-mult-{globalization}",
    )
    nan_result = phx.optim.minimize(
        nan_problem,
        initial,
        method=phx.optim.MethodOfMovingAsymptotes(policy),
        termination=phx.optim.OptimizationTermination(
            absolute_optimality=0.0,
            relative_optimality=0.0,
            absolute_step=0.0,
            relative_step=0.0,
            maximum_steps=4,
        ),
    )
    assert int(nan_result.status) == int(
        phx.optim.OptimizationStatus.NONFINITE_EVALUATION
    )
    assert nan_result.certificate is not None
    assert isinstance(nan_result.method_evidence, phx.optim.MMAEvidence)
    assert isinstance(step1_result.method_evidence, phx.optim.MMAEvidence)
    np.testing.assert_allclose(
        nan_result.parameters, step1_result.parameters, rtol=0.0, atol=1.0e-14
    )
    np.testing.assert_allclose(
        nan_result.certificate.inequality_multipliers,
        step1_result.certificate.inequality_multipliers,
        rtol=0.0,
        atol=1.0e-14,
    )
    np.testing.assert_allclose(
        nan_result.method_evidence.subproblem_residual,
        step1_result.method_evidence.subproblem_residual,
        rtol=0.0,
        atol=1.0e-14,
    )


def test_gcmma_nonconvex_conservatism_and_monotone_descent() -> None:
    coefficients = jnp.asarray((1.0, 1.5, 2.0))
    initial = jnp.asarray((0.6, 0.7, 0.8))

    def objective(value: Any, _: Any) -> Any:
        return jnp.sum(
            coefficients / value + 2.0 * jnp.sin(6.0 * value) + 3.0 * (value - 0.9) ** 2
        )

    def nonconvex_constraint(value: Any, _: Any) -> Any:
        return jnp.sum(value + 0.15 * jnp.cos(5.0 * value))

    budget = float(nonconvex_constraint(initial, None)) + 0.15
    problem = phx.optim.MinimizationProblem(
        objective,
        bounds=phx.optim.Bounds(0.15, 2.0),
        constraints=(
            phx.optim.NonlinearConstraint(
                nonconvex_constraint,
                upper=budget,
                constraint_id="nonconvex-budget",
            ),
        ),
        problem_id="nonconvex-gcmma",
    )
    policy = phx.optim.MMAPolicy(
        globalization="gcmma",
        move_limit=0.8,
        rho_initial=1.0e-5,
        rho_minimum=1.0e-5,
        max_inner_steps=12,
    )
    termination = phx.optim.OptimizationTermination(
        absolute_optimality=2.0e-5,
        relative_optimality=0.0,
        absolute_step=1.0e-12,
        relative_step=0.0,
        maximum_steps=160,
    )
    result = phx.optim.minimize(
        problem,
        initial,
        method=phx.optim.MethodOfMovingAsymptotes(policy),
        termination=termination,
    )

    assert result.successful
    assert result.optimality_certificate is not None
    assert result.optimality_certificate.certified
    assert result.provenance.globalization == "globally-convergent-moving-asymptotes"
    assert float(result.objective) < float(objective(initial, None))
    assert float(result.diagnostics.primal_feasibility) <= 2.0e-5
    assert isinstance(result.method_evidence, phx.optim.MMAEvidence)
    assert result.method_evidence.inner_iterations is not None
    assert int(result.method_evidence.inner_iterations) > 0
    assert (
        int(result.method_evidence.subproblem_iterations)
        == (
            int(result.diagnostics.iterations)
            + int(result.method_evidence.inner_iterations)
        )
        * policy.dual_iterations
    )

    jitted = eqx.filter_jit(
        lambda x0: (
            phx.optim.minimize(
                problem,
                x0,
                method=phx.optim.MethodOfMovingAsymptotes(policy),
                termination=termination,
            ).parameters
        )
    )
    np.testing.assert_allclose(jitted(initial), result.parameters, rtol=1.0e-10)
