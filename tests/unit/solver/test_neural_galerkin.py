#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx


def _constant_growth_problem(*, initial: Any = 1.0) -> Any:
    domain = phx.domain.Interval1d(0.0, 1.0)
    field = domain.Parameter(jnp.asarray(initial))
    component = domain.component()
    batch = component.sample(
        phx.domain.PointSampling(
            8,
            layout=phx.domain.SampleLayout((("x",),)),
            design="uniform",
        ),
        key=jr.key(0),
    )
    realization = phx.integration.from_samples(
        phx.integration.mean_over(component),
        batch,
    )
    problem = phx.solver.NeuralGalerkinProblem(
        {"u": field},
        lambda _time, functions, _args: {"u": functions["u"]},
        (phx.solver.FieldProjectionMetric("u", realization),),
        problem_id="constant-neural-growth",
    )
    return domain, batch, problem


def test_native_neural_galerkin_evolves_and_reconstructs_constant_field() -> None:
    _domain, batch, problem = _constant_growth_problem()
    grid = phx.dynamics.TimeGrid(
        jnp.asarray([0.0, 0.1, 0.2]),
        time_id="constant-growth-grid",
    )
    result = phx.solver.solve_neural_galerkin(
        problem,
        grid,
        solver=phx.solver.Euler(),
        dt0=0.01,
        tangent=phx.solver.NeuralTangentSolvePolicy(damping=0.0),
        dense=True,
    )

    expected = (1.0 + 0.01) ** 20
    assert bool(result.successful)
    assert jnp.allclose(result.parameter_solution.states[-1, 0], expected, rtol=2e-6)
    final = result.field_at(2, "u")(batch)
    assert jnp.allclose(final.data, expected)
    dense = result.functions_at_time(jnp.asarray(0.15))["u"](batch)
    assert jnp.all(jnp.isfinite(dense.data))
    assert jnp.all(result.audit.accepted)
    assert jnp.max(result.audit.relative_projection_defect) < 1e-10


def test_neural_galerkin_zero_sync_jit_and_invalid_node_masking() -> None:
    _domain, _batch, problem = _constant_growth_problem()
    grid = phx.dynamics.TimeGrid(
        jnp.asarray([0.0, 0.1, 0.2]),
        time_id="jit-zero-sync-grid",
    )

    @eqx.filter_jit
    def run_valid(p: Any) -> Any:
        return phx.solver.solve_neural_galerkin(
            p,
            grid,
            solver=phx.solver.Euler(),
            dt0=0.02,
            tangent=phx.solver.NeuralTangentSolvePolicy(damping=0.0),
        )

    compiled = run_valid(problem)
    assert bool(compiled.successful)
    assert jnp.all(compiled.audit.accepted)

    @eqx.filter_jit
    def run_step_limited(p: Any) -> Any:
        return phx.solver.solve_neural_galerkin(
            p,
            grid,
            solver=phx.solver.Euler(),
            dt0=0.01,
            max_steps=1,
            tangent=phx.solver.NeuralTangentSolvePolicy(damping=0.0),
        )

    failed = run_step_limited(problem)
    assert not bool(failed.successful)
    assert bool(failed.audit.accepted[0])
    assert not bool(failed.audit.accepted[-1])
    assert int(failed.audit.status[-1]) == -1


def test_neural_galerkin_vmap_audit_sanitizes_invalid_trailing_nodes() -> None:
    domain = phx.domain.Interval1d(0.0, 1.0)
    component = domain.component()
    batch = component.sample(
        phx.domain.PointSampling(
            8,
            layout=phx.domain.SampleLayout((("x",),)),
            design="uniform",
        ),
        key=jr.key(2),
    )
    realization = phx.integration.from_samples(
        phx.integration.mean_over(component),
        batch,
    )
    grid = phx.dynamics.TimeGrid(
        jnp.asarray([0.0, 0.1, 0.2]),
        time_id="vmap-nan-guard-grid",
    )

    def checked_rate(time: jax.Array, functions: Any, args: Any) -> dict[str, Any]:
        field = functions["u"]
        val = field.func.value
        checked_value = eqx.error_if(
            val,
            ~jnp.isfinite(time) | jnp.any(~jnp.isfinite(val)),
            "rate received non-finite parameters from an invalid audit node",
        )
        return {"u": domain.Parameter(args * checked_value)}

    metric = phx.solver.FieldProjectionMetric("u", realization)
    tangent = phx.solver.NeuralTangentSolvePolicy(damping=0.0)
    base_problem = phx.solver.NeuralGalerkinProblem(
        {"u": domain.Parameter(jnp.asarray(1.0))},
        checked_rate,
        (metric,),
        args=jnp.asarray(1.0),
        problem_id="vmap-nan-guard",
    )

    def run_one(scale: jax.Array) -> tuple[jax.Array, jax.Array]:
        problem = eqx.tree_at(lambda p: p.args, base_problem, scale)
        result = phx.solver.solve_neural_galerkin(
            problem,
            grid,
            solver=phx.solver.Euler(),
            dt0=0.01,
            max_steps=1,
            tangent=tangent,
        )
        return result.audit.accepted, result.audit.status

    accepted, status = jax.jit(jax.vmap(run_one))(jnp.asarray([1.0, 2.0, 3.0]))
    assert bool(jnp.all(accepted[:, 0]))
    assert bool(jnp.all(~accepted[:, -1]))
    assert bool(jnp.all(status[:, -1] == -1))


def test_default_tsit5_neural_galerkin_matches_exponential_growth() -> None:
    _domain, _batch, problem = _constant_growth_problem()
    grid = phx.dynamics.TimeGrid(
        jnp.linspace(0.0, 0.4, 5),
        time_id="tsit-growth-grid",
    )
    result = phx.solver.solve_neural_galerkin(
        problem,
        grid,
        tangent=phx.solver.NeuralTangentSolvePolicy(damping=0.0),
        rtol=1e-7,
        atol=1e-9,
    )

    assert bool(result.successful)
    assert jnp.allclose(
        result.parameter_solution.states[-1, 0],
        jnp.exp(0.4),
        rtol=2e-5,
        atol=2e-6,
    )
    assert result.parameter_solution.solver_name == "Tsit5"


def test_gram_neural_galerkin_accepts_randomized_nystrom_preconditioning() -> None:
    _domain, _batch, problem = _constant_growth_problem()
    damping = 1e-3
    tangent = phx.solver.NeuralTangentSolvePolicy(
        "gram",
        damping=damping,
        preconditioner=phx.linalg.RandomizedNystromPreconditionerBuilder(
            1,
            oversampling=0,
            shift=damping,
        ),
    )
    grid = phx.dynamics.TimeGrid(
        jnp.asarray([0.0, 0.05]),
        time_id="gram-growth-grid",
    )
    result = phx.solver.solve_neural_galerkin(
        problem,
        grid,
        tangent=tangent,
        solver=phx.solver.Euler(),
        dt0=0.01,
    )

    assert bool(result.successful)
    assert jnp.all(result.audit.accepted)
    assert jnp.all(result.audit.matvec_count > 0)


def test_neural_contracts() -> None:
    domain = phx.domain.Interval1d(0.0, 1.0)
    field = domain.Parameter(jnp.asarray(1.0))
    component = domain.component()
    source = phx.integration.per_step(
        phx.integration.mean_over(component),
        phx.integration.MonteCarloPlan(8),
    )
    with pytest.raises(TypeError, match="IntegrationRealization"):
        # ty: ignore[invalid-argument-type]
        phx.solver.FieldProjectionMetric("u", source)

    batch = component.sample(phx.domain.PointSampling(4), key=jr.key(1))
    realization = phx.integration.from_samples(
        phx.integration.mean_over(component), batch
    )
    with pytest.raises(KeyError, match="missing"):
        phx.solver.NeuralGalerkinProblem(
            {"u": field},
            lambda _time, functions, _args: {"u": functions["u"]},
            (phx.solver.FieldProjectionMetric("v", realization),),
        )
    domain, _batch, problem = _constant_growth_problem()
    bad = phx.solver.NeuralGalerkinProblem(
        problem.functions,
        lambda _time, _functions, _args: {"v": domain.Parameter(jnp.asarray(1.0))},
        problem.metrics,
        parameter_subspace=problem.parameter_subspace,
    )
    grid = phx.dynamics.TimeGrid(
        jnp.asarray([0.0, 0.1]),
        time_id="bad-rate-grid",
    )
    with pytest.raises(ValueError, match="exactly the evolved"):
        phx.solver.solve_neural_galerkin(
            bad,
            grid,
            solver=phx.solver.Euler(),
            dt0=0.1,
        )
    with pytest.raises(ValueError, match="certified_backsolve"):
        phx.solver.solve_neural_galerkin(
            problem,
            grid,
            adjoint=phx.solver.BacksolveAdjoint(),
        )
    result = phx.solver.solve_neural_galerkin(
        problem,
        grid,
        solver=phx.solver.Euler(),
        dt0=0.1,
        adjoint=phx.solver.BacksolveAdjoint(),
        adjoint_policy=phx.solver.NeuralGalerkinAdjointPolicy("certified_backsolve"),
    )
    assert bool(result.successful)
    _domain, _batch, first_problem = _constant_growth_problem(initial=1.0)
    _domain, _batch, second_problem = _constant_growth_problem(initial=1.0)
    first_grid = phx.dynamics.TimeGrid(jnp.asarray([0.0, 0.05]), time_id="epoch-first")
    second_grid = phx.dynamics.TimeGrid(jnp.asarray([0.05, 0.1]), time_id="epoch-second")
    plan = phx.solver.NeuralGalerkinEpochPlan(
        (
            phx.solver.NeuralGalerkinEpoch(
                first_problem, first_grid, population_id="population-0"
            ),
            phx.solver.NeuralGalerkinEpoch(
                second_problem, second_grid, population_id="population-1"
            ),
        )
    )
    solved = phx.solver.solve_neural_galerkin_epochs(
        plan,
        solver=phx.solver.Euler(),
        dt0=0.01,
    )
    replayed = phx.solver.replay_neural_galerkin_epochs(
        plan,
        solved.replay_journal,
        solver=phx.solver.Euler(),
        dt0=0.01,
    )
    assert jnp.array_equal(
        replayed.replay_journal.boundary_parameters,
        solved.replay_journal.boundary_parameters,
    )
    changed = eqx.tree_at(
        lambda value: value.boundary_parameters,
        solved.replay_journal,
        solved.replay_journal.boundary_parameters.at[0, 0].add(0.1),
    )
    with pytest.raises(ValueError, match="frozen boundary"):
        phx.solver.replay_neural_galerkin_epochs(
            plan,
            changed,
            solver=phx.solver.Euler(),
            dt0=0.01,
        )
    _domain, _batch, problem = _constant_growth_problem()
    grid = phx.dynamics.TimeGrid(
        jnp.asarray([0.0, 0.05]),
        time_id="node-validation-grid",
    )
    result = phx.solver.solve_neural_galerkin(
        problem,
        grid,
        solver=phx.solver.Euler(),
        dt0=0.05,
    )

    with pytest.raises(IndexError, match="out of range"):
        result.functions_at(2)
    with pytest.raises(KeyError, match="Unknown"):
        result.field_at(0, "missing")
    with pytest.raises(ValueError, match="Dense"):
        result.functions_at_time(0.025)
