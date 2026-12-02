from typing import Any

import jax.numpy as jnp
import pytest

import phydrax as phx


opt = phx.optim


def _problem() -> Any:
    return opt.MinimizationProblem(
        lambda value, target: jnp.sum((value - target) ** 2),
        bounds=opt.Bounds(0.0, 1.0),
        constraints=(
            opt.NonlinearConstraint(
                lambda value, _: jnp.asarray([jnp.sum(value)]),
                lower=1.0,
                upper=1.0,
                constraint_id="sum-one",
            ),
        ),
        problem_id="structured-spine-quadratic",
    )


def _termination() -> Any:
    return opt.OptimizationTermination(
        absolute_optimality=1e-6,
        relative_optimality=0.0,
        maximum_steps=80,
    )


def _compilation(target: Any = None) -> Any:
    target_ = jnp.asarray([0.25, 0.75]) if target is None else target
    return opt.compile_structured_minimization(
        _problem(),
        jnp.asarray([0.5, 0.5]),
        sample_args=target_,
    )


def test_structured_contracts() -> None:
    compilation = _compilation()
    prepared = compilation.prepared
    refreshed = opt.refresh_structured_nonlinear(
        prepared,
        jnp.asarray([0.4, 0.6]),
    )
    assert refreshed.template.template_id == prepared.template.template_id
    assert refreshed.numeric_binding_id != prepared.numeric_binding_id
    assert int(refreshed.numeric_version) == int(prepared.numeric_version) + 1

    with pytest.raises(ValueError, match="bound roles changed"):
        opt.refresh_structured_nonlinear(
            prepared,
            constraint_lower=jnp.asarray([-jnp.inf]),
        )
    compilation = _compilation()
    method = opt.PrimalDualInteriorPoint(
        mode="dense-filter",
        max_dense_dimension=32,
    )
    result = opt.solve_structured_minimization(
        compilation,
        method=method,
        termination=_termination(),
    )
    assert bool(result.successful)
    assert result.structured.warm_start.structure_id == compilation.program.structure_id
    assert jnp.allclose(
        result.optimization.parameters,
        jnp.asarray([0.25, 0.75]),
        atol=3e-4,
    )
    assert result.optimization.certificate is not None
    compilation = _compilation()
    method = opt.PrimalDualInteriorPoint(mode="sparse-augmented")
    initial = jnp.asarray(
        [
            [0.5, 0.5],
            [0.1, 0.9],
            [0.8, 0.2],
        ]
    )
    pooled = opt.solve_pooled_structured_nonlinear(
        compilation.prepared,
        initial,
        method=method,
        termination=_termination(),
        lane_count=2,
    )
    assert len(pooled.results) == 3
    assert sorted(pooled.evidence.completion_order.tolist()) == [0, 1, 2]
    assert int(pooled.evidence.refills) == 1
    assert all(bool(result.successful) for result in pooled.results)
    compilation = _compilation()
    result = opt.solve_structured_minimization(
        compilation,
        method=opt.PrimalDualInteriorPoint(
            mode="dense-filter",
            max_dense_dimension=32,
        ),
        termination=_termination(),
    )
    tangent = opt.structured_solution_jvp(
        compilation.prepared,
        result.structured,
        jnp.asarray([1.0, 0.0]),
    )
    assert bool(tangent.regular)
    assert jnp.allclose(tangent.value, jnp.asarray([0.5, -0.5]), atol=2e-4)

    seed = opt.structured_parameter_continuation(
        compilation.prepared,
        result.structured,
        lambda coordinate: jnp.asarray([0.25 + coordinate, 0.75 - coordinate]),
        parameter_lower=-0.2,
        parameter_upper=0.2,
    )
    assert jnp.linalg.norm(seed.problem.residual(seed.state, 0.0, None)) < 1e-5
    compilation = _compilation()
    solved = opt.solve_structured_minimization(
        compilation,
        method=opt.PrimalDualInteriorPoint(
            mode="dense-filter",
            max_dense_dimension=32,
        ),
        termination=_termination(),
    )
    refreshed = opt.refresh_structured_nonlinear(
        compilation.prepared,
        jnp.asarray([0.4, 0.6]),
    )

    with pytest.raises(ValueError, match="numeric binding"):
        opt.structured_solution_jvp(
            refreshed,
            solved.structured,
            jnp.asarray([1.0, 0.0]),
        )
    with pytest.raises(ValueError, match="numeric binding"):
        opt.structured_parameter_continuation(
            refreshed,
            solved.structured,
            lambda coordinate: jnp.asarray([coordinate, 1.0 - coordinate]),
        )
    problem = opt.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: jnp.sum((state - 1.0) ** 2 + design**2),
        problem_id="structured-state-design-quadratic",
        acceptance_policy=opt.StateAcceptancePolicy(
            state_relative_tolerance=0.0,
            state_absolute_tolerance=1e-7,
        ),
    )
    compilation = opt.compile_structured_state_design(
        problem,
        jnp.asarray([0.0]),
        jnp.asarray([0.0]),
    )
    solved = opt.solve_structured_state_design(
        compilation,
        method=opt.PrimalDualInteriorPoint(mode="sparse-augmented"),
        termination=_termination(),
    )
    assert bool(solved.successful)
    assert jnp.allclose(solved.state, jnp.asarray([0.5]), atol=2e-3)
    assert jnp.allclose(solved.design, jnp.asarray([0.5]), atol=2e-3)
    constraint = opt.StateDesignConstraint(
        lambda state, design, scale: jnp.stack((state[0] + design[0], scale * design[0])),
        lower=jnp.asarray((1.0, -jnp.inf)),
        upper=jnp.asarray((1.0, 2.0)),
        constraint_id="state-design-vector",
    )
    problem = opt.StateDesignProblem(
        lambda state, design, _: state - design,
        lambda state, design, _: jnp.sum(state**2 + design**2),
        constraints=(constraint,),
        problem_id="structured-state-design-constraints",
    )
    compilation = opt.compile_structured_state_design(
        problem,
        jnp.asarray((0.5,)),
        jnp.asarray((0.5,)),
        sample_args=jnp.asarray(2.0),
        exact_hessian=False,
    )
    program = compilation.optimization.program
    values = program.constraints(
        jnp.asarray((0.5, 0.5)),
        jnp.asarray(2.0),
    )

    assert program.num_constraints == 3
    assert jnp.allclose(values, jnp.asarray((0.0, 1.0, 1.0)))
    assert jnp.array_equal(
        program.constraint_lower,
        jnp.asarray((0.0, 1.0, -jnp.inf)),
    )
    assert jnp.array_equal(
        program.constraint_upper,
        jnp.asarray((0.0, 1.0, 2.0)),
    )
    assert program.equality_indices.tolist() == [0, 1]
    assert program.upper_indices.tolist() == [2]


def test_sparse_augmented_method_uses_exact_structured_derivatives() -> None:
    compilation = _compilation()
    method = opt.PrimalDualInteriorPoint(mode="sparse-augmented")
    result = opt.solve_structured_minimization(
        compilation,
        method=method,
        termination=_termination(),
    )
    assert bool(result.successful)
    assert method.structured_capabilities.exact_sparse_jacobian
    assert method.structured_capabilities.exact_sparse_hessian
    assert jnp.allclose(
        result.optimization.parameters,
        jnp.asarray([0.25, 0.75]),
        atol=2e-3,
    )


def test_sparse_structured_ipm_honors_relative_tolerance_and_evaluation_limit() -> None:
    compilation = _compilation()
    method = opt.PrimalDualInteriorPoint(mode="sparse-augmented")
    relative = opt.solve_structured_minimization(
        compilation,
        method=method,
        termination=opt.OptimizationTermination(
            absolute_optimality=0.0,
            relative_optimality=1.0,
            maximum_steps=4,
        ),
    )
    exhausted = opt.solve_structured_minimization(
        compilation,
        method=method,
        termination=opt.OptimizationTermination(
            absolute_optimality=0.0,
            relative_optimality=0.0,
            maximum_steps=20,
            maximum_evaluations=1,
        ),
    )

    assert bool(relative.successful)
    assert int(exhausted.optimization.status) == int(
        opt.OptimizationStatus.MAXIMUM_EVALUATIONS_REACHED
    )
    assert int(exhausted.structured.work.backtracking_evaluations) == 0


def test_sparse_structured_ipm_counts_each_attempted_line_search_trial() -> None:
    compilation = _compilation()
    result = opt.solve_structured_minimization(
        compilation,
        method=opt.PrimalDualInteriorPoint(
            mode="sparse-augmented",
            sufficient_decrease=0.999999,
            maximum_line_search_steps=3,
        ),
        termination=opt.OptimizationTermination(
            absolute_optimality=0.0,
            relative_optimality=0.0,
            maximum_steps=1,
        ),
    )

    assert (
        int(result.structured.work.backtracking_evaluations)
        == int(result.optimization.diagnostics.objective_evaluations) - 2
    )


def test_kkt_plan_reports_executed_dense_form_and_reuses_factorization() -> None:
    plan = opt.plan_kkt(2, 1)
    assert plan.form == "dense-augmented"
    factor = opt.factor_kkt(
        jnp.diag(jnp.asarray([2.0, 4.0])),
        jnp.asarray([[1.0, 1.0]]),
        plan,
    )
    first = opt.solve_factored_kkt(
        factor,
        jnp.asarray([-2.0, -4.0]),
        jnp.asarray([0.0]),
    )
    second = opt.solve_factored_kkt(
        factor,
        jnp.asarray([1.0, -1.0]),
        jnp.asarray([0.5]),
    )
    assert bool(first.finite & first.inertia_matches)
    assert float(second.residual_norm) <= 1e-10


def test_spineax_provider_is_explicit_and_reports_unreliable_zero_inertia() -> None:
    capabilities = phx.linalg.sparse_provider_capabilities("cudss")
    assert capabilities.factorization == "ldlt"
    assert capabilities.numeric_refactorization
    assert capabilities.inertia
    assert not capabilities.reliable_zero_inertia
    method = phx.linalg.SparseLDLT()
    assert method.provider == "cudss"
    availability = phx.backends.cudss_availability()
    assert availability.capabilities.backend == "cudss"
    unsafe = opt.PrimalDualInteriorPoint(
        mode="sparse-augmented",
        linear_policy=phx.linalg.LinearSolvePolicy(method),
    )
    with pytest.raises(ValueError, match="zero-inertia"):
        opt.solve_structured_minimization(
            _compilation(),
            method=unsafe,
            termination=_termination(),
        )


def test_bound_form_certificate_splits_two_sided_net_duals_but_rejects_one_sided_wrong_signs() -> (
    None
):
    for lower, upper, point, multiplier, valid in [
        (0.5, 1.5, 0.5, -1.0, True),
        (0.5, 1.5, 1.5, 1.0, True),
        (0.5, float("inf"), 0.5, 1.0, False),
        (-float("inf"), 1.5, 1.5, -1.0, False),
    ]:
        coordinates = jnp.asarray([point])
        constraints = lambda value, _: value
        space = phx.linalg.ArraySpace((1,), dtype=coordinates.dtype)
        pattern = phx.sparse.SparsePattern.from_coo([0], [0], (1, 1))
        jacobian = phx.sparse.compile_sparse_jacobian(
            constraints,
            coordinates,
            source=space,
            target=space,
            structure=pattern,
            compiler="native",
        )
        program = opt.StructuredNonlinearProgram(
            lambda value, _: -multiplier * value[0],
            constraints,
            jacobian,
            # ty: ignore[invalid-argument-type]
            variable_lower=[-jnp.inf],
            # ty: ignore[invalid-argument-type]
            variable_upper=[jnp.inf],
            # ty: ignore[invalid-argument-type]
            constraint_lower=[lower],
            # ty: ignore[invalid-argument-type]
            constraint_upper=[upper],
            constraint_sources=("physical-range",),
            program_id="bound-form-dual-certificate",
            structure_id="scalar-range",
        )
        certificate = program.certificate(
            coordinates,
            jnp.asarray([multiplier]),
            jnp.zeros(1),
            jnp.zeros(1),
            active_tolerance=1e-8,
        )
        assert jnp.allclose(certificate.stationarity_residual, 0.0)
        assert certificate.primal_feasibility == 0.0
        if valid:
            assert certificate.dual_feasibility == 0.0
            assert certificate.complementarity == 0.0
        else:
            assert certificate.dual_feasibility > 0.0


def test_dense_structured_route_rejects_unconsumed_dual_warm_start() -> None:
    compilation = _compilation()
    dense = opt.PrimalDualInteriorPoint(mode="dense-filter", max_dense_dimension=32)
    solved = opt.solve_structured_minimization(
        compilation,
        method=dense,
        termination=_termination(),
    )

    assert not dense.structured_capabilities.portable_warm_start
    with pytest.raises(ValueError, match="does not support structured dual warm starts"):
        dense.solve_structured(
            compilation.prepared,
            solved.optimization.parameters,
            termination=_termination(),
            warm_start=solved.structured.warm_start,
        )


def test_structured_sparse_sensitivity_preserves_row_owners_and_bound_identities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jax

    from phydrax.optim._structured_sensitivity import _generic_problem

    point = jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64)
    target = jnp.asarray([-1.0, 0.5, 1.0], dtype=jnp.float64)
    problem = opt.MinimizationProblem(
        lambda x, args: 0.5 * jnp.sum((x - args) ** 2),
        bounds=opt.Bounds(
            jnp.asarray([0.0, -jnp.inf, -jnp.inf], dtype=jnp.float64),
            jnp.inf,
        ),
        constraints=(
            opt.NonlinearConstraint(
                lambda x, _: jnp.asarray([x[0] + 2.0 * x[1] - x[2]]),
                lower=0.0,
                upper=0.0,
                constraint_id="owned-row",
            ),
        ),
        problem_id="structured-owned-row",
    )
    compilation = opt.compile_structured_minimization(problem, point, sample_args=target)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Structured sensitivity must use sparse derivative actions.")

    monkeypatch.setattr(jax, "jacfwd", forbidden)
    result = opt.constrained_solution_jvp(
        _generic_problem(compilation.prepared),
        point,
        target,
        jnp.asarray([2.0, 3.0, 4.0], dtype=jnp.float64),
    )
    assert bool(result.regular)
    assert int(result.active_constraints) == 1
    assert jnp.allclose(result.value, jnp.asarray([0.0, 2.2, 4.4]), atol=1e-9)
