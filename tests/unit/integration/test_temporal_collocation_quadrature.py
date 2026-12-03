from typing import Any

import jax.numpy as jnp

import phydrax as phx
from phydrax.domain import Interval1d
from phydrax.operators.integral import TemporalCollocationIntegralOperator


def test_temporal_collocation_plan_uses_fixed_capacity_lifecycle_and_identity() -> None:
    domain = Interval1d(0.0, 1.0)
    component = domain.component({"x": phx.domain.Interior()})
    target = phx.integration.over(component)
    plan = phx.integration.TemporalCollocationQuadraturePlan(
        jnp.asarray([0.25, 0.75, jnp.nan]),
        jnp.asarray([0.5, 0.5, jnp.nan]),
        active=jnp.asarray([True, True, False]),
        solver_id="solver:temporal:Tsit5:test",
        max_collocation=3,
        throw=False,
    )

    @domain.Function("x")
    def integrand(x: Any) -> Any:
        return x[0]

    realization = phx.integration.materialize(target, plan)
    estimate = phx.integration.reduce(integrand, realization)
    assert jnp.allclose(estimate.value.data, 0.5)
    assert isinstance(
        estimate.diagnostics, phx.integration.TemporalCollocationDiagnostics
    )
    assert estimate.diagnostics.solver_id == "solver:temporal:Tsit5:test"
    assert int(estimate.diagnostics.active_collocation) == 2
    assert (
        realization.batch.provenance == "temporal-collocation:solver:temporal:Tsit5:test"
    )
    assert estimate.provenance.method == "temporal-collocation"
    assert estimate.provenance.realization == "solver:temporal:Tsit5:test"

    assert (
        phx.operators.TemporalCollocationIntegralOperator
        is TemporalCollocationIntegralOperator
    )
    operator = phx.operators.TemporalCollocationIntegralOperator(target, plan)
    operator_estimate = operator(integrand)
    assert jnp.allclose(operator_estimate.value.data, 0.5)
    assert isinstance(
        operator_estimate.diagnostics, phx.integration.TemporalCollocationDiagnostics
    )


def test_temporal_collocation_solver_failure_is_typed_not_converged() -> None:
    domain = Interval1d(0.0, 1.0)
    component = domain.component({"x": phx.domain.Interior()})
    target = phx.integration.over(component)
    plan = phx.integration.TemporalCollocationQuadraturePlan(
        jnp.asarray([0.5]),
        jnp.asarray([1.0]),
        solver_id="solver:temporal:failed",
        solver_successful=False,
        throw=False,
    )
    assert not bool(plan.solver_successful)

    @domain.Function("x")
    def integrand(x: Any) -> Any:
        return x[0]

    estimate = phx.integration.integrate(integrand, target, plan)
    assert int(estimate.status) == int(
        phx.integration.IntegrationStatus.COLLOCATION_SOLVE_FAILED
    )
    assert (
        phx.integration.status_message(int(estimate.status))
        == "Temporal collocation solve failed"
    )
    assert isinstance(
        estimate.diagnostics, phx.integration.TemporalCollocationDiagnostics
    )
    assert not bool(estimate.diagnostics.solver_successful)
