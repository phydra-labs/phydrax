from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest

import phydrax as phx


@pytest.mark.parametrize("breakpoint", [-1.0, 2.0], ids=["below", "above"])
@pytest.mark.parametrize("budget", [None, 1], ids=["funded", "underfunded"])
def test_outside_breakpoint_never_extends_support(
    breakpoint: float, budget: int | None
) -> None:
    plan = phx.integration.AdaptiveQuadraturePlan(
        breakpoints=(breakpoint,),
        max_evaluations=budget,
        collect_partition=True,
        throw=False,
    )
    result = phx.integration.adaptive_interval_callable(
        jnp.ones_like, jnp.asarray([0.0, 1.0]), plan
    )
    assert result.status == int(phx.integration.IntegrationStatus.INVALID_BOUNDS)
    assert result.error_estimate is not None
    assert result.num_evaluations == 0 and jnp.isinf(result.error_estimate)
    partition = result.diagnostics.partition
    assert partition is None or not jnp.any(partition.active)


def test_breakpoint_preserves_fractional_split_with_integer_bounds() -> None:
    plan = phx.integration.AdaptiveQuadraturePlan(
        breakpoints=(0.0, 0.25, 1.0), collect_partition=True
    )
    result = phx.integration.adaptive_interval_callable(
        jnp.ones_like, jnp.asarray([0, 1]), plan
    )
    assert result.successful and jnp.allclose(result.value, 1.0)
    partition = result.diagnostics.partition
    assert jnp.array_equal(
        partition.lower_bounds[partition.active], jnp.asarray([0.0, 0.25])
    )


@pytest.mark.parametrize(
    "bounds",
    [(1.0, 0.0), (float("nan"), 1.0), (0.0, float("inf"))],
    ids=["reversed", "nan", "inf"],
)
def test_invalid_interval_with_discovery_is_an_inactive_receipt(
    bounds: tuple[float, float],
) -> None:
    plan = phx.integration.AdaptiveQuadraturePlan(
        discovery=phx.integration.BreakpointDiscoveryPlan(),
        collect_partition=True,
        throw=False,
    )
    result = phx.integration.adaptive_interval_callable(
        jnp.ones_like, jnp.asarray(bounds), plan
    )
    assert result.status == int(phx.integration.IntegrationStatus.INVALID_BOUNDS)
    assert result.num_evaluations == 0 and not jnp.any(
        result.diagnostics.partition.active
    )


def test_outside_unrounded_breakpoint_refuses_at_float32_boundary() -> None:
    plan = phx.integration.AdaptiveQuadraturePlan(
        breakpoints=(1.0 + 2.0**-35,), throw=False
    )
    result = phx.integration.adaptive_interval_callable(
        jnp.ones_like, jnp.asarray([0.0, 1.0], dtype=jnp.float32), plan
    )
    assert result.status == int(phx.integration.IntegrationStatus.INVALID_BOUNDS)
    assert result.num_evaluations == 0


def test_huge_same_sign_interval_samples_stay_in_support() -> None:
    lo, hi = 1.25e308, 1.5e308

    def constant(points: jax.Array) -> jax.Array:
        return jnp.where((points >= lo) & (points <= hi), 1.0, jnp.nan)

    plan = phx.integration.AdaptiveQuadraturePlan(throw=False)
    result = phx.integration.adaptive_interval_callable(
        constant, jnp.asarray([lo, hi]), plan
    )
    assert result.successful and float(result.value) == pytest.approx(hi - lo)


def test_invalid_batched_breakpoint_does_not_contaminate_neighbor() -> None:
    plan = phx.integration.AdaptiveQuadraturePlan(breakpoints=(0.5,), throw=False)

    def action(interval: jax.Array) -> Any:
        return phx.integration.adaptive_interval_callable(jnp.ones_like, interval, plan)

    results = jax.jit(jax.vmap(action))(jnp.asarray([[0.0, 1.0], [1.0, 2.0]]))
    assert jnp.array_equal(results.successful, jnp.asarray([True, False]))
    assert jnp.allclose(results.value[0], 1.0) and results.num_evaluations[1] == 0


def test_adaptive_contracts() -> None:
    for rule in [
        phx.integration.GaussKronrodRule(21),
        phx.integration.ClenshawCurtisRule(4),
        phx.integration.TanhSinhRule(3),
    ]:
        domain = phx.domain.ScalarInterval(-1.0, 2.0, label="x")
        function = domain.Function("x")(lambda x: x**4 - 2.0 * x + 1.0)
        plan = phx.integration.AdaptiveQuadraturePlan(
            rule,
            absolute_tolerance=1e-9,
            relative_tolerance=1e-9,
            max_intervals=32,
            collect_partition=True,
        )

        estimate = phx.integration.integrate(
            function, phx.integration.over(domain.component()), plan
        )

        assert estimate.successful
        assert jnp.allclose(jnp.asarray(estimate.value.data), 6.6, atol=1e-8)
        assert estimate.error_kind == "embedded-rule"
        assert estimate.error_estimate is not None
        assert estimate.diagnostics.partition is not None
    plan = phx.integration.AdaptiveQuadraturePlan(
        absolute_tolerance=1e-10,
        relative_tolerance=1e-10,
        max_intervals=16,
        collect_partition=True,
    )
    estimate = phx.integration.adaptive_interval_callable(
        lambda points: points**4 - 2.0 * points + 1.0,
        jnp.asarray((-1.0, 2.0)),
        plan,
    )

    assert estimate.successful
    assert jnp.allclose(estimate.value, 6.6, atol=1e-10)
    assert estimate.error_kind == "embedded-rule"
    assert estimate.provenance.target == "callable"
    assert estimate.diagnostics.partition is not None
    domain = phx.domain.ScalarInterval(0.0, 1.0, label="x")
    function = domain.Function("x")(lambda x: jnp.abs(x - 0.3))
    plan = phx.integration.AdaptiveQuadraturePlan(
        absolute_tolerance=1e-12,
        relative_tolerance=1e-12,
        breakpoints=(0.3,),
        max_intervals=8,
        collect_partition=True,
    )

    estimate = phx.integration.integrate(
        function, phx.integration.over(domain.component()), plan
    )

    assert estimate.successful
    assert jnp.allclose(jnp.asarray(estimate.value.data), 0.29, atol=1e-11)
    assert estimate.diagnostics.partition.count >= 2
    domain = phx.domain.ScalarInterval(0.0, 1.0, label="x")
    function = domain.Function("x")(lambda x: jnp.sin(100.0 * x))
    plan = phx.integration.AdaptiveQuadraturePlan(
        absolute_tolerance=0.0,
        relative_tolerance=0.0,
        max_intervals=1,
        throw=False,
    )

    estimate = phx.integration.integrate(
        function, phx.integration.over(domain.component()), plan
    )

    assert estimate.status == int(
        phx.integration.IntegrationStatus.MAXIMUM_INTERVALS_REACHED
    )
    assert not estimate.successful
    domain = phx.domain.ScalarInterval(0.0, 1.0, label="x")
    function = domain.Function("x")(lambda x: jnp.where(x > 0.5, jnp.nan, x))
    plan = phx.integration.AdaptiveQuadraturePlan(max_intervals=4, throw=False)

    estimate = phx.integration.integrate(
        function, phx.integration.over(domain.component()), plan
    )

    assert estimate.status == int(phx.integration.IntegrationStatus.NONFINITE_INTEGRAND)
    domain = phx.domain.ScalarInterval(0.0, 1.0, label="x")
    function = domain.Function("x")(lambda x: jnp.ones_like(x))
    plan = phx.integration.AdaptiveQuadraturePlan(
        max_evaluations=1,
        throw=False,
    )

    estimate = phx.integration.integrate(
        function,
        phx.integration.over(domain.component()),
        plan,
    )

    assert estimate.num_evaluations == 1
    assert estimate.status == int(
        phx.integration.IntegrationStatus.MAXIMUM_EVALUATIONS_REACHED
    )
    assert not estimate.successful
    domain = phx.domain.ScalarInterval(0.0, 1.0, label="x")
    function = domain.Function("x")(lambda x: jnp.exp(3.0 * x))
    log_density = domain.Function("x")(lambda x: -5.0 + 2.0 * x)
    target = phx.integration.normalized_density(
        phx.integration.over(domain.component()),
        log_density,
    )
    plan = phx.integration.AdaptiveQuadraturePlan(
        phx.integration.ClenshawCurtisRule(1),
        absolute_tolerance=0.5,
        relative_tolerance=0.0,
        max_intervals=1,
        throw=False,
    )

    estimate = phx.integration.integrate(function, target, plan)

    # ty: ignore[unsupported-operator]
    assert estimate.error_estimate > plan.absolute_tolerance
    assert estimate.status == int(phx.integration.IntegrationStatus.REFINEMENT_STAGNATION)
    assert not estimate.successful
    x = phx.domain.ScalarInterval(0.0, 1.0, label="x")
    t = phx.domain.ScalarInterval(0.0, 1.0, label="t")
    domain = phx.domain.ProductDomain(x, t)
    union = phx.domain.ComponentSum(
        (
            domain.component({"t": phx.domain.FixedStart()}),
            domain.component({"t": phx.domain.FixedEnd()}),
        )
    )
    function = domain.Function("x", "t")(lambda x, t: (1.0 - 2.0 * t) * x**2)
    target = phx.integration.over(union)
    plan = phx.integration.AdaptiveQuadraturePlan(
        phx.integration.ClenshawCurtisRule(1),
        absolute_tolerance=0.0,
        relative_tolerance=0.51,
        max_intervals=1,
        throw=False,
    )

    estimate = phx.integration.integrate(function, target, plan)

    # ty: ignore[unsupported-operator]
    assert estimate.error_estimate > plan.relative_tolerance * jnp.abs(
        estimate.value.data
    )
    assert estimate.status == int(phx.integration.IntegrationStatus.REFINEMENT_STAGNATION)
    assert not estimate.successful

    throwing_plan = phx.integration.AdaptiveQuadraturePlan(
        phx.integration.ClenshawCurtisRule(1),
        absolute_tolerance=0.0,
        relative_tolerance=0.51,
        max_intervals=1,
        throw=True,
    )
    with pytest.raises(eqx.EquinoxRuntimeError, match="component-sum"):
        throwing_estimate = phx.integration.integrate(function, target, throwing_plan)
        jax.block_until_ready(throwing_estimate.value.data)


def test_adaptive_execution_is_jittable_and_differentiable() -> None:
    domain = phx.domain.ScalarInterval(0.0, 1.0, label="x")
    target = phx.integration.over(domain.component())
    plan = phx.integration.AdaptiveQuadraturePlan(
        absolute_tolerance=1e-10,
        relative_tolerance=1e-10,
        max_intervals=16,
    )

    def objective(coefficient: Any) -> Any:
        function = domain.Function("x")(lambda x: coefficient * x**2)
        return phx.integration.integrate(function, target, plan).value.data

    value = jax.jit(objective)(3.0)
    tangent = jax.jvp(objective, (3.0,), (1.0,))[1]
    gradient = jax.grad(objective)(3.0)

    assert jnp.allclose(value, 1.0, atol=1e-12)
    assert jnp.allclose(tangent, 1.0 / 3.0, atol=1e-12)
    assert jnp.allclose(gradient, 1.0 / 3.0, atol=1e-12)


def test_normalized_adaptive_density_uses_density_in_both_ratio_terms() -> None:
    domain = phx.domain.ScalarInterval(0.0, 1.0, label="x")
    function = domain.Function("x")(lambda x: x)
    log_density = domain.Function("x")(lambda x: jnp.log1p(x))
    target = phx.integration.normalized_density(
        phx.integration.over(domain.component()), log_density
    )

    estimate = phx.integration.integrate(
        function,
        target,
        phx.integration.AdaptiveQuadraturePlan(
            absolute_tolerance=1e-11,
            relative_tolerance=1e-11,
        ),
    )

    assert estimate.successful
    assert jnp.allclose(jnp.asarray(estimate.value.data), 5.0 / 9.0, atol=1e-10)
    assert estimate.error_kind == "ratio-embedded-rule"
