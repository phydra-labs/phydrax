from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._strict import StrictModule
from phydrax.finance.contracts._options import OptionType, VanillaPayoff
from phydrax.finance.models._diffusion import (
    BachelierModel,
    Black76Model,
    BlackScholesModel,
    HestonModel,
)
from phydrax.finance.valuation._analytic import (
    evaluate_bachelier_european,
    evaluate_black76_european,
    evaluate_black_scholes_european,
    invert_bachelier_implied_volatility,
    invert_black76_implied_volatility,
    invert_black_scholes_implied_volatility,
)
from phydrax.finance.valuation._fourier import (
    evaluate_heston_cos,
    evaluate_heston_fourier,
    heston_log_price_characteristic_function,
    HestonCOSPlan,
    HestonFourierPlan,
)
from phydrax.finance.valuation._hedging import evaluate_hedge_replay
from phydrax.finance.valuation._lattice import (
    evaluate_lattice,
    LatticePlan,
    LatticeProblem,
)
from phydrax.finance.valuation._pde import evaluate_pde, FiniteDifferencePlan, PDEProblem
from phydrax.finance.valuation._sensitivity import (
    evaluate_aad_greeks,
    evaluate_bump_greeks,
    GreekRequest,
)


def test_black_scholes_benchmark_parity_and_all_implied_volatility_inversions() -> None:
    call = evaluate_black_scholes_european(
        BlackScholesModel(0.2), 100.0, 100.0, 1.0, 0.05
    )
    put = evaluate_black_scholes_european(
        BlackScholesModel(0.2),
        100.0,
        100.0,
        1.0,
        0.05,
        option_type=OptionType.PUT,
    )
    assert jnp.allclose(call.value, 10.450583572, rtol=2e-6)
    assert jnp.allclose(call.value - put.value, 100.0 - 100.0 * jnp.exp(-0.05), rtol=2e-6)
    recovered = invert_black_scholes_implied_volatility(
        call.value, 100.0, 100.0, 1.0, 0.05
    )
    assert jnp.allclose(recovered.volatility, 0.2, rtol=2e-5)

    black = evaluate_black76_european(Black76Model(0.35), 95.0, 100.0, 2.0, 0.9)
    recovered_black = invert_black76_implied_volatility(
        black.value, 95.0, 100.0, 2.0, 0.9
    )
    assert jnp.allclose(recovered_black.volatility, 0.35, rtol=2e-5)

    normal = evaluate_bachelier_european(BachelierModel(8.0), -2.0, 1.0, 1.5, 0.95)
    recovered_normal = invert_bachelier_implied_volatility(
        normal.value, -2.0, 1.0, 1.5, 0.95
    )
    assert jnp.allclose(recovered_normal.volatility, 8.0, rtol=2e-5)


def test_lattice_refinement_and_pde_cross_engine_agree_with_analytic_value() -> None:
    model = BlackScholesModel(0.2)
    payoff = VanillaPayoff(100.0, OptionType.PUT)
    problem = LatticeProblem(model, payoff, 100.0, 1.0, 0.05)
    analytic = evaluate_black_scholes_european(
        model, 100.0, 100.0, 1.0, 0.05, option_type=OptionType.PUT
    ).value
    coarse = evaluate_lattice(problem, LatticePlan(50)).value
    fine = evaluate_lattice(problem, LatticePlan(400)).value
    assert jnp.abs(fine - analytic) < jnp.abs(coarse - analytic)

    pde_problem = PDEProblem(model, payoff, 100.0, 1.0, 0.05)
    pde = evaluate_pde(
        pde_problem,
        FiniteDifferencePlan(
            space_steps=200,
            time_steps=200,
            spot_maximum=400.0,
        ),
    )
    assert jnp.allclose(pde.value, analytic, atol=8e-2)


def test_heston_characteristic_function_and_transform_engines_agree() -> None:
    model = HestonModel(2.0, 0.04, 0.2, -0.5, 0.04)
    assert jnp.allclose(
        heston_log_price_characteristic_function(model, 0.0, 100.0, 1.0, 0.03, 0.01),
        1.0,
    )
    fourier = evaluate_heston_fourier(
        model,
        100.0,
        100.0,
        1.0,
        0.03,
        HestonFourierPlan(num_nodes=2048),
        dividend_yield=0.01,
    )
    cos = evaluate_heston_cos(
        model,
        100.0,
        100.0,
        1.0,
        0.03,
        HestonCOSPlan(num_terms=256),
        dividend_yield=0.01,
    )
    assert jnp.allclose(fourier.value, cos.value, atol=8e-2)


class _QuadraticValuation(StrictModule):
    def __call__(self, parameters: Any) -> Any:
        return parameters[0] ** 2 + 3.0 * parameters[1]


def test_aad_and_bump_greeks_defend_first_and_second_order_contracts() -> None:
    request = GreekRequest(
        ("spot", "rate"),
        second_order_names=("spot",),
        bump_sizes=jnp.array([1.0e-3, 1.0e-4]),
    )
    parameters = jnp.array([2.0, 0.1])
    aad = evaluate_aad_greeks(
        _QuadraticValuation(), parameters, request, valuation_id="quadratic"
    )
    base = _QuadraticValuation()(parameters)
    up = jnp.stack(
        tuple(
            # ty: ignore[not-subscriptable]
            _QuadraticValuation()(parameters.at[index].add(request.bump_sizes[index]))
            for index in range(2)
        )
    )
    down = jnp.stack(
        tuple(
            # ty: ignore[not-subscriptable]
            _QuadraticValuation()(parameters.at[index].add(-request.bump_sizes[index]))
            for index in range(2)
        )
    )
    bumped = evaluate_bump_greeks(base, up, down, request, valuation_id="quadratic")
    assert jnp.allclose(aad.first_order, jnp.array([4.0, 3.0]))
    assert jnp.allclose(aad.second("spot"), 2.0)
    assert jnp.allclose(bumped.first_order, aad.first_order, rtol=1e-3)
    assert jnp.allclose(bumped.second("spot"), 2.0, rtol=2e-2)


def test_self_financing_hedge_replay_is_exact_for_unit_underlying_claim() -> None:
    times = jnp.array([0.0, 0.5, 1.0])
    spots = jnp.array([100.0, 110.0, 105.0])
    replay = evaluate_hedge_replay(
        times,
        spots,
        spots,
        jnp.ones_like(spots),
        0.0,
        replay_id="unit-underlying",
    )
    assert replay.evidence.self_financing
    assert jnp.allclose(replay.replication_errors, 0.0)


class _CoupledQuarticValuation(StrictModule):
    def __call__(self, parameters: Array) -> Array:
        return jnp.sum(parameters**4) + jnp.sum(parameters) ** 2


@pytest.mark.parametrize("count", [1, 4, 32])
@pytest.mark.parametrize("selection", ["none", "partial", "all"])
def test_requested_aad_diagonals_match_analytic_coupled_quartic(
    count: int, selection: str
) -> None:
    names = tuple(f"p{index}" for index in range(count))
    second = (
        () if selection == "none" else names[::2] if selection == "partial" else names
    )
    parameters = np.linspace(0.1, 0.9, count, dtype=np.float64)
    result = evaluate_aad_greeks(
        _CoupledQuarticValuation(),
        parameters,
        GreekRequest(names, second_order_names=second),
        valuation_id="coupled-quartic",
    )
    np.testing.assert_allclose(
        result.first_order,
        4 * parameters**3 + 2 * parameters.sum(),
        rtol=1e-12,
    )
    expected = np.asarray(
        [
            12 * parameters[index] ** 2 + 2 if name in second else np.nan
            for index, name in enumerate(names)
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(result.second_order_diagonal, expected, rtol=1e-12)
    assert bool(result.evidence.finite)


def test_first_order_request_does_not_require_finite_curvature() -> None:
    class FractionalValuation(StrictModule):
        def __call__(self, parameters: Array) -> Array:
            return parameters[0] ** 1.5

    result = evaluate_aad_greeks(
        FractionalValuation(),
        jnp.zeros((1,), dtype=jnp.float64),
        GreekRequest(("spot",)),
        valuation_id="fractional",
    )
    np.testing.assert_array_equal(result.first_order, [0.0])
    assert bool(result.evidence.finite)
    assert bool(jnp.isnan(result.second_order_diagonal[0]))


def test_requested_nonfinite_curvature_is_refused() -> None:
    class FractionalValuation(StrictModule):
        def __call__(self, parameters: Array) -> Array:
            return parameters[0] ** 1.5

    with pytest.raises(eqx.EquinoxRuntimeError, match="non-finite derivatives"):
        evaluate_aad_greeks(
            FractionalValuation(),
            jnp.zeros((1,), dtype=jnp.float64),
            GreekRequest(("spot",), second_order_names=("spot",)),
            valuation_id="fractional",
        )
