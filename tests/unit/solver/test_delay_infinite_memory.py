#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import pytest

import phydrax as phx


def _infinite_memory_problem(*, stochastic: Any = False) -> Any:
    lags = jnp.asarray([0.2, 1.0, 10.0])
    tail = phx.solver.FunctionalDelay(
        "tail",
        lambda time, state, history, args: jnp.mean(history.values(lags), axis=0),
        (0.1, jnp.inf),
    )
    noise = (
        (
            phx.solver.DelayWienerTerm(
                "driver",
                lambda time, state, memory, args: jnp.zeros(state.shape + (1,)),
                (1,),
                structure="additive",
                basis_id="infinite-memory-driver",
            ),
        )
        if stochastic
        else ()
    )
    return phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: memory["tail"],
        lambda time, args: jnp.ones((1,)),
        (tail,),
        t0=0.0,
        t1=0.1,
        wiener_terms=noise,
    )


def test_full_history_supports_infinite_memory_functionals() -> None:
    problem = _infinite_memory_problem()
    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.0, 0.05, 0.1]),
        solver=phx.solver.Euler(),
        dt0=0.01,
        max_steps=32,
    )

    assert problem.maximum_delay is None
    assert problem.delay_terms[0].infinite_memory
    assert jnp.allclose(solution.states[:, 0], jnp.asarray([1.0, 1.05, 1.1]))
    assert solution.stats["infinite_memory"]
    assert solution.metadata["infinite_memory"]
    assert jnp.isinf(
        solution.metadata["functional_delay_contracts"][0]["lag_interval"][1]
    )


def test_stochastic_full_history_accepts_infinite_memory_functionals() -> None:
    problem = _infinite_memory_problem(stochastic=True)
    realization = phx.stochastic.WienerRealization(
        jr.key(31),
        (1,),
        support=(0.0, 0.1),
        tolerance=1e-5,
        noise_id=problem.noise_id,
    )
    solution = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.0, 0.05, 0.1]),
        solver=phx.solver.Euler(),
        realization=realization,
        dt0=0.01,
        max_steps=32,
    )

    assert jnp.allclose(solution.states[..., 0], jnp.asarray([1.0, 1.05, 1.1]))
    assert solution.metadata["infinite_memory"]


def test_infinite_memory_rejects_bounded_history_execution() -> None:
    for execution in ["rolling", "segmented"]:
        problem = _infinite_memory_problem()

        with pytest.raises(ValueError, match="finite maximum"):
            if execution == "rolling":
                phx.solver.solve_delay(
                    problem,
                    save_times=jnp.asarray([0.1]),
                    solver=phx.solver.Euler(),
                    dt0=0.01,
                    history_mode="rolling",
                    history_capacity=16,
                )
            else:
                phx.solver.solve_delay_segmented(
                    problem,
                    save_times=jnp.asarray([0.1]),
                    solver=phx.solver.Euler(),
                    dt0=0.01,
                    max_steps_per_segment=8,
                )


def test_exponential_convolution_delay_lifts_exact_prony_memory_in_solve_delay() -> None:
    # Solve y' = -m, m' = -lam * m + y with y(0) = 1, m(0) = 0, lam = 1.0.
    # Characteristic roots: r^2 + r + 1 = 0 => r = -0.5 +/- i * sqrt(3)/2.
    lam = 1.0
    exp_term = phx.solver.ExponentialConvolutionDelay(
        "tail",
        jnp.asarray([lam]),
        jnp.asarray([1.0]),
        jnp.asarray([[0.0]]),
    )
    placeholder = phx.solver.FunctionalDelay(
        "tail",
        lambda time, state, history, args: jnp.zeros_like(state),
        (0.1, jnp.inf),
    )
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: -memory["tail"],
        lambda time, args: jnp.ones((1,)),
        (placeholder,),
        t0=0.0,
        t1=1.5,
    )
    times = jnp.linspace(0.0, 1.5, 7)
    solution = phx.solver.solve_delay(
        problem,
        save_times=times,
        rtol=1e-9,
        atol=1e-11,
        history_mode="rolling",
        history_capacity=64,
        max_steps=512,
        exponential_delays=(exp_term,),
    )
    omega = jnp.sqrt(3.0) / 2.0
    exact = jnp.exp(-0.5 * times) * (
        jnp.cos(omega * times) + (0.5 / omega) * jnp.sin(omega * times)
    )

    assert bool(solution.successful)
    assert jnp.allclose(solution.states[:, 0], exact, rtol=1e-7, atol=1e-8)
    evidence = solution.stats["infinite_memory_evidence"]
    assert len(evidence) == 1
    assert bool(evidence[0].exact)
    assert not bool(evidence[0].truncated)
    assert int(evidence[0].realization_dimension) == 1


def test_certified_truncated_functional_delay_certifies_and_refuses_violations() -> None:
    placeholder = phx.solver.FunctionalDelay(
        "tail",
        lambda time, state, history, args: jnp.ones_like(state),
        (0.1, jnp.inf),
    )
    problem = phx.solver.DelayDifferentialProblem(
        lambda time, state, memory, args: memory["tail"],
        lambda time, args: jnp.ones((1,)),
        (placeholder,),
        t0=0.0,
        t1=0.4,
    )
    valid_trunc = phx.solver.CertifiedTruncatedFunctionalDelay(
        "tail",
        lambda window, args: window(0.2),
        0.5,
        lambda time, args: jnp.asarray(1e-4),
        1e-3,
    )
    ok_sol = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.0, 0.2, 0.4]),
        solver=phx.solver.Euler(),
        dt0=0.02,
        history_mode="rolling",
        max_steps=None,
        certified_truncated_delays=(valid_trunc,),
    )
    assert bool(ok_sol.successful)
    ev_ok = ok_sol.stats["infinite_memory_evidence"][0]
    assert bool(ev_ok.truncated)
    assert bool(ev_ok.valid)

    bad_trunc = phx.solver.CertifiedTruncatedFunctionalDelay(
        "tail",
        lambda window, args: window(0.2),
        0.5,
        lambda time, args: jnp.asarray(5e-2),
        1e-3,
    )
    bad_sol = phx.solver.solve_delay(
        problem,
        save_times=jnp.asarray([0.4]),
        solver=phx.solver.Euler(),
        dt0=0.02,
        max_steps=64,
        certified_truncated_delays=(bad_trunc,),
    )
    assert not bool(bad_sol.successful)
    assert bad_sol.backend_result == phx.solver.TemporalStatus.NONFINITE_STATE
    with pytest.raises(eqx.EquinoxRuntimeError):
        phx.solver.solve_delay(
            problem,
            save_times=jnp.asarray([0.4]),
            solver=phx.solver.Euler(),
            dt0=0.02,
            max_steps=64,
            throw=True,
            certified_truncated_delays=(bad_trunc,),
        )
