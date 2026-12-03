#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""End-to-end tests for native solve_differential and solve_differential_ensemble."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax._identity import execution_metadata_payload
from phydrax.execution import (
    CallableIterationStopRule,
    IterationCountObserver,
    IterationPlan,
    IterationTraceObserver,
)
from phydrax.solver import (
    BacksolveAdjoint,
    Bosh3,
    ClipStepSizeController,
    CommutatorFreeSolver,
    ComplexStatePolicy,
    DifferentialEvent,
    DifferentialEventCondition,
    DifferentialIterationMetrics,
    DifferentialProblem,
    Dopri5,
    Dopri8,
    Euler,
    EulerHeun,
    ExplicitMidpoint,
    ForwardModeAdjoint,
    FrozenScheduleReplayAdjoint,
    GeometricEuler,
    Heun,
    HybridGuardPlan,
    ImplicitAdjoint,
    ImplicitEuler,
    ItoMilstein,
    KenCarp3,
    KenCarp4,
    KenCarp5,
    Kvaerno3,
    Kvaerno5,
    LeapfrogMidpoint,
    OnlineBinomialAdjoint,
    PIDController,
    Ralston,
    ReversibleHeun,
    RKMK,
    SemiImplicitEuler,
    SeparableHamiltonianVectorField,
    ShARK,
    Sil3,
    solve_differential,
    solve_differential_ensemble,
    SplitDifferentialProblem,
    SRA1,
    SRKMK,
    SSPRK33,
    SSPRK54,
    SteadyStateCondition,
    StepTo,
    StormerVerlet,
    StratonovichMilstein,
    temporal_differentiation_evidence,
    temporal_method_capabilities,
    TemporalPrecisionPolicy,
    TemporalStatus,
    Tsit5,
    WienerTerm,
)


# ---------------------------------------------------------------------------
# 1. Explicit ODE solvers (adaptive, fixed, SSP, partitioned, dense, status)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "solver",
    [
        Tsit5(),
        Dopri5(),
        Dopri8(),
        Bosh3(),
        Heun(),
        ExplicitMidpoint(),
        Ralston(),
        ReversibleHeun(),
    ],
    ids=[
        "Tsit5",
        "Dopri5",
        "Dopri8",
        "Bosh3",
        "Heun",
        "ExplicitMidpoint",
        "Ralston",
        "ReversibleHeun",
    ],
)
def test_explicit_adaptive_ode_solvers_accuracy_and_dense(solver: Any) -> None:
    def harmonic(_t: Array, y: Array, omega: Array) -> Array:
        return jnp.stack((y[1], -(omega**2) * y[0]))

    omega = jnp.asarray(1.5, dtype=jnp.float64)
    problem = DifferentialProblem(
        harmonic,
        jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        t0=0.0,
        t1=2.0,
        args=omega,
        problem_id="native-harmonic",
    )
    save_ts = jnp.linspace(0.0, 2.0, 9)
    low_order = isinstance(solver, (Heun, ExplicitMidpoint, Ralston, ReversibleHeun))
    sol = solve_differential(
        problem,
        save_times=save_ts,
        solver=solver,
        rtol=1e-4 if low_order else 1e-7,
        atol=1e-6 if low_order else 1e-9,
        dense=True,
    )
    assert bool(sol.backend_successful)
    assert int(sol.backend_result) == int(TemporalStatus.SUCCESS)
    assert not bool(sol.event_terminated)
    assert sol.temporal_evidence is not None
    assert sol.temporal_evidence.backend_id == "backend:native"

    expected = jnp.stack(
        (jnp.cos(omega * save_ts), -omega * jnp.sin(omega * save_ts)), axis=-1
    )
    tol = 5e-3 if low_order else 2e-4
    np.testing.assert_allclose(np.asarray(sol.states), np.asarray(expected), atol=tol)
    np.testing.assert_allclose(
        np.asarray(sol.terminal_state), np.asarray(expected[-1]), atol=tol
    )

    q_ts = jnp.asarray([0.37, 1.13, 1.89], dtype=jnp.float64)
    dense_vals = sol.evaluate(q_ts)
    dense_expected = jnp.stack(
        (jnp.cos(omega * q_ts), -omega * jnp.sin(omega * q_ts)), axis=-1
    )
    dense_tol = 2e-2 if low_order else 5e-4
    np.testing.assert_allclose(
        np.asarray(dense_vals), np.asarray(dense_expected), atol=dense_tol
    )


@pytest.mark.parametrize(
    ("solver", "atol"),
    [
        (Euler(), 3e-2),
        (SSPRK33(), 1e-6),
        (SSPRK54(), 1e-8),
        (LeapfrogMidpoint(), 2e-3),
    ],
    ids=["Euler", "SSPRK33", "SSPRK54", "LeapfrogMidpoint"],
)
def test_fixed_step_and_ssp_ode_solvers(solver: Any, atol: float) -> None:
    problem = DifferentialProblem(
        lambda _t, y, rate: -rate * y,
        jnp.asarray([2.0, -1.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
        args=jnp.asarray(0.7, dtype=jnp.float64),
    )
    save_ts = jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float64)
    sol = solve_differential(
        problem,
        save_times=save_ts,
        solver=solver,
        dt0=0.02,
        dense=True,
    )
    expected = jnp.asarray([2.0, -1.0]) * jnp.exp(-0.7 * save_ts)[:, None]
    assert bool(sol.backend_successful)
    np.testing.assert_allclose(np.asarray(sol.states), np.asarray(expected), atol=atol)
    assert sol.evaluate(jnp.asarray([0.25, 0.75])).shape == (2, 2)


def test_stepto_clip_controller_and_max_steps_status_and_throw() -> None:
    problem = DifferentialProblem(
        lambda _t, y, _a: -y,
        jnp.asarray([1.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
    )
    grid = jnp.linspace(0.0, 1.0, 41)
    sol_stepto = solve_differential(
        problem,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        solver=SSPRK33(),
        stepsize_controller=StepTo(grid),
    )
    assert bool(sol_stepto.backend_successful)
    np.testing.assert_allclose(
        np.asarray(sol_stepto.terminal_state),
        np.asarray([np.exp(-1.0)]),
        atol=1e-6,
    )

    clipped = ClipStepSizeController(
        PIDController(rtol=1e-6, atol=1e-8),
        step_ts=jnp.asarray([0.33, 0.67]),
    )
    sol_clip = solve_differential(
        problem,
        save_times=jnp.asarray([0.33, 0.67, 1.0]),
        solver=Tsit5(),
        stepsize_controller=clipped,
    )
    assert bool(sol_clip.backend_successful)

    sol_max = solve_differential(
        problem,
        save_times=jnp.asarray([0.0, 1.0]),
        solver=Euler(),
        dt0=0.01,
        max_steps=5,
        throw=False,
    )
    assert int(sol_max.backend_result) == int(TemporalStatus.MAX_STEPS_REACHED)
    assert not bool(sol_max.backend_successful)

    with pytest.raises(Exception, match="Native differential solve failed"):
        solve_differential(
            problem,
            save_times=jnp.asarray([0.0, 1.0]),
            solver=Euler(),
            dt0=0.01,
            max_steps=5,
            throw=True,
        )


def test_semi_implicit_euler_on_separable_hamiltonian() -> None:
    ham = SeparableHamiltonianVectorField(
        lambda _t, q, _a: q,
        lambda _t, p, _a: p,
        1,
    )
    problem = DifferentialProblem(
        ham,
        jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        t0=0.0,
        t1=2.0,
    )
    sol = solve_differential(
        problem,
        save_times=jnp.asarray([0.0, 1.0, 2.0]),
        solver=SemiImplicitEuler(),
        dt0=0.005,
    )
    assert bool(sol.backend_successful)
    energies = 0.5 * jnp.sum(sol.states**2, axis=-1)
    assert float(jnp.max(jnp.abs(energies - energies[0]))) < 5e-3


# ---------------------------------------------------------------------------
# 2. Stiff ODE solvers (Robertson, N=56 stiff reaction, jax.vmap batch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "solver",
    [Kvaerno5(), Kvaerno3(), ImplicitEuler()],
    ids=["Kvaerno5", "Kvaerno3", "ImplicitEuler"],
)
def test_stiff_solvers_on_robertson_and_n56_with_vmap(solver: Any) -> None:
    def robertson(_t: Array, y: Array, _a: Any) -> Array:
        y0, y1, y2 = y[0], y[1], y[2]
        dy0 = -0.04 * y0 + 1.0e4 * y1 * y2
        dy1 = 0.04 * y0 - 1.0e4 * y1 * y2 - 3.0e7 * y1 * y1
        dy2 = 3.0e7 * y1 * y1
        return jnp.stack((dy0, dy1, dy2))

    prob = DifferentialProblem(
        robertson,
        jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64),
        t0=0.0,
        t1=40.0,
    )
    sol = solve_differential(
        prob,
        save_times=jnp.asarray([0.0, 0.4, 4.0, 40.0]),
        solver=solver,
        dt0=1e-4,
        rtol=1e-4,
        atol=1e-7,
        max_steps=4096,
    )
    assert bool(sol.backend_successful)
    np.testing.assert_allclose(
        np.asarray(jnp.sum(sol.states, axis=-1)), np.ones((4,)), atol=1e-5
    )
    assert int(sol.stats["num_nonlinear_iterations"]) > 0
    assert int(sol.stats["num_linear_iterations"]) > 0

    if isinstance(solver, Kvaerno5):
        # N=56 stiff linear reaction chain batched across rates with jax.vmap!
        n_dim = 56
        modes = jnp.geomspace(1.0, 5e3, n_dim, dtype=jnp.float64)
        y0_n56 = jnp.linspace(0.5, 1.5, n_dim, dtype=jnp.float64)

        def solve_scaled(scale: Array) -> Array:
            p = DifferentialProblem(
                lambda _t, y, s: -(s * modes) * y,
                y0_n56,
                t0=0.0,
                t1=0.2,
                args=scale,
            )
            return solve_differential(
                p,
                save_times=jnp.asarray([0.2]),
                solver=Kvaerno5(),
                dt0=1e-4,
                rtol=1e-6,
                atol=1e-8,
            ).terminal_state

        scales = jnp.asarray([0.8, 1.0, 1.5], dtype=jnp.float64)
        batched = jax.jit(jax.vmap(solve_scaled))(scales)
        expected = y0_n56[None, :] * jnp.exp(-0.2 * scales[:, None] * modes[None, :])
        np.testing.assert_allclose(np.asarray(batched), np.asarray(expected), atol=2e-5)


# ---------------------------------------------------------------------------
# 3. Split IMEX solvers (KenCarp3/4/5, Sil3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "solver",
    [KenCarp4(), KenCarp3(), KenCarp5(), Sil3()],
    ids=["KenCarp4", "KenCarp3", "KenCarp5", "Sil3"],
)
def test_split_imex_solvers_on_stiff_additive_problem(solver: Any) -> None:
    stiff_rate = jnp.asarray(50.0, dtype=jnp.float64)

    def exp_rhs(t: Array, y: Array, _a: Any) -> Array:
        return jnp.asarray([jnp.cos(t), -0.3 * y[1]])

    def imp_rhs(_t: Array, y: Array, _a: Any) -> Array:
        return jnp.asarray([-stiff_rate * y[0], -stiff_rate * (y[1] - y[0])])

    prob = SplitDifferentialProblem(
        exp_rhs,
        imp_rhs,
        jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
    )
    sol = solve_differential(
        prob,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        solver=solver,
        rtol=1e-6,
        atol=1e-8,
        dense=True,
    )
    assert bool(sol.backend_successful)
    assert sol.temporal_evidence is not None
    assert sol.temporal_evidence.equation_form == "additive-ode"

    # Reference exact analytical solution for component 0: y0' + 50 y0 = cos(t)
    t = jnp.asarray([0.0, 0.5, 1.0])
    a = 50.0
    c = 1.0 - a / (a * a + 1.0)
    y0_exact = c * jnp.exp(-a * t) + (a * jnp.cos(t) + jnp.sin(t)) / (a * a + 1.0)
    np.testing.assert_allclose(
        np.asarray(sol.states[:, 0]), np.asarray(y0_exact), atol=5e-5
    )
    assert sol.evaluate(jnp.asarray([0.25, 0.75])).shape == (2, 2)


# ---------------------------------------------------------------------------
# 4. SDEs & Ensembles (Itô, Stratonovich, Milstein, SRA1, ShARK, operators, antithetic)
# ---------------------------------------------------------------------------


def test_sde_ito_and_stratonovich_gbm_pathwise_convergence() -> None:
    mu = 0.25
    sigma = 0.4
    y0 = jnp.asarray([1.5], dtype=jnp.float64)
    real = phx.stochastic.WienerRealization(
        jr.key(42),
        (1,),
        support=(0.0, 1.0),
        tolerance=1e-4,
        noise_id="gbm-noise",
    )
    w_end = float(real.increments(0.0, 1.0)[0])
    ito_exact = float(y0[0]) * np.exp((mu - 0.5 * sigma * sigma) * 1.0 + sigma * w_end)
    strat_exact = float(y0[0]) * np.exp(mu * 1.0 + sigma * w_end)

    wiener = WienerTerm(
        "w",
        lambda _t, y, _a: sigma * y[..., None],
        (1,),
        structure="commutative",
        basis_id="gbm-noise",
    )
    ito_prob = DifferentialProblem(
        lambda _t, y, _a: mu * y,
        y0,
        t0=0.0,
        t1=1.0,
        wiener_terms=(wiener,),
        interpretation="ito",
    )
    strat_prob = DifferentialProblem(
        lambda _t, y, _a: mu * y,
        y0,
        t0=0.0,
        t1=1.0,
        wiener_terms=(wiener,),
        interpretation="stratonovich",
    )
    sol_euler = solve_differential(
        ito_prob,
        save_times=jnp.asarray([1.0]),
        realization=real,
        solver=Euler(),
        dt0=1e-3,
    )
    sol_ito_mil = solve_differential(
        ito_prob,
        save_times=jnp.asarray([1.0]),
        realization=real,
        solver=ItoMilstein(),
        dt0=2e-3,
    )
    sol_eh = solve_differential(
        strat_prob,
        save_times=jnp.asarray([1.0]),
        realization=real,
        solver=EulerHeun(),
        dt0=1e-3,
    )
    sol_strat_mil = solve_differential(
        strat_prob,
        save_times=jnp.asarray([1.0]),
        realization=real,
        solver=StratonovichMilstein(),
        dt0=2e-3,
    )
    assert abs(float(sol_euler.terminal_state[0]) - ito_exact) < 5e-2
    assert abs(float(sol_ito_mil.terminal_state[0]) - ito_exact) < 5e-3
    assert abs(float(sol_eh.terminal_state[0]) - strat_exact) < 5e-2
    assert abs(float(sol_strat_mil.terminal_state[0]) - strat_exact) < 5e-3


def test_sde_sra1_shark_operator_and_diagonal_wiener_and_antithetic_ensemble() -> None:
    # Additive OU process with operator + diagonal WienerTerms
    op_mat = jnp.asarray([[0.3, 0.0], [0.0, 0.2]], dtype=jnp.float64)
    space = phx.linalg.ArraySpace((2,), dtype=jnp.float64)
    op = phx.linalg.DenseLinearOperator(op_mat, source=space, target=space)

    prob = DifferentialProblem(
        lambda _t, y, _a: -0.5 * y,
        jnp.asarray([1.0, -0.5], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
        wiener_terms=(
            WienerTerm(
                "op_noise",
                lambda _t, _y, _a: op,
                (2,),
                structure="additive",
                representation="operator",
            ),
            WienerTerm(
                "diag_noise",
                lambda _t, _y, _a: jnp.asarray([0.1, 0.15], dtype=jnp.float64),
                (2,),
                structure="additive",
                representation="diagonal",
            ),
        ),
        interpretation="ito",
    )
    real = phx.stochastic.WienerRealization.antithetic(
        jr.key(7),
        (4,),
        support=(0.0, 1.0),
        num_pairs=4,
        tolerance=1e-3,
        levy_area="space_time",
    )
    save_ts = jnp.asarray([0.0, 0.5, 1.0])
    for solver in (SRA1(), ShARK()):
        ens = solve_differential_ensemble(
            prob,
            save_times=save_ts,
            realization=real,
            solver=solver,
            dt0=0.05,
            dense=True,
        )
        assert ens.sample_shape == (8,)
        assert ens.states.shape == (8, 3, 2)
        assert jnp.all(ens.backend_successful)
        # For linear additive OU, antithetic pairs satisfy (X_+ + X_-)/2 == y0 * exp(-0.5 t)!
        pair_means = 0.5 * (ens.states[0::2] + ens.states[1::2])
        det_mean = jnp.asarray([1.0, -0.5]) * jnp.exp(-0.5 * save_ts)[:, None]
        np.testing.assert_allclose(
            np.asarray(pair_means),
            np.broadcast_to(np.asarray(det_mean), (4, 3, 2)),
            atol=1e-4,
        )
        dense_eval = ens.evaluate(jnp.asarray([[0.2, 0.4], [0.6, 0.8]]))
        assert dense_eval.shape == (8, 2, 2, 2)

    # ShARK refuses brownian-only realization
    bad_real = phx.stochastic.WienerRealization(
        jr.key(8), (4,), support=(0.0, 1.0), levy_area="brownian"
    )
    with pytest.raises(ValueError, match="levy_area"):
        solve_differential(
            prob,
            save_times=jnp.asarray([1.0]),
            realization=bad_real,
            solver=ShARK(),
            dt0=0.05,
        )


# ---------------------------------------------------------------------------
# 5. Geometric solvers (SO(3), quaternion, StormerVerlet, CommutatorFree, SRKMK)
# ---------------------------------------------------------------------------


def _assert_so(mat: Array, *, atol: float = 1e-7) -> None:
    prod = jnp.swapaxes(mat, -1, -2) @ mat
    np.testing.assert_allclose(
        np.asarray(prod),
        np.broadcast_to(np.eye(mat.shape[-1]), prod.shape),
        atol=atol,
    )
    assert bool(jnp.all(jnp.linalg.det(mat) > 0.0))


def test_geometric_solvers_so3_quaternion_hamiltonian_and_srkmk() -> None:
    geom3 = phx.metrix.SpecialOrthogonalStateGeometry(3)
    omega1 = jnp.asarray([[0.0, -0.7, 0.2], [0.7, 0.0, -0.3], [-0.2, 0.3, 0.0]])
    omega2 = jnp.asarray([[0.0, 0.1, -0.4], [-0.1, 0.0, 0.6], [0.4, -0.6, 0.0]])
    so3_prob = DifferentialProblem(
        lambda t, r, _a: r @ (omega1 + t * omega2),
        jnp.eye(3),
        t0=0.0,
        t1=1.0,
        state_geometry=geom3,
    )
    for solver in (
        GeometricEuler(geom3),
        RKMK(geom3, method="midpoint"),
        RKMK(geom3, method="rk4"),
        CommutatorFreeSolver(geom3),
    ):
        sol = solve_differential(
            so3_prob,
            save_times=jnp.asarray([0.0, 0.5, 1.0]),
            solver=solver,
            dt0=0.05,
            dense=True,
        )
        assert bool(sol.backend_successful)
        _assert_so(sol.states)
        _assert_so(sol.evaluate(jnp.linspace(0.0, 1.0, 11)))

    # Quaternion unequal point (4,) vs tangent (3,)
    qgeom = phx.metrix.ScalarFirstQuaternionStateGeometry()
    w_vec = jnp.asarray([0.2, -0.1, 0.3], dtype=jnp.float64)
    q_prob = DifferentialProblem(
        lambda _t, _q, _a: w_vec,
        jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64),
        t0=0.0,
        t1=0.4,
        state_geometry=qgeom,
    )
    q_sol = solve_differential(
        q_prob,
        save_times=jnp.asarray([0.0, 0.2, 0.4]),
        solver=RKMK(qgeom, method="midpoint"),
        dt0=0.05,
    )
    expected_q = qgeom.retract(jnp.asarray([1.0, 0.0, 0.0, 0.0]), 0.4 * w_vec)
    np.testing.assert_allclose(
        np.asarray(q_sol.terminal_state), np.asarray(expected_q), atol=1e-7
    )

    # StormerVerlet long-horizon energy conservation
    ham = SeparableHamiltonianVectorField(
        lambda _t, q, _a: q,
        lambda _t, p, _a: p,
        1,
    )
    h_prob = DifferentialProblem(ham, jnp.asarray([1.0, 0.0]), t0=0.0, t1=50.0)
    h_sol = solve_differential(
        h_prob,
        save_times=jnp.linspace(0.0, 50.0, 501),
        solver=StormerVerlet(1),
        dt0=0.1,
    )
    energies = 0.5 * jnp.sum(h_sol.states**2, axis=-1)
    assert float(jnp.max(jnp.abs(energies - energies[0]))) < 2e-3

    # SRKMK on stochastic SO(2) Stratonovich ensemble
    geom2 = phx.metrix.SpecialOrthogonalStateGeometry(2)
    gen = jnp.asarray([[0.0, -1.0], [1.0, 0.0]])
    s_prob = DifferentialProblem(
        lambda _t, r, _a: 0.2 * (r @ gen),
        jnp.eye(2),
        t0=0.0,
        t1=1.0,
        wiener_terms=(
            WienerTerm(
                "rot",
                lambda _t, r, _a: (0.5 * (r @ gen))[..., None],
                (1,),
                structure="commutative",
            ),
        ),
        interpretation="stratonovich",
        state_geometry=geom2,
    )
    s_real = phx.stochastic.WienerRealization(
        jr.key(11), (1,), support=(0.0, 1.0), sample_shape=(3,), tolerance=1e-3
    )
    s_ens = solve_differential_ensemble(
        s_prob,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        realization=s_real,
        solver=SRKMK(geom2),
        dt0=0.02,
        dense=True,
    )
    _assert_so(s_ens.states)
    _assert_so(s_ens.evaluate(jnp.asarray([0.25, 0.75])))


# ---------------------------------------------------------------------------
# 6. Native Complex128, nested PyTree states, float32 + float64 clock & 8-placement precision
# ---------------------------------------------------------------------------


@pytest.mark.strict_jax
def test_complex128_native_real_coordinates_reject_and_nested_pytree() -> None:
    # Unitary Schrödinger evolution i psi' = H psi => psi' = -i H psi
    h_mat = jnp.asarray([[1.0, 0.5j], [-0.5j, -1.0]], dtype=jnp.complex128)
    psi0 = jnp.asarray([1.0 + 0.0j, 0.0 + 0.0j], dtype=jnp.complex128)
    prob = DifferentialProblem(
        lambda _t, psi, _a: jnp.asarray(-1j, dtype=jnp.complex128) * (h_mat @ psi),
        psi0,
        t0=0.0,
        t1=1.0,
    )
    sol_native = solve_differential(
        prob,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        solver=Tsit5(),
        rtol=1e-8,
        atol=1e-10,
        dense=True,
    )
    assert sol_native.states.dtype == jnp.complex128
    assert sol_native.temporal_evidence is not None
    assert sol_native.temporal_evidence.state_coordinates is None
    norms = jnp.sum(jnp.abs(sol_native.states) ** 2, axis=-1)
    np.testing.assert_allclose(np.asarray(norms), np.ones((3,)), atol=1e-7)
    dense_c = sol_native.evaluate(jnp.asarray([0.25, 0.75]))
    assert dense_c.dtype == jnp.complex128

    sol_packed = solve_differential(
        prob,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        solver=Tsit5(),
        rtol=1e-8,
        atol=1e-10,
        complex_state_policy=ComplexStatePolicy("real_coordinates"),
        dense=True,
    )
    assert sol_packed.temporal_evidence is not None
    assert sol_packed.temporal_evidence.state_coordinates is not None
    np.testing.assert_allclose(
        np.asarray(sol_packed.states), np.asarray(sol_native.states), atol=1e-7
    )
    np.testing.assert_allclose(
        np.asarray(sol_packed.evaluate(jnp.asarray([0.25, 0.75]))),
        np.asarray(dense_c),
        atol=1e-7,
    )

    with pytest.raises(ValueError, match="rejected"):
        solve_differential(
            prob,
            save_times=jnp.asarray([1.0]),
            complex_state_policy=ComplexStatePolicy("reject"),
        )

    # Nested mixed real/complex PyTree state with native differentiation
    tree_y0 = {
        "amp": jnp.asarray([1.0, 2.0], dtype=jnp.float64),
        "phase": jnp.asarray([1.0 + 0.0j], dtype=jnp.complex128),
    }
    tree_prob = DifferentialProblem(
        lambda _t, st, rate: {
            "amp": -rate * st["amp"],
            "phase": (jnp.asarray(1j, dtype=jnp.complex128) * rate.astype(jnp.complex128))
            * st["phase"],
        },
        tree_y0,
        t0=0.0,
        t1=1.0,
        args=jnp.asarray(0.5, dtype=jnp.float64),
    )
    tree_sol = solve_differential(
        tree_prob,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        solver=Tsit5(),
        rtol=1e-8,
        atol=1e-10,
        dense=True,
    )
    assert tree_sol.states["amp"].dtype == jnp.float64
    assert tree_sol.states["phase"].dtype == jnp.complex128
    np.testing.assert_allclose(
        np.asarray(tree_sol.terminal_state["amp"]),
        np.asarray([np.exp(-0.5), 2.0 * np.exp(-0.5)]),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.asarray(tree_sol.terminal_state["phase"]),
        np.asarray([np.exp(0.5j)]),
        atol=1e-7,
    )
    dense_tree = tree_sol.evaluate(jnp.asarray([0.25, 0.75]))
    assert dense_tree["amp"].shape == (2, 2)
    assert dense_tree["phase"].shape == (2, 1)


@pytest.mark.strict_jax
def test_float32_state_with_float64_clock_and_8_placement_precision() -> None:
    precision = TemporalPrecisionPolicy(
        coefficient_dtype="float64",
        state_dtype="float32",
        stage_dtype="float32",
        accumulation_dtype="float64",
        residual_dtype="float32",
        decision_dtype="float64",
        checkpoint_dtype="float32",
        output_dtype="float32",
    )
    prob = DifferentialProblem(
        lambda _t, y, _a: -y,
        jnp.asarray([1.0], dtype=jnp.float32),
        t0=0.0,
        t1=1.0,
    )
    assert prob.t0.dtype == jnp.float64
    assert prob.t1.dtype == jnp.float64
    sol = solve_differential(
        prob,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        solver=Tsit5(),
        precision=precision,
        dense=True,
    )
    assert sol.times.dtype == jnp.float64
    assert sol.states.dtype == jnp.float32
    assert sol.evaluate(jnp.asarray([0.25, 0.75])).dtype == jnp.float32
    np.testing.assert_allclose(
        np.asarray(sol.terminal_state),
        np.asarray([np.exp(-1.0)], dtype=np.float32),
        atol=1e-5,
    )

    # Complex state -> real output_dtype must be refused by validate_temporal_state
    cplx_prob = DifferentialProblem(
        lambda _t, y, _a: jnp.asarray(-1j, dtype=jnp.complex128) * y,
        jnp.asarray([1.0 + 0.0j], dtype=jnp.complex128),
        t0=0.0,
        t1=1.0,
    )
    with pytest.raises(ValueError, match="complex output dtype"):
        solve_differential(
            cplx_prob,
            save_times=jnp.asarray([1.0]),
            precision=TemporalPrecisionPolicy(output_dtype="float64"),
        )


# ---------------------------------------------------------------------------
# 7. Terminal & non-terminal events, HybridEventTape, dense left/right limits, SteadyState
# ---------------------------------------------------------------------------


def test_terminal_event_ift_gradient_and_hybrid_guard_plan() -> None:
    def event_time_for_rate(rate: Array) -> Array:
        prob = DifferentialProblem(
            lambda _t, y, r: -r * y,
            jnp.asarray([2.0], dtype=jnp.float64),
            t0=0.0,
            t1=5.0,
            args=rate,
        )
        ev = DifferentialEvent(
            DifferentialEventCondition(
                lambda _t, y, _a: y[0] - 0.5, direction=-1, terminal=True
            )
        )
        sol = solve_differential(
            prob,
            save_times=jnp.asarray([0.0, 5.0]),
            solver=SSPRK54(),
            dt0=0.01,
            event=ev,
            max_steps=1024,
        )
        return sol.terminal_time

    rate0 = jnp.asarray(0.8, dtype=jnp.float64)
    t_star = event_time_for_rate(rate0)
    expected_t = np.log(4.0) / 0.8
    assert np.isclose(float(t_star), expected_t, rtol=1e-4)
    dt_dr = jax.grad(event_time_for_rate)(rate0)
    expected_grad = -np.log(4.0) / (0.8**2)
    assert np.isclose(float(dt_dr), expected_grad, rtol=2e-3)

    # HybridGuardPlan normalization (tested on Tsit5 adaptive primal)
    prob = DifferentialProblem(
        lambda _t, y, _a: -y,
        jnp.asarray([2.0], dtype=jnp.float64),
        t0=0.0,
        t1=5.0,
    )
    guard_plan = HybridGuardPlan(
        lambda _t, y, _a: y[0] - 1.0,
        direction=-1,
        terminal=True,
        guard_id="half-level",
    )
    sol_gp = solve_differential(
        prob,
        save_times=jnp.asarray([0.0, 5.0]),
        solver=Tsit5(),
        event=guard_plan,
        rtol=1e-8,
        atol=1e-10,
    )
    assert bool(sol_gp.event_terminated)
    assert int(sol_gp.backend_result) == int(TemporalStatus.EVENT_OCCURRED)
    assert np.isclose(float(sol_gp.terminal_time), np.log(2.0), rtol=1e-7)


def test_bouncing_ball_nonterminal_multi_reset_tape_and_dense_limits() -> None:
    g = 9.81
    restitution = 0.8
    h0 = 2.0

    def ball_rhs(_t: Array, y: Array, _a: Any) -> Array:
        return jnp.asarray([y[1], -g])

    def bounce_reset(_t: Array, y: Array, _a: Any) -> Array:
        return jnp.asarray([0.0, -restitution * y[1]])

    event = DifferentialEvent(
        DifferentialEventCondition(
            lambda _t, y, _a: y[0],
            direction=-1,
            terminal=False,
            reset=bounce_reset,
        ),
        maximum_events=8,
    )
    prob = DifferentialProblem(
        ball_rhs,
        jnp.asarray([h0, 0.0], dtype=jnp.float64),
        t0=0.0,
        t1=3.0,
    )
    sol = solve_differential(
        prob,
        save_times=jnp.linspace(0.0, 3.0, 31),
        solver=Tsit5(),
        stepsize_controller=PIDController(rtol=1e-9, atol=1e-11, dtmax=0.2),
        event=event,
        dense=True,
    )
    assert bool(sol.backend_successful)
    assert int(sol.backend_result) == int(TemporalStatus.SUCCESS)
    assert not bool(sol.event_terminated)

    t1_exact = np.sqrt(2.0 * h0 / g)
    v1_in = -g * t1_exact
    t2_exact = t1_exact + 2.0 * restitution * t1_exact
    t3_exact = t2_exact + 2.0 * (restitution**2) * t1_exact

    tape = sol.stats["event_tape"]
    assert int(tape.event_count) == 3
    np.testing.assert_allclose(
        np.asarray(tape.event_times[:3]),
        np.asarray([t1_exact, t2_exact, t3_exact]),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        np.asarray(tape.states_before[0]), np.asarray([0.0, v1_in]), atol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(tape.states_after[0]),
        np.asarray([0.0, -restitution * v1_in]),
        atol=1e-6,
    )

    # Exact dense left and right limits across the first bounce knot!
    t1_recorded = tape.event_times[0]
    y_left = sol.evaluate(t1_recorded, left=True)
    y_right = sol.evaluate(t1_recorded, left=False)
    np.testing.assert_allclose(np.asarray(y_left), np.asarray([0.0, v1_in]), atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(y_right), np.asarray([0.0, -restitution * v1_in]), atol=1e-6
    )


def test_steady_state_condition_stops_early() -> None:
    prob = DifferentialProblem(
        lambda _t, y, target: -3.0 * (y - target),
        jnp.asarray([0.0, 5.0], dtype=jnp.float64),
        t0=0.0,
        t1=50.0,
        args=jnp.asarray([2.0, -1.0], dtype=jnp.float64),
    )
    sol = solve_differential(
        prob,
        save_times=jnp.asarray([0.0, 50.0]),
        solver=Tsit5(),
        event=SteadyStateCondition(rtol=1e-6, atol=1e-8),
        rtol=1e-8,
        atol=1e-10,
    )
    assert bool(sol.event_terminated)
    assert float(sol.terminal_time) < 20.0
    np.testing.assert_allclose(
        np.asarray(sol.terminal_state), np.asarray([2.0, -1.0]), atol=1e-5
    )


# ---------------------------------------------------------------------------
# 8. All 5 Native Adjoints
# ---------------------------------------------------------------------------


def test_online_binomial_adjoint_bounded_and_unbounded() -> None:
    def loss(
        y0: Array,
        rate: Array,
        *,
        solver: Any,
        dt0: float | None,
        max_steps: int | None,
        ckpts: int | None,
    ) -> Array:
        prob = DifferentialProblem(
            lambda _t, y, r: -r * y,
            y0,
            t0=0.0,
            t1=1.5,
            args=rate,
        )
        sol = solve_differential(
            prob,
            save_times=jnp.asarray([0.5, 1.5]),
            solver=solver,
            adjoint=OnlineBinomialAdjoint(checkpoints=ckpts),
            dt0=dt0,
            rtol=1e-4,
            atol=1e-6,
            max_steps=max_steps,
        )
        return jnp.sum(sol.states)

    y0 = jnp.asarray([1.5, -0.7], dtype=jnp.float64)
    rate = jnp.asarray(0.6, dtype=jnp.float64)
    # Exact L = sum(y0) * (exp(-0.5 r) + exp(-1.5 r))
    expected_dy0 = np.full((2,), np.exp(-0.5 * 0.6) + np.exp(-1.5 * 0.6))
    expected_dr = float(jnp.sum(y0)) * (
        -0.5 * np.exp(-0.5 * 0.6) - 1.5 * np.exp(-1.5 * 0.6)
    )

    # Bounded high-order SSPRK54
    g_y0_b, g_r_b = jax.grad(
        lambda a, b: loss(a, b, solver=SSPRK54(), dt0=0.02, max_steps=256, ckpts=None),
        argnums=(0, 1),
    )(y0, rate)
    np.testing.assert_allclose(np.asarray(g_y0_b), expected_dy0, rtol=1e-6)
    assert np.isclose(float(g_r_b), expected_dr, rtol=1e-6)

    # Unbounded max_steps=None with checkpoints=4 on adaptive ReversibleHeun!
    g_y0_u, g_r_u = jax.grad(
        lambda a, b: loss(
            a, b, solver=ReversibleHeun(), dt0=None, max_steps=None, ckpts=4
        ),
        argnums=(0, 1),
    )(y0, rate)
    np.testing.assert_allclose(np.asarray(g_y0_u), expected_dy0, rtol=1e-3)
    assert np.isclose(float(g_r_u), expected_dr, rtol=1e-3)


def test_frozen_schedule_replay_forward_reverse_and_second_order_ad() -> None:
    def f(rate: Array) -> Array:
        prob = DifferentialProblem(
            lambda _t, y, r: -r * y,
            jnp.asarray([2.0], dtype=jnp.float64),
            t0=0.0,
            t1=1.2,
            args=rate,
        )
        sol = solve_differential(
            prob,
            save_times=jnp.asarray([1.2]),
            solver=SSPRK54(),
            dt0=0.02,
            adjoint=FrozenScheduleReplayAdjoint(replay_mode="block"),
            max_steps=128,
        )
        return sol.terminal_state[0]

    r0 = jnp.asarray(0.75, dtype=jnp.float64)
    val_jvp, df_jvp = jax.jvp(f, (r0,), (jnp.asarray(1.0, dtype=jnp.float64),))
    df_grad = jax.grad(f)(r0)
    _, d2f = jax.jvp(jax.grad(f), (r0,), (jnp.asarray(1.0, dtype=jnp.float64),))

    exact_val = 2.0 * np.exp(-1.2 * 0.75)
    exact_d1 = -1.2 * exact_val
    exact_d2 = (1.2**2) * exact_val
    assert np.isclose(float(val_jvp), exact_val, rtol=1e-7)
    assert np.isclose(float(df_jvp), exact_d1, rtol=1e-6)
    assert np.isclose(float(df_grad), exact_d1, rtol=1e-6)
    assert np.isclose(float(d2f), exact_d2, rtol=1e-5)


def test_forward_mode_adjoint_unbounded_jvp() -> None:
    def f(rate: Array) -> Array:
        prob = DifferentialProblem(
            lambda _t, y, r: -r * y,
            jnp.asarray([1.0], dtype=jnp.float64),
            t0=0.0,
            t1=2.0,
            args=rate,
        )
        sol = solve_differential(
            prob,
            save_times=jnp.asarray([2.0]),
            solver=Tsit5(),
            adjoint=ForwardModeAdjoint(),
            rtol=1e-8,
            atol=1e-10,
            max_steps=None,
        )
        return sol.terminal_state[0]

    r0 = jnp.asarray(0.5, dtype=jnp.float64)
    val, tangent = jax.jvp(f, (r0,), (jnp.asarray(1.0, dtype=jnp.float64),))
    assert np.isclose(float(val), np.exp(-1.0), rtol=1e-7)
    assert np.isclose(float(tangent), -2.0 * np.exp(-1.0), rtol=1e-6)


def test_backsolve_adjoint_multi_subsaveat_gradient() -> None:
    def loss(y0: Array, rate: Array) -> Array:
        prob = DifferentialProblem(
            lambda _t, y, r: -r * y,
            y0,
            t0=0.0,
            t1=1.0,
            args=rate,
        )
        sol = solve_differential(
            prob,
            save_times=jnp.asarray([0.25, 0.6, 1.0]),
            solver=Tsit5(),
            adjoint=BacksolveAdjoint(),
            rtol=1e-8,
            atol=1e-10,
            max_steps=512,
        )
        return jnp.sum(sol.states) + 0.5 * jnp.sum(sol.terminal_state)

    y0 = jnp.asarray([1.2, -0.4], dtype=jnp.float64)
    r0 = jnp.asarray(0.8, dtype=jnp.float64)
    g_y0, g_r = jax.grad(loss, argnums=(0, 1))(y0, r0)
    ts = np.asarray([0.25, 0.6, 1.0])
    expected_dy0 = np.full((2,), np.sum(np.exp(-r0 * ts)) + 0.5 * np.exp(-r0))
    expected_dr = float(jnp.sum(y0)) * (
        float(np.sum(-ts * np.exp(-r0 * ts))) - 0.5 * float(np.exp(-r0))
    )
    np.testing.assert_allclose(np.asarray(g_y0), expected_dy0, rtol=1e-5)
    assert np.isclose(float(g_r), expected_dr, rtol=1e-5)


def test_implicit_adjoint_steady_state_forward_and_reverse() -> None:
    def equilibrium(theta: Array) -> Array:
        prob = DifferentialProblem(
            lambda _t, y, p: -4.0 * (y - jnp.stack((p[0] ** 2, p[0] * p[1]))),
            jnp.asarray([0.0, 0.0], dtype=jnp.float64),
            t0=0.0,
            t1=40.0,
            args=theta,
        )
        sol = solve_differential(
            prob,
            save_times=jnp.asarray([40.0]),
            solver=Tsit5(),
            adjoint=ImplicitAdjoint(),
            event=SteadyStateCondition(rtol=1e-10, atol=1e-12),
            rtol=1e-9,
            atol=1e-11,
            max_steps=None,
        )
        return sol.terminal_state

    theta0 = jnp.asarray([1.5, -2.0], dtype=jnp.float64)
    eq_val, jvp_out = jax.jvp(
        equilibrium, (theta0,), (jnp.asarray([1.0, 0.5], dtype=jnp.float64),)
    )
    np.testing.assert_allclose(np.asarray(eq_val), np.asarray([2.25, -3.0]), atol=1e-7)
    # J = [[2 p0, 0], [p1, p0]] => J @ [1, 0.5] = [3.0, -2.0 + 0.75] = [3.0, -1.25]
    np.testing.assert_allclose(np.asarray(jvp_out), np.asarray([3.0, -1.25]), atol=1e-6)

    grad_sum = jax.grad(lambda th: jnp.sum(equilibrium(th)))(theta0)
    # d(p0^2 + p0*p1)/dp = [2 p0 + p1, p0] = [1.0, 1.5]
    np.testing.assert_allclose(np.asarray(grad_sum), np.asarray([1.0, 1.5]), atol=1e-6)


# ---------------------------------------------------------------------------
# 9. Live IterationPlan (step, attempt, output, device_stop) & public helpers
# ---------------------------------------------------------------------------


def test_live_iteration_plan_step_attempt_and_device_stop() -> None:
    prob = DifferentialProblem(
        lambda _t, y, _a: -0.5 * y,
        jnp.asarray([1.0], dtype=jnp.float64),
        t0=0.0,
        t1=5.0,
    )
    stop_rule = CallableIterationStopRule(
        lambda _initial: jnp.asarray(0, dtype=jnp.int32),
        lambda count, record: (
            count + jnp.int32(1),
            record.coordinates.accepted >= jnp.int32(5),
        ),
        "stop-at-5-steps",
    )
    plan = IterationPlan(
        granularity="step",
        observers=(IterationCountObserver(), IterationTraceObserver(16)),
        stop_rule=stop_rule,
    )
    sol = solve_differential(
        prob,
        save_times=jnp.asarray([0.0, 5.0]),
        solver=Euler(),
        dt0=0.1,
        iteration=plan,
    )
    assert int(sol.backend_result) == int(TemporalStatus.ITERATION_STOPPED)
    assert not bool(sol.backend_successful)
    assert sol.iteration_evidence is not None
    assert bool(sol.iteration_evidence.stop_requested)
    counts = sol.iteration_evidence.observer_outputs[0]
    assert int(counts.committed) == 5
    assert isinstance(
        sol.iteration_evidence.terminal.metrics, DifferentialIterationMetrics
    )
    assert np.isclose(float(sol.terminal_time), 0.5, atol=1e-12)

    # Attempt granularity on adaptive solver
    attempt_plan = IterationPlan(
        granularity="attempt",
        observers=(IterationCountObserver(),),
    )
    sol_att = solve_differential(
        prob,
        save_times=jnp.asarray([0.0, 5.0]),
        solver=Tsit5(),
        iteration=attempt_plan,
    )
    assert bool(sol_att.backend_successful)
    assert sol_att.iteration_evidence is not None
    att_counts = sol_att.iteration_evidence.observer_outputs[0]
    assert int(att_counts.attempted) == int(sol_att.stats["num_steps"])
    assert int(att_counts.committed) == int(sol_att.stats["num_accepted_steps"])


def test_temporal_method_capability_and_differentiation_helpers() -> None:
    caps = temporal_method_capabilities(Tsit5())
    assert caps.method_id == "temporal:native:Tsit5"
    assert caps.order == 5

    diff_ev = temporal_differentiation_evidence(
        OnlineBinomialAdjoint(checkpoints=8),
        adaptive=True,
        has_event=True,
        event_aware=True,
        stochastic=False,
        maximum_steps=100,
    )
    assert diff_ev.checkpointing == "online-binomial"
    assert diff_ev.checkpoint_count == 8
    assert diff_ev.event_semantics == "implicit-event-replay"
    assert eqx.filter_jit(
        lambda x: (
            solve_differential(
                DifferentialProblem(lambda _t, y, _a: -y, x, t0=0.0, t1=0.5),
                save_times=jnp.asarray([0.5]),
            ).terminal_state
        )
    )(jnp.asarray([1.0])).shape == (1,)


def test_endpoint_time_gradients_across_adjoints() -> None:
    # y' = -0.5 * y, y(t0) = 2.0 => y(t1) = 2 * exp(-0.5 * (t1 - t0))
    t0_v = jnp.asarray(0.2, dtype=jnp.float64)
    t1_v = jnp.asarray(1.5, dtype=jnp.float64)
    expected_dt1 = -1.0 * np.exp(-0.5 * 1.3)
    expected_dt0 = +1.0 * np.exp(-0.5 * 1.3)

    for label, adj in (
        ("online-binomial", OnlineBinomialAdjoint(checkpoints=4)),
        ("frozen-replay", FrozenScheduleReplayAdjoint()),
        ("backsolve", BacksolveAdjoint()),
    ):

        def _loss(ts0: Array, ts1: Array, _adj: Any = adj) -> Array:
            prob = DifferentialProblem(
                lambda _t, y, _a: -0.5 * y,
                jnp.asarray([2.0], dtype=jnp.float64),
                t0=ts0,
                t1=ts1,
            )
            sol = solve_differential(
                prob,
                save_times=jnp.asarray([ts0, ts1]),
                solver=Tsit5(),
                rtol=1e-9,
                atol=1e-11,
                adjoint=_adj,
            )
            return jnp.sum(sol.states[-1]) + 0.25 * sol.times[0]

        gt0, gt1 = jax.grad(_loss, argnums=(0, 1))(t0_v, t1_v)
        assert np.isclose(float(gt0), expected_dt0 + 0.25, atol=1e-5), label
        assert np.isclose(float(gt1), expected_dt1, atol=1e-5), label

    def _fwd_loss(ts0: Array, ts1: Array) -> Array:
        prob = DifferentialProblem(
            lambda _t, y, _a: -0.5 * y,
            jnp.asarray([2.0], dtype=jnp.float64),
            t0=ts0,
            t1=ts1,
        )
        sol = solve_differential(
            prob,
            save_times=jnp.asarray([ts1]),
            solver=Tsit5(),
            rtol=1e-9,
            atol=1e-11,
            adjoint=ForwardModeAdjoint(),
        )
        return jnp.sum(sol.terminal_state)

    _, jt0 = jax.jvp(_fwd_loss, (t0_v, t1_v), (jnp.asarray(1.0), jnp.asarray(0.0)))
    _, jt1 = jax.jvp(_fwd_loss, (t0_v, t1_v), (jnp.asarray(0.0), jnp.asarray(1.0)))
    assert np.isclose(float(jt0), expected_dt0, atol=1e-5)
    assert np.isclose(float(jt1), expected_dt1, atol=1e-5)


def test_frozen_replay_nonterminal_bouncing_ball_saltation_ad() -> None:
    g_val = 9.81

    def _bounce_height(h0: Array, e_rest: Array) -> Array:
        event = DifferentialEvent(
            DifferentialEventCondition(
                lambda _t, y, _a: y[0],
                direction=-1,
                terminal=False,
                reset=lambda _t, y, _a: jnp.stack([jnp.zeros_like(y[0]), -e_rest * y[1]]),
            ),
            maximum_events=4,
        )
        prob = DifferentialProblem(
            lambda _t, y, _a: jnp.stack([y[1], jnp.asarray(-g_val, dtype=y.dtype)]),
            jnp.stack([h0, jnp.asarray(0.0, dtype=h0.dtype)]),
            t0=0.0,
            t1=1.0,
        )
        sol = solve_differential(
            prob,
            save_times=jnp.asarray([1.0]),
            solver=Tsit5(),
            rtol=1e-9,
            atol=1e-11,
            event=event,
            adjoint=FrozenScheduleReplayAdjoint(),
        )
        return sol.terminal_state[0]

    h0_v = jnp.asarray(2.0, dtype=jnp.float64)
    e_v = jnp.asarray(0.8, dtype=jnp.float64)
    gh0, ge = jax.grad(_bounce_height, argnums=(0, 1))(h0_v, e_v)
    eps = jnp.asarray(1e-6, dtype=jnp.float64)
    fd_h0 = (
        float(_bounce_height(h0_v + eps, e_v)) - float(_bounce_height(h0_v - eps, e_v))
    ) / (2.0 * float(eps))
    fd_e = (
        float(_bounce_height(h0_v, e_v + eps)) - float(_bounce_height(h0_v, e_v - eps))
    ) / (2.0 * float(eps))
    assert np.isclose(float(gh0), fd_h0, atol=1e-4)
    assert np.isclose(float(ge), fd_e, atol=1e-4)


@pytest.mark.strict_jax
def test_float32_nonautonomous_tsit5_and_precision_evidence() -> None:
    prob = DifferentialProblem(
        lambda t, y, _a: -y + jnp.cos(t),
        jnp.asarray([1.0], dtype=jnp.float32),
        t0=jnp.float32(0.0),
        t1=jnp.float32(1.0),
    )
    assert prob.t0.dtype == jnp.float32
    assert prob.t1.dtype == jnp.float32
    sol = solve_differential(
        prob,
        save_times=jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float32),
        solver=Tsit5(),
        dense=True,
    )
    assert sol.times.dtype == jnp.float32
    assert sol.states.dtype == jnp.float32
    assert sol.temporal_evidence is not None
    assert sol.temporal_evidence.precision_evidence is not None
    observed = dict(sol.temporal_evidence.precision_evidence.observed)
    assert observed["coefficient"] == "float32"
    assert observed["certification"] == "float32"
    # Analytical solution for y' + y = cos(t), y(0) = 1:
    # y(t) = 0.5 * (cos(t) + sin(t) + exp(-t))
    expected_t1 = 0.5 * (np.cos(1.0) + np.sin(1.0) + np.exp(-1.0))
    assert np.isclose(float(sol.terminal_state[0]), expected_t1, atol=1e-4)


def test_complex_wiener_diffusion_on_real_state_refused() -> None:
    y0_real = jnp.asarray([1.0, 2.0], dtype=jnp.float64)
    dense_cplx = WienerTerm(
        "dense_c",
        lambda _t, y, _a: (
            jnp.asarray(1j, dtype=jnp.complex128) * jnp.ones(y.shape + (1,))
        ),
        (1,),
        representation="dense",
    )
    diag_cplx = WienerTerm(
        "diag_c",
        lambda _t, y, _a: jnp.asarray(1j, dtype=jnp.complex128) * jnp.ones_like(y),
        (2,),
        representation="diagonal",
    )
    op_cplx = WienerTerm(
        "op_c",
        lambda _t, _y, _a: phx.linalg.DenseLinearOperator(
            jnp.asarray([[1j], [1j]], dtype=jnp.complex128),
            source=phx.linalg.ArraySpace((1,), dtype=jnp.complex128),
            target=phx.linalg.ArraySpace((2,), dtype=jnp.complex128),
        ),
        (1,),
        representation="operator",
    )
    for term in (dense_cplx, diag_cplx, op_cplx):
        with pytest.raises(TypeError, match="complex diffusion"):
            DifferentialProblem(
                lambda _t, y, _a: jnp.zeros_like(y),
                y0_real,
                t0=0.0,
                t1=0.5,
                wiener_terms=(term,),
            )


def test_event_capacity_exceeded_does_not_commit_past_unapplied_event() -> None:
    g = 9.81
    h0 = 2.0
    restitution = 0.8
    t1_exact = np.sqrt(2.0 * h0 / g)
    t2_exact = t1_exact + 2.0 * restitution * t1_exact

    event = DifferentialEvent(
        DifferentialEventCondition(
            lambda _t, y, _a: y[0],
            direction=-1,
            terminal=False,
            reset=lambda _t, y, _a: jnp.asarray([0.0, -restitution * y[1]]),
        ),
        maximum_events=1,
    )
    prob = DifferentialProblem(
        lambda _t, y, _a: jnp.asarray([y[1], -g]),
        jnp.asarray([h0, 0.0], dtype=jnp.float64),
        t0=0.0,
        t1=3.0,
    )
    save_ts = jnp.linspace(0.0, 3.0, 31)
    sol = solve_differential(
        prob,
        save_times=save_ts,
        solver=Tsit5(),
        stepsize_controller=PIDController(rtol=1e-8, atol=1e-10, dtmax=0.2),
        event=event,
    )
    assert int(sol.backend_result) == int(TemporalStatus.EVENT_CAPACITY_EXCEEDED)
    assert not bool(sol.backend_successful)
    # Terminal time must not advance past the unapplied 2nd bounce event.
    assert float(sol.terminal_time) < t2_exact
    # Saves strictly after terminal_time must remain unwritten (NaN).
    after_mask = np.asarray(save_ts) > float(sol.terminal_time) + 1e-12
    assert np.all(np.isnan(np.asarray(sol.states)[after_mask]))


def test_zero_segment_dense_interpolation_on_immediate_stop() -> None:
    y0 = jnp.asarray([3.5, -1.25], dtype=jnp.float64)
    prob = DifferentialProblem(lambda _t, y, _a: -100.0 * y, y0, t0=1.5, t1=2.5)
    sol = solve_differential(
        prob,
        save_times=jnp.asarray([1.5]),
        solver=Tsit5(),
        stepsize_controller=PIDController(
            rtol=1e-12, atol=1e-14, dtmin=0.5, force_dtmin=False
        ),
        dt0=0.5,
        dense=True,
    )
    assert int(sol.backend_result) == int(TemporalStatus.DT_MIN_REACHED)
    assert sol.interpolation is not None
    assert int(sol.interpolation.num_segments) == 0
    np.testing.assert_allclose(np.asarray(sol.evaluate(jnp.asarray(1.5))), np.asarray(y0))
    np.testing.assert_allclose(
        np.asarray(sol.interpolation.derivative(jnp.asarray(1.5))),
        np.zeros_like(np.asarray(y0)),
    )


def test_many_saves_grad_hvp_checkpoint_dtype_and_compiler_admission() -> None:
    save_ts_1k = jnp.linspace(0.0, 1.0, 1000)
    k0 = jnp.asarray(0.5, dtype=jnp.float64)
    expected_1k = float(
        np.sum(-np.linspace(0.0, 1.0, 1000) * np.exp(-0.5 * np.linspace(0.0, 1.0, 1000)))
    )

    for adj in (OnlineBinomialAdjoint(), FrozenScheduleReplayAdjoint()):

        def _loss_1k(k: Array, _adj: Any = adj) -> Array:
            prob = DifferentialProblem(
                lambda _t, y, a: -a * y,
                jnp.asarray([1.0], dtype=jnp.float64),
                t0=0.0,
                t1=1.0,
                args=k,
            )
            return jnp.sum(
                solve_differential(
                    prob, save_times=save_ts_1k, solver=Tsit5(), adjoint=_adj
                ).states
            )

        g_1k = jax.jit(jax.grad(_loss_1k))(k0)
        assert np.isclose(float(g_1k), expected_1k, rtol=1e-4)

    # OnlineBinomialAdjoint HVP & Hessian (args=k AND closed-over k) + checkpoint_dtype="float32".
    save_ts_21 = jnp.linspace(0.0, 1.0, 21)
    ts_np = np.linspace(0.0, 1.0, 21)
    exact_g = float(np.sum(-2.0 * ts_np * np.exp(-2.0 * 0.7 * ts_np)))
    exact_h = float(np.sum(4.0 * (ts_np**2) * np.exp(-2.0 * 0.7 * ts_np)))
    k_h = jnp.asarray(0.7, dtype=jnp.float64)

    def _loss_args(k: Array) -> Array:
        prob = DifferentialProblem(
            lambda _t, y, a: -a * y,
            jnp.asarray([1.0], dtype=jnp.float64),
            t0=0.0,
            t1=1.0,
            args=k,
        )
        return jnp.sum(
            solve_differential(
                prob,
                save_times=save_ts_21,
                solver=Tsit5(),
                rtol=1e-9,
                atol=1e-11,
                adjoint=OnlineBinomialAdjoint(checkpoints=4),
            ).states
            ** 2
        )

    def _loss_closed(k: Array) -> Array:
        prob = DifferentialProblem(
            lambda _t, y, _a: -k * y,
            jnp.asarray([1.0], dtype=jnp.float64),
            t0=0.0,
            t1=1.0,
        )
        return jnp.sum(
            solve_differential(
                prob,
                save_times=save_ts_21,
                solver=Tsit5(),
                rtol=1e-9,
                atol=1e-11,
                adjoint=OnlineBinomialAdjoint(checkpoints=4),
            ).states
            ** 2
        )

    for fn in (_loss_args, _loss_closed):
        g_v, h_v = jax.jvp(jax.grad(fn), (k_h,), (jnp.asarray(1.0, dtype=jnp.float64),))
        assert np.isclose(float(g_v), exact_g, rtol=1e-5)
        assert np.isclose(float(h_v), exact_h, rtol=1e-5)
        assert np.isclose(float(jax.hessian(fn)(k_h)), exact_h, rtol=1e-5)

    def _loss_ckpt32(k: Array) -> Array:
        prob = DifferentialProblem(
            lambda _t, y, a: -a * y,
            jnp.asarray([1.0], dtype=jnp.float64),
            t0=0.0,
            t1=1.0,
            args=k,
        )
        return jnp.sum(
            solve_differential(
                prob,
                save_times=save_ts_21,
                solver=Tsit5(),
                rtol=1e-9,
                atol=1e-11,
                adjoint=OnlineBinomialAdjoint(checkpoints=4),
                precision=TemporalPrecisionPolicy(checkpoint_dtype="float32"),
            ).states
            ** 2
        )

    g_ckpt32 = jax.grad(_loss_ckpt32)(k_h)
    assert np.isclose(float(g_ckpt32), exact_g, rtol=1e-4)

    # Compiler admission (execution_metadata_payload) for primal & differentiated solve_differential.
    for adj, is_fwd in (
        (OnlineBinomialAdjoint(checkpoints=4), False),
        (FrozenScheduleReplayAdjoint(), False),
        (BacksolveAdjoint(), False),
        (ForwardModeAdjoint(), True),
    ):

        def _admit_fn(k: Array, _adj: Any = adj) -> Array:
            prob = DifferentialProblem(
                lambda _t, y, a: -a * y,
                jnp.asarray([1.0], dtype=jnp.float64),
                t0=0.0,
                t1=1.0,
                args=k,
            )
            return jnp.sum(
                solve_differential(
                    prob, save_times=save_ts_21, solver=Tsit5(), adjoint=_adj
                ).states
            )

        p1 = execution_metadata_payload(jax.make_jaxpr(_admit_fn)(k0))
        assert p1["kind"] == "compiler-program"
        assert p1 == execution_metadata_payload(jax.make_jaxpr(_admit_fn)(k0))
        diff_fn: Any = (
            (lambda k, _f=_admit_fn: jax.jvp(_f, (k,), (jnp.ones_like(k),))[1])
            if is_fwd
            else jax.grad(_admit_fn)
        )
        dp1 = execution_metadata_payload(jax.make_jaxpr(diff_fn)(k0))
        assert dp1["kind"] == "compiler-program"
        assert dp1 == execution_metadata_payload(jax.make_jaxpr(diff_fn)(k0))
