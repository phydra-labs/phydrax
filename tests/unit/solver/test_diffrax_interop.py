#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Tests for zero-import isolation and optional phydrax[diffrax] DiffraxMethod adapter."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import phydrax as phx
from phydrax.solver import (
    ComplexStatePolicy,
    DifferentialEvent,
    DifferentialEventCondition,
    DifferentialProblem,
    DiffraxMethod,
    solve_differential,
    solve_differential_ensemble,
    temporal_method_capabilities,
    TemporalStatus,
    WienerTerm,
)
from phydrax.solver._diffrax_interop import _require_diffrax


def test_native_solve_never_imports_diffrax_lineax_or_optimistix() -> None:
    root = Path(__file__).resolve().parents[3]
    script = textwrap.dedent("""
        import sys
        import jax.numpy as jnp
        import jax.random as jr
        import phydrax as phx
        from phydrax.solver import (
            DifferentialEvent,
            DifferentialEventCondition,
            DifferentialProblem,
            Kvaerno5,
            RKMK,
            ShARK,
            SplitDifferentialProblem,
            SSPRK33,
            Tsit5,
            WienerTerm,
            solve_differential,
        )

        # 1. Explicit ODE
        ode = DifferentialProblem(lambda _t, y, _a: -y, jnp.asarray([1.0]), t0=0.0, t1=1.0)
        sol_ode = solve_differential(ode, save_times=jnp.asarray([0.0, 1.0]), solver=Tsit5(), dense=True)
        assert bool(sol_ode.backend_successful)

        # 2. Stiff ODE
        sol_stiff = solve_differential(ode, save_times=jnp.asarray([1.0]), solver=Kvaerno5())
        assert bool(sol_stiff.backend_successful)

        # 3. Split IMEX
        split = SplitDifferentialProblem(
            lambda _t, y, _a: -0.2 * y,
            lambda _t, y, _a: -10.0 * y,
            jnp.asarray([1.0]),
            t0=0.0,
            t1=0.5,
        )
        sol_split = solve_differential(split, save_times=jnp.asarray([0.5]))
        assert bool(sol_split.backend_successful)

        # 4. SSPRK & Geometric
        sol_ssp = solve_differential(ode, save_times=jnp.asarray([1.0]), solver=SSPRK33(), dt0=0.1)
        assert bool(sol_ssp.backend_successful)
        geom = phx.metrix.SpecialOrthogonalStateGeometry(2)
        gen = jnp.asarray([[0.0, -1.0], [1.0, 0.0]])
        g_prob = DifferentialProblem(
            lambda _t, r, _a: r @ gen, jnp.eye(2), t0=0.0, t1=0.5, state_geometry=geom
        )
        sol_g = solve_differential(g_prob, save_times=jnp.asarray([0.5]), solver=RKMK(geom), dt0=0.1)
        assert bool(sol_g.backend_successful)

        # 5. SDE + Event
        sde = DifferentialProblem(
            lambda _t, y, _a: -y,
            jnp.asarray([1.0]),
            t0=0.0,
            t1=0.5,
            wiener_terms=(WienerTerm("w", lambda _t, _y, _a: jnp.asarray([[0.2]]), (1,), structure="additive"),),
        )
        real = phx.stochastic.WienerRealization(
            jr.key(0), (1,), support=(0.0, 0.5), levy_area="space_time", tolerance=1e-2
        )
        sol_sde = solve_differential(sde, save_times=jnp.asarray([0.5]), realization=real, solver=ShARK(), dt0=0.05)
        assert bool(sol_sde.backend_successful)

        ev = DifferentialEvent(DifferentialEventCondition(lambda _t, y, _a: y[0] - 0.6, direction=-1, terminal=True))
        sol_ev = solve_differential(ode, save_times=jnp.asarray([0.0, 1.0]), event=ev)
        assert bool(sol_ev.event_terminated)

        loaded = [mod for mod in ("diffrax", "lineax", "optimistix") if mod in sys.modules]
        assert loaded == [], f"Unexpected optional backends imported: {loaded}"
    """)
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_missing_diffrax_extra_raises_clean_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name: str, package: str | None = None) -> object:
        if name == "diffrax":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(ImportError, match=r"phydrax\[diffrax\]"):
        _require_diffrax()
    with pytest.raises(ImportError, match=r"phydrax\[diffrax\]"):
        DiffraxMethod(object())


def test_diffrax_method_ode_stiff_sde_complex_and_events() -> None:
    dfx = pytest.importorskip("diffrax")

    # 1. Explicit ODE + dense + capabilities
    ode_prob = DifferentialProblem(
        lambda _t, y, _a: -0.7 * y,
        jnp.asarray([2.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
    )
    method_tsit5 = DiffraxMethod(dfx.Tsit5())
    caps = temporal_method_capabilities(method_tsit5)
    assert caps.method_id == "temporal:diffrax:Tsit5"
    assert caps.order == 5

    sol_tsit5 = solve_differential(
        ode_prob,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        solver=method_tsit5,
        rtol=1e-7,
        atol=1e-9,
        dense=True,
    )
    assert bool(sol_tsit5.backend_successful)
    assert int(sol_tsit5.backend_result) == int(TemporalStatus.SUCCESS)
    assert sol_tsit5.temporal_evidence is not None
    assert sol_tsit5.temporal_evidence.backend_id == "backend:diffrax"
    np.testing.assert_allclose(
        np.asarray(sol_tsit5.terminal_state),
        np.asarray([2.0 * np.exp(-0.7)]),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        np.asarray(sol_tsit5.evaluate(jnp.asarray([0.25]))),
        np.asarray([[2.0 * np.exp(-0.7 * 0.25)]]),
        atol=1e-5,
    )

    # 2. Stiff ODE via DiffraxMethod(dfx.Kvaerno5())
    stiff_prob = DifferentialProblem(
        lambda _t, y, _a: jnp.asarray([-50.0 * y[0], -0.5 * y[1]]),
        jnp.asarray([1.0, 2.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
    )
    sol_stiff = solve_differential(
        stiff_prob,
        save_times=jnp.asarray([1.0]),
        solver=DiffraxMethod(dfx.Kvaerno5()),
        rtol=1e-6,
        atol=1e-8,
    )
    assert bool(sol_stiff.backend_successful)
    np.testing.assert_allclose(
        np.asarray(sol_stiff.terminal_state),
        np.asarray([np.exp(-50.0), 2.0 * np.exp(-0.5)]),
        atol=1e-5,
    )

    # 3. Additive SDE via DiffraxMethod(dfx.ShARK()) with space_time Lévy area + ensemble
    sde_prob = DifferentialProblem(
        lambda _t, y, _a: -0.5 * y,
        jnp.asarray([1.0], dtype=jnp.float64),
        t0=0.0,
        t1=1.0,
        wiener_terms=(
            WienerTerm(
                "w",
                lambda _t, _y, _a: jnp.asarray([[0.2]], dtype=jnp.float64),
                (1,),
                structure="additive",
            ),
        ),
    )
    real = phx.stochastic.WienerRealization.antithetic(
        jr.key(5),
        (1,),
        support=(0.0, 1.0),
        num_pairs=3,
        tolerance=1e-3,
        levy_area="space_time",
    )
    ens_shark = solve_differential_ensemble(
        sde_prob,
        save_times=jnp.asarray([0.0, 0.5, 1.0]),
        realization=real,
        solver=DiffraxMethod(dfx.ShARK()),
        dt0=0.05,
        dense=True,
    )
    assert ens_shark.sample_shape == (6,)
    assert jnp.all(ens_shark.backend_successful)
    pair_mean = 0.5 * (ens_shark.states[0::2, -1, 0] + ens_shark.states[1::2, -1, 0])
    np.testing.assert_allclose(
        np.asarray(pair_mean), np.full((3,), np.exp(-0.5)), atol=1e-4
    )

    # 4. Complex state packing through DiffraxMethod
    cplx_prob = DifferentialProblem(
        lambda _t, y, _a: -1j * y,
        jnp.asarray([1.0 + 0.0j], dtype=jnp.complex128),
        t0=0.0,
        t1=1.0,
    )
    sol_cplx = solve_differential(
        cplx_prob,
        save_times=jnp.asarray([0.0, 1.0]),
        solver=DiffraxMethod(dfx.Tsit5()),
        rtol=1e-7,
        atol=1e-9,
    )
    assert sol_cplx.states.dtype == jnp.complex128
    assert sol_cplx.temporal_evidence is not None
    assert sol_cplx.temporal_evidence.state_coordinates is not None
    np.testing.assert_allclose(
        np.asarray(sol_cplx.terminal_state), np.asarray([np.exp(-1j)]), atol=1e-6
    )

    with pytest.raises(ValueError, match="rejected"):
        solve_differential(
            cplx_prob,
            save_times=jnp.asarray([1.0]),
            solver=DiffraxMethod(dfx.Tsit5()),
            complex_state_policy=ComplexStatePolicy("reject"),
        )

    # 5. Terminal event bridging succeeds; non-terminal reset is refused
    term_ev = DifferentialEvent(
        DifferentialEventCondition(
            lambda _t, y, _a: y[0] - 1.0, direction=-1, terminal=True
        )
    )
    sol_ev = solve_differential(
        ode_prob,
        save_times=jnp.asarray([0.0, 1.0]),
        solver=DiffraxMethod(dfx.Tsit5()),
        event=term_ev,
        rtol=1e-8,
        atol=1e-10,
    )
    assert bool(sol_ev.event_terminated)
    assert int(sol_ev.backend_result) == int(TemporalStatus.EVENT_OCCURRED)
    assert np.isclose(float(sol_ev.terminal_time), np.log(2.0) / 0.7, rtol=1e-5)

    nonterm_ev = DifferentialEvent(
        DifferentialEventCondition(
            lambda _t, y, _a: y[0] - 1.0,
            direction=-1,
            terminal=False,
            reset=lambda _t, y, _a: 2.0 * y,
        ),
        maximum_events=4,
    )
    with pytest.raises(ValueError, match="native Phydrax temporal solver"):
        solve_differential(
            ode_prob,
            save_times=jnp.asarray([0.0, 1.0]),
            solver=DiffraxMethod(dfx.Tsit5()),
            event=nonterm_ev,
        )


@pytest.mark.parametrize("levy", ["brownian", "space_time", "space_time_time"])
def test_diffrax_uses_supplied_wiener_path(levy: phx.stochastic.LevyAreaKind) -> None:
    dfx = pytest.importorskip("diffrax")
    realization = phx.stochastic.WienerRealization.antithetic(
        jr.key(17), (1,), support=(0.0, 1.0), num_pairs=1, levy_area=levy
    )
    problem = DifferentialProblem(
        lambda _t, y, _args: jnp.zeros_like(y),
        jnp.zeros(1, dtype=jnp.float64),
        t0=0.25,
        t1=0.75,
        wiener_terms=(
            WienerTerm(
                "w", lambda _t, _y, _args: jnp.ones((1, 1)), (1,), structure="additive"
            ),
        ),
    )
    sol = solve_differential_ensemble(
        problem,
        save_times=jnp.array([0.75]),
        solver=DiffraxMethod(dfx.Euler() if levy == "brownian" else dfx.ShARK()),
        realization=realization,
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.25,
    )
    tree = realization.brownian_tree(realization.path_keys[0])
    expected = tree.evaluate_increment(0.25, 0.75)
    np.testing.assert_allclose(
        sol.terminal_state, jnp.stack((expected, -expected)), atol=1e-12
    )


@pytest.mark.parametrize(
    "controller",
    [
        phx.solver.ConstantStepSize(step_ts=(0.25,)),
        phx.solver.StepTo([0.0, 1.0], jump_ts=(0.25,)),
    ],
    ids=["fixed-breakpoint", "scheduled-jump"],
)
def test_diffrax_refuses_unrepresentable_fixed_breakpoints(
    controller: phx.solver.AbstractDifferentialStepController,
) -> None:
    dfx = pytest.importorskip("diffrax")
    problem = DifferentialProblem(
        lambda t, y, _: jnp.ones_like(y) * (t < 0.25), jnp.zeros(1), t0=0.0, t1=1.0
    )
    with pytest.raises(ValueError, match="cannot honor"):
        solve_differential(
            problem,
            save_times=jnp.asarray([1.0]),
            solver=DiffraxMethod(dfx.Euler()),
            dt0=1.0,
            stepsize_controller=controller,
        )
