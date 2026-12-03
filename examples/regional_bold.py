#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Run delayed regional oscillators with persistent Balloon–Windkessel state."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

import phydrax as phx
from phydrax.applications import neuroscience as ns


def main() -> None:
    connectivity = ns.RegionalConnectivity(
        ("stimulated", "downstream"),
        np.asarray([[0.0, 0.2], [1.0, 0.0]], dtype=np.float64),
        np.asarray([[0.0, 0.137], [0.211, 0.0]], dtype=np.float64),
    )

    def history(time_s: jax.Array, args: Any) -> jax.Array:
        del time_s, args
        return jnp.zeros((2, 2), dtype=jnp.float64)

    def drive(time_s: jax.Array, neural: jax.Array, args: Any) -> jax.Array:
        del args
        pulse = 0.3 * jnp.exp(-jnp.square((time_s - 0.5) / 0.2))
        return jnp.zeros_like(neural).at[0, 0].set(pulse)

    problem = ns.regional_bold_problem(
        connectivity,
        ns.Hopf(
            a_per_s=-0.4,
            frequency_hz=jnp.asarray([0.08, 0.11], dtype=jnp.float64),
            coupling_per_s=0.6,
        ),
        history,
        ns.BalloonWindkessel(),
        ns.NeuralBOLDDrive(
            jnp.asarray([1.0, 0.0], dtype=jnp.float64),
            jnp.asarray([0.0, 0.0], dtype=jnp.float64),
            gain=0.5,
        ),
        t0=0.0,
        t1=8.0,
        drive=drive,
    )
    solution = ns.solve_regional(
        problem,
        save_times=jnp.linspace(0.0, 8.0, 65, dtype=jnp.float64),
        solver=phx.solver.Heun(),
        stepsize_controller=phx.solver.ConstantStepSize(),
        dt0=0.025,
    )
    if solution.bold is None:
        raise RuntimeError("Joint regional/BOLD problem did not return BOLD samples.")
    if not bool(jnp.all(solution.bold.sample_valid)):
        raise RuntimeError("Regional/BOLD solve produced invalid active samples.")
    print("peak fractional BOLD:", jnp.max(solution.bold.values, axis=0))
    print("final neural state:", solution.neural.values[-1])


if __name__ == "__main__":
    main()
