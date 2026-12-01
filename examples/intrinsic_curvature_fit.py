#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Recover signed curvature from distances at fixed chart coordinates."""

from math import atan, isclose, sqrt

import jax.numpy as jnp
from jax import Array

from phydrax.metrix import StereographicSpaceForm
from phydrax.nonlinear import (
    Bisection,
    NonlinearStatus,
    NonlinearTermination,
    scalar_root,
    ScalarRootProblem,
    ScalarRootResult,
)
from phydrax.transport import IntrinsicSquaredDistanceCost


def run() -> ScalarRootResult:
    """Recover curvature from an independent observation at unit radius."""
    expected_curvature = 0.75
    root_curvature = sqrt(expected_curvature)
    observed = jnp.asarray((2 * atan(root_curvature / 2) / root_curvature) ** 2)
    origin = jnp.zeros((1, 2), dtype=observed.dtype)
    point = jnp.asarray([[1.0, 0.0]], dtype=observed.dtype)

    def residual(curvature: Array, observed_squared_distance: Array) -> Array:
        geometry = StereographicSpaceForm(2, curvature=curvature)
        matrix = IntrinsicSquaredDistanceCost(geometry).matrix(origin, point)
        return matrix[0, 0] - observed_squared_distance

    # The bracket starts on the hyperbolic side and its midpoint is flat.
    # All trial curvatures admit the same fixed pair of chart points.
    problem = ScalarRootProblem(residual, bracket=(-1.25, 1.25))
    result = scalar_root(
        problem,
        method=Bisection(),
        args=observed,
        termination=NonlinearTermination(
            absolute_residual=max(1e-10, 8 * float(jnp.finfo(observed.dtype).eps)),
            relative_residual=0.0,
            maximum_steps=40,
        ),
    )
    if not bool(result.successful & result.bracket_valid):
        status = NonlinearStatus(int(result.status))
        raise RuntimeError(f"Curvature fit failed: {status.name}.")
    if not isclose(float(result.root), expected_curvature, rel_tol=0.0, abs_tol=1e-5):
        raise RuntimeError("Curvature fit did not recover the independent model.")
    return result


if __name__ == "__main__":
    fit = run()
    print(
        f"Recovered curvature: {float(fit.root):.8f} (expected 0.75000000); "
        f"residual: {float(fit.value):.3e}"
    )
