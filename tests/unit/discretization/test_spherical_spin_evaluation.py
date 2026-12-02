from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _complex_space(bandlimit: int, spin: int) -> Any:
    return phx.discretization.SphericalSpectralPlan(
        bandlimit,
        spin=spin,
        reality=False,
        execution="recursive" if abs(spin) <= 6 else "precomputed",
        precision=phx.discretization.SpectralPrecisionPolicy(jnp.complex128),
    ).prepare()


def _modal(space: Any) -> Any:
    center = space.layout.bandlimit - 1
    coefficients = jnp.zeros(space.coefficient_shape, dtype=jnp.complex128)
    for degree in range(abs(space.layout.spin), space.layout.bandlimit):
        coefficients = coefficients.at[degree, center + min(1, degree)].set(
            0.2 * (degree + 1) - 0.1j
        )
        coefficients = coefficients.at[degree, center - min(1, degree)].set(
            -0.07 + 0.03j * degree
        )
    return coefficients


@pytest.mark.parametrize("spin", [-2, -1, 1, 2])
def test_spin_point_evaluation_matches_grid_reconstruction(spin: int) -> None:
    space = _complex_space(5, spin)
    coefficients = _modal(space)
    theta, phi = jnp.meshgrid(
        space.transform.theta,
        space.transform.phi,
        indexing="ij",
    )
    actual = eqx.filter_jit(space.evaluate_angles)(coefficients, theta, phi)
    expected = space.reconstruct(coefficients)
    np.testing.assert_allclose(actual, expected, rtol=4e-11, atol=4e-12)


def test_spin_frame_rotation_and_framed_pole_are_explicit() -> None:
    spin = 2
    space = _complex_space(4, spin)
    coefficients = _modal(space)
    theta, phi, angle = 0.8, -0.4, 0.3
    baseline = space.evaluate_angles(coefficients, theta, phi)
    rotated = space.evaluate_angles(
        coefficients,
        theta,
        phi,
        frame_angle=angle,
    )
    np.testing.assert_allclose(
        rotated,
        baseline * jnp.exp(-1j * spin * angle),
        rtol=3e-12,
        atol=3e-13,
    )

    north = jnp.asarray([0.0, 0.0, 1.0])
    east = jnp.asarray([0.0, 1.0, 0.0])
    local_north = jnp.asarray([-1.0, 0.0, 0.0])
    framed = space.evaluate(
        coefficients,
        north,
        tangent_frame=(east, local_north),
    )
    angular = space.evaluate_angles(coefficients, 0.0, 0.0)
    np.testing.assert_allclose(framed, angular, rtol=3e-12, atol=3e-13)
    _, tangent = jax.jvp(
        lambda polar: space.evaluate_angles(coefficients, polar, phi).real,
        (jnp.asarray(theta),),
        (jnp.asarray(1.0),),
    )
    assert jnp.isfinite(tangent)
    with pytest.raises(Exception, match="requires an explicit tangent_frame"):
        space.evaluate(coefficients, north)


@pytest.mark.parametrize("spin", [1, 8])
def test_spin_polar_angle_jvp_preserves_endpoint_derivatives(spin: int) -> None:
    space = _complex_space(spin + 2, spin)
    center = space.layout.bandlimit - 1
    modes = jnp.zeros((*space.coefficient_shape, 2), dtype=jnp.complex128)
    modes = modes.at[spin, center - spin + 1, 0].set(1 - 0.5j)
    modes = modes.at[spin, center + spin - 1, 1].set(-0.5 + 1j)
    polar = jnp.asarray([0.0, np.pi])
    phi = jnp.asarray([0.12, -0.35])

    evaluate = jax.jit(lambda angles: space.evaluate_angles(modes, angles, phi))
    _, tangent = jax.jvp(evaluate, (polar,), (jnp.ones_like(polar),))
    step = jnp.asarray([1e-6, -1e-6])
    numerical = (evaluate(polar + step) - evaluate(polar)) / step[:, None]
    np.testing.assert_allclose(tangent, numerical, atol=4e-6, rtol=4e-6)
    assert abs(tangent[0, 0]) > 0.1
    assert abs(tangent[1, 1]) > 0.1
