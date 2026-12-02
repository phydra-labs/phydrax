#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from scipy.special import sph_harm_y

from phydrax._model._structure import (
    model_from_structure_recipe,
    model_structure_recipe,
)
from phydrax._spectral._spherical import SphericalExecution
from phydrax._spectral._spherical_kernels import (
    price_mcewen_slices,
    risbo_wigner_d_full,
    SphericalSampling,
)
from phydrax.discretization import SphericalHarmonicPlan


def _real_bandlimited_coefficients(bandlimit: int) -> np.ndarray:
    """Exact Condon-Shortley coefficients for ``_real_bandlimited_field``."""
    center = bandlimit - 1
    coefficients = np.zeros((bandlimit, 2 * bandlimit - 1), dtype=np.complex128)
    # Re(Y_{l, m}) = 0.5 * (Y_{l, m} + (-1)^m * Y_{l, -m})
    coefficients[2, center + 1] += 0.5
    coefficients[2, center - 1] += -0.5
    coefficients[3, center - 2] += 0.15
    coefficients[3, center + 2] += 0.15
    coefficients[1, center] += -0.2
    return coefficients


def _scipy_synthesize(
    coefficients: np.ndarray,
    theta: np.ndarray,
    phi: np.ndarray,
    *,
    reality: bool = False,
) -> np.ndarray:
    bandlimit = coefficients.shape[0]
    center = bandlimit - 1
    theta_grid, phi_grid = np.meshgrid(theta, phi, indexing="ij")
    values = np.zeros(theta_grid.shape, dtype=np.complex128)
    for degree in range(bandlimit):
        for order in range(-degree, degree + 1):
            coeff = coefficients[degree, center + order]
            if coeff != 0.0:
                values += coeff * sph_harm_y(degree, order, theta_grid, phi_grid)
    return np.real(values) if reality else values


def _real_bandlimited_field(plan: SphericalHarmonicPlan) -> jax.Array:
    theta, phi = np.meshgrid(
        np.asarray(plan.theta, dtype=np.float64),
        np.asarray(plan.phi, dtype=np.float64),
        indexing="ij",
    )
    return jnp.asarray(
        np.real(sph_harm_y(2, 1, theta, phi))
        + 0.3 * np.real(sph_harm_y(3, -2, theta, phi))
        - 0.2 * np.real(sph_harm_y(1, 0, theta, phi))
    )


def test_spherical_transform_round_trip_matches_bandlimited_field() -> None:
    for sampling in ("mw", "mwss", "dh", "gl"):
        plan = SphericalHarmonicPlan(4, sampling=sampling)
        values = _real_bandlimited_field(plan)

        coefficients = plan.analysis(values)
        reconstructed = plan.synthesis(coefficients)
        sphere_measure = jnp.sum(plan.theta_quadrature_weights) * jnp.sum(
            plan.phi_quadrature_weights
        )

        assert values.shape == plan.sample_shape
        assert coefficients.shape == plan.coefficient_shape
        assert jnp.allclose(reconstructed, values, rtol=1e-11, atol=1e-11)
        assert jnp.allclose(sphere_measure, 4.0 * jnp.pi, rtol=1e-12, atol=1e-12)


def test_spherical_transform_adjoint_preserves_complex_pairing() -> None:
    plan = SphericalHarmonicPlan(5, spin=1, reality=False)
    degree = jnp.arange(plan.bandlimit)[:, None]
    order = jnp.arange(-(plan.bandlimit - 1), plan.bandlimit)[None, :]
    valid = (jnp.abs(order) <= degree) & (degree >= abs(plan.spin))
    coefficients = (
        jr.normal(jr.key(1), plan.coefficient_shape)
        + 1j * jr.normal(jr.key(2), plan.coefficient_shape)
    ) * valid

    actual = plan.analysis(plan.synthesis(coefficients))

    assert jnp.allclose(actual, coefficients, rtol=1e-11, atol=1e-11)


def test_spherical_transform_compilation_preserves_sampling_geometry() -> None:
    plan = SphericalHarmonicPlan(4, sampling="mw")
    first = _real_bandlimited_field(plan)
    values = jnp.stack(
        (
            jnp.stack((first, -0.5 * first), axis=-1),
            jnp.stack((0.25 * first, 2.0 * first), axis=-1),
        )
    )
    expected_first = _real_bandlimited_coefficients(4)
    expected_reconstruction = _scipy_synthesize(
        expected_first,
        np.asarray(plan.theta),
        np.asarray(plan.phi),
        reality=True,
    )

    actual = eqx.filter_jit(lambda transform, field: transform.analysis(field))(
        plan, values
    )
    reconstructed = eqx.filter_jit(
        lambda transform, coefficients: transform.synthesis(coefficients)
    )(plan, actual)
    gradient = jax.grad(lambda field: jnp.sum(jnp.abs(plan.analysis(field)) ** 2))(first)

    assert actual.shape == (2, *plan.coefficient_shape, 2)
    assert jnp.allclose(actual[0, ..., 0], expected_first, rtol=1e-12, atol=1e-12)
    assert jnp.allclose(reconstructed, values, rtol=1e-11, atol=1e-11)
    assert jnp.allclose(expected_reconstruction, first, rtol=1e-12, atol=1e-12)
    assert jnp.all(jnp.isfinite(gradient))
    with pytest.raises(ValueError, match="exceed the absolute spin"):
        SphericalHarmonicPlan(2, spin=2, reality=False)
    with pytest.raises(ValueError, match="spin-zero"):
        SphericalHarmonicPlan(4, spin=1, reality=True)
    with pytest.raises(ValueError, match="sampling"):
        # ty: ignore[invalid-argument-type]
        SphericalHarmonicPlan(4, sampling="healpix")
    with pytest.raises(ValueError, match="execution"):
        # ty: ignore[invalid-argument-type]
        SphericalHarmonicPlan(4, execution="dense")
    with pytest.raises(ValueError, match="max_precompute_bytes"):
        SphericalHarmonicPlan(4, max_precompute_bytes=1)


def test_spherical_transform_rejects_invalid_support() -> None:
    plan = SphericalHarmonicPlan(4)
    with pytest.raises(ValueError, match="Spherical analysis expects"):
        plan.analysis(jnp.ones((4, 8)))
    with pytest.raises(ValueError, match="Spherical synthesis expects"):
        plan.synthesis(jnp.ones((4, 8)))
    with pytest.raises(TypeError, match="requires real values"):
        plan.analysis(jnp.ones(plan.sample_shape, dtype="complex128"))


def test_spherical_transform_numeric_route_preserves_bandlimit() -> None:
    recursive = SphericalHarmonicPlan(4, execution="recursive")
    precomputed = SphericalHarmonicPlan(4, execution="precomputed")
    values = _real_bandlimited_field(recursive)

    expected = recursive.analysis(values)
    actual = precomputed.analysis(values)

    assert recursive.fingerprint == precomputed.fingerprint
    assert recursive.layout_id == precomputed.layout_id
    assert recursive.transform_id == precomputed.transform_id
    assert recursive.execution_id != precomputed.execution_id
    assert recursive.precompute_bytes > 0
    assert precomputed.precompute_bytes > 0
    assert jnp.allclose(actual, expected, rtol=1e-11, atol=1e-11)
    assert jnp.allclose(
        precomputed.synthesis(actual),
        recursive.synthesis(expected),
        rtol=1e-11,
        atol=1e-11,
    )


def test_spherical_transform_gradients_match_directional_and_adjoint_oracles() -> None:
    plan = SphericalHarmonicPlan(4, sampling="mwss", spin=1, reality=False)
    coefficients = jr.normal(jr.key(41), plan.coefficient_shape) + 1j * jr.normal(
        jr.key(42), plan.coefficient_shape
    )
    tangent = jr.normal(jr.key(43), plan.coefficient_shape) + 1j * jr.normal(
        jr.key(44), plan.coefficient_shape
    )
    gradient = jax.grad(lambda modal: jnp.sum(jnp.abs(plan.synthesis(modal)) ** 2))
    _, action = eqx.filter_jit(
        lambda modal, delta: jax.jvp(gradient, (modal,), (delta,))
    )(coefficients, tangent)
    np.testing.assert_allclose(action, gradient(tangent), atol=3e-10, rtol=3e-10)
    for execution in ("recursive", "precomputed"):
        for spin, reality in ((0, True), (1, False)):
            plan = SphericalHarmonicPlan(
                4, sampling="mwss", execution=execution, spin=spin, reality=reality
            )
            shape = (2, *plan.sample_shape, 2)
            values = jr.normal(jr.key(31), shape)
            direction = jr.normal(jr.key(32), shape)
            if not reality:
                values = values + 1j * jr.normal(jr.key(33), shape)
                direction = direction + 1j * jr.normal(jr.key(34), shape)
            coefficients = plan.analysis(values)
            coefficient_direction = plan.analysis(direction)

            for transform, primal, tangent in (
                (plan.analysis, values, direction),
                (plan.synthesis, coefficients, coefficient_direction),
            ):
                output, actual = eqx.filter_jit(
                    lambda value, delta: jax.jvp(transform, (value,), (delta,))
                )(primal, tangent)
                np.testing.assert_allclose(
                    actual, transform(tangent), atol=3e-11, rtol=3e-11
                )
                step = 1e-4
                difference = (
                    transform(primal + step * tangent)
                    - transform(primal - step * tangent)
                ) / (2 * step)
                np.testing.assert_allclose(actual, difference, atol=3e-9, rtol=3e-9)
                cotangent = jr.normal(jr.key(35), output.shape)
                if jnp.iscomplexobj(output):
                    cotangent = cotangent + 1j * jr.normal(jr.key(36), output.shape)
                pullback = jax.linear_transpose(transform, primal)
                # JAX complex cotangents use the real part of the bilinear pairing,
                # not a Hermitian pairing. This also exercises real/complex interfaces.
                np.testing.assert_allclose(
                    jnp.real(jnp.sum(actual * cotangent)),
                    jnp.real(jnp.sum(tangent * pullback(cotangent)[0])),
                    atol=3e-10,
                    rtol=3e-10,
                )


def test_recursive_numeric_preparation_derivatives_are_explicitly_rejected() -> None:
    plan = SphericalHarmonicPlan(4)
    values = _real_bandlimited_field(plan)
    # ty: ignore[missing-union-attribute]
    table = plan.transform.forward_tables.log_seeds

    def alter_table(replacement: Any) -> Any:
        changed = eqx.tree_at(
            lambda prepared: prepared.transform.forward_tables.log_seeds,
            plan,
            replacement,
        )
        return jnp.sum(jnp.abs(changed.analysis(values)) ** 2)

    with pytest.raises(ValueError, match="fixed preparation state"):
        jax.jvp(alter_table, (table,), (jnp.ones_like(table),))
    with pytest.raises(ValueError, match="fixed preparation state"):
        jax.grad(alter_table)(table)


def test_spherical_artifact_refuses_incompatible_recurrence_tables() -> None:
    recipe = model_structure_recipe(SphericalHarmonicPlan(3))
    forward = recipe["fields"]["transform"]["fields"]["forward_tables"]
    forward["items"].append(forward["items"][0])
    with pytest.raises(ValueError, match="named-tuple fields are invalid"):
        model_from_structure_recipe(recipe)


@pytest.mark.parametrize("sampling", ["mw", "mwss", "dh", "gl"])
@pytest.mark.parametrize("bandlimit", [1, 4, 8, 16])
def test_spherical_transform_matches_scipy_oracle_across_samplings_and_bandlimits(
    sampling: SphericalSampling,
    bandlimit: int,
) -> None:
    rng = np.random.default_rng(100 + bandlimit)
    center = bandlimit - 1
    degrees = np.arange(bandlimit, dtype=np.int32)[:, None]
    orders = np.arange(-center, center + 1, dtype=np.int32)[None, :]
    valid = np.abs(orders) <= degrees

    real_coeffs = (
        rng.normal(size=(bandlimit, 2 * bandlimit - 1))
        + 1j * rng.normal(size=(bandlimit, 2 * bandlimit - 1))
    ) * valid
    real_coeffs[:, center] = np.real(real_coeffs[:, center])
    for m in range(1, bandlimit):
        real_coeffs[:, center - m] = ((-1) ** m) * np.conj(real_coeffs[:, center + m])

    complex_coeffs = (
        rng.normal(size=(bandlimit, 2 * bandlimit - 1))
        + 1j * rng.normal(size=(bandlimit, 2 * bandlimit - 1))
    ) * valid

    for execution in ("recursive", "precomputed"):
        real_plan = SphericalHarmonicPlan(
            bandlimit,
            sampling=sampling,
            spin=0,
            reality=True,
            execution=execution,
        )
        expected_real = _scipy_synthesize(
            real_coeffs,
            np.asarray(real_plan.theta),
            np.asarray(real_plan.phi),
            reality=True,
        )
        synthesized_real = real_plan.synthesis(real_coeffs)
        analyzed_real = real_plan.analysis(expected_real)
        np.testing.assert_allclose(
            synthesized_real, expected_real, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(analyzed_real, real_coeffs, rtol=1e-11, atol=1e-11)
        if bandlimit > 1:
            pos_orders = np.arange(1, bandlimit, dtype=np.int32)
            expected_neg = np.flip(
                ((-1) ** pos_orders)[None, :] * np.conj(analyzed_real[:, center + 1 :]),
                axis=-1,
            )
            np.testing.assert_allclose(
                analyzed_real[:, :center], expected_neg, rtol=1e-12, atol=1e-12
            )

        complex_plan = SphericalHarmonicPlan(
            bandlimit,
            sampling=sampling,
            spin=0,
            reality=False,
            execution=execution,
        )
        expected_complex = _scipy_synthesize(
            complex_coeffs,
            np.asarray(complex_plan.theta),
            np.asarray(complex_plan.phi),
            reality=False,
        )
        synthesized_complex = complex_plan.synthesis(complex_coeffs)
        analyzed_complex = complex_plan.analysis(expected_complex)
        np.testing.assert_allclose(
            synthesized_complex, expected_complex, rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(
            analyzed_complex, complex_coeffs, rtol=1e-11, atol=1e-11
        )

    # Independent Gauss-Legendre quadrature oracle verifies exact scipy integral weights.
    if sampling == "gl":
        gl_plan = SphericalHarmonicPlan(bandlimit, sampling="gl", reality=False)
        field = _scipy_synthesize(
            complex_coeffs,
            np.asarray(gl_plan.theta),
            np.asarray(gl_plan.phi),
            reality=False,
        )
        theta_grid, phi_grid = np.meshgrid(
            np.asarray(gl_plan.theta, dtype=np.float64),
            np.asarray(gl_plan.phi, dtype=np.float64),
            indexing="ij",
        )
        pixel_weights = (
            np.asarray(gl_plan.theta_quadrature_weights)[:, None]
            * np.asarray(gl_plan.phi_quadrature_weights)[None, :]
        )
        quad_oracle = np.zeros_like(complex_coeffs)
        for el in range(bandlimit):
            for m in range(-el, el + 1):
                basis = sph_harm_y(el, m, theta_grid, phi_grid)
                quad_oracle[el, center + m] = np.sum(
                    field * np.conj(basis) * pixel_weights
                )
        np.testing.assert_allclose(
            gl_plan.analysis(field), quad_oracle, rtol=1e-11, atol=1e-11
        )


@pytest.mark.parametrize("sampling", ["mw", "mwss", "dh", "gl"])
@pytest.mark.parametrize(
    ("bandlimit", "spin", "executions"),
    [
        (4, 0, ("recursive", "precomputed")),
        (5, 1, ("recursive", "precomputed")),
        (6, 2, ("recursive", "precomputed")),
        (6, -2, ("recursive", "precomputed")),
        (10, 8, ("precomputed",)),
    ],
)
def test_spherical_transform_spin_harmonics_and_pole_identities(
    sampling: SphericalSampling,
    bandlimit: int,
    spin: int,
    executions: tuple[SphericalExecution, ...],
) -> None:
    rng = np.random.default_rng(200 + bandlimit + 7 * spin)
    center = bandlimit - 1
    degrees = np.arange(bandlimit, dtype=np.int32)[:, None]
    orders = np.arange(-center, center + 1, dtype=np.int32)[None, :]
    valid = (np.abs(orders) <= degrees) & (degrees >= abs(spin))
    coefficients = jnp.asarray(
        (
            rng.normal(size=(bandlimit, 2 * bandlimit - 1))
            + 1j * rng.normal(size=(bandlimit, 2 * bandlimit - 1))
        )
        * valid
    )

    for execution in executions:
        plan = SphericalHarmonicPlan(
            bandlimit,
            sampling=sampling,
            spin=spin,
            reality=False,
            execution=execution,
        )
        values = plan.synthesis(coefficients)
        recovered = plan.analysis(values)
        np.testing.assert_allclose(recovered, coefficients, rtol=1e-11, atol=1e-11)

        # Analytical north/south pole values for spin-weighted spherical harmonics.
        phi = np.asarray(plan.phi)
        coeffs_np = np.asarray(coefficients)
        el_range = np.arange(abs(spin), bandlimit, dtype=np.int64)
        norm = np.sqrt((2.0 * el_range + 1.0) / (4.0 * np.pi))
        if sampling == "mwss":
            spin_phase = -1.0 if (spin & 1) else 1.0
            north_expected = (
                spin_phase
                * np.sum(norm * coeffs_np[el_range, center - spin])
                * np.exp(-1j * spin * phi)
            )
            np.testing.assert_allclose(values[0], north_expected, rtol=1e-11, atol=1e-11)
        if sampling in ("mw", "mwss"):
            degree_phase = np.where((el_range & 1) == 0, 1.0, -1.0)
            south_expected = np.sum(
                degree_phase * norm * coeffs_np[el_range, center + spin]
            ) * np.exp(1j * spin * phi)
            np.testing.assert_allclose(values[-1], south_expected, rtol=1e-11, atol=1e-11)


def test_price_mcewen_and_risbo_wigner_d_agree_including_poles_and_equator() -> None:
    bandlimit = 8
    angles = jnp.asarray([0.0, 1e-5, 0.7, 0.5 * np.pi, 2.5, np.pi - 1e-5, np.pi])
    dl = jnp.zeros(
        (angles.shape[0], 2 * bandlimit - 1, 2 * bandlimit - 1),
        dtype=jnp.float64,
    )
    risbo_planes = []
    for degree in range(bandlimit):
        dl = jax.vmap(
            lambda plane, beta, degree=degree: risbo_wigner_d_full(
                plane, beta, bandlimit, degree
            )
        )(dl, angles)
        risbo_planes.append(dl)
    risbo_all = jnp.stack(tuple(risbo_planes), axis=-1)

    for spin in (-2, -1, 0, 1, 2):
        slices = price_mcewen_slices(angles, bandlimit, spin)
        expected = jnp.swapaxes(risbo_all[:, :, bandlimit - 1 - spin, :], 0, 1)
        expected = expected.at[:, :, : abs(spin)].set(0.0)
        assert jnp.all(jnp.isfinite(slices))
        np.testing.assert_allclose(slices, expected, rtol=1e-12, atol=1e-12)


def test_spherical_transform_second_order_ad_and_precompute_limits() -> None:
    for execution in ("recursive", "precomputed"):
        plan = SphericalHarmonicPlan(
            5, sampling="mwss", spin=2, reality=False, execution=execution
        )
        field = jr.normal(jr.key(51), plan.sample_shape) + 1j * jr.normal(
            jr.key(52), plan.sample_shape
        )
        delta = jr.normal(jr.key(53), plan.sample_shape) + 1j * jr.normal(
            jr.key(54), plan.sample_shape
        )
        grad_fn = jax.grad(lambda x: jnp.sum(jnp.abs(plan.analysis(x)) ** 2))
        _, hvp = eqx.filter_jit(lambda x, dx: jax.jvp(grad_fn, (x,), (dx,)))(field, delta)
        np.testing.assert_allclose(hvp, grad_fn(delta), rtol=3e-10, atol=3e-10)

        with pytest.raises(ValueError, match="max_precompute_bytes"):
            SphericalHarmonicPlan(8, execution=execution, max_precompute_bytes=0)
        with pytest.raises(ValueError, match="max_precompute_bytes"):
            SphericalHarmonicPlan(8, execution=execution, max_precompute_bytes=64)


@pytest.mark.parametrize("execution", ["recursive", "precomputed"])
def test_spherical_synthesis_ignores_poisoned_padded_modes(
    execution: SphericalExecution,
) -> None:
    plan = SphericalHarmonicPlan(3, spin=1, reality=False, execution=execution)
    degrees = jnp.arange(3)[:, None]
    valid = (jnp.abs(jnp.arange(-2, 3)) <= degrees) & (degrees >= 1)
    clean = jnp.zeros(plan.coefficient_shape, dtype=jnp.complex128).at[1, 2].set(1j)
    poisoned = jnp.where(valid, clean, jnp.asarray(complex(np.nan, np.inf)))
    np.testing.assert_allclose(
        eqx.filter_jit(plan.synthesis)(poisoned), plan.synthesis(clean), atol=1e-13
    )


def test_spherical_recursive_spin_range_and_precompute_budget() -> None:
    for spin in (-7, 7):
        with pytest.raises(ValueError, match="use precomputed execution"):
            SphericalHarmonicPlan(10, spin=spin, reality=False)

    plan = SphericalHarmonicPlan(3, sampling="gl")
    bounded = SphericalHarmonicPlan(
        3, sampling="gl", max_precompute_bytes=plan.precompute_bytes
    )
    np.testing.assert_allclose(
        bounded.analysis(jnp.ones(bounded.sample_shape))[0, 2],
        np.sqrt(4 * np.pi),
        atol=1e-13,
    )
    with pytest.raises(ValueError, match="max_precompute_bytes"):
        SphericalHarmonicPlan(
            3, sampling="gl", max_precompute_bytes=plan.precompute_bytes - 1
        )
