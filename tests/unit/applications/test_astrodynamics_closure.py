from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def _context() -> Any:
    astro = phx.applications.astrodynamics
    return astro.AstrodynamicsContext(
        astro.AstrodynamicsScaleContract.si(),
        astro.ReferenceEpoch(astro.TimeInstant(astro.JulianDate(2451545.0), "TT")),
        astro.FrameDefinition("earth", "icrf", pseudo_inertial=True),
    )


def _provenance(context: Any) -> Any:
    astro = phx.applications.astrodynamics
    return astro.AstrodynamicsDataProvenance(
        producer="test",
        producer_version="1",
        source_id="synthetic",
        checksum="sha256:test",
        license_id="test-data",
        frame_id=context.frame.frame_id,
        epoch_id=context.epoch.epoch_id,
        scale_id=context.scale.scale_id,
        differentiability="constant",
    )


def test_time_eop_frame_and_ephemeris_closure(tmp_path: Any) -> None:
    astro = phx.applications.astrodynamics
    context = _context()
    provenance = _provenance(context)
    route = astro.PreparedTimeRoute(
        (
            astro.TimeScaleTransform.gps_to_tai(provenance),
            astro.TimeScaleTransform.tai_to_tt(provenance),
        )
    )
    result = route.apply(0.0)
    np.testing.assert_allclose(result.relative_seconds, 51.184)

    eop = astro.PreparedEarthOrientation(
        astro.EarthOrientationRecordSet(
            jnp.asarray([0.0, 86400.0]),
            jnp.zeros(2),
            jnp.zeros(2),
            jnp.zeros(2),
            jnp.zeros(2),
            jnp.zeros(2),
            jnp.zeros(2),
            jnp.zeros(2),
            jnp.asarray([False, False]),
            provenance,
        ),
        2451545.0,
    ).evaluate(0.0)
    assert bool(eop.valid)
    np.testing.assert_allclose(
        eop.rotation_gcrs_to_itrs @ eop.rotation_gcrs_to_itrs.T, jnp.eye(3), atol=1e-12
    )

    # ty: ignore[invalid-argument-type]
    catalog = astro.CelestialBodyCatalog(("body",), [1.0], [1.0], context)
    coefficients = jnp.zeros((1, 1, 3, 3))
    coefficients = coefficients.at[0, 0, 0, 0].set(0.5)
    coefficients = coefficients.at[0, 0, 0, 1].set(0.5)
    # ty: ignore[invalid-argument-type]
    ephemeris = astro.ChebyshevEphemeris([0.0, 1.0], coefficients, catalog, provenance)
    for bad_kind in (0.9, 0.0, True):
        with pytest.raises(TypeError, match="scalar integer"):
            ephemeris.evaluate(0.25, bad_kind)
    for outside in (-1, 1, np.uint64(2**32), jnp.asarray(2**32, dtype=jnp.int64)):
        invalid = ephemeris.evaluate(0.25, outside)
        assert (
            not invalid.valid
            and invalid.status == astro.AstrodynamicsStatus.INVALID_DOMAIN
        )
    for nonfinite in (np.nan, np.inf):
        invalid = ephemeris.evaluate(nonfinite, 0)
        assert (
            not invalid.valid
            and invalid.status == astro.AstrodynamicsStatus.NONFINITE_INPUT
        )
    sample = ephemeris.evaluate(0.25, 0)
    assert bool(sample.valid)
    np.testing.assert_allclose(sample.state.position[0], 0.25, atol=1e-12)
    np.testing.assert_allclose(sample.state.velocity[0], 1.0, atol=1e-12)


def test_batched_ephemeris_ids_and_endpoints_preserve_original_support() -> None:
    astro = phx.applications.astrodynamics
    ctx = _context()
    catalog = astro.CelestialBodyCatalog(
        ("active", "inactive"),
        jnp.ones(2),
        jnp.ones(2),
        ctx,
        active_mask=jnp.asarray([True, False]),
    )
    ephemeris = astro.ChebyshevEphemeris(
        jnp.asarray([0.0, 1.0]), jnp.zeros((1, 2, 3, 2)), catalog, _provenance(ctx)
    )
    evaluate = jax.jit(jax.vmap(lambda t, i: ephemeris.evaluate(t, i).valid))
    np.testing.assert_array_equal(
        evaluate(
            jnp.asarray([0.0, 1.0, 0.5, 0.5, 0.5]),
            jnp.asarray([0, 0, 1, 2**32, 2], dtype=jnp.uint64),
        ),
        [True, True, False, False, False],
    )
    with phx.config.context(phx.config.NumericsConfig(enable_x64=False)):
        for wide in (2**90, np.uint64(2**32)):
            assert int(ephemeris.evaluate(0.5, wide).status) == int(
                astro.AstrodynamicsStatus.INVALID_DOMAIN
            )


def test_gravity_ias15_and_hierarchy_closure() -> None:
    astro = phx.applications.astrodynamics
    context = _context()
    provenance = _provenance(context)
    cosine = jnp.zeros((3, 3)).at[0, 0].set(1.0)
    field = astro.SphericalHarmonicGravityField(
        cosine, jnp.zeros_like(cosine), 1.0, 1.0, context, provenance
    )
    gravity = astro.SphericalHarmonicGravity(field)
    evaluated = gravity.evaluate(0.0, jnp.asarray([2.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(
        evaluated.acceleration, jnp.asarray([-0.25, 0.0, 0.0]), atol=1e-10
    )

    solver = phx.solver.IAS15Plan(relative_tolerance=1e-10, absolute_tolerance=1e-12)
    trajectory = solver.solve(
        lambda t, q, v, args: -q,
        jnp.asarray([1.0]),
        jnp.asarray([0.0]),
        jnp.linspace(0.0, 1.0, 5),
    )
    assert bool(jnp.all(trajectory.valid))
    np.testing.assert_allclose(trajectory.position[-1, 0], jnp.cos(1.0), atol=2e-7)

    positions = jnp.asarray([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    tree = astro.PreparedOctree3D(positions, jnp.ones(2), leaf_capacity=1)
    hierarchy = astro.BarnesHutGravityPlan3D(tree, jnp.ones(2)).evaluate(positions)
    assert bool(hierarchy.valid)
    np.testing.assert_allclose(hierarchy.acceleration[0, 0], 0.25, atol=1e-12)
    np.testing.assert_allclose(hierarchy.acceleration[1, 0], -0.25, atol=1e-12)
