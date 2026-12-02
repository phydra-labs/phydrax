# Astrophysical observations

The native observation path separates observer projection, source occultation,
instrument response, and normalized likelihoods. It reuses Phydrax observation,
posterior, state-space, and native MCMC contracts rather than introducing an astronomy
inference runtime.

## Transit photon counts

```python
import jax.numpy as jnp
import phydrax as phx

physics = phx.applications.astrophysics
disk = physics.PolynomialLimbDarkenedDisk(jnp.asarray([0.3, 0.2]))
occultation = physics.CircularOccultationPlan(disk)
relative_flux = occultation.evaluate(jnp.asarray([2.0, 0.0]), 0.1).relative_flux

wavelength = jnp.asarray([4.0e-7, 5.0e-7, 6.0e-7])
provenance = physics.ObservationDataProvenance.native("synthetic")
band = physics.PhotonCountingBandpass(
    wavelength, jnp.ones(3), provenance, band_id="synthetic"
)
plan = physics.TransitPhotometryPlan(
    (band,),
    jnp.asarray([0, 0]),
    jnp.asarray([30.0, 30.0]),
    collecting_area=1.0,
    background_rate=0.1,
)
result = plan.evaluate(relative_flux, jnp.full((2, 3), 1.0e-9))
assert bool(jnp.all(result.valid))
```

Wavelength is measured in meters and source spectral energy flux density in
`W m^-2 m^-1`. Photon rates use the immutable bandpass nodes and trapezoidal weights;
there is no evaluation-time interpolation or extrapolation. Response curves require
source/version/checksum/license provenance.

The occultation law is `I(mu) = 1 - sum u_n (1 - mu)^(n+1)`. Construction rejects a
negative intensity law or non-positive total stellar flux. Circular contact is a real
piecewise-smooth boundary and is not replaced by a smoothing surrogate.

## Poisson observations

`transit_poisson_log_prob` delegates to the normalized scalar Poisson likelihood. A
zero physical photon rate remains zero. Because the existing Poisson natural coordinate
is a finite log rate, inference requires a strictly positive expected mean, normally
through an explicit physical background. No hidden floor is added. Invalid model rows
produce negative infinity; user-masked missing observations contribute zero through the
existing observation mask.

## Other concrete operators

The same package includes fixed binned responses, normalized PSF convolution,
fixed-ray emission/absorption transfer, and static complex-field operator
sequences. These are concrete array boundaries for external X-ray, imaging,
ray-transfer, and optics packages; they are not a provider registry or a second
operator framework.

## General-relativistic imaging and interferometry

`GRObserverScreenPlan` constructs an evidenced metric-orthonormal tetrad and fixed
null-ray batch. `GRRayPlan` traces bounded null or timelike histories with explicit
capture, escape, metric-domain, and work events; optional screen-basis/Jacobi
transport retains independent residuals. Fast-light and monotone slow-light plasma
records have explicit chart, convention, unit, source, support, and interpolation
evidence.

MNY96 Stokes-$I$ synchrotron evidence, typed polarized ray paths, invariant transfer,
`StokesImage`, canonical `phydrax.units.JANSKY`, direct Stokes visibilities,
polarization products, and gain-invariant closure quantities form one composable
observation path. Active polarization/Faraday approximations and their composite
polarized prediction remain reference-unqualified. A capture event is not a horizon
classification; a plausible image is not convergence or scientific qualification;
closure phases do not supply calibration. Fixed-branch inverse adapters refuse ray
event/topology derivatives. See the
[general-relativistic imaging guide](guides_black_hole_imaging.md).

Frequency-domain strain, PSDs, interferometer geometry, waveform response, and
normalized detector-network inference belong to the dedicated
`phydrax.applications.astrophysics.gravitational_waves` package. The clean
boundary prevents a generic frequency-response helper from becoming a second,
under-specified likelihood convention. See the
[gravitational-wave inference guide](guides_gravitational_wave_inference.md).

`BinnedResponsePlan` adapts the shared `LinearObservationPlan`; CMB bandpower and
survey windows use the same labeled response algebra. Core
Cholesky/precision covariance actions and Gaussian likelihoods are shared with
orbit determination and cosmology, while PSF, bandpass, ray, occultation,
antenna, and measurement geometry remain domain-specific. Observation
provenance uses the shared dependency-aware differentiation contract rather
than a second three-valued vocabulary.
