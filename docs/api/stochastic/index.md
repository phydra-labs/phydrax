# Stochastic processes and state space

`phydrax.stochastic` owns mathematical process contracts, stochastic realizations,
trajectory provenance, martingale decompositions, state-space models, transition adapters,
and backward stochastic equations. Numerical integration remains in `phydrax.solver`;
statistical filtering, smoothing, diagnostics, calibration, and portable results remain in
`phydrax.uq`.

The central invariants are explicit:

- physical case axes, process-realization axes, time axes, and state event axes are never
  inferred from array rank;
- a realization identifies the random object being queried, not merely a PRNG key;
- pathwise transition kernels preserve one driver segment across a complete transition;
- failed transitions and event streams remain masked and status-coded rather than being
  silently replaced by valid draws;
- weak, martingale, BSDE, and filtering diagnostics account for dependence clusters.

Finite-step learning can reuse canonical solver coefficients through
`EulerMaruyamaTransitionKernel` and masked `EulerMaruyamaQuasiLikelihood`.
`IsothermalPortHamiltonianDynamics` adds the complete state-dependent Itô
fluctuation--dissipation correction and an exact Gibbs-stationarity diagnostic;
it does not label the local Gaussian transition as an exact SDE likelihood.

## Periodic power-law random fields

`PeriodicPowerLawFieldPlan` prepares bounded, member-addressed sampling in an
all-Fourier `TensorSpectralDiscretization`. The orthonormal complex convention is
$c_n=\sqrt V A(|k_n|)\xi_n$, with $A(k)=\mathrm{scale}\,k^{-\beta}$,
zero mean, Euclidean cutoff, and exactly Hermitian coefficients. Before Leray
projection, $\mathbb E|c_n|^2=V A(|k_n|)^2$ per component on every retained mode.
The real latent laws are standard normal and uniform on $[-\sqrt3,\sqrt3]$.
Reality is exact in modal space. A complex inverse FFT can still report
machine-roundoff imaginary leakage on odd-length axes; no coefficient repair or
silencing of that independent reconstruction diagnostic is performed.

The tensor-trigonometric basis draws independent cosine/sine product latents.
Its product series is normalized modewise by $2^{r/2}$, where $r$ counts nonzero
frequency coordinates, to match that same complex spectrum. A sine factor at
zero frequency vanishes; all even-axis Nyquist cosine and sine terms are
excluded. Conversion uses deterministic separable folds, without colliding
additions. `fractional_gaussian(H, spatial_dimension=d)` chooses $\beta=H+d/2$,
from the continuum radial spectral scaling $k^{d-1}A(k)^2=k^{-1-2H}$.
The product-series family is motivated by
[Herde et al. (2024), Appendix B.2.2, Eq. (42)](https://arxiv.org/html/2405.19101v2#A2.E42),
but this API uses unit-variance laws and modewise normalization rather than that
paper's uniform $[-1,1]$ configuration. The Gaussian recipe describes a finite
periodic field, not nonperiodic fBm; finite-band torus increments need not have
an exact $2H$ exponent at all radii.

Solenoidal generation requires `(d,)` components for `d=2` or `3`. The realization
reports coefficient energy removed by Leray projection and subsequent
restriction. Retained-band restriction gathers coefficients, zeros target
Nyquist planes, and never reprojects: coefficients and cumulative energy evidence
are bitwise transitive. Different domains, ranks, and refinement are refused.
The baseline preprojection energy and current discretization are retained as
dynamic provenance, making removed energy independent of restriction history.

`plan_id` identifies the amplitude, parsed coefficient law and basis, component
shape, and solenoidal policy once, independently of discretization and resources.
`field_id` binds that `plan_id` to the scientific generation discretization.
`prepared_id` also includes resource policies; changing these policies does not
change addressed samples. `coefficient_realization_id` fingerprints the typed
root key once, while `coupling_id` identifies its combination with the generation
field. Subsets preserve both IDs. Coupled resolutions come from restriction,
not independently preparing a second resolution with the same root.
Member indices lie in `[0, 2**32)`; sampling requires typed `threefry2x32`
PRNG keys. Legacy uint32 keys and non-member-separable batched RNG implementations
(such as `rbg`) are refused.
Fixed-size padded member lanes are masked. Memory admission includes padded
output and live worksets and raises `phydrax.execution.MemoryBudgetError` with
`budget="maximum_sample_bytes"`, `required_bytes`, and `limit_bytes` before
numerical sampling. Invalid cap values remain `ValueError`; booleans, strings,
and non-real scientific scalar parameters are refused with `TypeError`.
`fractional_gaussian` requires a positive integral dimension and finite
`0 < H < 1`.

The sampling benchmark measures public preparation, the first `sample` and
`restrict` calls (including compilation), and warmed calls. Compiler memory is
reported for the public prepared restriction callable; the public sampler has
host admission/key-identity work and no public lowering route. Its numerical
gate checks an independent signed-mode gather and the analytic projected modal
energy within five conservative normal-law standard errors.

::: phydrax.stochastic.FourierCoefficientLaw

::: phydrax.stochastic.FourierSeriesBasis

::: phydrax.stochastic.PowerLawSpectralAmplitude

::: phydrax.stochastic.PeriodicPowerLawFieldPlan

::: phydrax.stochastic.PreparedPeriodicPowerLawField

::: phydrax.stochastic.PeriodicPowerLawFieldRealization

## API sections

- [State-space models and solver transition adapters](state_space.md)
- [Gaussian score diffusions](diffusion.md)
- [Signatures and path kernels](signatures.md)
- [Martingale problems and stopping](martingales.md)
- [Backward stochastic differential equations](bsde.md)
- [Filtering and smoothing](../uq/filtering.md)
- [Differential, jump, hybrid, and SPDE integration](../solver/differential.md)

## Boundary with stochastic control and games

This package describes random objects and path evidence; it does not infer a decision
problem from an SDE or a BSDE. The control and game APIs deliberately keep the following
roles separate:

| Namespace | Decision or information class | Time and stochastic semantics | Evidence ceiling |
|---|---|---|---|
| `phydrax.stochastic` | No policy class is assumed. Realizations, trajectories, martingales, and BSDE predictors are supplied explicitly. | Realization, time, state, noise, and dependence-cluster axes are declared by their contracts. | Process, path, residual, or regression evidence only. |
| `phydrax.control.stochastic` | One decision maker; full-state feedback, a centralized Gaussian belief, or a supplied open-loop candidate, depending on the problem type. | A physical action is chosen from pre-increment information. Prepared noise is then consumed by the transition. | Exact results only for the declared LQG classes; otherwise fixed-policy, fitted-value, finite-grid, or stochastic-maximum-principle evidence. |
| `phydrax.control.games` | Multiple ordered players with explicit action or policy-parameter ownership and an explicitly named information pattern. | Simultaneous feedback, open-loop controls, finite prescriptions, common information, and mean-field laws are distinct contracts. | The result label states whether the object is an exact LQ feedback Nash result, local stationarity/KKT evidence, a finite-grid reference, or a mean-field candidate. |

In a BSDE, $Z$ is the martingale integrand. It is not a physical control action.
Control adapters and stochastic-maximum-principle evaluators expose the action and
$Z$ (or the SMP martingale integrand) as separate arrays with separate shapes. See
[Backward stochastic differential equations](bsde.md) and
[Control](../control.md#stochastic-control-and-games).

There is no universal combined stochastic-control/game solver. Each entry point rejects
unsupported information, noise, constraint, or equilibrium semantics rather than
silently repairing data or falling back to another method.

## Trajectory measures

`trajectory_measure` exposes either masked time marginals or complete path units
as an external weighted integration target. `time_measure` exposes each saved,
possibly irregular path schedule as deterministic left-point or trapezoid
quadrature. Neither adapter resamples the trajectory or consumes a key.

::: phydrax.stochastic.StochasticTrajectory

---

::: phydrax.stochastic.trajectory_measure

---

::: phydrax.stochastic.time_measure

## State-time particle adapters

`trajectory_state_time_samples` preserves every valid trajectory node as a structured
particle with explicit state, time, path, independence, and time-index fields.
`TrajectoryStateTimeMode` is `"global"` or `"per_time"` and controls the declared
normalization semantics of the adapter. The result can be consumed directly by score
matching or exposed as a generic `WeightedSampleTarget`; no resampling or density
reconstruction occurs.

::: phydrax.stochastic.TrajectoryStateTimeSamples

---

::: phydrax.stochastic.trajectory_state_time_samples

---

::: phydrax.stochastic.trajectory_state_time_measure

## Realization provenance

::: phydrax.stochastic.WienerRealization

---

::: phydrax.stochastic.OrnsteinUhlenbeckRealization

---

::: phydrax.stochastic.PoissonClockRealization

---

::: phydrax.stochastic.CompositeStochasticRealization

---

::: phydrax.stochastic.realization_path_labels

---

::: phydrax.stochastic.realization_independence_labels


## Coupled stochastic hierarchies

`StochasticLevelSpec` names every approximation axis—time, space, retained noise,
surrogate fidelity, or another declared refinement—and records state, solver, problem,
and observable identities. `StochasticCouplingPlan` validates parent links, owns a
generic `DiscretizationHierarchy`, and prevents nominally adjacent levels with
incompatible contracts from being coupled accidentally. `NoiseCoupling` records the
shared realization and coarse/fine transformation rather than treating equal PRNG
keys as evidence of common randomness. Nested noise additionally requires explicit
coarse/fine basis IDs, one noise-family ID, and a passing `NoiseCouplingWitness`
whose covariance and increment projection residuals satisfy its tolerance.

These contracts are consumed by `solve_coupled_hierarchy` and multilevel integration.
Coarse and fine outputs retain pair IDs, validity, per-level cost, and coupling
provenance; a failed member is never silently replaced by an independent draw.

::: phydrax.stochastic.StochasticLevelSpec

---

::: phydrax.stochastic.StochasticCouplingPlan

---

::: phydrax.stochastic.NoiseCouplingWitness


## Path events and changes of measure

Path events have one score convention: success is `score >= 0`. Threshold crossings,
terminal sets, accumulated observables, and competing events share localization,
first-hit, terminal-score, and validity results. The same event objects drive ordinary
trajectory diagnostics and adaptive multilevel splitting.

`PathMeasureChange` objects retain interval log-density increments and cumulative
weights. Diffusion changes use the Girsanov drift shift; jump changes use compensator
rate ratios. `measure_changed_target` exposes the resulting weighted paths to the
ordinary integration API without claiming IID uncertainty for dependent trajectories.

::: phydrax.stochastic.ThresholdCrossingEvent

---

::: phydrax.stochastic.TerminalSetEvent

---

::: phydrax.stochastic.AccumulatedPathEvent

---

::: phydrax.stochastic.evaluate_path_event

---

::: phydrax.stochastic.DiffusionMeasureChange

---

::: phydrax.stochastic.JumpMeasureChange

---

::: phydrax.stochastic.measure_changed_target

## Lévy, fractional Gaussian, and rough paths

`LevyProcessRealization` owns a prefix-stable decreasing Poisson series. Increasing
`max_terms` preserves every represented jump. A cutoff is explicit, and Gaussian
small-jump closure uses a reserved, coupled `WienerRealization`; truncation and
Gaussian closure are therefore distinguishable approximations.

`FractionalGaussianRealization` samples the exact finite-grid law of a declared
fractional Gaussian process. The default `method="dense"` retains the covariance
eigendecomposition and its seeded path identity. Its read-only `covariance_factor`
exposes that dense factor. `method="davies-harte"` uses an exact, FFT-based
circulant embedding when the materialized grid begins exactly at `reference_time`
and has increasing uniform spacings; its `covariance_factor` is `None`. An explicit
request rejects an anchor mismatch, nonuniform grid, or numerically invalid
embedding. `method="auto"` keeps dense sampling for those grid mismatches and grids
below 256 increments, selects Davies–Harte for qualifying larger grids, and records
any dense fallback in `sampling_provenance`. The resolved `sampling_method` and
provenance are also included in stochastic-trajectory metadata.

Both methods support exact node queries or one declared global linear interpolant,
so overlapping increments remain additive. Sample batches are prefix-stable within
each resolved method. A `GeometricRoughPath` lifts either realization to levels one
and two and composes intervals by Chen's identity. The native rough solver is step
two and consequently requires a fractional Hurst exponent greater than one third.

::: phydrax.stochastic.SymmetricStableLevyProcess

---

::: phydrax.stochastic.LevyProcessRealization

---

::: phydrax.stochastic.FractionalGaussianProcess

---

::: phydrax.stochastic.FractionalGaussianRealization

---

::: phydrax.stochastic.GeometricRoughPath

---

::: phydrax.stochastic.compose_rough_path_segments

## Gaussian path constructions

`GaussianPathConstructionPlan` maps independent Normal or open-unit-cube
coordinates onto one declared Brownian grid. Chronological, Brownian-bridge, and
PCA constructions retain factor ordering, covariance reconstruction, rank
truncation, and realization identity; they do not treat equal random keys as
coupling evidence.

::: phydrax.stochastic.GaussianPathConstructionPlan

---

::: phydrax.stochastic.prepare_gaussian_path_construction

---

::: phydrax.stochastic.gaussian_path_from_unit_design

## Point processes

`ExponentialHawkesProcess` owns finite exponential-kernel intensities.
Likelihood results retain compensator, tie policy, stability, and nonpositive
intensity status. Simulation is fixed-capacity and never discards overflow.

::: phydrax.stochastic.ExponentialHawkesProcess

---

::: phydrax.stochastic.evaluate_hawkes_likelihood

---

::: phydrax.stochastic.simulate_hawkes

## Stochastic RF fading, clutter, and multipath channels

See the [RF Sensing & SAR Guide](../../guides_rf_sensing_sar.md) for Swerling RCS,
clutter laws, Doppler processes, Kronecker MIMO correlation, TDL/CDL multipath channels,
and differentiable discrete memoryless channels.

::: phydrax.stochastic.SwerlingCase

---

::: phydrax.stochastic.ClutterDistributionKind

---

::: phydrax.stochastic.ClutterDomain

---

::: phydrax.stochastic.FadingKind

---

::: phydrax.stochastic.SwerlingRCSLaw

---

::: phydrax.stochastic.RadarClutterLaw

---

::: phydrax.stochastic.FadingEnvelopeLaw

---

::: phydrax.stochastic.JakesDopplerProcess

---

::: phydrax.stochastic.exponential_correlation_matrix

---

::: phydrax.stochastic.KroneckerSpatialCorrelation

---

::: phydrax.stochastic.TappedDelayLineChannel

---

::: phydrax.stochastic.ClusteredDelayLineChannel

## Differentiable discrete memoryless channels

Integer inputs to a `DiscreteMemorylessChannel` must be valid alphabet indices;
soft inputs and mutual-information priors must sum to one. Relaxed and
straight-through samples preserve zero-probability outputs as impossible
events. Straight-through values are hard samples with the forward- and
reverse-mode derivatives of the corresponding relaxed sample.

::: phydrax.stochastic.BinarySymmetricChannel

---

::: phydrax.stochastic.BinaryZChannel

---

::: phydrax.stochastic.BinaryErasureChannel

---

::: phydrax.stochastic.DiscreteMemorylessChannel