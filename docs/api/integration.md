# Integration

Integration separates the mathematical measure from its numerical realization:

- a target declares support, measure, and normalization;
- a plan declares deterministic or stochastic discretization;
- `IntegrationEstimate` returns value, status, diagnostics, provenance, and only
  method-valid error evidence.

```python
import jax.numpy as jnp
import phydrax as phx

x = phx.domain.ScalarInterval(-1.0, 2.0, label="x")
square = x.Function("x")(lambda value: value**2)

estimate = phx.integration.integrate(
    square,
    phx.integration.over(x.component()),
    phx.integration.FixedQuadraturePlan(phx.integration.GaussLegendreRule(24)),
)
```

Domain-backed targets (`over`, `mean_over`, `expectation`, and `density` or
`normalized_density` over them) accept a support-compatible `DomainFunction` or a constant
array. A bare callable raises `TypeError`; wrap it as
`domain.Function(*labels)(callable)` with explicitly declared dependencies.
External raw-sample measures, mapped targets, multilevel samplers, and the
callable adaptive engines keep their raw-callable ABIs.

Adaptive interval breakpoints split the requested support; they cannot extend it.
An out-of-support breakpoint returns `INVALID_BOUNDS` (or raises under `throw=True`).

Randomized plans require `key=`; deterministic plans reject it. Use
`materialize(...)` followed by repeated `reduce(...)` calls when multiple
integrands must share exactly the same nodes or random design.

See [Integrals and measures](../guides_integrals.md) for target semantics,
normalization, method selection, uncertainty contracts, external weighted
measures, and composed space/time/stochastic reductions.

## Fixed-design Bayesian quadrature

Bayesian quadrature conditions a zero-mean Gaussian-process prior at one fixed
`PointSampling` design. Initial analytic support is deliberately narrow:
a normalized scalar `ProbabilityTarget` backed by `phydrax.uq.Normal`, and
a `SquaredExponentialKernel` optionally wrapped once in `ScaleKernel`. The
`GaussianKernelMean` is bound to the target identity, probability label, and
Gaussian location/scale content; reuse with a different measure is rejected.

```python
import phydrax as phx

z = phx.domain.ProbabilityDomain(phx.uq.Normal(0.0, 1.0), label="z")
target = phx.integration.expectation(z, target_id="standard-normal")
kernel = phx.kernels.SquaredExponentialKernel(length_scale=0.8)
kernel_mean = phx.integration.GaussianKernelMean(target, kernel)
plan = phx.integration.BayesianQuadraturePlan(
    kernel_mean,
    phx.domain.PointSampling(32, design="hammersley"),
    observation_noise=0.0,
    solve_regularization=1e-10,
)
realization = phx.integration.materialize(target, plan)
estimate = phx.integration.reduce(
    z.Function("z")(lambda value: value**2),
    realization,
)
```

`estimate.value` is the GP posterior integral mean.
`estimate.error_estimate` is the posterior standard deviation and its
`error_kind` is exactly `bayesian-posterior-standard-deviation`. This posterior
standard deviation is model-based uncertainty under the selected kernel,
observation-noise model, and fixed design. **It is not a deterministic or
frequentist error bound.** Observation noise changes the GP conditioning model;
`solve_regularization` is separate numerical regularization, and diagnostics
retain both values plus the complete child `phydrax.linalg` dense-LU solve result.

Unsupported targets, kernel algebra, and non-`DenseLU` solve routes fail during
construction or materialization. Failed solves, non-finite integrands or final
contractions, and posterior variance outside a dtype-aware roundoff envelope
produce explicit non-success statuses; no positive posterior-variance floor is
applied. Kernel and integrand operands are cast before evaluation, and variance
decisions include evaluation, accumulation, decision, and effective factorization
roundoff. Dense-LU operator, residual, and linear-accumulation dtypes must match
the integration accumulation dtype. `max_points` and the delegated linear-solve
resource policy guard allocations before execution. This is a
fixed-design capability only: active acquisition, WSABI, unnormalized evidence,
and arbitrary measures or kernels are not implemented.

## Callable adaptive engines

Specialized evaluators can reuse the bounded adaptive integration substrate without
constructing a domain component. `adaptive_interval_callable` accepts a batched
callable over interval coordinates, while `adaptive_triangle_callable` accepts a
batched callable over physical triangle points. Both consume the existing adaptive
plans and `IntegrationPrecisionPolicy`, and return the shared
`IntegrationEstimate` with partition, status, error-kind, evaluation-count, and
provenance diagnostics.

Layer evaluators should keep panel classification and singularity corrections in
their own orchestration layer, then wrap these estimates into layer-specific
approximation reports. They must not create parallel fixed-capacity refinement or
error-status implementations.

::: phydrax.integration.adaptive_interval_callable

---

::: phydrax.integration.adaptive_triangle_callable

## Workflow

::: phydrax.integration.integrate

---

::: phydrax.integration.materialize

---

::: phydrax.integration.reduce

---

::: phydrax.integration.from_samples

---

::: phydrax.integration.IntegrationRealization

---
::: phydrax.integration.calibrate

---


::: phydrax.integration.compress

---


## Precision placement

`IntegrationPrecisionPolicy` independently controls integrand evaluation,
reduction accumulation, adaptive/statistical decisions, and returned output.
Fixed, mapped, cubature, sparse-grid, product, weighted, Bayesian quadrature,
Monte Carlo, adaptive interval, adaptive triangle, MLMC, atlas-patch, weighted
Riemannian, and projective Calabi--Yau reductions all consume the same policy.
Rule, atlas, measure, and cubature identities remain mathematical identities and do not
change with execution precision.

Every `IntegrationEstimate` carries a content-addressed
`precision_evidence` envelope. Error estimates use decision precision; values
use output precision. MLMC checkpoint compatibility includes the precision
contract, so an accumulator cannot resume under a different dtype placement.
Atlas, metric-measure, and projective results retain the same evidence and cast
integrands before reduction; a completed low-precision scalar is never relabeled
as widened accumulation.

::: phydrax.integration.IntegrationPrecisionPolicy

---

## Factor-preserving bilinear assembly

`AxisFactorizedField` stores a sum-of-products field as named latent factors and
an `AxisContractionPlan`. `SeparableMLP.factorize_axes(...)` and
`LatentContractionModel.factorize_axis_batch(...)` expose this representation,
including selected coordinate partials, without evaluating the Cartesian
product support.

`factorized_bilinear_form` pairs each independent axis block locally, contracts
latent indices with `phydrax.ein.contract`, and returns the complete output-channel form
matrix. Its evidence records the full product point count and the largest local
block actually materialized. Coupled weights and masks are rejected rather than
silently destroying separability; represent such terms as additional declared
factors or use the ordinary integration path.

::: phydrax.integration.AxisFactorizedField

---

::: phydrax.integration.FactorizedBilinearTerm

---

::: phydrax.integration.FactorizedBilinearEvaluation

---

::: phydrax.integration.factorized_inner_product

---

::: phydrax.integration.factorized_bilinear_form


## Measure calibration

`calibrate` reweights an already materialized finite positive measure to exact or
quadratically reconciled normalized feature expectations. It preserves physical
mass and sample metadata, requires a successful core calibration, and appends
ordered transformation evidence before downstream reduction.

::: phydrax.integration.MeasureCalibrationDiagnostics

---

::: phydrax.integration.MeasureTransformationRecord

---

::: phydrax.integration.TransformedIntegrationDiagnostics

---

## Measure compression

`weighted_mmd`, `kernel_herd`, randomized pivoted Cholesky, and
`select_inducing_points` preserve every trailing axis declared by
`kernel.input_ndim`. Point designs therefore remain `(point, coordinate)`,
while a signature-kernel empirical measure is `(path, knot, channel)`.
Blockwise reductions slice only the leading measure axis. They never flatten a
path or infer ragged lengths; canonicalize padded suffixes first with
`phydrax.stochastic.repeat_last_path_padding`.

```python
observed_time = jnp.linspace(0.0, 1.0, 5)
observed_path = jnp.stack((observed_time, observed_time**2), axis=-1)
observed_paths = jnp.stack((observed_path, -observed_path, 0.5 * observed_path))
simulated_time = jnp.linspace(0.0, 1.0, 6)
simulated_path = jnp.stack((simulated_time, simulated_time**2), axis=-1)
simulated_paths = jnp.stack(
    (simulated_path, -simulated_path, 0.5 * simulated_path, 1.5 * simulated_path)
)
path_kernel = phx.kernels.SignaturePDEKernel(
    phx.kernels.LinearKernel(),
    polynomial_order=5,
)
distance = phx.coresets.weighted_mmd(
    observed_paths,
    simulated_paths,
    kernel=path_kernel,
)
selection = phx.coresets.kernel_herd(
    simulated_paths,
    phx.coresets.KernelHerding(3, kernel=path_kernel),
)
```

::: phydrax.coresets.MomentRecombination

---

::: phydrax.coresets.moment_recombine

---

::: phydrax.coresets.KernelHerding

---

::: phydrax.coresets.kernel_herd

---

::: phydrax.coresets.weighted_mmd

---

::: phydrax.integration.MeasureCompressionDiagnostics

---

## Prepared linear reductions

`prepare_linear_reduction` converts an already materialized realization into an
immutable linear action with explicit coefficient fields, reduced/retained
native axes, precision, transformations, and provenance. It supports complete
and partial reductions, including fiber-valued actions.

The action is exact for its fixed represented measure. A fixed Monte Carlo or
adaptive population remains an empirical realization; preparing it does not
promote it to a continuum-exact integral. Realizations whose weights depend
implicitly on the constrained integrand are rejected.

`refresh_linear_reduction` changes the numeric version only when points,
coefficients, masks, density, or transformations change. Runtime application
evaluates the integrand with the caller's key and contracts the frozen
coefficients directly; it does not rematerialize or call generic `reduce`.

::: phydrax.integration.PreparedLinearReduction

---

::: phydrax.integration.prepare_linear_reduction

---

::: phydrax.integration.refresh_linear_reduction

## Term integration sources

Scalar penalties make realization ownership explicit:

- `per_step(target, plan)` materializes a fresh realization when a term
  evaluation is prepared;
- `fixed(realization)` reuses one materialized realization;
- `caller(target)` requires the evaluation caller to supply a compatible
  realization;
- `adaptive(target, initial_plan, policy)` delegates collocation refresh to
  `FunctionalSolver`.

Within one `FunctionalSolver` update, preparation occurs once per active term.
The resulting realization is reused across gradient, line-search, population,
curvature, and term-diagnostic evaluations for that update.

Use `mean_over(condition.on)` for normalized pointwise residual means and
`over(condition.on)` for physical or counting-measure integrals.

::: phydrax.integration.per_step

---

::: phydrax.integration.fixed

---

::: phydrax.integration.caller

---

::: phydrax.integration.adaptive

## Targets

::: phydrax.integration.over

---

::: phydrax.integration.mean_over

---

::: phydrax.integration.expectation

---

::: phydrax.integration.density

---

::: phydrax.integration.normalized_density

---

::: phydrax.integration.mapped

---

::: phydrax.integration.discrete

---

::: phydrax.integration.weighted

::: phydrax.integration.markov_chain_measure

---

::: phydrax.integration.ComponentTarget

---

::: phydrax.integration.ProbabilityTarget

---

::: phydrax.integration.DensityTarget

---

::: phydrax.integration.MappedTarget

---

::: phydrax.integration.DiscreteMeasureTarget

---

::: phydrax.integration.WeightedSampleTarget

## Plans

::: phydrax.integration.GaussianKernelMean

---

::: phydrax.integration.BayesianQuadraturePlan

---

::: phydrax.integration.FixedQuadraturePlan

---

::: phydrax.integration.AdaptiveQuadraturePlan

---

::: phydrax.integration.AdaptiveTrianglePlan

---

::: phydrax.integration.MonteCarloPlan

---

::: phydrax.integration.StratifiedMonteCarloPlan

---

::: phydrax.integration.QuasiMonteCarloPlan

---

::: phydrax.integration.ImportanceSamplingPlan

---

::: phydrax.integration.SparseGridPlan

---

::: phydrax.integration.CellQuadraturePlan

---

::: phydrax.integration.ProductIntegrationPlan

## Coupled multilevel estimation

A `MultilevelTarget` supplies paired fine/coarse samples from one validated stochastic
hierarchy or `FidelityPath`. `MultilevelMonteCarloPlan` allocates work from measured
correction variance and cost while retaining attempted and valid counts independently.
`FidelityMultilevelSampler` constructs the pairs from one prefix-stable input sampler
and level evaluator, evaluates only the requested adjacent levels, and assigns
independent random namespaces to separate correction levels.

The plan distinguishes two estimands. `finest_level` estimates the declared target
model and has zero truncation bias relative to that discrete target. `limit` requires
either at least three stochastic refinement levels or an explicit terminal bias bound.
Checkpoints and result archives retain the hierarchy, sampler, estimand, plan, and
precision identities. `MLMCErrorLedger` keeps unavailable spatial, temporal,
covariance-approximation, and solver errors out of the statistical RMSE.

::: phydrax.integration.FidelityMultilevelSampler

---

::: phydrax.integration.fidelity_multilevel_target

---

::: phydrax.integration.MultilevelMonteCarloPlan

---

::: phydrax.integration.MultilevelSampleBatch

---

::: phydrax.integration.MultilevelEstimatorState

---

::: phydrax.integration.MultilevelDiagnostics

---

::: phydrax.integration.MLMCErrorLedger

---

::: phydrax.integration.initialize_multilevel

---

::: phydrax.integration.advance_multilevel

---

::: phydrax.integration.finalize_multilevel

---

::: phydrax.integration.write_multilevel_checkpoint

---

::: phydrax.integration.read_multilevel_checkpoint

## Rare-event splitting

Adaptive multilevel splitting consumes a canonical stochastic path event and two
ordinary solver callbacks: one initial population sampler and one continuation
sampler. Quantile levels, killed/branched ancestry, path scores, probability factors,
and stopping status remain explicit. Replication reports between-run uncertainty; a
single adaptively branched population is not mislabeled as IID Monte Carlo.

::: phydrax.integration.AdaptiveMultilevelSplittingPlan

---

::: phydrax.integration.adaptive_multilevel_splitting

---

::: phydrax.integration.replicate_adaptive_multilevel_splitting

---

::: phydrax.integration.AdaptiveMultilevelSplittingResult

## Smolyak control hierarchies

`SmolyakSurrogateHierarchyAdapter` pairs a deterministic sparse-grid surrogate with
the expensive model using a prefix-stable input sampler. Level zero estimates the
surrogate expectation; level one estimates the paired fine-minus-surrogate correction.
The adapter emits ordinary `MultilevelSampleBatch` objects, so variance and cost
allocation use the same multilevel estimator rather than a second control-variate
implementation.

::: phydrax.integration.SmolyakSurrogateHierarchyAdapter

---

::: phydrax.integration.smolyak_surrogate_expectation

## Sampling designs and estimators

::: phydrax.integration.IIDDesign

---

::: phydrax.integration.LatinHypercubeDesign

---

::: phydrax.integration.AntitheticDesign

---

::: phydrax.integration.RandomizedQMCDesign

---

::: phydrax.integration.StratifiedDesign

---

::: phydrax.integration.ControlVariateEstimator

---

::: phydrax.integration.SampleMeanEstimator

---

::: phydrax.integration.SelfNormalizedEstimator

## Rules

::: phydrax.integration.CubatureRule

`CubatureRule(reference, degree, /, *, dimension=None, ...)` admits generic
`reference="simplex"` or `"tensor"` only with an explicit positive dimension.
The native polynomial owner supplies unit-simplex Duffy or unit-cube Gauss rules,
and reference identity is `simplex:N` / `tensor:N`. Named reference defaults are
unchanged; generic dimension is never inferred from a shape or display string.


---

::: phydrax.integration.GaussianCubatureRule

---

::: phydrax.integration.GenzMalikRule

---

::: phydrax.integration.TensorProductCubatureRule

---

::: phydrax.integration.GaussLegendreRule

---

::: phydrax.integration.GaussKronrodRule

---

::: phydrax.integration.GaussHermiteRule

---

::: phydrax.integration.ClenshawCurtisRule

---

::: phydrax.integration.TanhSinhRule

---

::: phydrax.integration.ReferenceIntervalRule

---

::: phydrax.integration.ReferenceQuadrilateralRule

---

::: phydrax.integration.ReferenceTriangleRule

---

::: phydrax.integration.ReferenceHexahedronRule

---

::: phydrax.integration.ReferenceTetrahedronRule

---

::: phydrax.integration.interval_rule_data

---

::: phydrax.integration.reference_rule_data

## Estimates, status, and provenance

::: phydrax.integration.IntegrationEstimate

---

::: phydrax.integration.IntegrationStatus

---

::: phydrax.integration.status_message

---

::: phydrax.integration.IntegrationProvenance

## Diagnostics

::: phydrax.integration.BayesianQuadratureDiagnostics

---

::: phydrax.integration.FixedQuadratureDiagnostics

---

::: phydrax.integration.AdaptiveQuadratureDiagnostics

---

::: phydrax.integration.AdaptiveTriangleDiagnostics

---

::: phydrax.integration.AdaptiveTrianglePartition

---

::: phydrax.integration.MonteCarloDiagnostics

---

::: phydrax.integration.AntitheticDiagnostics

---

::: phydrax.integration.StratifiedDiagnostics

---

::: phydrax.integration.RandomizedQMCDiagnostics

---

::: phydrax.integration.WeightedSampleDiagnostics

---

::: phydrax.integration.SparseGridDiagnostics

---

::: phydrax.integration.MappedIntegrationDiagnostics

---

::: phydrax.integration.ProductIntegrationDiagnostics

## Realized batches

::: phydrax.integration.PointIntegrationBatch

---

::: phydrax.integration.SeparableIntegrationBatch

---

::: phydrax.integration.MappedIntegrationBatch

---

::: phydrax.integration.WeightedSampleBatch

---

::: phydrax.integration.ProductIntegrationRealization

---

::: phydrax.integration.SparseGridRealization

## Capability-closed adaptive integration

`AdaptiveStratifiedEstimator` and `AdaptiveImportanceEstimator` are the only
solver-managed estimators for signed or complex lower-level integrands.
`AdaptiveIntegration` freezes one `AdaptiveSignedPopulation` for an optimizer
update, so value, gradient, curvature, and line-search evaluations see the same
realization. Refinement scores may use magnitudes or centered squares, but the
reduced estimand is always the original signed value. Allocation, resampling,
and epoch transitions are nondifferentiable.

`BreakpointDiscoveryPlan` adds fixed-budget Chebyshev/dyadic pilot evidence to
`AdaptiveQuadraturePlan`. `DiscoveredBreakpoints.kinds` are diagnostic jump,
cusp, or nonfinite-bracket candidates, not analytic singularity proofs.
Overflow and unresolved nonfinite neighborhoods return typed nonconverged
statuses.

`AdaptiveCubaturePlan` couples finite scalar coordinates and vector-valued
`HyperRectangle` factors in one flattened adaptive budget. `GenzMalikRule`
provides fully symmetric degree-7, -9, -11, and -13 embedded pairs;
`TensorProductCubatureRule` provides nested per-axis Gauss--Kronrod pairs.
Both return a fixed-capacity `AdaptiveCubaturePartition` with local estimates,
error indicators, directional split indicators, and active bounds. Static
physical breakpoints seed target integration, while callable breakpoints use
the canonical cube. `max_batch_points` bounds each integrand point batch.

The adaptive cubature indicator combines embedded-rule disagreement,
variation rescaling, roundoff protection, and parent/children consistency. It
is not a universal error bound. Rules preserve finite declared products and
uniform probability reference transports; they do not mesh arbitrary
predicates, infer dependent limits, silently map infinite axes, or remove the
curse of dimensionality. Nonfinite values fail closed. Geometry cubature
continues to consume GTA `CubatureMapEvaluation` measure/admissibility
evidence, including exact nonuniform scaling, and never guesses surface
Jacobians from mapped points.

`AdaptiveSparseGridPlan` and `prepare_adaptive_sparse_grid` perform eager,
downward-closed Smolyak topology refinement. The returned realization is
immutable and JAX-safe; frontier selection is outside differentiation and its
indicator is not a universal error bound.

## Temporal collocation quadrature

`TemporalCollocationQuadraturePlan` binds fixed-capacity physical collocation
nodes and weights to an explicit temporal `solver_id` and scalar success
evidence. It participates in the ordinary `IntegrationPlan`,
`materialize`/`reduce`/`integrate` lifecycle. Inactive padded slots retain a
Boolean mask and zero weight; solver failure is a typed nonconverged
`TemporalCollocationDiagnostics` outcome and is never relabeled as quadrature
convergence.
