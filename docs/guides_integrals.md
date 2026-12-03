# Integrals and measures

Phydrax integration is organized around three explicit objects:

1. a **target** defines the measure and normalization convention;
2. a **plan** defines how that target is discretized or sampled;
3. an **estimate** returns the value, status, diagnostics, provenance, and only a
   method-valid error estimate.

The same execution path supports fixed and adaptive quadrature, fixed-design
Bayesian quadrature, Monte Carlo, randomized quasi-Monte Carlo, importance
sampling, sparse grids, mapped cells, and mixed product plans.

For named analytic primitives such as Dawson's integral, the Faddeeva function,
and Voigt profiles, use [`phydrax.special`](guides_special_functions.md). Those
functions own fixed approximation and differentiation contracts; they do not run
through integration targets or quadrature plans.

## Targets define the mathematical quantity

A plan never decides whether an integral is normalized. The target does.

| Constructor | Quantity |
| --- | --- |
| `over(component)` | $\int f\,d\mu$ under the component's physical/counting measure |
| `mean_over(component)` | $\int f\,d\mu / \int 1\,d\mu$ |
| `expectation(probability)` | $\mathbb E_p[f]$ for a `ProbabilityDomain` |
| `density(base, log_density)` | $\int f\exp(\ell)\,d\nu$ relative to the base target $\nu$ |
| `normalized_density(base, log_density)` | $\int f\exp(\ell)\,d\nu / \int \exp(\ell)\,d\nu$ |
| `mapped(rule, mapping, jacobian)` | reference-cell quadrature mapped to physical coordinates |
| `weighted(samples, log_weights)` | reduction of externally supplied raw log weights |
| `discrete(points, weights, axes=...)` | deterministic reduction under supplied nonnegative quadrature weights |

For component targets, the induced measure follows the selected component:

- geometry `Interior()` uses physical volume, area, or length;
- geometry `Boundary()` uses boundary arclength or surface measure;
- scalar-interval `Interior()` uses interval length;
- scalar-interval `Boundary()` uses endpoint counting measure;
- fixed slices use unit-mass Dirac semantics;
- dataset components use the domain's declared probability or count measure.

`component.where`, `component.where_all`, and `component.weight_all` remain part of
the target measure. They are applied at quadrature or sample points before reduction.
A normalized target divides by the correspondingly filtered and weighted mass.

`density(base, ...)` preserves the base target's measure. In particular,
`density(mean_over(component), ...)` integrates against the normalized component
measure; only `normalized_density(...)` additionally normalizes by the supplied
density mass.

## Basic fixed quadrature

```python
import phydrax as phx
import jax.numpy as jnp

space = phx.domain.ScalarInterval(-1.0, 2.0, label="x")


@space.Function("x")
def square(x):
    return x**2


target = phx.integration.over(space.component())
plan = phx.integration.FixedQuadraturePlan(phx.integration.GaussLegendreRule(24))
estimate = phx.integration.integrate(square, target, plan)

value = estimate.value
assert estimate.successful
```

Component, probability, and density targets evaluate integrands at labeled domain
points, so the integrand must be a `DomainFunction` whose dependencies are supported
by the target domain with the same factor support. Arrays and other non-callable
values are integrated as zero-dependency constants. A bare Python callable is
rejected with `TypeError`; declare its dependencies explicitly with
`domain.Function(*labels)(callable)`. Phydrax never infers dependency labels from a
callable signature. External sample arrays, mapped targets, multilevel samplers,
and the `adaptive_*_callable` engines keep their documented raw-callable ABIs.

Fixed plans support interval rules such as `GaussLegendreRule`,
`GaussKronrodRule`, `ClenshawCurtisRule`, and `TanhSinhRule`. A deterministic fixed
rule reports no statistical uncertainty. `error_estimate is None` is deliberate.
Additive component terms retain their own weights, filters, and normalization.
Fixed-coordinate reuse was evaluated for identical deterministic selectors;
explicit coordinate sharing did not reduce compiler temporary workspace in the
measured 1/2/4/8-term cases (largest workspace: 8,208 bytes for either route).
Consequently the memory gate retains termwise lowering; no cache, stochastic
sampling change, or cross-selector sharing is introduced.

A `ProbabilityDomain` used through `over(probability.component())` is lowered through
its quantile map and retains unit probability mass. This is measure-equivalent to
`expectation(probability)`; it is not a Lebesgue integral over the support endpoints.

## Measure-matched Gaussian rules

`GaussHermiteRule` integrates directly against a normalized standard-normal
reference measure. It avoids sending a bounded interval rule through a normal
quantile map, which is inefficient for tail-sensitive moments:

```python
normal = phx.domain.ProbabilityDomain(
    phx.uq.Normal(0.0, 1.0),
    label="z",
)
moment = phx.integration.integrate(
    normal.Function("z")(lambda z: z**20),
    phx.integration.expectation(normal),
    phx.integration.FixedQuadraturePlan(phx.integration.GaussHermiteRule(11)),
)
```

The rule requires a distribution with a standard-normal reference transform.
Built-in `Normal` and `LogNormal` provide one. Combine different reference
measures with `ProductIntegrationPlan`; one fixed rule is never silently
reinterpreted for an incompatible factor.

### Coupled standard-normal cubature

`GaussianCubatureRule(dimension, degree)` is the multidimensional counterpart
for a product of standard-normal reference measures. Its positive formulas are
certified for every monomial of total degree through three or five; this is a
total-degree contract, not a tensor-product order. Automatic selection uses the
`2d`-point Stroud--Secrest degree-three rule, the three-point Hermite rule in one
dimension at degree five, the nine-point Stroud--Secrest rule in two dimensions,
and the positive Stroud--Secrest axis/diagonal rule above two dimensions.
`maximum_points` and `maximum_rule_bytes` reject an infeasible formula before it
is materialized.

Use one grouped `ProductIntegrationPlan` entry so every transformed coordinate
shares the rule's single cubature axis:

```python
gaussian_x = phx.domain.ProbabilityDomain(
    phx.uq.Normal(1.0, 2.0), label="x"
)
gaussian_y = phx.domain.ProbabilityDomain(
    phx.uq.Normal(-2.0, 0.5), label="y"
)
gaussian_domain = phx.domain.ProductDomain(gaussian_x, gaussian_y)
gaussian_function = gaussian_domain.Function("x", "y")(
    lambda x, y: ((x - 1.0) / 2.0) ** 2 * ((y + 2.0) / 0.5) ** 2
)
gaussian_plan = phx.integration.ProductIntegrationPlan(
    {
        ("x", "y"): phx.integration.FixedQuadraturePlan(
            phx.integration.GaussianCubatureRule(2, 5)
        )
    }
)
gaussian_moment = phx.integration.integrate(
    gaussian_function,
    phx.integration.over(gaussian_domain.component()),
    gaussian_plan,
)
```

Every grouped factor must declare a standard-normal reference transform.
Built-in `Normal` and `LogNormal` factors qualify. A rule dimension mismatch,
an incompatible factor, or a family/degree combination outside the built-in
positive catalog is rejected rather than lowered as independent
one-dimensional quadrature.

## Curated multidimensional cubature

`CubatureRule(reference, degree)` returns a prepared positive rule with points
inside its canonical reference domain. Supported references are `"triangle"`,
`"tetrahedron"`, `"circle"`, `"disk"`, `"sphere"`, and `"ball"`. Rules expose
their family, certified reference polynomial degree, node count, source identity,
storage, and content-derived `rule_id`.

Triangle rules through degree 30 and tetrahedron rules through degree 15 use
Xiao--Gimbutas data. Higher requested simplex degrees use an explicit positive
Duffy--Gauss fallback by default; set `allow_duffy_fallback=False` to require a
tabulated rule. Circle, disk, and ball rules use positive periodic/radial product
constructions. Sphere rules use only positive-weight Lebedev formulas.

The sphere table expands Robert Parrish's `getLebedevSphere` rules from
SciPy 1.18.0. See the bundled SciPy BSD-3-Clause and Parrish BSD-2-Clause
notices. For scientific citation use V. I. Lebedev and D. N. Laikov,
*A quadrature formula for the sphere of the 131st algebraic order of accuracy*,
Doklady Mathematics 59(3) (1999), 477–481.

The simplex tables map nodes and weights from ModePy 2026.1 into the unit
simplex. The underlying rules are by H. Xiao and Z. Gimbutas
([DOI 10.1016/j.camwa.2009.10.027](https://doi.org/10.1016/j.camwa.2009.10.027)).
ModePy's extraction script names `triasymq_table.txt` and
`tetraarbq_table.txt`. Every retained source row (triangle degrees 1–30 and
tetrahedron degrees 1–15) matches the same row in the
[`triasymq` 1.7 snapshot](https://github.com/zgimbutas/triasymq/tree/26850dc26d0b69a6963e67c7e6d6398b46581bb6).
Neither table has its own license header; the corresponding Fortran
routines declare GPL-2.0-or-later. The authors' later
[BSD-licensed release 1.8](https://github.com/zgimbutas/triasymq/blob/7cc61227a347dd334bf328c667b2dd1681f04386/COPYING)
changes both tables, including the node counts of several tetrahedron rules.
Neither that later release nor ModePy's MIT license establishes a grant for
the exact historical rows. Distribution containing the frozen simplex
tables is blocked pending confirmation of the applicable terms.

```python
mapping = lambda reference: reference
jacobian = lambda reference: jnp.ones((reference.shape[0],))
integrand = lambda point: point[:, 0] + point[:, 1]
triangle_rule = phx.integration.CubatureRule("triangle", 10)
triangle_target = phx.integration.mapped(
    triangle_rule,
    mapping,
    jacobian,
)
estimate = phx.integration.integrate(
    integrand,
    triangle_target,
    phx.integration.CellQuadraturePlan(triangle_rule),
)
```

The certified degree belongs to the canonical reference measure. Affine maps
preserve that polynomial contract; nonlinear Jacobians generally do not.
Polynomial degree is not an error bound, so fixed cubature deliberately reports
`error_estimate=None`.

Analytic circles and spheres expose native interior and boundary cubature maps,
and watertight `MeshRegion` boundaries expose direct triangle charts. Pass the
matching `CubatureRule` through `FixedQuadraturePlan` to avoid bounding-box masks
or tensor chart bias. Rigid transformations, translations, and uniform scaling
preserve native cubature. Nonuniform scaling currently falls back only when the
caller chooses another plan; it is never silently assigned an incorrect surface
Jacobian.

## Materialize once, reduce many times

Separate materialization from reduction when multiple integrands share a target and
plan:

```python
realization = phx.integration.materialize(target, plan)

integral_square = phx.integration.reduce(square, realization)
integral_one = phx.integration.reduce(1.0, realization)
```

`IntegrationRealization` carries the typed target, plan, batch, and execution key.
Reusing it guarantees that stochastic integrands see the same sample design. This is
the preferred common-random-number pattern for comparisons and parameter sweeps.

`integrate(integrand, target, plan)` is exactly the one-shot materialize-and-reduce
form.

An integrand may itself be any nonempty PyTree of `DomainFunction`, callable, or
array leaves; each callable leaf must satisfy the target's integrand contract above.
Reduction preserves that container structure and every leaf dtype in
`estimate.value`; method diagnostics are returned with the same leaf structure.

## Calibrate a reusable finite realization

Calibration corrects a finite measure to externally known normalized feature
expectations without discarding source points:

```python
samples = jnp.linspace(0.0, 1.0, 41)
source = phx.integration.materialize(
    phx.integration.weighted(
        samples,
        jnp.zeros((41,)),
        normalized=False,
        target_mass=jnp.asarray(7.0),
    )
)
calibrated = phx.integration.calibrate(
    source,
    phx.weighting.ExactMoments(jnp.array([0.7])),
    features=samples,
)

physical_first_moment = phx.integration.reduce(lambda x: x, calibrated)
```

The calibration target is always a normalized expectation: here it requests mean
`0.7`. The transformed measure retains physical mass `7`, so reducing `x` returns
`4.9`. `QuadraticMoments` provides soft reconciliation when targets are uncertain or
outside the finite moment hull.

Calibration accepts one-axis `PointIntegrationBatch` and `WeightedSampleBatch`
realizations. A feature callable, array, named `phydrax.axes.AxisArray`, or supported feature
PyTree is canonicalized to `(source_points, moment_count)`. Sample values, named or
positional sample axis, explicit mask, zero-prior support, ancestry, support validity,
execution key, and source provenance remain attached. Strata, antithetic pairs,
replicates, component unions, and multi-axis measures are rejected until their joint
weight constraints can be preserved.

Each calibration or compression appends a `MeasureTransformationRecord`.
`TransformedIntegrationDiagnostics` retains that ordered history beside the
downstream reduction diagnostics. Because reweighting invalidates the original
quadrature or Monte Carlo error model, transformed reductions report
`error_estimate=None` rather than a misleading inherited bound.

## Compress a reusable finite realization

For several expensive integrands over the same finite positive measure, insert
compression between materialization and reduction:

```python
samples = jnp.linspace(0.0, 2.0, 25)
log_weights = jnp.zeros((25,))
source = phx.integration.materialize(phx.integration.weighted(samples, log_weights))
compressed = phx.integration.compress(
    source,
    phx.coresets.MomentRecombination(),
    features=jnp.stack((samples, samples**2), axis=1),
)

estimate_a = phx.integration.reduce(lambda x: jnp.exp(x), compressed)
estimate_b = phx.integration.reduce(lambda x: jnp.cos(x), compressed)
```

`MomentRecombination` returns nonnegative weights and preserves the supplied feature
moments, including mass through its internal constant feature. The result retains at
most one more active point than the supplied feature count. `KernelHerding(k)` instead
selects `k` equally weighted points that greedily reduce a blockwise kernel MMD.

Compression accepts the same finite one-axis measure substrate as calibration. It
rejects signed weights and any stratum, antithetic pair, replicate, or
component-union structure that cannot yet be preserved exactly. Source ancestry,
target mass, named sample axes, masks, execution key, and provenance survive the
reduction. Its `MeasureTransformationRecord` contains
`MeasureCompressionDiagnostics`; `TransformedIntegrationDiagnostics` keeps the
complete ordered transformation chain separate from downstream integration
diagnostics.

Compression discrepancy is not reported as `IntegrationEstimate.error_estimate`:
feature-moment residual and MMD are construction diagnostics, not general error bounds
for an arbitrary later integrand. Amortize compression only when its construction cost
is repaid across expensive evaluations.

## Adaptive one-dimensional quadrature

Use `AdaptiveQuadraturePlan` for a single active scalar interval. All other product
factors must be fixed.

```python
plan = phx.integration.AdaptiveQuadraturePlan(
    phx.integration.GaussKronrodRule(21),
    absolute_tolerance=1e-10,
    relative_tolerance=1e-10,
    max_intervals=256,
    breakpoints=(0.25,),
    collect_partition=True,
)
estimate = phx.integration.integrate(square, target, plan)
```

The global stopping test is

$$
e \leq \varepsilon_{\mathrm{abs}}
       + \varepsilon_{\mathrm{rel}}|I|.
$$

The diagnostics expose the active interval count, bounds, local integral estimates,
embedded-rule errors, and partition contributions when requested. The global error is
the sum of active local embedded-rule errors. `throw=True` turns a failed status into
a JIT-safe runtime error; set `throw=False` only when the caller checks
`estimate.successful`.

Known discontinuities or singular locations belong in `breakpoints`; they seed
separate initial intervals. Adaptive execution is differentiable through the selected
refinement path, but refinement decisions are discrete.

## Adaptive hyperrectangle cubature

Use `AdaptiveCubaturePlan` when several finite coordinates must share one
spatially adaptive partition. The rule owns the flattened coordinate dimension:

```python
space = phx.domain.HyperRectangle(
    lower=(-1.0, -1.0),
    upper=(1.0, 1.0),
    label="x",
)
field = space.Function("x")(lambda x: jnp.exp(-jnp.sum(x * x)))
plan = phx.integration.AdaptiveCubaturePlan(
    phx.integration.GenzMalikRule(2, degree=9),
    absolute_tolerance=1e-8,
    relative_tolerance=1e-8,
    max_cells=256,
    max_batch_points=64,
    collect_partition=True,
)
estimate = phx.integration.integrate(
    field,
    phx.integration.over(space.component()),
    plan,
)
```

`GenzMalikRule` supplies fully symmetric rules of total degree 7, 9, 11, or
13 with a degree-minus-two embedded rule on the same nodes. Degree 9 is the
general default. Degree 7 suits lower regularity, while degrees 11 and 13 pay
off only when the integrand is smooth enough to amortize their additional
nodes. All families have signed weights and retain a `2**dimension` corner
orbit, so they reduce but do not remove dimensional growth. Diagnostics expose
the weight 1-norm and total negative weight for conditioning decisions.

For low-dimensional smooth or oscillatory problems, use a nested tensor rule:

```python
tensor_rule = phx.integration.TensorProductCubatureRule(
    phx.integration.GaussKronrodRule(15),
    dimension=2,
)
```

Tensor products spend the product of their per-axis node counts but inherit
the full one-dimensional order along every axis. Qualification on the reference
workstation required 6,975 evaluations for this tensor rule on a two-dimensional
diagonal oscillation, compared with 21,125 for degree-13 Genz--Malik. Conversely,
degree-11 Genz--Malik resolved a three-dimensional narrow ridge in 10,549
evaluations, while the tensor rule needed 57,375. Use measured problem structure,
not dimension alone.

Known physical feature locations seed the initial Cartesian partition:

```python
plan = phx.integration.AdaptiveCubaturePlan(
    phx.integration.GenzMalikRule(2),
    breakpoints=((0.2,), (-0.3,)),
    max_cells=128,
)
```

For `integrate`, breakpoints are physical coordinates. For
`adaptive_cubature_callable`, they are coordinates in `[-1, 1]`. Values must
be finite, strictly increasing, unique, and strictly interior. They are static
topology, not differentiable moving interfaces. The product of per-axis segment
counts must fit `max_cells`.

Scalar intervals and vector-valued `HyperRectangle` factors may share one
plan. Coordinates flatten in domain-label order and then vector-component
order. Uniform-reference probability factors retain their declared transports;
arbitrary geometry, dependent limits, and implicit infinite-axis maps are not
converted into boxes.

The local rule reports both an embedded discrepancy and one fourth-difference
split score per axis. Refinement follows the measured axis while maintaining
bounded cell aspect ratio, and parent-versus-children disagreement remains in
the global error ledger. `max_batch_points` strictly bounds the point axis
passed to the integrand; padded lanes have zero contraction weight and do not
count as evaluations.

The result reports `error_kind="embedded-cubature-indicator"`. Its stopping
test matches adaptive interval quadrature, but the indicator is not a universal
error bound. Localized or oscillatory features can evade any finite deterministic
node set. Nonfinite values are never replaced by zero, and exhausted evaluation
or cell budgets remain nonconverged statuses. Differentiation follows the chosen
partition; selection and static breakpoints remain discrete.

## Adaptive triangle quadrature

`AdaptiveTrianglePlan` performs bounded four-way refinement over affine triangle
charts exposed by a geometry cubature atlas. The default positive degree-5 and
degree-10 rules form a paired error indicator:

```python
mesh_vertices = jnp.asarray(
    (
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
    )
)
mesh_faces = jnp.asarray(((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)))
mesh_domain = phx.domain.GeometryDomain(
    phx.geometry.MeshRegion(mesh_vertices, mesh_faces).compile()
)
mesh_boundary = mesh_domain.component({"x": phx.domain.Boundary()})
surface_field = mesh_domain.Function("x")(lambda x: jnp.sum(x * x))
plan = phx.integration.AdaptiveTrianglePlan(
    absolute_tolerance=1e-8,
    relative_tolerance=1e-8,
    max_cells=256,
    max_evaluations=20_000,
    collect_partition=True,
)
estimate = phx.integration.integrate(
    surface_field,
    phx.integration.over(mesh_boundary),
    plan,
)
```

The global stopping test matches adaptive interval quadrature. Because the two
triangle rules are not nested, the result reports
`error_kind="paired-reference-rule"`, not an embedded or statistical error.
`MAXIMUM_CELLS_REACHED`, `MAXIMUM_EVALUATIONS_REACHED`, and
`NONFINITE_INTEGRAND` remain distinct terminal statuses. Refinement is
differentiable through the chosen partition but its selection decisions are
discrete; fixed cubature remains preferable for repeatedly optimized objectives.

## Fixed-design Bayesian quadrature

Use Bayesian quadrature when a fixed set of evaluations should be interpreted
through a Gaussian-process prior rather than an IID sampling model. The initial
contract is intentionally closed: one normalized scalar Gaussian
`ProbabilityTarget`, one `SquaredExponentialKernel` optionally wrapped in
`ScaleKernel`, and one fixed `PointSampling` design.

```python
normal = phx.domain.ProbabilityDomain(phx.uq.Normal(0.0, 1.0), label="z")
gaussian_target = phx.integration.expectation(normal, target_id="standard-normal")
kernel_mean = phx.integration.GaussianKernelMean(
    gaussian_target,
    phx.kernels.SquaredExponentialKernel(length_scale=0.75),
)
plan = phx.integration.BayesianQuadraturePlan(
    kernel_mean,
    phx.domain.PointSampling(32, design="hammersley"),
    observation_noise=0.0,
    solve_regularization=1e-10,
)
realization = phx.integration.materialize(gaussian_target, plan)
mean = phx.integration.reduce(
    normal.Function("z")(lambda z: jnp.exp(0.2 * z)),
    realization,
)
```

Materialization evaluates the analytic Gaussian kernel mean and kernel double
mean in the requested evaluation dtype, prepares the normalized dense-LU
`phydrax.linalg` solve, and retains the solve result. Reduction casts
`DomainFunction` points before invoking the integrand and applies the resulting
weights to scalar, array, `phydrax.axes.AxisArray`, or PyTree outputs. Reusing the
realization shares exactly the same points, kernel system, and weights.

`observation_noise` is part of the GP observation model.
`solve_regularization` is a separate numerical diagonal shift; neither is
silently inferred from the other. With both set to zero, a singular design
returns `LINEAR_SOLVE_FAILED`. Non-finite outputs and posterior variance below
the dtype-aware roundoff envelope also fail explicitly. A tiny negative
variance within that envelope represents numerical zero; no positive variance
floor is introduced.

The estimate value is the posterior integral mean. Its error estimate has
`error_kind="bayesian-posterior-standard-deviation"`. **The posterior standard
deviation is not a deterministic or frequentist error bound.** It quantifies
uncertainty only under the declared GP prior, kernel hyperparameters,
observation noise, and fixed design. It must not be used as a stopping
certificate without an external calibration argument.

The kernel mean is bound to the target's stable `target_id`, probability label,
and Gaussian location/scale content; every part must match before reduction.
Only the preflighted `DenseLU` route is accepted. Its operator, residual, and
linear-accumulation dtypes must match integration accumulation; a lower
factorization dtype remains explicit and contributes to the posterior-variance
roundoff envelope. Unsupported density targets, non-Gaussian measures, kernel
sums/products, active acquisition, WSABI, and unnormalized evidence are outside
this capability rather than approximated by a fallback.

## Monte Carlo and variance reduction

```python
import jax.random as jr

plan = phx.integration.MonteCarloPlan(4096)
estimate = phx.integration.integrate(
    square,
    target,
    plan,
    key=jr.key(0),
)
```

In normal code, import `jax.random as jr` and pass `key=jr.key(0)`. Randomized plans
require an explicit key; deterministic plans reject `key=` because they do not
consume one.

Available direct designs are:

- `IIDDesign()` (the default);
- `LatinHypercubeDesign()` for scalar and box-like component targets;
- `AntitheticDesign(involution=...)` for an explicit measure-preserving pairing.

Antithetic diagnostics reduce pair means, not individual draws. A standard error is
reported only with at least two independent IID pairs. A single pair and antithetic
Latin-hypercube designs still return an estimate but deliberately report no
uncertainty. Antithetic plans require an even sample count.

A control variate states both the control and its known expectation:

```python
@space.Function("x")
def x_control(x):
    return x


control = phx.integration.ControlVariateEstimator(
    (x_control,),
    (0.5,),
    pilot_samples=128,
)
plan = phx.integration.MonteCarloPlan(
    4096,
    control_variate=control,
)
```

When coefficients are omitted, ordinary IID plans fit them on the first
`pilot_samples` and estimate on the disjoint remainder. Pilot observations are never
reused in the reported estimate or uncertainty. Alternatively, supply coefficients
explicitly. `same_sample_asymptotic=True` is an opt-in asymptotic mode and is named as
such because its finite-sample error estimate does not account for fitted-coefficient
uncertainty.

## Stratified Monte Carlo

`StratifiedMonteCarloPlan` requires an explicit positive-measure partition, such as a
`GeometryMeasurePartition` over boundary segments or interior simplices.

```python
partition = phx.geometry.GeometryMeasurePartition(
    (
        ((-1.0,), (0.5,)),
        ((0.5,), (2.0,)),
    ),
    (1.5, 1.5),
    kind="segment",
)


@space.Function("x")
def stratified_square(x):
    return x[0] ** 2


design = phx.integration.StratifiedDesign(
    partition,
    allocation="proportional",  # or "equal" / "explicit"
)
plan = phx.integration.StratifiedMonteCarloPlan(2048, design)
estimate = phx.integration.integrate(stratified_square, target, plan, key=jr.key(1))
```

The estimator is

$$
\widehat I = \sum_h \mu_h\,\overline f_h,
$$

and its variance estimate is

$$
\widehat{\mathrm{Var}}(\widehat I)
= \sum_h \mu_h^2 s_h^2/n_h.
$$

Allocations are deterministic for a fixed key and guarantee at least two samples per
stratum. `allocation="explicit"` accepts relative allocation weights whose length must
match the partition.

## Quasi-Monte Carlo

```python
plan = phx.integration.QuasiMonteCarloPlan(
    1024,
    sequence="sobol",
    scrambled=True,
    num_replicates=8,
)
estimate = phx.integration.integrate(square, target, plan, key=jr.key(2))
```

Sobol sample counts must be powers of two by default. Set
`allow_arbitrary_count=True` only when that loss of balance is intentional.
Randomized-QMC uncertainty is computed across independently scrambled replicates.
Unscrambled QMC is deterministic, permits one replicate, and reports no uncertainty.
The estimate's evaluation count includes every replicate.

Direct component integration and `ProductIntegrationPlan` use the same canonical
reference designs and exact target-measure transports as domain sampling. An axis
group such as `("x", "t")` consumes one joint design over the sum of both factors'
reference dimensions. Independent one-dimensional Sobol sequences are never
substituted for that joint net.

Integration remains responsible for target masses, masks, importance or Jacobian
weights, replicate diagnostics, and uncertainty estimates. Sharing the reference
transport does not turn weighted integration realizations into ordinary
`PointBatch` objects.

## Squaring randomized integral estimates

An unbiased integral estimate does not remain unbiased after a trainable squared
mismatch. If `I_hat = I + epsilon` and `E[epsilon] = 0`, then

$$
\mathbb E[(a + \widehat I)^2]
= (a + I)^2 + \operatorname{Var}(\widehat I).
$$

Use `MomentPenalty` for deterministic per-step plans, fixed realizations, or
caller-supplied realizations. It rejects resampled stochastic plans. Use
`RandomizedMomentPenalty` when a moment is resampled during optimization:

```text
term = phx.terms.RandomizedMomentPenalty(
    condition,
    phx.integration.per_step(
        phx.integration.over(condition.on),
        phx.integration.MonteCarloPlan(128),
    ),
    num_realizations=2,
    loss_mode="u_statistic",
)
```

`"u_statistic"` and `"independent_product"` estimate the intended squared
mean without the variance term, but an individual value may be negative.
They therefore require `FunctionalSolver.solve(..., keep_best=False)` and an
independent fixed realization for validation. `"plug_in"` is nonnegative but
retains the variance bias by explicit request.

Freezing a realization produced by a randomized plan is different: conditional
on those fixed sites it defines one deterministic finite objective. Validate
that objective against independent or refined sites to detect overfitting to
the realization.

## Importance sampling and weighted samples

```python
probability = phx.domain.ProbabilityDomain(
    phx.uq.Normal(0.0, 1.0),
    label="z",
)
proposal = phx.uq.Normal(0.0, 2.0)


@probability.Function("z")
def field(z):
    return z**2


plan = phx.integration.ImportanceSamplingPlan(
    4096,
    proposal,
    self_normalized=True,
)
estimate = phx.integration.integrate(
    field,
    phx.integration.expectation(probability),
    plan,
    key=jr.key(3),
)
```

Importance materialization retains raw target-to-proposal log ratios. Log weights are
normalized with a log-sum-exp calculation only during reduction. Diagnostics include
the estimated normalizer, normalizer error, entropy, coefficient of variation,
maximum normalized weight, effective sample size, finite-weight counts, and full
log-weighted moment diagnostics.

Self-normalization changes the estimand: it is a ratio estimator, not an unbiased
substitute for an ordinary importance estimate. Strict support handling is the only
supported policy. Built-in distributions combine support metadata with deterministic
target-quantile checks and report `PROPOSAL_SUPPORT_FAILURE`. Custom distributions
must provide truthful `support`, `contains`, and `icdf` semantics; black-box support
cannot be inferred exactly from finite samples.

For external weighted samples, use `weighted(...)`; this API accepts raw log
weights, explicit sample axes, masks, target mass, support validity, and
producer-owned stratum, pair, replicate, and ancestry IDs. Set
`independent=True` only when the sampled units genuinely have independent
provenance. Otherwise Phydrax returns the estimate and weight diagnostics but
deliberately leaves `error_estimate=None`. Effective sample size diagnoses
weight degeneracy; it never certifies independence. Use `from_samples(...)`
separately to attach authoritative component-measure weights to an existing
structured point batch.

## External discrete and weighted measures

`discrete(...)` and `weighted(...)` are already-materialized targets. They take
no integration plan and consume no random key:

```python
import phydrax.axes as cx
import jax.numpy as jnp

nodes = cx.AxisArray(jnp.asarray([0.0, 0.5, 1.0]), dims=("node",))
weights = cx.AxisArray(jnp.asarray([0.25, 0.5, 0.25]), dims=("node",))
target = phx.integration.discrete(nodes, weights, axes="node")
estimate = phx.integration.integrate(lambda x: x**2, target)

samples = cx.AxisArray(
    jnp.arange(2 * 4, dtype=jnp.float64).reshape((2, 4)),
    dims=("case", "particle"),
)
log_weights = cx.AxisArray(jnp.zeros((2, 4)), dims=("case", "particle"))
empirical = phx.integration.weighted(
    samples,
    log_weights,
    sample_axes="particle",
    independent=False,
)
means = phx.integration.integrate(lambda values: values, empirical)
```

Named weight fields make reduced and retained axes explicit. A target may
reduce several sample axes at once; every other weight axis is retained.
Masks are evaluated per retained slice. An empty slice reports
`NO_VALID_SAMPLES`, an included invalid log weight reports `INVALID_WEIGHTS`,
and an included nonfinite value reports `NONFINITE_INTEGRAND`. Masked or
zero-weight nonfinite values do not poison a valid reduction.

`normalized=True` computes a weighted mean. With `normalized=False`, supplied
`target_mass` scales the normalized mean to a known physical mass; without
`target_mass`, raw log weights define the ordinary sample-mean estimator.
Self-normalization, known-mass scaling, and raw-weight estimation are distinct
estimands.

## Trajectory, filtering, time, and spatial measures

Producer adapters expose existing stochastic and spatial objects without
resampling them:

```python
trajectory = phx.stochastic.StochasticTrajectory(
    jnp.asarray([0.0, 0.4, 1.0]),
    jnp.arange(2 * 3 * 4, dtype=jnp.float64).reshape((2, 3, 4)),
    realization_axes=("path",),
    realization_shape=(2,),
    state_axes=("space",),
    realizations=(None,),
)
marginal = phx.stochastic.trajectory_measure(trajectory, mode="marginal")
path = phx.stochastic.trajectory_measure(trajectory, mode="path")
time = phx.stochastic.time_measure(trajectory, rule="trapezoid")

marginal_mean = phx.integration.integrate(lambda states: states, marginal)
time_integrals = phx.integration.integrate(path.samples, time)
path_expectation = phx.integration.integrate(time_integrals.value, path)

space_axis = phx.discretization.FourierAxisSpec(4).materialize(0.0, 1.0)
spatial_discretization = phx.discretization.TensorSpectralDiscretization.from_axes(
    (space_axis,)
)
space = phx.integration.spatial_measure(
    spatial_discretization,
    spatial_dims="space",
)
spatial_integrals = phx.integration.integrate(path.samples, space)
```

For a `ParticleFilterResult` named `filter_result`,
`phx.uq.particle_posterior_measure(filter_result)` returns a weighted target;
integrating a particle observable against it retains case and filtering-time
axes.

Marginal trajectory measures retain time and mask failed states independently.
Path measures exclude an entire path after any failed saved state. IID standard
errors are enabled only when trajectory realization metadata declares distinct
independent path units. Missing, antithetic, coupled, or shared-noise metadata
suppresses the standard error.

`time_measure(...)` uses each path's saved schedule and supports left-point and
trapezoid rules on strictly increasing irregular times. Validity masks must be
contiguous prefixes; fewer than two active nodes produce
`NO_VALID_SAMPLES`. `spatial_measure(...)` reuses deterministic physical
quadrature, including separable tensor-grid weights, and reports fixed
diagnostics. Particle posterior measures retain physical case and filtering
time axes, preserve ancestry, mask failed steps and particles, and always
suppress IID uncertainty because filtering particles are dependent.

Reductions compose without a fused product abstraction. For a stochastic
field, reduce space first, then sampled time, then complete paths. Each stage
retains every axis needed by the next stage and contains failures through its
mask and status.

## Sparse grids and product plans

A `SparseGridPlan` couples scalar axes through a weighted total-degree Smolyak
index set. For dimension `d`, level `L`, and positive anisotropy `a`, Phydrax uses

`{alpha in N_0^d : sum(a[j] * alpha[j]) <= L - 1}`.

The bounded default is a nested Clenshaw--Curtis sequence with one midpoint at
axis level zero and `2**level + 1` nodes afterward:

```python
plan = phx.integration.SparseGridPlan(
    3,
    5,
    anisotropy=(1.0, 1.5, 3.0),
)
```

Anisotropy accepts finite positive real values. Smaller values refine an axis
more aggressively. Node identity is structural, so reuse between nested levels
does not depend on rounded floating-point coordinates.

Standard-normal reference measures use normalized Gauss--Hermite rules:

```python
normal = phx.domain.ProbabilityDomain(
    phx.uq.Normal(2.0, 0.5),
    label="z",
)
plan = phx.integration.SparseGridPlan(
    1,
    5,
    axis_rules="gauss-hermite",
)
mean_square = phx.integration.integrate(
    normal.Function("z")(lambda z: z**2),
    phx.integration.over(normal.component()),
    plan,
)
```

For mixed products, pass one rule per coupled axis. `"clenshaw-curtis"` supports
bounded scalar factors and bounded uniform-reference probability factors.
`"gauss-hermite"` requires a `ProbabilityDomain` whose distribution declares a
standard-normal reference transform. Built-in `Normal` and `LogNormal`
distributions provide that transform.

The deterministic error indicator is the difference from the immediately
coarser level. It is reported as
`error_kind="sparse-grid-level-difference"` and is not a statistical standard
error. Diagnostics separately report current and previous node counts, the
number of nonzero tensor terms, and the resolved axis rules.

Sparse grids support interior scalar/probability factors and fixed slices;
boundary selectors require a boundary-capable fixed plan.

!!! warning "Node-count migration"
    Multivariate sparse grids now use the conventional one-point
    Clenshaw--Curtis base rule. Existing constructors remain valid, but node
    locations, evaluation counts, and output ordering differ from releases that
    started every axis with both endpoints. Output ordering was never a public
    contract.

Use `ProductIntegrationPlan` when factor groups need different methods:

```python
plan = phx.integration.ProductIntegrationPlan(
    {
        ("x", "y"): phx.integration.SparseGridPlan(2, 4),
        "t": phx.integration.FixedQuadraturePlan(phx.integration.GaussLegendreRule(8)),
    }
)
```

Axis groups must be disjoint and cover every non-fixed label exactly once. Fixed
labels need no plan. Deterministic product factors require interior selectors;
Monte Carlo and QMC factors also accept selectors with an exact reference
transport, including interval boundaries.

Separate stochastic groups form a tensor-product estimator. Phydrax reports no
single-realization standard error for that dependent Cartesian sample; group the
labels under one joint stochastic plan when a paired joint design is intended.
Replicated randomized-QMC tensor products report uncertainty across independent
full-product replicates. Mixed deterministic/stochastic products preserve each
stochastic axis until deterministic factors have been integrated out.

Product plans honor `target.axes`: only selected factor axes and their geometry
corrections are reduced. Control variates are supported by direct Monte Carlo and QMC
plans, but are rejected inside product factors rather than silently ignored.

## Mapped reference cells and CAD boundaries

`mapped(reference_rule, mapping, jacobian)` handles arbitrary supplied
reference-to-physical maps. `CellQuadraturePlan` selects the reference rule used for
the mapped realization.

Supplying `target_mass=` makes that mass authoritative: mapped weights are rescaled
to it, and diagnostics report the same physical mass.

CAD geometries expose chart atlases internally. Boundary lowering maps reference
nodes through every segment or face chart, multiplies by chart Jacobians, and honors
trim masks. Measure-zero chart seams are not sampled twice. For analytic geometry,
physical boundary weights and normals are derived from the geometry's measure
partition.

## Three-dimensional spherical multipoles

`LaplaceMultipolePlan3D` prepares a bounded spherical-harmonic FMM for
`1/(4*pi*r)`. `execution="level_octree"` prepares a
`phydrax.discretization.spatial.AdaptiveOctree` over the reference sources: a
cell is subdivided while it holds more than `source_leaf_occupancy` sources and
lies above `depth`, and targets are located in its leaves at evaluation. Its
adaptive-FMM U/V/W/X interaction lists keep one cell of clearance for sources
displaced by up to `maximum_reference_displacement`; `far_interaction_capacity`
bounds each of the V, W, and X lists and `near_interaction_capacity` the U list.
`execution="plane_dual"` prepares separate compact Morton source and target
planes, conservatively pads their reference node bounds by
`maximum_reference_displacement`, and freezes the resulting far/near routes.
Both realizations preserve arbitrary source/target supports, exact near P2P,
the orthonormal Condon--Shortley `(ell,m)` layout, source-normal dipoles,
separate far/near values, stale-topology behavior, and the geometric
truncation bound.

`translation_route="dense"` (the default) applies M2M, M2L, and L2L by
equivalent-charge projection on a prepared spherical quadrature.
The dense route checks the quadrature, economy factorization and translation table against `maximum_coefficient_bytes` before setup; a rank-deficient table cannot represent the declared harmonic modes.
`translation_route="rotation"` instead rotates each displacement onto the
polar axis with the shared spherical rotation substrate, applies the exact
axial translation coefficients of the same orthonormal complex `(ell,m)`
layout, and rotates back; it allocates no projection quadrature. It supports
expansion orders 0 through 8 and finite displacements up to `1e8`. M2L refuses
coincident centers (radius below `1e-8`), while zero-shift M2M and L2L are exact
identities with their analytic displacement derivatives. Derivatives with
respect to centers, positions, and strengths are exact on and near the polar
axis. Resource evidence includes the translation tables and workspace. The
Helmholtz and modified Helmholtz plans refuse the rotation route. Rotation
translations apply Wigner blocks and axial tables directly to coefficient
vectors, so per-pair workspace grows with the cube of the order rather than its
fourth power, and far M2L runs in bounded event batches. Compilation is much
cheaper than for the dense route at moderate and high orders; strength
derivatives can be slower, so the dense route remains the default.

The prepared adaptive-octree action executes:

```text
P2M -> M2M -> (V) M2L + (X) P2L -> L2L -> L2P
                        + (W) M2P + (U) exact near P2P.
```

`far_local` returns far-only local expansions centered at the requested target
centers, including the W-list contributions converted by M2L.

Plane routes own source and target capacities independently. Queue, far, and
near capacities are fixed at preparation; exhaustion invalidates the complete
evaluation rather than consuming truncated routes. Source/target positions and
strengths remain branchwise differentiable within the accepted reference
envelope. Morton ordering, membership, opening, and route identity are
piecewise-constant topology.

```python
plan = phx.operators.LaplaceMultipolePlan3D(
    reference_sources,
    lower,
    upper,
    reference_targets=reference_targets,
    depth=3,
    expansion_order=5,
)
prepared = plan.prepare()
result = prepared.evaluate(source_positions, strengths, target_positions)
```

```python
plane = phx.operators.LaplaceMultipolePlan3D(
    reference_sources,
    lower,
    upper,
    reference_targets=reference_targets,
    depth=3,
    expansion_order=5,
    maximum_reference_displacement=0.02,
    execution="plane_dual",
    source_leaf_occupancy=8,
    target_leaf_occupancy=8,
    plane_coarsening_factor=4,
)
prepared = plane.prepare()
```

`HelmholtzMultipolePlan3D` uses the outgoing
`exp(1j*k*r)/(4*pi*r)` convention. `ModifiedHelmholtzMultipolePlan3D` uses the
decaying `exp(-kappa*r)/(4*pi*r)` convention. Both accept the same plane policy.
For wave-aware routes, `maximum_plane_node_argument` bounds the physical
node radius multiplied by `k` or `kappa`; unresolved nodes are opened to exact
near completion. Complex values retain native JAX real-objective JVP/VJP
semantics; the route topology remains nondifferentiable.

`evaluate_laplace_layer_multipole_3d` and
`prepare_laplace_qbx_far_local_3d` accept either prepared execution route.
They preserve density/weight conversion, source-normal orientation, requested
QBX center translation, and far-only ownership. Singular BEM quadrature,
trace/jump terms, and QBX near correction remain outside this executor.

## Scale-normalized Cartesian particle FMM

`CartesianExpansionSpace` enumerates the graded three-dimensional
multi-indices through order seven. `CartesianFMMOperators` implements the full
P2M, M2M, M2L, L2L, L2P, and softened P2P chain. Multipoles and locals are
normalized by a finite power-of-two node radius, so translations use
dimensionless shifts and degree-wise scale ratios instead of unbounded powers
of physical coordinates.

`UniformFMMPlan` applies these operators to free-space softened particle
gravity through a compact Morton plane schedule. Its geometric opening angle
accepts nonoverlapping node pairs of unequal size; unopened leaf pairs receive
exact P2P completion. The default deterministic reduction orders contributions
by stable route identity. `fast` and `compensated` accumulation are explicit
alternatives.

Ordered P2M uses the existing leaf-slot rows and native sparse reduction.
L2L and L2P broadcast through distinct child/particle ownership, so their
transposes sum cotangents within bounded owner rows rather than issuing
unordered duplicate-index GPU additions. On the qualified B200 runtime,
deterministic and compensated float32/float64 primal, strength JVP, and strength
VJP evaluations replay bitwise within the same compiled program, including
after evaluating changed strengths. The fast route retains its unordered
arithmetic semantics; cross-program or cross-device bitwise equality is not
implied. Prepared fields and plan identities are unchanged.

```python
tree = phx.solver.ParticleOctreePlan3D((1.0, 1.0, 1.0), 8).prepare(
    positions,
    masses,
)
fmm = phx.solver.UniformFMMPlan(
    1.0,
    phx.solver.CartesianExpansionSpace(5),
    softening=0.01,
    opening_angle=0.5,
)
result = fmm.evaluate(tree)
```

`result.fmm_evidence` reports expansion order, opening angle, every
required/allocated interaction capacity, per-pass work counts, node scale
range, accumulation policy, and completion. Capacity exhaustion invalidates
the complete result rather than evaluating a truncated traversal.

Near and far work run through the shared `phydrax.sparse` streamed relation
owner. Accepted near leaf pairs and far node pairs are prepared once as
receiver-major bounded fragments; each fragment evaluates its leaf-pair
messages (softened potential and gradient for every target particle) or far
M2L messages and accumulates them with the selected `accumulation` policy into
the receiver, so particle-pair and far-message working storage is bounded by
the fragment, not by the near or far capacity.

Select the optional Pallas near-field realization with
`execution_backend="pallas", pallas_interpret=False` for compiled CUDA
execution. Each Pallas program owns one receiver leaf: it loads the target
particles once, walks the fragment's ordered source leaves, applies masks and
self exclusion, evaluates the softened kernel (or the erfc split kernel of a
`short_range_scale` plan, through CUDA libdevice), accumulates in registers with
the selected policy, and stores once. `phx.backends.pallas_spatial_availability()`
is its availability boundary. On CPU, explicitly select `pallas_interpret=True`
for the semantic interpreter; compiled CPU, TPU, and ROCm execution are refused,
as are mixed or unsupported floating dtypes. The kernel's JVP is the JAX
reference of the same bounded fragment, so potential and gradient cotangents
and mixed derivatives are exact; derivative passes execute that JAX reference.
This does not change the whole-FMM orientation below: `evaluate` supports
reverse-mode differentiation, not JVP. The JAX realization remains the default;
no speedup is implied by selecting Pallas.

The whole FMM has a rematerializing custom VJP: the forward pass does not
retain an ordinary JAX tape for every tree pass, and the backward pass rebuilds
the accepted numerical operator before applying its pullback. Morton ordering,
node membership, and opening decisions remain piecewise-constant topology;
positions and masses remain differentiable within the accepted branch.

`evaluate_monopole` exposes the same pass chain as a signed Laplace monopole
field. `prepare_structure` builds the position-dependent part once as a
`PreparedUniformFMMStructure`: the Morton plane schedule and sorted point
order, the dual-tree far/near lists, and their prepared streamed relations.
Each `evaluate_monopole(structure, strengths)` call consumes only
the strength vector and returns a `LaplaceMonopoleFieldResult` with
`potential[i] = G * sum_{j != i} q[j] / sqrt(|x[i] - x[j]|**2 + eps**2)` over
active sources and `gradient[i]`, the true derivative of `potential[i]` with
respect to `x[i]`. The gradient is the acceleration `evaluate` returns for
masses equal to `q`. Strengths are signed, so zero-net and dipole-like source
sets are valid; inactive rows are zero. `G` and `eps` are the plan's
`gravitational_constant` and `softening`. The result carries the same
`CartesianFMMResourceEvidence`. Capacity exhaustion, an active point outside
the box, or a failed stream sets `successful` to false and invalidates the
payload; it is not raised and never reported as a usable zero field. The
structure is a PyTree whose metadata is static, so a matrix-free Krylov solve
can close over it inside `jax.jit` and `lax.while_loop` and refresh strengths on
every iteration. The gravity route `evaluate` composes the same preparation and
kernel. Plans with `short_range_scale` are refused. On a fixed prepared
structure, strength refreshes and forward- and reverse-mode strength
differentiation use this same field route.

`refresh_structure(previous, positions, box_size=..., depth=...)` returns a
`UniformFMMStructureTransition`. When the plane schedule refits without
reordering (unchanged membership, activity, IDs, and canonical order) and every
retained far pair still satisfies the opening criterion under current geometry,
the interaction topology and prepared streams are reused (`reused_topology`);
otherwise the structure is rebuilt (`rebuilt`). A refit and a fresh build can
choose different valid far/near partitions. Plans with a short-range cutoff
rebuild whenever positions move, because pairs omitted by the cutoff are not
re-examined. A failed candidate never replaces the accepted structure.

```python
plan = phx.solver.UniformFMMPlan(
    1.0, phx.solver.CartesianExpansionSpace(5), softening=0.01
)
structure = plan.prepare_structure(positions, box_size=(1.0, 1.0, 1.0), depth=8)
field = plan.evaluate_monopole(structure, strengths)
refreshed = plan.evaluate_monopole(structure, new_strengths)
```

The Cartesian particle FMM is free-space only. `TreePMPlan` may select a
`UniformFMMPlan` prepared with matching `short_range_scale` and
`short_range_cutoff`; its high-order Cartesian M2L then evaluates the same
erfc/Gaussian short-range complement used by Barnes--Hut. TreePM mesh
calibration remains the authority for the combined periodic force.

`PeriodicEwaldForcePlan` retains `real_space_execution="direct_shells"` as its
default reference. The explicit `screened_radius` route uses bounded
Morton-radius relations over the declared finite image set and `real_cutoff`.
It reports real-pair capacity and fails closed on overflow. It does not claim
an infinite-image real-space tail certificate beyond the selected finite image
set and reciprocal truncation.

## Estimate contract and failures

Every `IntegrationEstimate` contains:

- `value`: a `phydrax.axes.AxisArray`, or an integrand-matching PyTree of fields, preserving
  non-integrated output axes and dtypes;
- `status` and `successful`;
- `num_evaluations`;
- `error_estimate` and `error_kind`, when the method justifies them;
- typed method-specific `diagnostics`;
- `provenance` identifying the method, target kind, and realization.

Inside compiled code, branch with JAX control flow on the array-valued `status` or
`successful` fields. Convert a concrete status to a message only outside compiled
execution:

```python
ok = estimate.successful
message = phx.integration.status_message(estimate.status)
```

`IntegrationStatus` distinguishes non-finite integrands, invalid normalization mass,
invalid bounds or weights, exhausted adaptive budgets, proposal-support failures, and
unsampled strata. A deterministic rule never fabricates a variance estimate from its
node values.

## Integral functionals

`phx.terms.IntegralFunctional` accepts an integration target and an explicit
realization source. Use `fixed(realization)` to reuse one materialization,
`per_step(target, plan)` to materialize from each evaluation key, or
`caller(target)` to require a caller-supplied realization. Raw signed integral
functionals are added directly to `FunctionalSolver`; residual penalties remain
nonnegative.

The local, nonlocal, spatial, and time-convolution operators under
`phx.operators` remain field-transform operators. They are separate from the global
measure-aware integration API described here.

## Adaptive epochs and declared transports

Use `AdaptiveStratifiedEstimator` or `AdaptiveImportanceEstimator` when an
`IntegralFunctional` has a signed integrand. The solver freezes the population
for a complete optimizer update; absolute values are refinement scores only.
Use `BreakpointDiscoveryPlan` for bounded numerical candidates, and inspect its
overflow/nonfinite evidence rather than treating candidate kinds as singularity
proofs. Use `AdaptiveCubaturePlan` for coupled finite products and
`prepare_adaptive_sparse_grid` for eager dimension-adaptive Smolyak topology.

Probability axes expose one validated `reference_transport`. Uniform and
standard-normal reference rules must match that object exactly; empirical,
discrete, mixed, or undeclared dependent laws require weighted/discrete targets
or an explicit certified transport.

Per-collocation temporal solves use `TemporalCollocationQuadraturePlan`, which
keeps static capacity, active masks, solver identity, and failure evidence in
the ordinary integration lifecycle.
