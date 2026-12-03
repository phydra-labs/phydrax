# Solvers and training

This guide explains how `FunctionalSolver` evaluates losses and how `solve()` updates parameters.

[Native projector Monte Carlo](guides_projector_monte_carlo.md) has its own
prepare/initialize/step/solve state machine, explicit energy/inverse-energy
units, and committed raw histories. It is not functional minimization, VMC,
TDVP, or quantum jumps. Continuation uses the same solve entry point;
checkpoint reads require a caller-prepared template, and capacity enlargement
uses an explicit resource-only restart relation with the same physical draws.

## Functional minimization versus trajectory integration

`FunctionalSolver` and the differential backend solve different problems:

| Path | Computes | Typical use |
| --- | --- | --- |
| `FunctionalSolver` | Parameters minimizing residual, data, integral, and model-loss terms | PINNs, inverse problems, variational objectives |
| `solve_differential` | One finite-dimensional ODE/SDE trajectory (`backend:native`) | Numerical reference solves, differentiable simulation |
| `solve_markov_cubature` | One deterministic positive weighted approximation of an SDE law | Weak moments, distribution propagation, deterministic objectives |
| `solve_differential_ensemble` | Coupled SDE trajectories with retained realization provenance | Process uncertainty, stochastic transition data |
| `solve_projector_monte_carlo` | Bounded sparse signed/complex ground-state coefficient projection | Native self-adjoint lattice columns, complete annihilation, physical ratio estimators |

An SDE is specified by `DifferentialProblem` with one or more named `WienerTerm`
objects and an explicit `phx.stochastic.WienerRealization` (backed by Phydrax's
native `VirtualBrownianTree`). The problem declares coefficient shapes and
Itô/Stratonovich semantics. The realization owns a global support interval,
Brownian root key, sample shape, approximation tolerance, Lévy-area level, and
optional noise-basis identity. Reusing it over subintervals, models, or
discretizations queries the same global paths.

The default deterministic solver is native `phx.solver.Tsit5()` with
`phx.solver.PIDController` and `OnlineBinomialAdjoint()` (supporting both bounded
`max_steps` and unbounded `max_steps=None` with `checkpoints >= 1`). The default
Itô and Stratonovich methods are fixed-step `phx.solver.Euler()` and
`phx.solver.EulerHeun()`, so `dt0` is required. Phydrax validates interpretation,
basis, support, fixed-step tolerance, and Lévy-area contracts before integration.
Pass native `phx.solver` solvers (`Heun`, `Bosh3`, `Dopri5`, `Dopri8`,
`ReversibleHeun`, `ImplicitEuler`, `Kvaerno3`--`Kvaerno5`, `KenCarp3`--`KenCarp5`,
`Sil3`, `SemiImplicitEuler`, `LeapfrogMidpoint`, `SSPRK33`, `SSPRK54`,
`ItoMilstein`, `StratonovichMilstein`, `SRA1`, `ShARK`), controllers
(`ConstantStepSize`, `StepTo`, `PIDController`, `ClipStepSizeController`),
events (`DifferentialEvent`, `DifferentialEventCondition`,
`SteadyStateCondition`), and adjoints (`OnlineBinomialAdjoint`,
`FrozenScheduleReplayAdjoint`, `ForwardModeAdjoint`, `BacksolveAdjoint`,
`ImplicitAdjoint`) directly. Optional external Diffrax solvers remain available
via `pip install "phydrax[diffrax]"` and `solver=phx.solver.DiffraxMethod(...)`.

Pass `dense=True` to either integration function when states must be evaluated between
saved times. `DifferentialSolution.evaluate(query_times)` accepts arbitrarily shaped
shared query arrays and returns `sample_shape + query_shape + state_shape`; dense data
is not retained by default.

### Deterministic weak-law propagation

`solve_markov_cubature` propagates a finite positive law instead of sampling
independent trajectories. At every active interval of a `TemporalMesh`, a
`GaussianCubatureRule` branches each retained state, and
`PolynomialRecombination` reduces the expanded law while preserving standardized
total-degree polynomial moments. The retained capacity is fixed at trace time:
for state dimension `d` and recombination degree `p`, it is
`comb(d + p, p)`, including the mass constraint. The expanded capacity is that
number times the increment or path count.

```python
import jax.numpy as jnp
import phydrax as phx

mesh = phx.discretization.TemporalMesh.uniform(
    0.0,
    1.0,
    8,
    role="driver",
)
problem = phx.solver.DifferentialProblem(
    lambda time, state, args: jnp.zeros_like(state),
    jnp.asarray([0.0]),
    t0=0.0,
    t1=1.0,
    wiener_terms=(
        phx.solver.WienerTerm(
            "noise",
            lambda time, state, args: jnp.ones(state.shape + (1,)),
            (1,),
            structure="additive",
        ),
    ),
)
plan = phx.solver.MarkovCubaturePlan(
    mesh,
    phx.integration.GaussianCubatureRule(1, 3),
)
law = phx.solver.solve_markov_cubature(problem, plan)
second_moment = phx.integration.integrate(
    lambda states: states[..., 0] ** 2,
    law.measure(),
)
```

The default `weak-euler` method is weak order one. It supports Itô problems and
additive Stratonovich problems. `method="stratonovich-flow"` instead drives the
declared additive or commutative Stratonovich vector fields along a
degree-three-certified `WienerCubaturePathData`; `flow_substeps` controls the
fixed RK4 integration within each path segment. General/noncommutative
Stratonovich noise is rejected because straight degree-three paths do not carry
the required area information.

Recombination freezes discrete support indices under differentiation and solves
the selected moment system again for the tangent calculation. Points and
continuous weights therefore retain finite JAX derivatives without pretending
that pivot changes are smooth. `maximum_expanded_particles`, feature/storage
limits, terminal status, per-step mass/moment residuals, numerical rank, minimum
weight, and retained/expanded counts make every resource and validity boundary
explicit. Inactive temporal intervals hold the law and record no expansion.
This deterministic law has no Monte Carlo standard error; discretization and
finite-degree cubature error remain numerical error.

### Array state geometry

`DifferentialProblem(state_geometry=...)` keeps the usual vector-field signature
`(time, state, args) -> state-shaped array`, while declaring that the array lies
on a constrained state space. Metrix supplies Euclidean, embedded, pointwise,
special-orthogonal, and symmetric-positive-definite geometries. A nontrivial
geometry validates the initial state and requires a geometric solver:

```python
import jax.numpy as jnp
import phydrax as phx

geometry = phx.metrix.SpecialOrthogonalStateGeometry(3)
omega = jnp.array([[0.0, -0.4, 0.2], [0.4, 0.0, -0.1], [-0.2, 0.1, 0.0]])
problem = phx.solver.DifferentialProblem(
    lambda t, rotation, args: rotation @ omega,
    jnp.eye(3),
    t0=0.0,
    t1=2.0,
    state_geometry=geometry,
)
solution = phx.solver.solve_differential(
    problem,
    save_times=jnp.linspace(0.0, 2.0, 21),
    solver=phx.solver.RKMK(geometry),
    dt0=0.05,
    dense=True,
)
```

`GeometricEuler` and `RKMK` integrate deterministic dynamics. RKMK requires an
exact local pullback; an `EmbeddedStateGeometry` must therefore supply explicit
inverse-retraction and pullback callables. `CommutatorFreeSolver` executes an
explicit `CommutatorFreeTableau` only when the geometry declares a shared
trivialization (the built-in Euclidean and SO(n) geometries). SPD(n) uses RKMK
rather than the commutator-free solver. `SRKMK` is the explicit Stratonovich
solver for nontrivial geometry. Generic Itô geometry is intentionally rejected
rather than approximated by projection.

SO(n) supports exponential and Cayley retractions. The exponential
`inverse_retract` uses a degree-63 Cayley/atanh series and accepts only a Cayley
spectral radius strictly below 0.5; it explicitly rejects points outside that
numerically justified local neighborhood. The Cayley pullback uses its analytic
inverse differential; the exponential pullback solves every leading batch
element independently, normalizes its right-hand side, and applies a
differentiable matrix-free solve of the exponential JVP with zero absolute
tolerance, dimension-scaled Krylov cycles, and fixed \(O(n^2)\) workspace per
state. It recomputes each relative differential residual and rejects a
nonconverged solve. Neither solver pullback depends on the logarithm cutoff.
SPD(n) uses a symmetric
congruence/exponential retraction. Dense
interpolation and root-finding events evaluate through the same retraction, so
queried states remain on the declared state space.
`DifferentialSolution.state_geometry_id`, `solver_id`, and `resolved_method`
record geometry and numerical-method provenance.


`DifferentialSolution.to_predictive()` converts an ensemble to a
`PredictiveField` whose leading sample axis is labeled `process`. This label means
intrinsic stochastic forcing. Time-step or spatial-discretization error is
`numerical` uncertainty and is not estimated or inserted automatically. Spatial
SDE/SPDE models must expose a finite-dimensional semidiscretization and a declared
noise basis.

See [API → Solver → Differential equation integration](api/solver/differential.md)
for the complete shape, replay, and result contract.

## Neural Galerkin field evolution

`solve_neural_galerkin` evolves a finite parameter subspace while measuring its
induced fields on fixed physical integration realizations. At each vector-field
evaluation inside `solve_differential`, it projects the requested physical field
rate onto the model tangent space.
`NeuralTangentSolvePolicy("rectangular")` uses direct weighted least squares;
`"gram"` solves the damped empirical Gram system and may use a prepared positive
preconditioner. The certified implicit adjoint solves the self-adjoint damped normal
system with `adjoint_linear_policy`: by default the Gram policy, or for the
rectangular formulation PCG with positive damping and MINRES without damping.

The metric realization is frozen for the complete `solve_differential` solve.
Resampling at internal Runge--Kutta stages would make the parameter vector field
stochastic and invalidate ordinary adaptive-step error semantics. The native
temporal solver owns stepping, save times, dense parameter interpolation
(`NativeDenseInterpolation`), outer `TemporalStatus`, and adjoints. Phydrax audits
the tangent solve independently at every saved node; internal RK stages do not
expose their inner linear diagnostics.

```python
problem = phx.solver.NeuralGalerkinProblem(
    {"u": field},
    rate,
    (phx.solver.FieldProjectionMetric("u", realization),),
)
result = phx.solver.solve_neural_galerkin(
    problem,
    time_grid,
    tangent=phx.solver.NeuralTangentSolvePolicy(damping=1e-6),
    dense=True,
)
```

`result.functions_at(i)` reconstructs one valid saved node.
`functions_at_time(t)` is available only with `dense=True`; it uses native dense
interpolation of the parameter ODE and therefore retains the declared
parameterization. Backsolve adjoints, changing collocation populations, and soft
essential-boundary penalties are not supported in the initial contract. Use exact
enforcement when an essential condition must hold throughout the tangent evolution.

`trace_characteristics` likewise delegates backward feet to `solve_differential`
through increasing pseudo-time. `solve_characteristic_projection` samples query
points, traces their feet, freezes the pulled-back prior field values, and projects
each macro time slice with `FunctionalSolver`. A user-supplied wrap owns periodic
coordinates; invalid feet are never clipped silently.

## What `FunctionalSolver` does

A `FunctionalSolver` is a lightweight orchestrator that holds:

- `functions`: a mapping `{name: DomainFunction}` of the current fields,
- `terms`: one ordered collection of training penalties and signed objectives,
- `evaluation_terms`: optional held-out terms used only for diagnostics and logging,
- model-level losses attached to models with `model.add_model_loss(...)` or a custom
  model `__loss__` hook, and
- optional `enforcement`: a compiled `EnforcementProgram` that replaces raw fields
  with ansatz functions satisfying selected conditions.

The training functional is the sum of training-term losses and attached model
losses:

$$
\mathcal J = \sum_i \ell_i + \sum_k r_k.
$$

`evaluation_terms` are evaluated against the same current ansatz functions, but
they do not contribute to `loss(...)`, gradients, optimizer state, or best-model
selection. Use them for validation folds, held-out cases, or non-training
diagnostics.

## Loss evaluation (`loss(...)`)

When you call `solver.loss(key=...)`:

1) If an enforcement program is configured, it transforms the current `functions`
   mapping into *ansatz functions* via `solver.ansatz_functions()`.
2) The provided PRNG key is split into independent subkeys for terms and model losses.
3) Each training term is evaluated and the scalar losses are summed.
4) Model-level losses attached to the raw trainable models are evaluated and added.

Additional keyword arguments are forwarded to each term's `.loss(...)`.
The `iter_` keyword, when present, is also forwarded to model losses.

Raw objective terms may be negative. `IntegralFunctional` integrates its density
without squaring it; use this for energy/Ritz minimization, not for a residual penalty.

### Sampled term materialization

Terms derived from `AbstractSamplingTerm` own two stages:

1. `sample(key=...)` materializes an immutable batch of paths, labels, particles, or
   derivative probes;
2. `loss(..., batch=batch)` evaluates the current model on that batch.

For Optax training, `FunctionalSolver` performs stage 1 once per optimizer update,
outside `filter_value_and_grad` and the compiled loss. The identical batch is reused
for every value, gradient, line-search, and same-update parameter-view evaluation.
This prevents differentiation through Monte Carlo target construction and prevents
an optimizer population from silently receiving different targets within one update.
Native distribution evolution likewise materializes one batch per population update.

Fixed sampled terms return the same batch on every call and are the default for
common-random-number comparisons. Resampled terms receive deterministic fresh
subkeys each update. Multiple sampled terms receive distinct subkeys. Keep probe
counts, path counts, and other batch-shape policy fields fixed during one JIT-compiled
run.

Some sampled losses are signed estimators of nonnegative mathematical quantities. In
particular, a randomized-residual U-statistic can be negative on one finite batch even
though its expectation is a squared residual. Do not use the noisiest training draw
for `keep_best` selection. Prefer fixed probes for deterministic optimization or an
independent validation objective whose estimator matches the model-selection
criterion.

## Model losses

Use model losses for parameter-space penalties that are not residuals over a domain,
such as spectral penalties, norm targets, sparsity penalties, or architecture-specific
regularization. These losses are evaluated once per distinct raw model in
`solver.functions`; if two fields share the same model object, its model loss is not
double-counted.

For existing Phydrax models, attach a scalar penalty with `add_model_loss(...)`:

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import phydrax as phx

model = phx.nn.models.MLP(
    in_size=2,
    out_size="scalar",
    width_size=32,
    depth=2,
    key=jr.key(0),
).add_model_loss(
    lambda m: (jnp.linalg.norm(m.layers[0].weight) - 1.0) ** 2,
    weight=1e-4,
    label="unit_weight_norm",
)
```

The penalty callable receives the wrapped model as its first argument and may accept
keyword-only `key` and `iter_` arguments.

Custom model classes can instead implement `__loss__`:

```python
class MyModel(eqx.Module):
    weight: jax.Array

    def __call__(self, x, *, key=None):
        return self.weight @ x

    def __loss__(self, *, key=None, iter_=None):
        return 1e-4 * jnp.sum(self.weight**2)
```

During `solve(...)`, model losses contribute to gradients, optimizer state, and
best-model selection. When `log_terms=True`, structured training events include
them under `train/model_losses/...`, and TensorBoard uses the same scalar names.

## Exact enforcement

Exact enforcement is optional, but common when boundary, initial, or interior
conditions must hold by construction rather than through a penalty. Declare each
hard condition as an `EnforcementSpec`, compile the specifications once, and pass
the resulting `EnforcementProgram` to the solver:

```python
geom = phx.domain.Interval1d(-1.0, 1.0)
u = geom.Function("x")(lambda x: x[0])
functions = {"u": u}

component = geom.component()
interior_condition = phx.conditions.Residual("u", component, lambda value: value)
terms = (
    phx.terms.ResidualPenalty(
        interior_condition,
        phx.integration.per_step(
            phx.integration.mean_over(component),
            phx.domain.PointSampling(16),
        ),
    ),
)
boundary = geom.component({"x": phx.domain.Boundary()})
boundary_condition = phx.conditions.Dirichlet("u", boundary, target=0.0)
specs = (phx.enforcement.EnforcementSpec(boundary_condition),)
options = phx.enforcement.EnforcementOptions(gate_method="auto")
program = phx.enforcement.compile(
    functions,
    specs,
    options=options,
    key=jr.key(0),
)
solver = phx.solver.FunctionalSolver(
    functions=functions,
    terms=terms,
    enforcement=program,
)
```

The program is applied before scalar terms are evaluated, so every residual and
objective sees the same enforced fields. When there are no hard specifications
or interior anchors, pass `enforcement=None` rather than compiling an empty
program.

Geometry Dirichlet ansätze and preservation overlays use a dimensionless gate
derived from the certified boundary field. Set `gate_method` on
`EnforcementOptions`: `"auto"` selects an exact domain-specific profile for
intervals and hyperrectangles and the compact field transform for general
compiled geometry, `"global_r_equivalence"` selects the broad generic
transform, and `"compact"` makes the fallback explicit.
`gate_saturation_fraction` and `gate_linear_fraction` configure only the compact
transform.

Neumann, Robin, Sommerfeld, and traction ansätze use a compact dimensional
factor whose outward boundary derivative is one. Certified level sets are first
locally normalized by their gradient magnitude; signed-distance fields already
have the required local jet. A high-order compact saturation is exactly linear
near the boundary and bounds the interior amplitude. The factor gradient is the
outward unit normal at regular boundary points and inherits the field
certificate's piecewise regularity elsewhere.

`EnforcementSpec` infers derivative requirements from standard Neumann, Robin,
absorbing, and initial conditions. A custom transform must declare its
`DerivativeRequirement` values explicitly. The compiler uses these orders when
constructing later initial and interior overlays, preserving boundary
derivatives through the declared order.

See [API → Solver → Exact enforcement](api/solver/enforcement.md) for
the compiler, specification, anchor, and program APIs.

## Training (`solve(...)`)

`FunctionalSolver.solve(...)` runs an optimization loop over the parameters contained inside
`solver.functions`. Every array leaf has one declared role (see
[array roles](api/phydrax.md#array-roles-and-lanes)), and `solve(...)` splits the
function PyTree into three lanes:

- **parameters**: inexact arrays of parameter-owning models (for example stock
  `phydrax.nn` models, `EquinoxModel`, and `Domain.Parameter(...)`) and arrays
  declared with `parameter_field`,
- **model state**: arrays declared with `model_state_field`, carried unchanged by
  functional training because no functional objective returns a next model state,
- **fixed**: domains, observed data tables, fixed trajectory signals,
  hard-enforcement lookup tables, integer metadata, intentionally frozen models,
  arrays declared with `fixed_field`, and other fixed state.

This distinction matters for physics-data problems. Observed data may be a JAX
array so it can participate in JIT-compiled residuals, but it is not an optimizer
parameter and is excluded from gradients, optimizer state, target/EMA state, and
weight decay. Literal constant `DomainFunction` values are fixed; use
`Domain.Parameter(...)` when a scalar/vector coefficient should be optimized.

Roles are never inferred from dtype. An inexact array whose role is undeclared
(for example a raw `equinox.Module` field) makes `solve(...)` raise `ValueError`
before training, naming the entry and every undeclared path. Declare it with
`parameter_field`/`fixed_field`, wrap raw Equinox modules in `EquinoxModel`, or
pass an explicit `parameter_subspace`, which is itself the parameter declaration.
KFAC and `solve_linear_trial_space(...)` additionally require an empty model-state
lane.

Use `solver.partition_functions()` to inspect the exact `(parameters, model_state,
fixed)` lanes (`phydrax.combine_parameters` recombines them), or
`solver.trainable_functions()` when an external optimizer needs the parameters
PyTree shape.

### Optimizer support

`optim=` can be:

- an Optax `GradientTransformation` (standard first-order optimizers),
- an Optax `GradientTransformationExtraArgs` (line-search style optimizers),
- a Phydrax Riemannian optimizer,
- a native `OpenEvolutionStrategy`, or
- `phx.optim.kfac(...)` for supported quadratic residual objectives.

Optimizer selection changes only the numerical update backend. Every backend
receives the same run controls, objective state, prepared-evaluation contract,
reporting lifecycle, and final state replacement. Consequently, adaptive
collocation refreshes, stochastic payload reuse, term/data metrics, and
interruption handling do not depend on the optimizer family. `num_iter` is
validated before dispatch for every backend; zero is a no-op and negative values
are rejected.

Population methods requiring an explicit initial population, finite search
bounds, and selection semantics remain owned by
[`DesignConstraintSystem.search`](api/geometry.md#bounded-global-design-search).

### Optimizer evaluation parameters

Some gradient transformations (native `phydrax.optim` or optional Optax
transforms via `phydrax[ml]`) update raw training parameters but prescribe a
different parameter view for validation and model selection. Pass that
transformation as `evaluation_parameters(state, training_parameters)`. Gradients
and optimizer updates continue to use the raw parameters; diagnostics, best-state
selection, and returned functions use the transformed view. The transform must
preserve the parameter PyTree, leaf shapes, and dtypes.

```py
# Requires optional phydrax[ml] for optax.contrib.schedule_free
import optax

optimizer = optax.contrib.schedule_free(optax.sgd(1e-3), 1e-3)
solver = solver.solve(
    num_iter=1000,
    optim=optimizer,
    evaluation_parameters=optax.contrib.schedule_free_eval_params,
)
```

This contract is available for gradient-transformation optimizers, not distribution evolution.

### Iteration counter (`iter_`)

During training, the current epoch index is passed to each term's loss as `iter_`
(as a JAX scalar), so terms can implement schedules such as annealed weights.

### Prepared objective lifecycle

Every optimizer update first prepares one immutable objective realization. This
step selects the active training terms, samples explicit sampling terms,
materializes per-step integration sources, binds adaptive-collocation batches and
local weights, and assigns the evaluation keys and iteration value. Gradient
evaluation, line search, Riemannian candidate comparison, distribution-population
evaluation, and KFAC residual lowering consume that prepared object rather than
sampling independently.

Term values and data diagnostics are evaluated from the same prepared payload.
This keeps stochastic reporting consistent with the objective that produced the
update and prevents line-search or population size from changing the number of
random realizations. Adaptive populations remain persistent solver state and are
refreshed before preparation, recorded after an accepted optimizer update, and
settled once at run termination.

### Adaptive collocation sources

Sampling policy belongs to the integration source, not to a condition.
`phx.integration.adaptive(target, initial_plan, policy)` constructs an
`AdaptiveIntegration` source. Use it with `ResidualPenalty`; the residual condition
continues to describe only the fields, component, and operator:

```python
component = geom.component()
condition = phx.conditions.Residual(
    "u",
    component,
    lambda f: f,
)
```

Use `phx.sampling.collocation.RECOMMENDED_COLLOCATION_DEFAULTS` to inspect that
contract. When adaptive refinement is explicitly requested, R3 is the supported
general starting point. Support is declared by `COLLOCATION_POLICY_SUPPORT` and
`collocation_policy_support(...)`:

- **Stable:** fixed scrambled Sobol, periodic replacement, R3, and periodic
  separable sampling.
- **Conditional:** coreset collocation for residual-weighted, diversity-preserving
  paired points; RAR-D for sufficiently resolved oscillatory residuals; and
  hierarchical-axis refinement for nested coordinate-separable discretizations.

For production-style adaptive runs, separate proposal generation from solver
control with `controlled_collocation(...)`:

```python
policy = phx.sampling.collocation.controlled_collocation(
    phx.sampling.collocation.R3(
        refresh_every=25,
        sampler="sobol_scrambled",
        min_replace_fraction=0.1,
        max_retain_fraction=0.9,
    ),
    schedule=phx.sampling.collocation.RefreshSchedule(25),
    monitor=phx.sampling.collocation.ResidualMonitor(sampler="sobol_scrambled"),
    guard=phx.sampling.collocation.RefreshGuard(
        max_relative_regression=0.0,
        max_consecutive_rejections=2,
        suspension_steps=100,
    ),
    budget=phx.sampling.collocation.AdaptationBudget(
        max_candidate_evaluations=100_000,
        max_monitor_evaluations=25_000,
    ),
    anchors=phx.sampling.collocation.CoverageAnchors(0.25),
)
source = phx.integration.adaptive(
    phx.integration.mean_over(component),
    phx.domain.PointSampling(2_048, design="sobol_scrambled"),
    policy,
)
term = phx.terms.ResidualPenalty(condition, source)
solver = phx.solver.FunctionalSolver(functions={"u": u}, terms=[term])
```

The initial plan is a `PointSampling` or `GridSampling` plan. R3, RAR-D, and
periodic point replacement require a `PointSampling` plan with one integer sample
count. Adaptive refinement is opt-in. For fixed collocation, use an ordinary
per-step source and state the design directly:

```python
source = phx.integration.per_step(
    phx.integration.mean_over(component),
    phx.domain.PointSampling(2_048, design="sobol_scrambled"),
)
term = phx.terms.ResidualPenalty(condition, source)
```

`FunctionalSolver` detects training `ResidualPenalty` terms backed by
`AdaptiveIntegration`. It initializes one immutable population per such term,
refreshes eligible populations before optimizer updates, and materializes the
current batch and its local active weights as an integration realization for loss
evaluation. The trained solver retains those populations, so another `solve(...)`
call continues from the same state. Adaptive sources are not allowed in
`evaluation_terms`.

Controlled collocation maintains three distinct populations:

1. the mutable training population proposed by the wrapped policy,
2. a fixed independent monitor population used for acceptance and rollback,
3. an untouched test population owned by the application, never by the solver.

A proposed population is evaluated on the next eligible control step. Monitor
regression rejects and rolls it back; repeated rejection suspends adaptation for
the configured cooldown. `FunctionalSolver.solve(...)` settles any proposal still
pending after the final optimizer step without admitting another proposal. Coverage
anchors reserve a persistent low-discrepancy fraction of paired populations so
residual concentration cannot consume all global coverage. Monitor budgets reserve
the next validation evaluation before a proposal is admitted, so exhausting a
candidate or monitor budget cannot leave the final population unvalidated.

Use coreset collocation when an underresolved or localized residual repeatedly
concentrates ordinary residual-only selection. Delay selection until the network
residual is informative, retain an explicit global-coverage stratum, and validate
proposals independently:

```python
policy = phx.sampling.collocation.controlled_collocation(
    phx.sampling.collocation.CoresetCollocation(
        refresh_every=25,
        start_at=100,
        sampler="halton_scrambled",
        candidate_multiplier=8,
        exponent=0.5,
        uniform_fraction=0.5,
        minimum_ess_fraction=0.5,
        max_fill_distance_ratio=3.0,
    ),
    anchors=phx.sampling.collocation.CoverageAnchors(0.25),
)
```

Each refresh scores `candidate_multiplier × retained_count` points. `exponent=0.5`
turns the usual squared pointwise residual into residual-magnitude importance. The
score distribution is normalized before mixing it with the uniform distribution, so
`uniform_fraction` is dimensionless and does not depend on PDE units. If the mixture
would have less than `minimum_ess_fraction × candidate_count` effective samples, the
policy increases the effective uniform fraction and reports the adjustment.

Candidate coordinates are range-normalized on every refresh. With `kernel=None` (the
default), the policy constructs a shared `SquaredExponentialKernel` whose length
scale is the median nonzero pairwise distance of a bounded candidate subsample. Pass
any explicit `phx.kernels.AbstractPositiveDefiniteKernel` to use the same covariance
semantics as GP inference; for example,
`phx.kernels.Matern32Kernel(length_scale=0.25)` uses normalized-coordinate units.
The fill-distance guard rejects a proposal whose normalized candidate fill distance
exceeds `max_fill_distance_ratio` times that of the current population. Selection
validity, acceptance, MMD, requested and effective mixture fractions, importance ESS,
resolved stationary scales, fill distances, guard activation, candidate count, and
kernel-evaluation count are all exposed through solver data metrics.

The policy uses the ordinary `ControlledCollocationPolicy` monitor, rollback, budget,
and `CoverageAnchors` contracts. Its residual-derived sampling measure intentionally
changes the effective training distribution, so keep it conditional and compare it
against fixed low-discrepancy collocation on an untouched monitor and the physical
quantity of interest.

Choose the population representation first:

| Representation | Policies | Budget unit | Appropriate support |
| --- | --- | --- | --- |
| `PointBatch` | `PeriodicCollocation`, `R3`, `RARD`, `CoresetCollocation` | retained points and residual candidate evaluations | General pointwise PINNs |
| `GridBatch` | `PeriodicSeparableCollocation`, `HierarchicalAxisCollocation` | axis nodes **and** implied logical evaluations | Separable models and nested axis-aligned structure |

`RARD` is retained for oscillatory or distributed residual structure when the
candidate and training budgets are large enough to resolve the residual field.
Its inactive slots receive zero loss weight and are activated incrementally from
the residual-weighted candidate distribution. Use an independent monitor: the
method is not a low-budget default.

For a fixed-capacity axis hierarchy, use `NestedDyadicAxisSpec(...)` with
`initial_level=...` on every adaptive axis and select
`phx.sampling.collocation.HierarchicalAxisCollocation(...)`. Inactive nodes remain
in the static JAX shape but receive zero active weight; refreshes activate nested
nodes without recompilation. Hierarchical-axis proposals must be validation-gated:
activation can improve solution-grid error while worsening the independently
measured PDE residual.

When `log_terms=True`, adaptive diagnostics are appended to each training term:
refresh counters, point/logical/axis-node counts, effective sample size, active
counts, and candidate evaluation counts. Compare methods at equal **residual
evaluation** and **logical evaluation** budgets; equal retained point counts alone
are not an equal-cost comparison. Controlled policies additionally report refresh
attempts/accepts/rejections, monitor mean/RMS/maximum, suspension state, and
cumulative candidate, monitor, and training residual-evaluation counts.

Set `profile_adaptive=True` on `solve(...)` only when measuring the eager refresh
boundary. It device-synchronizes refresh and optimizer work and stores
`refresh_wall_time_seconds` and `optimizer_wall_time_seconds` in
`trained_solver.training_diagnostics`. Leave it disabled for ordinary training,
because synchronization changes execution timing.

### `jit` and `keep_best`

- If `jit=True`, the per-step update is JIT-compiled when using standard Optax optimizers.
  (Line-search optimizers are not JIT-wrapped.)
- If `keep_best=True`, the returned solver uses the best parameter set observed over all epochs
  (by objective value); otherwise it returns the final parameters.
- `train_term_sample_size=k` samples `k` training terms per gradient-optimizer step and
  rescales their losses to estimate the complete term sum. This is useful when
  terms have different static shapes, because JIT can compile smaller per-subset
  steps instead of one large graph containing every term.

### Logging and TensorBoard

`solve(...)` emits structured logging events and can independently write TensorBoard
metrics. PhydraX logging is disabled by default; configure a process-level sink and
enable it before training.

- `log_every`: `training.step.completed` cadence. The default `0` disables sampled
  step events.
- `log_terms`: include per-term and per-model-loss values in structured events and
  TensorBoard.
- `tensorboard_log_dir`: write TensorBoard event files.
- `tensorboard_every`: TensorBoard scalar cadence. By default it follows a positive
  `log_every`, otherwise it writes every iteration.

File sinks are owned by `phydrax.logging`, not by an individual solver:

```python
phx.config.configure(phx.config.LoggingConfig(enabled=True))
handler_id = phx.logging.add_json_sink("runs/example.events.jsonl")
try:
    trained = solver.solve(num_iter=200, log_every=10)
finally:
    phx.logging.remove_sink(handler_id)
```

Regression data-fit terms such as `SupervisedDatasetTerm`,
`RaggedTimeSeriesDataTerm`, or `TrajectoryCaseDataTerm` report:

- `data_accuracy`: `1 - data_relative_l2_error`
- `data_relative_l2_error`: prediction-target relative L2 error
- `data_rmse`: root mean squared prediction-target error

`SupervisedClassificationTerm` instead reports classification evidence from the
exact prepared mini-batch:

- `data_negative_log_likelihood`
- `data_accuracy`
- `data_brier_score`
- `data_effective_weight`
- `data_valid`
- `data_status`

Multilabel terms report `data_binary_accuracy`,
`data_effective_label_weight`, and `data_observed_label_count`; ordinal terms add
expected rank and rank mean absolute error. Soft targets omit hard accuracy and
report cross-entropy plus target entropy. Focal terms continue reporting ordinary
NLL/Brier alongside focal risk.

Dense, trajectory, graph, and operator classification keep case and support
reductions separate. Statistical means divide by active observation mass; physical
integrals preserve the geometry/trajectory/query quadrature measure. Overlap terms
form sufficient statistics over one frozen support before taking a Dice, Jaccard, or
Tversky ratio. They are never averages of independent pointwise overlap values.

When ragged trajectory data is enforced with
`phx.enforcement.enforce_ragged_time_series(...)`, the data is part of the ansatz
rather than a loss term. Train with physics penalties only, and put a
`RaggedTimeSeriesDataTerm` in `evaluation_terms` if diagnostics are required. Use
`interpolation="cubic_hermite"` when the physics residual needs second time
derivatives.

TensorBoard writes aggregate training scalars under `train/...`, training-term
scalars under `train/terms/...`, and evaluation-only term scalars under
`eval/terms/...`.

```python
solver = solver.solve(
    num_iter=200,
    optim=phx.optim.adam(1e-3),
    seed=0,
    log_every=10,
    tensorboard_log_dir="runs/example",
    tensorboard_every=1,
)
```

View the run with:

```bash
tensorboard --logdir runs
```

## Training and evaluation data terms

Use index-scoped empirical terms for held-out validation. For ordinary row-wise
data, split the row indices and pass the training term through `terms` and the
validation term through `evaluation_terms`:

```python
import jax.numpy as jnp
import jax.random as jr
import phydrax as phx

rows = jnp.asarray([[0.0], [0.2], [0.4], [0.6], [0.8], [1.0]])
targets = 1.0 + 2.0 * rows[:, 0]
domain = phx.domain.DatasetDomain(rows)
train_idx, val_idx = phx.data_utils.train_test_split_indices(
    domain.size,
    test_fraction=0.2,
    key=jr.key(0),
)

train_data = phx.terms.SupervisedDatasetTerm(
    "u",
    domain.component(),
    targets,
    sampling=phx.domain.PointSampling(32, design="uniform"),
    indices=train_idx,
    label="train_data",
)
val_data = phx.terms.SupervisedDatasetTerm(
    "u",
    domain.component(),
    targets,
    sampling=phx.domain.PointSampling(32, design="uniform"),
    indices=val_idx,
    label="val_data",
)
```

For ragged trajectories, use `case_indices=...` on
`RaggedTimeSeriesDataTerm` or `TrajectoryCaseDataTerm`. The split is by dataset
row, so all observations from a held-out trajectory remain held out.

## Minimal example

```python
import equinox as eqx
import jax.random as jr
import phydrax as phx

geom = phx.domain.Interval1d(0.0, 1.0)

# Trainable scalar field u_theta(x)
model = phx.nn.models.MLP(
    in_size=1,
    out_size="scalar",
    width_size=16,
    depth=2,
    key=eqx.internal.doc_repr(jr.key(0), "jr.key(0)"),
)
u = geom.Model("x")(model)

layout = phx.domain.SampleLayout((("x",),))
component = geom.component()

# A toy residual that encourages u(x) ≈ 0 in Ω.
condition = phx.conditions.Residual("u", component, lambda f: f)
source = phx.integration.per_step(
    phx.integration.mean_over(component),
    phx.domain.PointSampling(128, layout=layout),
)
term = phx.terms.ResidualPenalty(condition, source)

solver = phx.solver.FunctionalSolver(functions={"u": u}, terms=[term])
loss0 = solver.loss(key=eqx.internal.doc_repr(jr.key(0), "jr.key(0)"))
solver = solver.solve(num_iter=20, optim=phx.optim.adam(1e-3), seed=0)
loss1 = solver.loss(key=jr.key(1))
print(loss0, loss1)
```
