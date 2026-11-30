# Nonlinear systems

## Scope and contracts

`phydrax.nonlinear` owns nonlinear algebraic systems, fixed-point iterations,
nonlinear preconditioning, full-approximation multigrid, variational inequalities,
and implicit root derivatives. Optimization remains in `phydrax.optim`; continuation
and bifurcation workflows remain in `phydrax.continuation`.

A root workflow has four explicit pieces:

1. `NonlinearSystemProblem` defines the residual, optional auxiliary output, and
   accepted-state validity predicate.
2. `JacobianPolicy` selects automatic JVP/VJP actions, sparse derivatives,
   directional finite differences, or an explicit operator supplied by the caller.
3. an `AbstractNonlinearMethod` supplies iteration and globalization semantics.
4. `NonlinearTermination` supplies residual, step, work, and divergence limits.

The returned `NonlinearResult` always carries a portable status, residual, numerical
work diagnostics, capabilities, and provenance. A finite trial rejected by a validity
predicate is distinct from a nonfinite evaluation. A failed inner linear solve is
also distinct from line-search or trust-region rejection.

`NonlinearTermination.maximum_linear_iterations` is a hard aggregate inner-work
budget. Newton methods pass the remaining allowance into each prepared native
Krylov solve, so the last admissible solve cannot overrun the outer contract.
`NonlinearTermination.maximum_residual` optionally caps the scale-aware
absolute-plus-relative residual threshold. Composed solvers use this bound when an
outer acceptance contract is stricter than the caller's standalone stopping rule.
`NewtonForcingPolicy` chooses a constant or Eisenstat--Walker relative tolerance
without rebuilding the prepared linear plan. `JacobianRefreshPolicy` independently
selects every-step, periodic, stagnation, or globalization-rejection refresh.

`NonlinearPrecisionPolicy` separates stored state and residual dtypes from
accumulation, convergence-decision, and returned-output dtypes. Newton line-search
merits, trust-region geometry, residual norms, and final certification use the
resolved accumulation and decision precisions without promoting the iterated state.
Widened inner products support Euclidean or diagonal `ArraySpace` pairings and
Euclidean `PyTreeSpace` pairings; unsupported custom pairings fail before execution.
Prepared solves retain the policy identity across refresh, and every
`NonlinearResult` records both that identity and effective precision evidence.

!!! example
    ```python
    import jax.numpy as jnp
    import phydrax as phx


    problem = phx.nonlinear.NonlinearSystemProblem(
        lambda state, args: {
            "temperature": state["temperature"] ** 2 - args,
        },
        problem_id="positive-square-root",
        validity=lambda state, residual, auxiliary, args: (
            state["temperature"] >= 0.0
        ),
    )
    result = phx.nonlinear.root(
        problem,
        {"temperature": jnp.asarray(1.0)},
        method=phx.nonlinear.NewtonKrylov(),
        termination=phx.nonlinear.NonlinearTermination(
            absolute_residual=1e-10,
            relative_residual=0.0,
        ),
        args=jnp.asarray(2.0),
    )
    assert bool(result.successful)
    ```

## Newton methods and linear coordinates

`NewtonKrylov` uses a residual-merit Armijo search. `NewtonTrustRegion` accepts a
step through agreement between the physical residual norm and its local linear
model. Both reuse the symbolic linear-solve plan across accepted Jacobian refreshes.
Their default Jacobian is matrix-free and their default linear method is restarted
GMRES.
When the linear policy declares `RecyclingPolicy`, Newton carries the immutable
GCRO-DR state between inner solves and refreshes retained operator images after
numeric Jacobian updates.

A nonlinear state and residual may use different PyTree containers while still having
the same coordinate dimension. Phydrax then rebases the Jacobian action onto one
canonical coordinate space while preserving its matrix-free JVP/VJP actions. It does
not materialize a dense Jacobian or change the requested linear method. Unequal
coordinate dimensions are rejected; large structured problems may instead expose
compatible state/residual spaces or supply a deliberate sparse or preconditioned
linear policy.

Automatic Jacobian actions accept the native linearization storage policy:
`JacobianPolicy(linearization_policy=phx.linalg.LinearizationPolicy("rematerialize"))`.
The default `"store"` retains derivative intermediates; `"rematerialize"` recomputes
the same automatic derivative to keep prepared and refreshed root storage small.
Neither choice changes the physical residual or switches derivative sources.
`policy_id` is a deterministic fingerprint of the derivative source, applicable
finite-difference step or sparse plan, explicit provider's qualified source location,
and linearization storage policy; dynamic provider/state arrays remain numerical data.

`RootLineSearch` and `RootTrustRegion` expose every globalization constant. Domain
rejections, nonfinite trials, accepted/rejected steps, Jacobian preparations, linear
iterations, and refresh counts are returned in `NonlinearDiagnostics`.

For repeated solves with unchanged spaces and derivative structure, split symbolic
selection from numerical refresh:

```python
prepared = phx.nonlinear.prepare_nonlinear(
    problem,
    {"temperature": jnp.asarray(1.0)},
    method=phx.nonlinear.NewtonKrylov(),
    args=jnp.asarray(2.0),
)
first = phx.nonlinear.solve_prepared_nonlinear(prepared)

changed = phx.nonlinear.NonlinearSystemProblem(
    problem.residual_function,
    validity=problem.validity_function,
    problem_id=problem.problem_id,
)
refreshed = phx.nonlinear.refresh_nonlinear(
    prepared,
    changed,
    {"temperature": jnp.asarray(1.0)},
    args=jnp.asarray(3.0),
)
second = phx.nonlinear.solve_prepared_nonlinear(refreshed)
```

Refresh preserves the linear template and plan IDs while replacing the residual,
Jacobian actions, initial state, and numeric linear state. Changed problem identity,
spaces, derivative structure, or unsupported nonlinear methods are rejected rather
than replanned. Per-call termination overrides may tighten work limits without
changing the prepared artifact.

## Finite nonlinear updates and composition

A complete solve and a finite update have different contracts. An
`AbstractNonlinearUpdate` may apply a Newton step, Picard correction, FAS cycle,
or subdomain sweep without claiming that the resulting state is a root.
`NonlinearUpdateResult.applied` means that bounded work produced a finite,
physically valid proposal; only a complete `NonlinearResult` can certify
convergence.

`plan_nonlinear_update`, `prepare_nonlinear_update`,
`refresh_nonlinear_update`, and `apply_prepared_nonlinear_update` bind the
physical state/residual spaces and retain update history or prepared linear
state. Work controls are checked before an indivisible update. Arbitrary
callables enter this lifecycle only through `FunctionNonlinearUpdate`.

`AbstractNonlinearUpdate` is the neutral `ACCELERATOR` component slot
(`slot_semantic_id="phydrax.nonlinear.update"`), and
`FunctionNonlinearUpdate` is its canonical callable and learned
implementation. Its `function(state, args)` is a stateless operation or a
callable module held as a dynamic child, so a learned model inside it keeps its
PARAMETER arrays. Every `AbstractArrayModel` in the callable is bound to the
update slot, and `component_contracts()` returns the bound contracts; a
`ComponentBinding` with another authority is rejected. A model declaring ports
cannot be a bare child: the callable binds it with its own owner ports,
`bind_component(model, AbstractNonlinearUpdate, owner_ports=...,
port_mapping=...)`. Capabilities derive
from the models' execution and derivative contracts: a host-only model makes
the update non-JIT and a stopped or input-nondifferentiable model makes the
action non-differentiable. A proposal is never trusted. Application evaluates
the original problem at the current state and the candidate and reports
`APPLIED` only when the candidate and its residual are finite and
`problem.valid` accepts them; an out-of-domain proposal is `DOMAIN_REJECTED`.
`NonlinearRichardson` and `NonlinearGMRES` keep their native globalization,
re-evaluating the original residual of every trial state, so a learned
proposal can accelerate a solve but cannot certify one.

```python
class LearnedCorrection(phx.StrictModule):
    network: phx.nn.models.MLP

    def __call__(self, state, target):
        return state + self.network(target - state)


update = phx.nonlinear.FunctionNonlinearUpdate(
    LearnedCorrection(network), update_id="learned-correction"
)
method = phx.nonlinear.NonlinearRichardson(update)
```

Initial states follow the same rule. `select_initial_state(problem, baseline,
provider, args=args)` asks a `phydrax.linalg.AbstractInitialGuessProvider`
for `provider.propose(args, baseline)`, evaluates the original residual at the
proposal and at the native `baseline`, and returns the proposal only when
`problem.valid` accepts it with a strictly smaller residual norm (or when the
baseline itself is invalid). Selection is one decision per state: the residual
norms and validity are scalars, and every state leaf follows it. The returned
state is stopped, and its `InitialGuessDiagnostics` record both residual norms,
proposal validity, the accepted branch, and the provider identity, exactly as a
linear solve reports `result.initial_guess`. Any nonlinear method, including
`implicit_root_result`, can start from the selected state.

`CompositeNonlinearUpdate` supports static multiplicative, weighted additive,
and safeguarded residual-optimal composition. Every child is evaluated from
the declared base state, its result remains component evidence, and the
combined candidate is independently evaluated against the original physical
problem. `NonlinearRichardson` adds physical-residual Armijo globalization.
`NonlinearGMRES` accepts a typed update rather than an untracked callable.

`NonlinearSubdomain` declares state and residual restrictions, correction
prolongation, one local residual, and a typed local update.
`NonlinearAdditiveSchwarz`, `NonlinearMultiplicativeSchwarz`, and
`NonlinearGaussSeidel` preserve this topology under JIT and certify the global
residual after local work. `ASPIN` uses additive Schwarz as a left nonlinear
preconditioner and prepares local dense Jacobian inverses for reuse within each
outer approximate-Jacobian action. Its nested local work is explicitly marked
as incompletely countable.

## Lagged linear updates

`LaggedLinearSolveUpdate` refreshes a declared linear operator `B(state)` and
solves `B(state) direction = -residual(state)`. This defines the local affine
model `residual(state) + B(state) direction` without probing the nonlinear
residual at zero. The operator must preserve its source, target, identity, and
symbolic structure across numeric refreshes; all linear work routes through
`phydrax.linalg`.

The update only returns a finite, physically valid proposal. Compose it with
`NonlinearRichardson` for physical-residual Armijo globalization or with another
typed update graph. Root success is always certified against the original
`NonlinearSystemProblem`, never against the lagged model. A lagged operator is
therefore an approximate primal model or preconditioner, not a replacement for
the exact Jacobian in an implicit derivative.

Stationary `PicardUpdate` applies one fixed preconditioned residual correction.
`LaggedLinearSolveUpdate` is distinct: its operator is rebuilt from the current
state while its prepared symbolic linear plan is retained.

## Fixed points and nonlinear acceleration

`FixedPointProblem` represents `state = mapping(state, args)`. Its
`as_nonlinear_problem()` conversion exposes the canonical residual
`mapping(state, args) - state` to Newton and implicit-root methods without
changing the problem identity. Conversion is explicit: partitioned coupling
retains its declared sweep and simultaneous-root semantics.

`PicardIteration` and `FixedPointIteration` provide relaxation. A finite initial
fixed point succeeds after one mapping evaluation and zero iterations.
`AndersonAcceleration(kind="type-i" | "type-ii")` limits its effective history
to `min(history, coordinate_dimension)`. Both variants use the damped update
`raw - (S + damping * Y) * coefficients`, where `S` and `Y` are state and
fixed-point-residual secants. Type I solves the Hermitian cross-secant system;
Type II solves the regularized rectangular least-squares problem directly,
without forming normal equations. Coefficient solves and mapping evaluations
are counted exactly. Conditioning, residual growth, and nonfinite candidates
restart the fixed-capacity history.

`FixedPointIteration(acceleration=AitkenRelaxation())` applies one bounded
Irons–Tuck scalar to the complete fixed-point increment. With
`r_k = mapping(x_k) - x_k` and `delta = r_k - r_{k-1}`, it computes
`omega_k = -omega_{k-1} * Re(vdot(r_{k-1}, delta)) / Re(vdot(delta, delta))`,
then advances `x_{k+1} = x_k + omega_k * r_k`. The first step uses
`initial_relaxation` (default `1.0`). Bounds must be finite and satisfy
`0 < minimum_relaxation <= initial_relaxation <= maximum_relaxation`;
their defaults are `0.05` and `1.5`. A zero denominator or nonfinite candidate
retains the previous coefficient, followed by clipping. Additional damping is
refused: Aitken requires `damping=1.0`.

Aitken uses one mapping evaluation per step after the initial evaluation and
performs zero coefficient solves. It allocates no Anderson history. One scalar
applied to a PyTree assumes commensurate or nondimensionalized coordinates.
`diagnostics.acceleration_restarts` counts safeguard retentions for Aitken,
versus history restarts for Anderson; ordinary clipping is not a retention.
Fixed-point methods expose terminal iteration evidence, not per-step coefficients.
Each new solve starts fresh increment/coefficient history.

`FixedPointProblem(mapping, evaluation_work=True)` declares a mapping that returns
`(mapped_state, work)`, where `work` is a fixed-structure PyTree of non-negative
integer arrays: the owner-reported work of that one evaluation.
`FixedPointIteration` sums it over every evaluation it executes, including the
initial evaluation and the unaccelerated re-evaluations of safeguarded Anderson steps,
and returns the exact total in `NonlinearResult.evaluation_work`, consistent with
`diagnostics.residual_evaluations`. Methods that only call `mapping()`, including
`SteffensenIteration` and residual conversion, do not account the work and report
`evaluation_work=None`; partitioned coupling uses this channel to count the
participant work of rejected interface iterates.

`SteffensenIteration` provides elementwise Aitken/Steffensen acceleration and
falls back to the ordinary mapped point when the accelerated residual is worse
or the denominator is singular. Fixed-point termination is the physical norm
of `mapping(state) - state`; convergence of an acceleration coefficient solve
is never treated as fixed-point convergence.

## Nonlinear preconditioning

Left and right nonlinear preconditioners have separate contracts:

- a left preconditioner maps a physical residual into a declared residual space;
- a right preconditioner maps a latent state into the physical state before residual
  evaluation.

`LeftPreconditionedSystem` and `RightPreconditionedSystem` retain both coordinate
spaces and reconstruct the physical result explicitly. Phydrax validates source,
target, state, and residual structures before iteration; it does not infer an
isomorphism from equal flattened sizes.

Every transformed solve returns the reconstructed physical state, physical residual,
physical auxiliary output, and a separate `NonlinearTransformationEvidence` record.
Success therefore certifies the original problem. A transformed residual may not
hide a nonfinite or invalid reconstructed physical root.

## Full approximation scheme

`FASHierarchy` is an immutable sequence of `FASLevel` objects. Every level declares
its nonlinear operator, restriction, prolongation, smoother, and coarse solve.
`FASCyclePolicy` selects V, W, or F traversal with explicit visit counts. `fas_cycle`
returns residual reduction, level visits, coarse solves, transfer counts, and a
portable status. `FASNonlinearPreconditioner` exposes the same hierarchy through the
nonlinear-preconditioner interface.

FAS uses the full-approximation coarse equation, including the tau correction. It is
not a linear correction scheme with nonlinear labels.

## Variational inequalities and complementarity

`VariationalInequalityProblem` combines a nonlinear map with explicit `Bounds`.
`SemismoothNewton` solves a natural-map or Fischer--Burmeister residual with a
configurable `GeneralizedDerivativePolicy`. Infinite one-sided bounds are
handled without invalid arithmetic.

`feasibility="allow-infeasible"` retains the ordinary semismooth Newton path.
`feasibility="preserve-box"` projects every trial before operator evaluation,
so an operator whose mathematical domain is the box never receives an
out-of-domain state. The accepted and returned state is exactly projected.

`prepare_variational_inequality`, `refresh_variational_inequality`, and
`solve_prepared_variational_inequality` separate compilation from repeated
solves. Refresh permits new finite bound values but rejects changed
unbounded/lower/upper/box/fixed topology.

`ComplementarityCertificate` reports lower/upper feasibility, natural residual,
Fischer--Burmeister residual, active sets, and finiteness separately. A loose
nonlinear residual tolerance cannot turn an infeasible point into a successful
VI result; final success requires the complementarity certificate as well.

`fischer_burmeister_map(value, operator_value, bounds, derivative_policy=...)`
evaluates the box Fischer--Burmeister residual directly, for callers that
assemble their own complementarity rows. A leaf is zero exactly where the value
is feasible and the operator value is nonnegative at an active lower bound,
nonpositive at an active upper bound, and zero in the interior. Fixed entries map
to `value - lower` and unbounded entries map to the operator value.

## General root selection

Scalar equations use `ScalarRootProblem`. Certified bracket methods include
`Bisection`, `Brent`, `Ridder`, and `TOMS748`; safeguarded Newton and Halley
retain the bracket while consuming analytic or automatic derivatives.

Vector systems expose complementary local and global strategies:

| Problem evidence | Recommended method |
|---|---|
| small, smooth, accurate second derivatives | `VectorHalley` |
| smooth square system | `NewtonKrylov` or `NewtonTrustRegion` |
| repeated solve with stable Jacobian | `Chord` |
| expensive or unavailable Jacobian | `Broyden` or `DFSANE` |
| difficult basin or ill-conditioned start | `PseudoTransient` |
| deterministic fallback graph | `RobustRoot` |
| one capability-selected native attempt | `FastRoot` |

`RootPolyalgorithm` shares one physical work budget across attempts, retains
every attempt in `NonlinearResult.attempts`, and hands the best physical state
forward. The first selected method owns the initial residual evaluation.
Subsequent Broyden, pseudo-transient, and DF-SANE attempts consume the retained
residual and auxiliary value without evaluating them again. Consecutive Newton
attempts additionally retain the prepared Jacobian, symbolic linear template,
numeric refresh state, and Krylov recycling state; attempt-local counters and
globalization controls are reset before execution. Provenance reports residual
reuse and prepared handoff counts. `FastRoot` likewise selects from the state
dimension before residual preparation, so capability selection does not add a
hidden evaluation. Fallbacks are never hidden.

`NonlinearWorkBudget` carries traced residual, validity, derivative, setup,
linear, preconditioner, and local-update limits. `NonlinearAttemptEvidence`
forms a fixed-topology component tree. Multiplicative compositions truly
short-circuit: later components return zero-work skipped evidence and perform
no residual or local-solver work.

## Iteration evidence

`root(..., iteration=plan)` emits typed nonlinear diagnostics at accepted or
attempt granularity for native Newton line-search and trust-region methods.
Records distinguish rejected globalization attempts and retain inner linear
status/work without executing host callbacks inside the nonlinear loop.
Device stop rules are honored only after an accepted state and return
`NonlinearStatus.USER_STOPPED` unless the final physical residual certificate
already passes.

Other root methods, scalar roots, and fixed-point solvers currently expose
terminal evidence only and reject a stronger requested granularity before
execution. Prepared Newton solves accept the same plan for complete or
single-step execution.

## Scaling, precision, batching, and sharding

`NonlinearScalingPolicy` and `scale_root` prepare a fixed diagonal coordinate
map and return a `ScaledRootSystem`. The public initial state and returned
state, residual, and auxiliary output remain physical. Solver-coordinate state,
residual, and iteration details remain separately available through
`NonlinearTransformationEvidence`.

Scaled roots map residual, step, residual-cap, and divergence stopping limits
through finite norm-equivalence bounds, then independently certify the final
root in the original residual-space norm. Euclidean and coordinate-diagonal
physical pairings are supported; a pairing without finite diagonal bounds is
rejected rather than solved under unverifiable tolerances. Physical
`linear_setup`, tangent setup, and adjoint setup routes are composed with
matrix-free state/residual scale operators. Scaling preparation performs one
physical residual evaluation outside the subsequent `root` work budget.

State and residual scales are positive real PyTrees with the physical leaf
shapes, including for complex physical states. Scaling changes solver
coordinates, not the physical success contract. Use the original problem's
residual-space pairing to define any physical component weighting.

The canonical `NonlinearPrecisionPolicy` controls state, residual/model,
direction, accumulation, decision/certificate, linear-solve, and output roles.
Its embedded `MixedPrecisionPolicy` is composed into native linear plans rather
than bypassing `phydrax.linalg`. `MixedPrecisionRootExecution(precision,
defect_correction_steps=0)` iterates in model precision, re-evaluates the
original problem in certificate precision (typically `float64`), and retains
the model solve as nested precision and transformation evidence. When
`defect_correction_steps > 0` and the initial certificate-precision residual
does not yet pass tolerance, `MixedPrecisionRootExecution` runs up to
`defect_correction_steps` outer certificate-precision (`float64`)
defect-correction sweeps: each sweep evaluates the exact certificate-precision
residual defect, solves for a correction direction through a model-precision
JVP linearization in `phydrax.linalg`, safeguards the step with certificate-
precision backtracking line search and validity checks, and accumulates the
state update in certificate precision. Diagnostics aggregate inner model-solve
and outer defect-correction work, `component_evidence` records
`"defect-correction-enabled"`, and an uncertified final residual reports
`TRANSFORMATION_CERTIFICATION_FAILED`.

Pure guarded residual batching substitutes a valid lane reference only for
declared mapped operands. Shared numerical parameters remain unmapped, explicit,
and active in forward and transpose derivatives; they acquire no broadcast axis
or reference-index operations. Empty branches remain guarded, and effectful
refusal callbacks retain native selected-lane ordering.

`SmallRootKernel` is a fixed-work, masked, batched dense-Newton kernel for small
array systems. Completed batch members stop updating independently.
`ShardedNonlinearPolicy` declares state/residual placement and whether norms are
local or collective; distributed semantics are never inferred from an array
that merely happens to be sharded.

### Component precision floor

`NonlinearPrecisionPolicy(components=...)` takes the bound `ComponentContract`
values of the learned or discretized components in the nonlinear work. `MODEL`,
`DISCRETIZATION`, and `SURROGATE` components define the residual and must declare
a `ComponentPrecisionContract`. `ACCELERATOR` and `DECISION` components never
raise the floor: the owner re-evaluates the residual that certifies their
proposals. `residual_floor(scale=None)` is the sum of the declared absolute and
relative (times the residual magnitude) evaluation-error floors of the
residual-defining components. The magnitude is `scale`, else the policy's
declared `residual_scale`. A declared `relative_error_floor` has no absolute value
without a magnitude, so it raises `ValueError` when neither is given. The floor is
`None` when no floor is declared. Machine epsilon is never substituted for an
undeclared floor, so the achievable tolerance comes only from declared floors.

`validate_tolerance(tolerance, residual_dtype=...)` rejects a positive absolute
tolerance below the component floor at the declared `residual_scale` or below
certificate precision epsilon. A relative component floor without a declared
`residual_scale` cannot certify any absolute tolerance and is refused. It also
rejects a residual-defining component whose compute dtype is coarser than the
residual dtype and that declares no error floor. Newton solves,
`prepare_nonlinear`, and prepared solves run with an overriding termination
validate the tolerance against the observed residual dtype before iterating. A
`model_dtype` distinct from the explicit state or residual dtype is accepted
only when a residual-defining component that computes in `model_dtype` records
its `cast_boundary_evidence`.

```python
surrogate = phx.bind_component(model, phx.ComponentAuthority.SURROGATE)
policy = phx.nonlinear.NonlinearPrecisionPolicy(components=(surrogate.contract(),))
tolerance = policy.residual_floor()  # None unless the model declares a floor

# A relative floor needs the declared residual magnitude it is relative to.
scaled = phx.nonlinear.NonlinearPrecisionPolicy(
    components=(surrogate.contract(),), residual_scale=10.0
)
```

## Solution-map derivatives

`SensitivityPolicy` selects implicit forward/reverse, unrolled, truncated, or
direct-loss-minimization semantics. `root_solution_jvp`,
`root_solution_vjp`, and `minimizer_solution_jvp` first certify that the
supplied state satisfies the declared residual or stationarity tolerance.
`SensitivityStatus.PRIMAL_FAILED` is returned before any derivative can be
accepted. `root_solution_second_jvp` preserves a failed first-order status
rather than relabeling it as a conditioning failure.

The final physical linearization is retained through
`prepare_linearization` and `JacobianLinearOperator`; directional actions and
solves do not construct a private dense Jacobian. The selected native linear
policy may still permit bounded materialization. Singular, ill-conditioned,
nonfinite, and failed derivative solves remain distinct
`SensitivityEvidence`. Evidence includes the primal residual norm and
tolerance, primal validity, native linear status, executed linear plan ID, and
the primal precision envelope.

## Implicit root differentiation

`implicit_root_result` runs the native nonlinear solve exactly once and returns a
`NonlinearResult` whose state, residual, and auxiliary output are evaluated at the
same accepted root. The state and user auxiliary leaves carry implicit JVP/VJP rules;
status, iteration counts, work diagnostics, provenance, and transformation evidence
remain nondifferentiable solver evidence. The explicit result therefore supports
differentiable downstream observables without discarding failure information.

`implicit_root` is the strict convenience form. It returns only the accepted state and
raises when the native solve is unsuccessful. It does not hide or repair failure; use
`implicit_root_result` when status-valued control flow or diagnostics are required.

Both entry points differentiate the mathematical root map through a fresh
linearized solve, not through nonlinear iteration history. They accept either
an ordinary problem/state/method contract or a `PreparedNonlinearSolve`, so a
caller can retain one symbolic linear template while refreshing runtime
parameters. `ImplicitRootDerivativePolicy` may select different tangent and
adjoint `LinearSolvePolicy` values; the adjoint defaults to the tangent policy,
and Newton methods supply their primal linear policy when no tangent policy is
declared. The primal method must declare
`capabilities.implicit_differentiation`; explicit tangent and adjoint policies do
not admit a method that declares it unsupported. Singular or incompatible derivative
systems fail through certified derivative solves instead of returning an unverified
gradient.

Before solving, the model components of a structured residual callable and of
`args` are admitted for the implicit root map. Each component needs classical
`C¹` value regularity near the root, or a `"branch-margin"` regularity condition,
under its bound authority (`MODEL` for a bare model). Its randomness must be
deterministic, evaluated in its inference state, or bound to one
`phydrax.FrozenRealization`; resampled or undeclared randomness is rejected. Newton
preparation applies the same randomness admission to the certified primal solve.
An opaque residual closure hides its components and is recorded as undeclared
determinism and regularity in `NonlinearResult.component_evidence`.

`implicit_fixed_point_result` is the fixed-point form. Its primal is one stopped
damped Picard, Anderson, or Aitken `FixedPointIteration` solve of
`state = mapping(state, args)`; it rejects any other method with `TypeError` and never switches to a Newton
primal. The accepted state is the root of `mapping(state, args) - state`, so tangent
and adjoint derivatives solve with `I - d mapping/d state` matrix-free. Fixed-point
iteration owns no linear policy, so `derivative_policy` must declare the tangent
`LinearSolvePolicy` (the adjoint defaults to it). The model components of a
structured mapping callable and of `args` pass the same `C¹` or `"branch-margin"`
regularity and randomness admission, and an opaque mapping closure is recorded as
`"mapping:determinism-undeclared"` and `"mapping:regularity-undeclared"`. Status,
diagnostics, provenance, and precision evidence are those of the primal iteration;
derivatives are meaningful only for a successful result, and differentiating a
failed iteration or an unresolved `I - d mapping/d state` system raises.

`implicit_root_output` attaches endpoint derivatives to an already-computed root
and output receipt. It returns the supplied `(root_state, receipt)` unchanged:
no second primal solve, output reconstruction, or numerical repair runs at this
boundary. The caller supplies the actual success evidence and owns the certified
endpoint and its physical/branchwise validity.

`arguments` carries active history and physical inputs. `residual_and_output`
evaluates the endpoint equations and output map together; one native
`PreparedLinearization` supplies both derivative actions at that point.
`root_space` declares the canonical coordinate-vector identity, and
`prepare_linear_solve` binds the owning prepared native solve to the resulting
operator. Forward and transpose actions reuse that preparation. A failed primal
or derivative solve refuses differentiation rather than returning zero or a
plausible tangent.

This boundary is appropriate when a partitioned primal has already converged
but sensitivities belong to different, jointly coupled endpoint equations.
Algorithmic tangents of the primal root/receipt are not the physical derivative;
the receipt's floating-point output tangent follows the supplied output map.
Array-bearing callbacks and spaces remain conditioned dynamic structure.

## Causal nonlinear recurrence

`CausalRecurrenceProblem` represents a fixed-length first-order recurrence as the
direct residual `state[t] - transition(parameters, state[t - 1], driver[t])`.
`solve_causal_recurrence` evaluates all local transitions concurrently and solves
the resulting affine temporal system with associative scans. The core contract is
one trajectory; consumers use `vmap` for physical cases.

`CausalNewton` supplies exact dense DEER or an explicitly identified quasi-Newton
linearization. `CausalLevenbergMarquardt` supplies ELK-style damping with
actual-versus-predicted reduction checks. Dense, diagonal, fixed-block, and
fixed-probe Hutchinson diagonal policies are available through
`CausalLinearizationPolicy`. Approximate linearizations alter only the proposed
direction: success is always certified by the direct recurrence residual.

The returned histories distinguish convergence, stagnation, nonfinite evaluation,
damping rejection, and exhausted work. Maximum steps never imply success.
The solved trajectory carries an exact implicit derivative: the backward pass solves
the exact reverse block-bidiagonal recurrence at the converged state and does not
differentiate through iteration counts, damping choices, or quasi-Newton probes.
Differentiating a failed solve raises instead of returning an approximate gradient.

Choose derivative execution explicitly with
`adjoint=CausalAdjointPolicy("action-scan")`. The default `"dense-associative"`
retains parallel temporal composition and admits its `T * d * d * itemsize`
transition stack against `maximum_dense_bytes` (64 MiB by default); it refuses
above the cap and names the two low-memory routes rather than silently switching.
`"action-scan"` uses exact sequential transition JVP/VJP actions without a dense
transition stack. `"checkpointed-action-scan"` uses the native block-checkpointed
scan, with `checkpoint_block_size` controlling recomputation. The public trajectory
and its tangent/cotangent remain horizon-sized outputs on every route.
`result.adjoint_route` and `result.adjoint_policy_id` record route and policy identity.
The benchmark `benchmarks.memory_causal_adjoint` records all routes' warmed latency
in one run and the observed crossover.

::: phydrax.nonlinear.CausalAdjointPolicy


::: phydrax.nonlinear.CausalRecurrenceProblem

---

::: phydrax.nonlinear.CausalLinearizationPolicy

---

::: phydrax.nonlinear.CausalNewton

---

::: phydrax.nonlinear.CausalLevenbergMarquardt

---

::: phydrax.nonlinear.CausalRecurrenceResult

---

::: phydrax.nonlinear.solve_causal_recurrence

## API reference

::: phydrax.nonlinear.NonlinearSystemProblem

---

::: phydrax.nonlinear.NonlinearTermination

---

::: phydrax.nonlinear.NonlinearPrecisionPolicy

---

::: phydrax.nonlinear.MixedPrecisionRootExecution

---

::: phydrax.nonlinear.NonlinearResult

---

::: phydrax.nonlinear.JacobianPolicy

---

::: phydrax.nonlinear.NewtonForcingPolicy

---

::: phydrax.nonlinear.JacobianRefreshPolicy

---

::: phydrax.nonlinear.PreparedNonlinearSolve

---

::: phydrax.nonlinear.prepare_nonlinear

---

::: phydrax.nonlinear.refresh_nonlinear

---

::: phydrax.nonlinear.solve_prepared_nonlinear

---

::: phydrax.nonlinear.NewtonKrylov

---

::: phydrax.nonlinear.NewtonTrustRegion

---
::: phydrax.nonlinear.AbstractNonlinearUpdate

---

::: phydrax.nonlinear.NonlinearUpdateResult

---

::: phydrax.nonlinear.PreparedNonlinearUpdate

---

::: phydrax.nonlinear.FunctionNonlinearUpdate

---

::: phydrax.nonlinear.select_initial_state

---

::: phydrax.nonlinear.LaggedLinearSolveUpdate

---

::: phydrax.nonlinear.NewtonStepUpdate

---

::: phydrax.nonlinear.CompositeNonlinearUpdate

---

::: phydrax.nonlinear.NonlinearRichardson

---

::: phydrax.nonlinear.NonlinearSubdomain

---

::: phydrax.nonlinear.NonlinearAdditiveSchwarz

---

::: phydrax.nonlinear.NonlinearMultiplicativeSchwarz

---

::: phydrax.nonlinear.NonlinearGaussSeidel

---

::: phydrax.nonlinear.ASPIN

---

::: phydrax.nonlinear.FixedPointProblem

---

::: phydrax.nonlinear.FixedPointIteration

---

::: phydrax.nonlinear.PicardIteration

---

::: phydrax.nonlinear.AndersonAcceleration

---

::: phydrax.nonlinear.AitkenRelaxation

---

::: phydrax.nonlinear.NonlinearScaling

---

::: phydrax.nonlinear.NonlinearScalingPolicy

---

::: phydrax.nonlinear.ScaledRootSystem

---

::: phydrax.nonlinear.scale_root

---

::: phydrax.nonlinear.NonlinearGMRES

---

::: phydrax.nonlinear.FASHierarchy

---

::: phydrax.nonlinear.FASCyclePolicy

---

::: phydrax.nonlinear.fischer_burmeister_map

---

::: phydrax.nonlinear.VariationalInequalityProblem

---

::: phydrax.nonlinear.SemismoothNewton

---

::: phydrax.nonlinear.PreparedVariationalInequalitySolve

---

::: phydrax.nonlinear.prepare_variational_inequality

---

::: phydrax.nonlinear.refresh_variational_inequality

---

::: phydrax.nonlinear.solve_prepared_variational_inequality

---


::: phydrax.nonlinear.NonlinearTransformationEvidence

---

::: phydrax.nonlinear.ImplicitRootDerivativePolicy

---

::: phydrax.nonlinear.implicit_root_result

---

::: phydrax.nonlinear.implicit_root_output

---


::: phydrax.nonlinear.implicit_root

---

::: phydrax.nonlinear.implicit_fixed_point_result

## Fixed-capacity local roots

`LocalRootPlan` and `VectorLocalRootPlan` solve bounded scalar or dense local systems
with device-side work limits and implicit-function derivatives. Dimensions one through
three use the tiny linear substrate; larger declared local systems use the native dense
linear runtime.

An implicit derivative requires an invertible local Jacobian. Scalar derivatives
below the declared `minimum_derivative`, and failed vector tangent solves, produce
nonfinite JVP/VJP values rather than a floored finite sensitivity. Root diagnostics
remain the owning convergence and conditioning evidence; finite primal values
alone do not certify an implicit derivative.

`VectorLocalRootPlan.solve_with_diagnostics(..., has_aux=True)` accepts a
residual returning `(residual, auxiliary)`. Newton and the implicit root remain
residual-only. One ordinary terminal evaluation supplies the diagnostic residual
and retains the auxiliary PyTree with its normal outer JVP/VJP/HVP; the diagnostic
Jacobian remains a separate residual-only forward derivative. This is suitable
for complete local constitutive candidate output that would otherwise be
recomputed again by the caller.
The callback must have one fixed output structure. The default remains the
two-result `(root, diagnostics)` interface.

::: phydrax.nonlinear.LocalRootPlan

---

::: phydrax.nonlinear.VectorLocalRootPlan

---

## Pseudo-transient continuation extensions

`PseudoTransient` supports local/state-dependent mass operators, defect-correction
linearization residuals, step relaxation hooks, stall detection, acceptance rules
(`PseudoTransientAcceptance`: `"monotone"` or `"linear-reduction"`), residual norm
references (`PseudoTransientNormReference`: `"initial"` or `"peak"`), and early
observable-settled termination via `ObservableSettledPolicy`. Enabling
`observable_settled` sets `capabilities().implicit_differentiation = False` because
stopping before residual convergence does not satisfy the implicit-function root
contract.

::: phydrax.nonlinear.ObservableSettledPolicy
