# Differential-algebraic equation integration

`phydrax.solver` integrates regular finite-dimensional implicit systems of the form

\[
F(t, y, \dot y, a) = 0
\]

on a declared `TimeGrid`. The implementation is native Phydrax: consistency and every
implicit stage use the prepared nonlinear and linear-solve lifecycles from
`phydrax.nonlinear` and `phydrax.linalg`, separate from the explicit/IMEX
`solve_differential` path.

This path covers regular index-one problems on either a declared fixed grid or an
adaptive accepted-step grid. It does not infer a differentiation index, reduce a
higher-index system, or handle events. Those capabilities require separate structural
and trajectory contracts rather than hidden heuristics in the integrator.

## System and structure

`DifferentialAlgebraicSystem` owns only the state-shaped residual and its invariant
metadata. Initialization and integration policy belong to the problem and solver.
`DAEStructure` declares differential/algebraic roles for variables and equations along
one component axis. For an unstructured state, use one role with
`component_axis=None`.

The residual, state, and state rate must all have `state_shape`. `state_scale`,
`state_rate_scale`, and `residual_scale` are independent positive, finite, real arrays
broadcast to that shape:

- state and state-rate scales define the coordinate weights used by consistency and
  BDF nonlinear solves;
- residual scale defines the equation weights used by convergence checks;
- none of the scales changes the raw value returned by `system(...)`.

`DifferentialAlgebraicSystem` also accepts an optional `InputLayout`. An autonomous
residual keeps the signature `residual(time, state, state_rate, args)`. An input-aware
residual uses `residual(time, state, state_rate, inputs, args)` and must be evaluated
with keyword-only `inputs`. Missing, extra, or incorrectly shaped inputs fail before
the residual runs. `from_mass_matrix` supports the same input-aware vector-field form;
the mass matrix itself remains independent of the input in this contract.

`DifferentialAlgebraicProblem` binds an `AbstractInputPolicy` whenever the system is
input-aware. Autonomous problems reject a policy; input-aware problems require one with
the exact `InputLayout` identity. The policy is evaluated at every consistency candidate,
implicit stage, residual certification, fixed/adaptive replay point, and continuation
boundary, so state-dependent policy derivatives enter native Jacobians. Continuations
retain and verify the policy ID. `HeldInputPolicy` provides state-independent,
piecewise-constant interval values with an explicit internal-node convention.

### Trial domains and structured root setup

Optional `trial_validity(time, state, state_rate, args, inputs)` declares the
residual's mathematical domain; autonomous systems receive `inputs=None`.
Supply its stable `trial_validity_id`. The native nonlinear solve checks this
predicate before evaluating a trial residual or Jacobian. Invalid candidates
backtrack or fail with domain evidence; they are not clipped into the domain
and are not evaluated merely to obtain a NaN. Initialization, implicit stages,
event roots, consistency, and derivative replay use the same predicate.

The system accepts `stage_linear_setup`, `initialization_linear_setup`,
`event_linear_setup`, `tangent_linear_setup`, and `adjoint_linear_setup`.
Each factory receives `(unknown, root_arguments, source_space, target_space)`
and returns a native linear setup operator. Spaces remain scaled `ArraySpace`;
an application may view flat field slices internally but must return an operator
compatible with the supplied spaces. A stage factory receives the actual increment
unknown `z`; `root_arguments.physical_state(z)` and `root_arguments.state_rate(z)`
recover its physical state and rate. Initialization root arguments expose the
free state/rate indices. Bordered event factories receive `[z.flatten(), time]`;
their arguments expose the same physical-state/rate methods, plus the guard, guard
scale, BDF history, and time bracket. Tangent and adjoint factories use these same
root coordinates; adjoint factories receive the transposed source/target ordering.
A stage operator cannot be reused blindly for a bordered event or initialization
root with different coordinates.

`DAEAttemptHistory.domain_failures`, `DAEEventResult.domain_failures`, and
`DAEInitializationResult.domain_failures` retain rejected-domain evidence.

Nontrivial state geometry is rejected by the native BDF backend. The current BDF
formula combines ambient Euclidean states and therefore cannot honestly preserve a
manifold-valued state.

```python
import jax
import jax.numpy as jnp
import phydrax as phx


def residual(time, state, state_rate, decay):
    del time
    differential = state_rate[0] + decay * state[0]
    constraint = state[1] - state[0] ** 2
    return jnp.stack((differential, constraint))


system = phx.dynamics.DifferentialAlgebraicSystem(
    residual,
    state_shape=(2,),
    structure=phx.dynamics.DAEStructure(
        ("differential", "algebraic"),
    ),
    state_scale=jnp.asarray((1.0, 1.0)),
    state_rate_scale=jnp.asarray((1.0, 1.0)),
    residual_scale=jnp.asarray((1.0, 1.0)),
    system_id="decay-with-constraint",
)
```

`DifferentialAlgebraicSystem.from_mass_matrix` is a convenience constructor for
`M(t, y, a) @ ydot - f(t, y, a) = 0`. The caller still supplies the structural roles;
a singular mass matrix alone does not prove index-one regularity.

## Consistent initialization

`DifferentialAlgebraicProblem` stores guesses for both `y(0)` and `ydot(0)` and an
explicit `DAEInitializationSpec`. The default is `index_one()`:

- fix differential state components;
- solve algebraic state components;
- solve differential rate components;
- fix algebraic rate components while marking those rates semantically unavailable.

The other modes are explicit:

- `fixed_rate_state()` fixes the entire supplied state and solves the entire rate;
- `check_only()` changes nothing and only checks the supplied pair;
- `from_masks(fixed_state, fixed_rate)` defines custom fixed/free scalar masks.

A custom contract must expose exactly one free state-or-rate scalar per residual
scalar. Masks operate on flattened scalar coordinates after structural broadcasting;
they do not silently choose a least-squares initialization.

```python
problem = phx.solver.DifferentialAlgebraicProblem(
    system,
    jnp.asarray((1.0, 0.0)),
    initial_state_rate=jnp.zeros(2),
    args=jnp.asarray(0.5),
    initialization=phx.solver.DAEInitializationSpec.index_one(),
    problem_id="decay-with-constraint-ivp",
)

initialization = phx.solver.initialize_dae(problem, 0.0)
assert bool(initialization.valid)
```

`DAEInitializationResult` returns the consistent state and rate, their corrections,
fixed masks, componentwise rate validity, scaled residual threshold and norms, native
nonlinear status and diagnostics, and a stable initialization ID. A check-only result
has no nonlinear solve. Failed consistency is reported as evidence; the solver does
not replace a failed pair with the original guess.

## Fixed and adaptive implicit lifecycle

`DAESolvePolicy.method` accepts `BDFMethod(maximum_order=1..5)` or a fixed-grid
stiffly accurate endpoint `ThetaMethod`. Native `NewtonKrylov` or
`NewtonTrustRegion` methods own initialization and stages alongside termination,
temporal reuse, regularity, replay, adjacent-step-ratio, and failure policies.
Supplying `DAEAdaptivePolicy` enables accepted-step BDF control; endpoint theta remains
fixed-grid.

BDF startup increases order only after sufficient accepted history exists. Rejections
or unsafe adjacent-step ratios lower the realized order. Every accepted state is
followed by an independent residual certification.

BDF and endpoint-theta nonlinear solves use an increment `z` about the retained
physical state `rate_reference`. Shared stage arguments define
`physical_state(z) = rate_reference + z` and
`state_rate(z) = shift * z + rate_offset`; BDF offsets are formed from retained
history differences. Predictors are translated into increment coordinates before
the nonlinear solve. Residuals, domain predicates, and input policies always receive
the physical state and the rate evaluated directly from the solved increment.

This permits Newton corrections smaller than one unit in the last place of a large
physical offset, such as temperature in kelvin, without relaxing residual tolerances
or declaring stagnation successful. The output state is rounded only when adding
the solved increment to its reference. Its accurately solved rate is retained
separately: do not recompute it by subtracting rounded output states, or pass a
physical state to `state_rate(z)`. Public `bdf_rate` and `endpoint_theta_rate`
utilities still accept physical state inputs, but cannot recover precision already
lost in those inputs. Independent residual certification uses the returned physical
state and retained rate.

Planning, preparation, and execution are separate:

1. `plan_dae` validates the grid, method, state contract, and static identities.
2. `prepare_dae` prepares reusable symbolic nonlinear/linear templates for the
   consistency problem and every implicit stage.
3. `solve_dae(prepared, ...)` solves consistency for the runtime state, rate, and
   model arguments, then refreshes numeric stage and Jacobian data while preserving
   both template identities.

```python
grid = phx.dynamics.TimeGrid(
    jnp.linspace(0.0, 1.0, 21),
    time_id="training-grid",
)
policy = phx.solver.DAESolvePolicy(
    method=phx.solver.BDFMethod(2),
    nonlinear_method=phx.nonlinear.NewtonKrylov(),
    nonlinear_termination=phx.nonlinear.NonlinearTermination(
        absolute_residual=1e-9,
        relative_residual=0.0,
        maximum_steps=20,
    ),
)
prepared = phx.solver.prepare_dae(problem, grid, policy=policy)
solution = phx.solver.solve_dae(prepared)
```

The fixed-grid prepared path supports JIT, JVP, VJP, and `vmap`. Each successful
stage increment has implicit derivatives obtained from that stage's residual
Jacobian. The physical-state translation and affine rate map remain differentiable,
including their retained-history dependencies; nonlinear iteration history and
diagnostics are nondifferentiable evidence.
Dependencies on previous accepted states are chained through the outer fixed-length
scan. Grid times are stop-gradient values: derivatives are for the declared discrete
fixed-grid map.

```python
def terminal_state(decay):
    solved = phx.solver.solve_dae(prepared, args=decay)
    return solved.states[-1, 0]

terminal_gradient = jax.jit(jax.grad(terminal_state))(jnp.asarray(0.5))
```

## Adaptive integration and accepted-step evidence

`TimeGrid` remains the requested output schedule for an adaptive solve. The controller
may take multiple internal steps between adjacent requested times and lands exactly on
every save boundary. Error weights apply only to differential variables; algebraic
equations are checked independently against `constraint_tolerance`. Residual,
nonlinear, linear, nonfinite, stale-Jacobian, regularity, and local-error failures have
distinct attempt statuses. Accepted-step, attempt, and consecutive-rejection
capacities are hard JAX-static bounds.

Adaptive preparation caps the implicit-stage nonlinear stopping threshold at values
that imply both `residual_tolerance` and `constraint_tolerance`; a nominally
successful root therefore cannot be rejected merely because Newton stopped against
a looser standalone threshold. Higher-order accepted-step proposals stay within the
method's admissible step-ratio interval before any order downgrade. Save-boundary
approaches are repartitioned when an otherwise admissible proposal would strand a
ratio-invalid tail. Every attempted step remains subject to the same local-error
certificate.

```python
adaptive_policy = phx.solver.DAESolvePolicy(
    method=phx.solver.BDFMethod(5),
    nonlinear_method=phx.nonlinear.NewtonKrylov(),
    adaptive=phx.solver.DAEAdaptivePolicy(
        relative_tolerance=1e-5,
        absolute_tolerance=1e-8,
        maximum_accepted_steps=1024,
        maximum_attempts=2048,
    ),
    temporal_reuse=phx.solver.DAETemporalReusePolicy(
        maximum_jacobian_age=4,
        maximum_alpha_ratio=2.0,
        refresh_after_iterations=4,
    ),
    replay=phx.solver.DAEReplayPolicy("chunked", chunk_size=32),
    regularity=phx.solver.DAERegularityPolicy(
        "periodic",
        interval=8,
        failure="status",
    ),
)
adaptive_prepared = phx.solver.prepare_dae(
    problem,
    grid,
    policy=adaptive_policy,
)
adaptive_solution = phx.solver.solve_dae(adaptive_prepared)
```

`DAETemporalReusePolicy` retains numerical Jacobian preparation and, when configured
on the Newton linear policy, GCRO-DR recycling state across related stages. Reuse is
permitted only within the configured Jacobian age, BDF coefficient ratio, and previous
Newton-work bounds. A failed reused stage is retried after a mandatory numerical
refresh. Eisenstat--Walker forcing and remaining aggregate work limits are passed as
dynamic controls into the prepared native Krylov solve; they do not change its static
loop or basis shape.

These guards also apply to fixed-grid BDF and endpoint-theta stages, including
event-enabled fixed-grid execution. A reused stage that lacks a certified root
is retried once with fresh numerical preparation at the original predictor.
The final certificate belongs to the retry; iteration, evaluation, linear-work,
and refresh counters include both attempts, and `stale_jacobian_retries` records
the retry explicitly. Setting `enabled=False` requests fresh preparation at every
stage. The fixed-grid scan retains the last numerical preparation and its
age/shift/work evidence internally; an event history reset invalidates reuse age.
Fresh preparation is constructed only inside the selected branch, including on
the adaptive route.
Runtime model arguments may replace the prepared argument PyTree. A changed tree,
array shape/dtype, or non-array argument value binds fresh stage numerics once
before the temporal scan so its retained numerical/static context stays aligned.
Changing only array values preserves the ordinary guarded refresh path and the
prepared template identities.

`DAEStepHistory` records accepted times, step sizes, BDF orders, local error ratios,
source attempt indices, and requested-time mappings. `DAEAttemptHistory` records every
attempt and its nonlinear and linear work. Both histories have fixed capacity plus an
explicit valid mask and count; padded entries are not observations.

## Segmented continuation

Every successful adaptive result carries a `DAEContinuation` boundary object with the
exact accepted BDF history, controller state, retained nonlinear preparation, and
modified-Newton reuse state (Jacobian age, last shift, last stage iteration count,
pending forced refresh), so the continued window makes the same Jacobian reuse
decisions as one uninterrupted segment. Pass it to a prepared solve whose first
requested time equals that boundary:

```text
first = phx.solver.solve_dae(first_prepared)
second = phx.solver.solve_dae(
    second_prepared,
    continuation=first.continuation,
)
```

Continuation requires matching problem, system, state, dtype, integration,
initialization, nonlinear-method, and stage-linear-plan identities. It cannot be
combined with `initial_state` or `initial_state_rate`. These checks prevent a restart
from silently applying BDF history or a recycled numerical operator to a different
model.

## Frozen accepted-grid derivatives and replay memory

Adaptive JVPs and VJPs first run the controller, then stop gradients through accepted
times, step sizes, orders, and save mappings. The accepted stages are replayed with
implicit root derivatives. The resulting derivative is the frozen accepted-grid
discrete derivative; it intentionally excludes derivatives of accept/reject decisions
and the step-size controller. Tightening the primal tolerance is the convergence
check against continuous sensitivities.

`DAEReplayPolicy("full")` stores the complete replay trajectory.
`DAEReplayPolicy("chunked", chunk_size=k)` rematerializes fixed-size segments during
the reverse pass. A chunk may instead be selected from `memory_budget_bytes`; exactly
one of `chunk_size` and `memory_budget_bytes` is required for chunked replay.
`DAESolvePlan` records the selected static chunk and conservative replay-memory
estimate, while `DAEReplayEvidence` records the realized accepted-step count. A failed
adaptive primal has no valid derivative.

## Local regularity evidence

`DAERegularityPolicy("solver-evidence")` records rank and convergence information
already available from consistency and nonlinear solves. The `"periodic"` mode
explicitly probes the configured consistency-coordinate Jacobian and the local
implicit-stage operator `F_y + shift * F_ydot` every `interval` accepted steps. Optional
`condition_limit` classifies an otherwise full-rank operator as numerically singular.
`failure="record"` preserves evidence without changing the solve; `"status"` promotes
a probed singular stage to an explicit rejected attempt and terminal status.

For fixed-grid periodic archives, `probe_batch_size=None` keeps the explicitly
parallel batched route. A positive `probe_batch_size` selects bounded native
`lax.map` batches. Interval-unrequested entries are not probed and remain ordered
`NOT_RUN`/rank `-1`/condition `NaN`/invalid entries in the same full-length archive.
The selector participates in the solve-plan identity. Adaptive and event-driven
probes are already sequential; their archive order is unchanged.

This evidence is local and numerical. It never claims a global differentiation index
or regularity between probes.

`DifferentialAlgebraicSolution` stores requested physical states and retained stage rates,
node validity, accepted-step and attempt histories, residual and constraint norms,
initialization, continuation, local regularity, replay, termination, and
plan/method/linear-plan provenance. If initialization or integration fails, unsaved
nodes are `NOT_RUN`; no fallback state is fabricated. Use `failure="error"` when a
non-successful solution must raise at the call boundary.

## Learned residual components

`DAESolvePolicy` is a fixed numerical policy; there is no separate learned DAE
method family. A learned defect, closure, or constitutive term enters through
the residual: pass the model in `args` (or hold it in the residual module) and
evaluate it inside `residual(time, state, state_rate, args)`, for example
`state_rate + state - defect(state)`. Every learned evaluation then passes
through the same lifecycle as the physical residual: trial-domain predicates,
implicit stage roots, independent residual certification, adaptive
accept/reject and rollback, regularity probes, and continuation identities.
Model parameters are ordinary `args` leaves, so fixed-grid JVP/VJP use the
implicit stage derivatives and adaptive derivatives the frozen accepted-grid
replay described above. A learned term never certifies a stage: acceptance is
decided by the native residual, constraint, and local-error checks.

## Semidiscrete implicit PDE residuals

`compile_semidiscrete_dae` lowers validated `PDEProblemIR` into a
`CompiledDiscreteResidual` and `DifferentialAlgebraicSystem`. It shares field layout,
coordinate, boundary-lift, parameter-binding, and expression validation with
`compile_semidiscrete_pde`, but retains temporal derivatives in the implicit
residual.

The required `equation_targets` mapping is a bijection from every equation name to
every field name. It determines residual component order and prevents positional
matching from silently changing the model. A differential target must contain exactly
one direct first temporal derivative of its target field. Algebraic targets contain
none. Temporal derivatives nested inside nonlinear or composite expressions are
rejected rather than approximated.

`SemidiscreteDAEStructuralReport` records targets, component roles, derivative counts,
and the explicit assumption `regular-index-1-required-unverified`. This is incidence
evidence, not a numerical rank certificate or an index claim. The compiled object's
`rate_jacobian` materializes the dense derivative of the residual with respect to the
state rate for diagnostics; the solver itself retains matrix-free native derivative
policies unless configured otherwise.

```text
compiled = phx.equations.compile_semidiscrete_dae(
    pde_problem,
    spatial_discretization,
    equation_targets={"momentum": "velocity", "constraint": "pressure"},
    parameter_values={"viscosity": 0.01},
)
dae_problem = phx.solver.DifferentialAlgebraicProblem(
    compiled.system,
    compiled.layout.pack(initial_fields),
    args=runtime_parameters,
)
```

Only semidiscrete states whose time derivative is representable by the PDE IR are
accepted. Unsupported temporal structure and a non-bijective residual layout fail at
compilation rather than becoming an invalid numerical solve.

## Trajectory interoperability

`phydrax.dynamics.identification.trajectory_data_from_differential_solution` accepts a
`DifferentialAlgebraicSolution`. It uses accepted BDF state rates as trajectory
derivatives, preserves componentwise rate validity, derives transition validity from
adjacent node validity, and retains the DAE plan in the source ID. The initialization
node is not labeled derivative-valid when the chosen consistency contract did not
determine all algebraic rates.

## API reference

::: phydrax.dynamics.DAEStructure

---

::: phydrax.dynamics.DifferentialAlgebraicSystem

---

::: phydrax.dynamics.HeldInputPolicy

---

::: phydrax.solver.DAEInitializationSpec

---

::: phydrax.solver.DAEInitializationResult

---

::: phydrax.solver.DAEInitializationStatus

---
::: phydrax.solver.DAEAdaptivePolicy

---

::: phydrax.solver.DAETemporalReusePolicy

---

::: phydrax.solver.DAEReplayPolicy

---

::: phydrax.solver.DAEReplayEvidence

---

::: phydrax.solver.DAERegularityPolicy

---

::: phydrax.solver.DAERegularityEvidence

---

::: phydrax.solver.DAERegularityStatus

---

::: phydrax.solver.DAEContinuation

---

::: phydrax.solver.DAEStepHistory

---

::: phydrax.solver.DAEAttemptHistory

---

::: phydrax.solver.DAEAttemptStatus

---

::: phydrax.solver.DAETerminationStatus

---


::: phydrax.solver.DAESolvePolicy

---

::: phydrax.solver.DAESolvePlan

---

::: phydrax.solver.PreparedDAESolve

---

::: phydrax.solver.DifferentialAlgebraicProblem

---

::: phydrax.solver.DifferentialAlgebraicSolution

---

::: phydrax.solver.DAEStatus

---

::: phydrax.solver.initialize_dae

---

::: phydrax.solver.plan_dae

---

::: phydrax.solver.prepare_dae

---

::: phydrax.solver.solve_dae

---

::: phydrax.equations.SemidiscreteDAEStructuralReport

---

::: phydrax.equations.CompiledDiscreteResidual

---

::: phydrax.equations.compile_semidiscrete_dae

## Declared structural reduction and event closure

`AcausalDAESource` is a finite host declaration: components contribute shaped
variable jets, residual blocks declare derivative incidence, and connections add
independent potential equalities plus signed flow balances. Every variable block
declares independent positive `state_scale` and `rate_scale` values, while every
equation block declares its positive `residual_scale`; compilation expands those
block scales into the three vectors owned by `DifferentialAlgebraicSystem`.
`analyze_dae_structure` uses the finite declaration for deterministic matching,
bounded Pantelides differentiation, block ordering, and bounded tearing. Its
structural index is conditional on the declared graph and quasi-regularity; opaque
residual callbacks never acquire an inferred analytic or global index.

An optional source `InputLayout` makes the compiled DAE input-aware. Its component
residuals receive `(time, jet, inputs, args)`, with `inputs` passed independently
from model arguments; autonomous sources retain `(time, jet, args)`. The compiler
checks sample-input, residual, and residual-scale shapes before producing the
runtime system, whose typed `CallableInputPolicy` or `HeldInputPolicy` is then
selected by the DAE problem.

`compile_acausal_dae` lowers successful analysis into the existing
`DifferentialAlgebraicSystem`. The compilation retains reconstruction, original
residual audit, and explicit initialization masks. Missing declared JVP incidence,
non-square structure, unmatched names, incompatible declared shapes, or
differentiation/tear capacity exhaustion fails before DAE preparation. Selecting
`initialization="structural"` is explicit; the input pair is never repaired in
place.

DAE event topology is an optional `event_plan` on `DAESolvePlan` and
`PreparedDAESolve`; it is never a numerical `DAESolvePolicy` field.
`HybridGuardPlan` owns only the scalar guard plus direction, priority, terminal
action, and identity. A DAE `HybridSchedulePlan` contains guard-only
`ScheduledHybridGuard` values, and `DAEEventPlan` binds exactly one authoritative
`DAEResetMap` to each guard.

Every accepted fixed or adaptive BDF candidate is inspected. A crossing is
localized by one augmented nonlinear root containing the shortened BDF stage and
guard equation in `[z.flatten(), time]` coordinates, with `z` measured from the newest
retained physical state. Guards see physical states; pre-event rates are evaluated
directly from `z`, never reconstructed from rounded state differences. The accepted
step is truncated to that root, the DAE reset emits
post-event state/rate guesses, consistency is solved and bounded, BDF history and
Jacobian reuse restart, and execution continues or terminates. Fixed-capacity
`DAEEventResult` arrays record bracket/winner indices, pre/post audit states,
residuals, consistency corrections, terminal state, capacity, and explicit status.
Nonfinite guards, grazing, localization failure, inadmissible consistency, and
capacity exhaustion fail closed.

Adaptive differentiation freezes accepted-grid, bracket, winner, and order
topology only. Replay recomputes the augmented event root, reset, and consistency
root from current dynamic arguments; recorded times and states are audit values and
are never substituted into the replayed solution. JVP/VJP therefore follow native
implicit nonlinear and transpose-linear solves, including event-time variation,
without inventing a DAE vector field or materializing a saltation matrix.

`ManifoldBDFMethod` supplies only fixed-chart local-coordinate BDF1/BDF2 stages.
`DAERegularityCertificatePlan` proves regularity only on its finite declared cells
using a center singular-value bound minus a certified operator variation. Uncovered
cells remain explicit and local probes are not certificates.

::: phydrax.dynamics.AcausalDAESource

---

::: phydrax.dynamics.DAEStructuralPolicy

---

::: phydrax.dynamics.analyze_dae_structure

---

::: phydrax.dynamics.compile_acausal_dae

---

::: phydrax.solver.DAEEventPlan

---

::: phydrax.solver.DAEEventResult

---

::: phydrax.solver.DAEEventStatus

---

::: phydrax.solver.DAEResetMap

---

::: phydrax.solver.DAEConsistencyCandidate

---

::: phydrax.solver.DAERegularityCertificatePlan

---

::: phydrax.solver.ManifoldBDFMethod

## Named block coordinates for reduced DAEs

`DAECoordinateAdapter` gives the named variable and equation blocks of a
`ReducedDAECompilation` exact coordinates in the native runtime without replacing
it. Only a compilation produced by the structural owner is admitted: its analysis
succeeded without tears inside the declared differentiation capacity, so an
unreduced higher-index declaration is refused by `compile_acausal_dae` with its
analysis status and never reaches the adapter. A plain `DifferentialAlgebraicSystem`
carries no structural evidence and is refused. Structural admission is a hypothesis
about the declared graph; local regularity evidence remains with the solver.

`variable_space` names every variable, with a nested block of derivative segments
(`"0"`, `"1"`, ...) for variables of order two or more. `equation_space` names the
reduced equations; `row_space` groups them as `"equations"` and, when present, the
reduction's `"kinematics"` rows. `variables` and `rows` record each block's native
range and differential-algebraic role, so distinct variable and equation role
orders stay distinct. `scale_view("state" | "rate" | "residual")` returns the
native scales as named blocks; the adapter never rescales them.

`bind_linearization(linearization)` returns the compilation with named-block setup
hooks. The factory receives named physical state and rate blocks evaluated at
`physical_state(z)` and `state_rate(z)` of each root and returns a
`DAEBlockJacobian` of unscaled partial derivatives
`dF/dstate` and `dF/dstate_rate` from `variable_space` to `equation_space`. The
adapter supplies the exact kinematic rows and applies the native residual scale
exactly once. Each root keeps its own map:

| Hook | Native unknown | Named columns | Named rows |
|---|---|---|---|
| stage | increment `z` | `"increment"` | `"equations"`, `"kinematics"` |
| initialization | free state and rate values | `"state"`, `"rate"` | `"equations"`, `"kinematics"` |
| event | `[z.flatten(), time]` | `"increment"`, `"time"` | `"equations"`, `"kinematics"`, `"guard"` |

The stage operator is `diag(1 / residual_scale) (F_x + shift F_xdot)`. The
initialization operator restricts `F_x` and `F_xdot` to the free state and rate
blocks; its free coordinates must be block-aligned and must match the adapter's
`DAEInitializationSpec`, which is checked at execution. The event operator borders
the stage operator with the exact time derivative of the scaled residual rows and
the exact gradient of the scaled guard. Tangent hooks return the forward map of the
active root; adjoint hooks return its coordinate transpose with reversed row and
column maps. Each is a `MappedBlockLinearOperator` on the supplied native
`ArraySpace`s; its Hilbert adjoint uses those spaces' pairings and is not
substituted by the transpose.

`correction_transfers(kind, groups)` returns a named restriction and prolongation
on the canonical Euclidean coordinates that Newton solves give to preconditioners.
Each group gathers its named residual rows into one local block and scatters that
block's correction into its named root columns; `role_groups(kind)` pairs
differential and algebraic rows with the columns of the same role (and the event
guard with time). One `SubspaceCorrectionTerm` with a
`BlockFactorizationPreconditionerBuilder` local solver then preconditions the
native root with the named block structure, and named extraction reaches the
user's explicit blocks, so dense local builders materialize only those blocks.

```python
adapter = phx.solver.DAECoordinateAdapter(compilation)
problem = phx.solver.DifferentialAlgebraicProblem(
    adapter.bind_linearization(linearization),
    initial_state,
    initialization="structural",
)
stage = phx.linalg.SubspaceCorrectionTerm(
    *adapter.correction_transfers("stage", adapter.role_groups("stage")),
    phx.linalg.BlockFactorizationPreconditionerBuilder(pivot, schur, "ldu"),
)
```

Transfers are specific to one root kind and orientation. Bind a setup hook only
when that root's nonlinear method has a preconditioning policy: stage and event
roots share `nonlinear_method`, and initialization uses `initialization_method`.
Stage transfers act on the stage coordinate size and are refused by event-root
preparation. Implicit derivative solves reuse the method's linear policy: tangent
solves have the forward orientation, while adjoint solves apply the same transfers
to the coordinate transpose. With exact local solvers, a single full-coverage term
remains exact in that orientation only when its transposed local pivot is
nonsingular; otherwise the adjoint linear solve reports its native failure status.

::: phydrax.solver.DAECoordinateAdapter

---

::: phydrax.solver.DAEBlockJacobian

---

::: phydrax.solver.DAEBlockCoordinate

---

::: phydrax.solver.DAERootCoordinates

---

::: phydrax.solver.DAEBlockLinearization

---

::: phydrax.solver.AutonomousDAEBlockLinearization

---

::: phydrax.solver.InputDAEBlockLinearization

---

::: phydrax.solver.DAERootKind

---

::: phydrax.solver.DAESetupHook

---

::: phydrax.solver.DAEScaleKind
