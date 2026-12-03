# Time integrators

Phydrax separates the mathematical equation form, temporal method, controller,
nonlinear/linear stage solve, and output schedule. `TimeGrid` contains requested output
nodes. Native adaptive solvers separately report a `RealizedTemporalMesh` of accepted
internal steps.

## Equation forms

| Form | Public problem | Backend |
| --- | --- | --- |
| Explicit ODE | `DifferentialProblem` | Native `solve_differential`, Rosenbrock-W, or Gauss IRK |
| Additive ODE | `SplitDifferentialProblem` | Native `solve_differential` ARK/IMEX (`KenCarp3`--`KenCarp5`, `Sil3`) |
| Implicit residual | `DifferentialAlgebraicProblem` | Native BDF or endpoint theta |
| Second order | `SecondOrderDifferentialProblem` | Native generalized-alpha |
| Slow/fast partition | `PartitionedDifferentialProblem` | Native fixed-ratio partitioned RK |
| SDE | `DifferentialProblem` plus `WienerTerm` | Native `solve_differential` (`Euler`, `EulerHeun`, Milstein, `SRA1`, `ShARK`, `ReversibleHeun`) |
| Manifold ODE/SDE | `DifferentialProblem` plus state geometry | Native geometric solvers (`GeometricEuler`, `StormerVerlet`, `RKMK`, `CommutatorFreeSolver`, `SRKMK`) |
| Neural field manifold | `NeuralGalerkinProblem` lowered to a parameter `DifferentialProblem` | Native `solve_differential` with fixed field metric |

Phydrax never inverts a mass matrix or discards an additive split implicitly.

Neural Galerkin accepts the ordinary deterministic native temporal catalog after
lowering selected model leaves to one parameter vector. Its integration realization
and evaluation key remain fixed for the complete solve so embedded error estimates see
one deterministic vector field. Saved-node audits, not hidden RK stages, retain the
tangent linear status and projection defect.
Unsupported problem/method/controller combinations fail before numerical execution.

## Method catalog

| Method | Order | Adaptive | Principal properties |
| --- | ---: | --- | --- |
| Native ERK (`Euler`, `Heun`, `ExplicitMidpoint`, `Ralston`, `Bosh3`, `Tsit5`, `Dopri5`, `Dopri8`) | 1--8 | Method-dependent | Nonstiff explicit ODE (`solver:native:{Name}`) |
| `ReversibleHeun` | 2 | Yes | Time-reversible explicit ODE/Stratonovich SDE |
| Native ESDIRK (`ImplicitEuler`, `Kvaerno3`--`Kvaerno5`) | 1, 3--5 | Yes | A/L-stable ESDIRK (`ImplicitStagePolicy`) |
| Native ARK/IMEX (`KenCarp3`--`KenCarp5`, `Sil3`) | 3--5 | Yes | Additive ERK/ESDIRK IMEX |
| Native partitioned (`SemiImplicitEuler`, `LeapfrogMidpoint`) | 1--2 | No | Symplectic/reversible partitioned ODE |
| Native SRK (`Euler`, `EulerHeun`, `ItoMilstein`, `StratonovichMilstein`, `SRA1`, `ShARK`) | 0.5--1.5 (strong) | Method-dependent | Itô/Stratonovich SDE with `VirtualBrownianTree` |
| `SSPRK33` | 3 | No | SSP coefficient 1 |
| `SSPRK54` | 4 | No | Five-stage low-storage SSP |
| `BDFMethod(1..5)` | 1--5 | Yes | Residual ODE/regular index-one DAE |
| `ThetaMethod(theta, endpoint=True)` | 1 or 2 | No | Backward Euler and Crank--Nicolson |
| `RosenbrockWMethod` | 3 | Yes | Matrix-free RA34PW2, embedded order 2 |
| `GeneralizedAlphaMethod` | 2 | No | Controlled high-frequency damping |
| `MultiratePartitionedRK` | 2 or 3 | No | Fixed-ratio synchronized subcycling |
| `ETDRKMethod(2)` / `ETDRKMethod(4)` | 2 or 4 | No | Prepared unbatched diagonal semilinear drift |
| `LESStabilityGuardedETDRKMethod(ETDRKMethod(...))` | 2 or 4 | No | Periodic static-LES ETDRK with current-state explicit stability refusal |
| `PreparedPeriodicDynamicETDRKMethod` | 2 or 4 | No | Compiled dynamic LES with transactional Lagrangian continuation |
| `PreparedMACDynamicExplicitMethod` | 1 | No | Projected periodic-uniform MAC dynamic LES with combined restriction |
| `DistributedPeriodicLESMethodPlan` | 2--4 | No | Device-resident distributed ETDRK2/4 or SSPRK33/54 |
| `UnstructuredLowMachLESFixedStepMethod` | 1 | No | Pressure-corrected tetrahedral LES with exact-step rollback |
| `MACIMEXEulerMethod` | 1 | Fixed or caller-stepped | Frozen accepted-state algebraic LES or constant molecular diffusion |
| `MACSBDF2Method` | 2 | No | Backward-Euler startup and projected-extrapolated frozen algebraic LES |
| `ChannelSBDF2Method` | 2 | No | Backward-Euler startup and restartable channel history |
| `GaussLegendreIRK(1..3)` | 2, 4, or 6 | No | A-stable, symplectic collocation |
| Geometric (`GeometricEuler`, `RKMK`, `CommutatorFreeSolver`, `SRKMK`) | 1--4 | No | Retraction-based manifold integration |
| `StormerVerlet` | 2 | No | Separable canonical Hamiltonians |
| Exponential Euler/Milstein | 1 | No | Matrix-free semilinear PDE/SPDE |
| `DiffraxMethod(...)` *(optional `phydrax[diffrax]`)* | Solver-defined | Solver-defined | Optional external `diffrax.AbstractSolver` interop |

`multirate_amr_schedule_plan(method, hierarchy)` binds a compatible third-order
multirate identity to the complete `AMRTimeSchedulePlan`; solver-owned
`BlockAMRRuntimePlan` remains responsible for N-level advancement, accepted ledgers,
reflux, and restriction.

`TemporalMethodCapabilities` reports equation forms, endpoint and dense-output order,
stability properties, stochastic requirements, stage abscissae, history depth, and
whether each claim is verified.

## Additive IMEX

```python
problem = phx.solver.SplitDifferentialProblem(
    explicit_drift,
    implicit_drift,
    initial_state,
    t0=0.0,
    t1=1.0,
    problem_id="reaction-diffusion-split",
)
solution = phx.solver.solve_differential(
    problem,
    save_times=jnp.linspace(0.0, 1.0, 101),
    solver=phx.solver.KenCarp4(),
)
```

A certified `CompiledDiscreteDynamics.semilinear_drift` can be lowered with
`split_differential_problem`. Its spatial `DiscretizationBundle` is preserved.

## Residual BDF and theta

```text
policy = phx.solver.DAESolvePolicy(
    method=phx.solver.BDFMethod(5),
    adaptive=phx.solver.DAEAdaptivePolicy(
        relative_tolerance=1e-5,
        absolute_tolerance=1e-8,
        maximum_accepted_steps=2048,
        maximum_attempts=4096,
    ),
)
solution = phx.solver.solve_dae(problem, output_grid, policy=policy)
```

`BDFMethod(k)` selects the maximum permitted order. Adaptive startup and rejected
steps lower the realized order when history or adjacent-step ratios are insufficient.
Continuation retains six state/rate slots and five accepted step sizes.

The stiffly accurate endpoint theta form supports residual DAEs:

```python
import phydrax as phx
crank_nicolson = phx.solver.ThetaMethod(0.5, endpoint=True)
```

The non-endpoint midpoint form is not used for residual DAEs. The equivalent
one-stage implicit midpoint method is `GaussLegendreIRK(1)` for explicit-form ODEs.

## Matrix-free stiff methods

`solve_rosenbrock` applies matrix-free RA34PW2 to one deterministic Euclidean
`DifferentialProblem`. With `adaptive=None` it follows the requested `TimeGrid`
exactly. Passing `RosenbrockAdaptivePolicy(...)` records accepted steps with
componentwise weighted-RMS error control and immediately replays the stopped schedule.
Jacobian products are JVPs and every stage uses `phydrax.linalg`; the state Jacobian is
never materialized.

Preparation separates host validation and linear-provider selection from transformed
execution:

```python
prepared = phx.solver.prepare_rosenbrock(
    problem,
    outputs,
    adaptive=phx.solver.RosenbrockAdaptivePolicy(),
)
source = phx.solver.solve_rosenbrock(prepared, args=parameters)
```

Successful adaptive solutions retain `temporal_mesh`. A source can be compacted into
an immutable record-once/replay-many solve:

```python
scheduled = phx.solver.schedule_rosenbrock(
    prepared,
    source,
    reference_args=parameters,
)
trial = phx.solver.solve_scheduled_rosenbrock(
    scheduled,
    args=changed_parameters,
)
```

The scheduled derivative is the derivative of the fixed realized discretization, not
of fresh controller decisions. Every replay recomputes the embedded error ratio and
all linear-stage diagnostics. An inadequate step makes the current and later requested
outputs invalid and sets `trial.stats["replay_adequacy"].refresh_required`; no adaptive
fallback occurs. Refresh is explicit: produce a fresh source with `solve_rosenbrock`,
then call `refresh_rosenbrock_schedule`. Inactive source capacity is skipped by control
flow rather than interpreted as a zero physical step.

`FixedStepReplayPolicy("full" | "step" | "block" | "scheduled")` controls
rematerialization for either fixed-length replay. `TimeGrid` continues to own requested
output sampling; `RealizedTemporalMesh` owns accepted internal steps.

::: phydrax.solver.PreparedRosenbrockSolve

::: phydrax.solver.ScheduledRosenbrockSolve

::: phydrax.solver.RosenbrockReplayAdequacy

::: phydrax.solver.prepare_rosenbrock

::: phydrax.solver.solve_rosenbrock

::: phydrax.solver.schedule_rosenbrock

::: phydrax.solver.solve_scheduled_rosenbrock

::: phydrax.solver.refresh_rosenbrock_schedule

`solve_implicit_runge_kutta` solves all Gauss stages as one nonlinear system. One,
two, and three stages have orders two, four, and six. `dense=True` retains the
collocation polynomial for arbitrary query times.

## Fixed-step rollout retention

`FixedStepRolloutPlan` separates full-state retention from full, step, or block
reverse-mode replay:

- `retention="final"` returns only the terminal state;
- `retention="checkpoints"` returns the initial state, every requested stride, and
  the terminal state exactly once;
- `retention="trajectory"` returns every endpoint and matches the legacy
  `solve_fixed_step` state layout.

Per-step observation uses `iteration=IterationPlan(...)`. Standard records contain
endpoint time, residual, method work, and accepted-state transform evidence.
Observer storage is independent of state-retention policy and remains pure during
checkpointed reverse replay. A device stop rule masks the remaining fixed-capacity
tail and retains the last complete endpoint.

`replay=FixedStepReplayPolicy("step")` rematerializes deterministic per-step work.
`FixedStepReplayPolicy("block", block_size=...)` retains block-boundary carries and
recomputes each block. Replay does not change primal values or output retention.

Native method evidence (`FixedStepResult.evidence`) survives under a declared
bound, `evidence_retention`:

- `"terminal"` (default) keeps the evidence of the last committed step and, as a
  separate record, of the step whose refusal stopped the rollout, with their step
  indices (-1 when absent); storage is independent of the step count;
- `"steps"` also stacks one record per step with a committed mask; entries after
  the refusal re-evaluate the held state and are not part of the trajectory;
- `"none"` keeps no method evidence.

`retry_fixed_step` keeps every attempt's evidence and native acceptance along
the policy's static attempt axis; `evidence` is that of the selected attempt
(accepted when `successful`, otherwise the last refusal).
`inactive_fixed_step_retry` returns a held transition with the identical PyTree
structure for branches that execute no attempt.

For nonzero retry capacity, the initial attempt and subsequent retries share one
bounded scan body; abstract preparation determines buffer structure without
executing a numerical attempt. Every active attempt starts from the same original
accepted state. Success or terminal refusal stops further method execution, and
`attempt_executed` distinguishes zero-masked unused capacity from actual refusal.
Zero retry capacity keeps the direct single-attempt host boundary. Candidate,
selected receipt, stacked evidence, and ordered effects retain their ownership.

::: phydrax.solver.FixedStepRolloutPlan

---

::: phydrax.solver.FixedStepRolloutResult

---

::: phydrax.solver.FixedStepEvidence

---

::: phydrax.solver.FixedStepEvidenceRetention

::: phydrax.solver.FixedStepReplayPolicy

Native `solve_differential` and `solve_differential_ensemble` support audited
`IterationPlan` telemetry across `"terminal"`, `"output"`, `"step"`, and `"attempt"`
granularities via `DifferentialIterationMetrics`, including device stop and host
streaming. Optional `DiffraxMethod` interop restricts iteration telemetry to
`"terminal"` and `"output"`.

## Fixed-step deterministic ensembles

`FixedStepEnsemblePlan` accepts any `FixedStepProblem` and a matching array or
PyTree of arrays with a leading member axis. Labels must be unique after trimming;
initial states must be finite, and weights must have positive finite total mass.
Uniform weights default to the empirical measure. Preparation pads lanes with a
valid member and an explicit validity mask, then lowers and compiles one stable
chunked `lax.map` executable. Execution reuses that executable.

```python
plan = phx.solver.FixedStepEnsemblePlan(
    problem, stacked_initial_states, ("member-a", "member-b", "member-c"),
    member_chunk_size=2,
    maximum_output_bytes=2**28,
)
prepared = plan.prepare(save_every=2)
result = phx.solver.execute_fixed_step_ensemble(prepared)
mean_trajectory = result.mean()
```

`result.times` is the common one-dimensional save grid, including the initial
and final times. State leaves have shape `(members, saves, *state_shape)`;
`valid` has shape `(members, saves)`. `solutions` is a batched native
`FixedStepSolution`, including per-member terminal `FixedStepEvidence`.
Padding lanes never appear in result arrays, identities, evidence, or reductions.
The admitted executable builds padded lanes by gathering the last valid member,
then unpads all solution buffers and computes member finiteness and status before
returning. Preparation retains only the plan's unpadded initial states; it does
not keep a second padded state copy or slice trajectories outside compilation.
Solver failure takes precedence over nonfinite-trajectory status, and the
weighted reducer excludes unsuccessful members. Overall evidence succeeds only
when every member succeeds and positive valid weight mass remains.

Semantic path IDs and realization IDs reuse `DeterministicInitialCondition`:
labels own semantic identity, while initial-state values and weights own realization
identity. Fingerprints are computed once during plan construction. Chunk size
and resource caps change plan/prepared/result execution identities, never path
or realization IDs; existing deterministic-ensemble IDs are unchanged.
`result.discretization_ids` retains the problem bundle's ordered artifact IDs
(an empty tuple for problems without a discretization bundle), so consumers can
bind trajectories to their declared spatial discretization rather than shape.

`maximum_output_bytes` admits both retained trajectories and compiler memory.
The retained estimate includes states, validity masks, times, and member status
and success masks. Required bytes are the greater of the compiler-reported peak
and `max(retained_bytes, compiler_output_bytes) + argument_bytes - alias_bytes
+ temporary_bytes + generated_code_bytes`. This is a compiler estimate, not an
allocator or unrelated-live-buffer measurement. Preparation refuses providers
without compiler memory analysis. `phydrax.execution.MemoryBudgetError` exposes
`budget="maximum_output_bytes"`, `required_bytes`, and `limit_bytes` before
execution. Chunk sizes, member limits, byte limits, and save strides require
positive integers (booleans and non-integral kinds are refused). The prepared
executable is process-local and is not a persistence payload.

::: phydrax.solver.FixedStepEnsemblePlan

::: phydrax.solver.PreparedFixedStepEnsemble

::: phydrax.solver.FixedStepEnsembleResult

::: phydrax.solver.execute_fixed_step_ensemble

## Accepted-step transforms and learned step correction

`AbstractAcceptedStepTransform` and `AbstractSSPRKStageTransform` are
`DISCRETIZATION`-authority component slots (slot IDs
`solver.accepted-step-transform` and `solver.ssprk-stage-transform`): structural
invariants of the transformed step certify them, not a residual. Classical
implementations (identity, callable stage transforms, Shepard renormalization,
entropy filters) are fixed; an implementation holding a model trains its
parameters.

The consuming method validates every transform result centrally, for direct
and composite transforms alike, exactly as SSP stage results are validated: the
transformed state preserves the candidate's PyTree structure, shapes, and
dtypes; `applied` and `successful` are Boolean scalars; the correction norm is
a scalar cast to the state's real dtype; optional `admissibility` evidence is a
scalar `AdmissibilityHeader`. An unsuccessful transform cannot change the
candidate, and its step is rejected.

`LearnedStepCorrection(model, state_shape=..., maximum_relative_correction=...)`
corrects the native candidate `c` of the accepted state `y`: the model maps the
flattened `(y, c)` to an increment `d`, proposing `p = c + d`. Native checks
admit `p` only when it is finite and inside `support`, satisfies every declared
`conserved` linear invariant to `conservation_tolerance` relative to the
candidate, respects `lower_bounds` (positivity with `0`), and obeys the
stability bound `||p - c|| <= maximum_relative_correction * ||c - y||`. The
decision is one `lifecycle.TransactionalCandidate` (`propose`) committed with
`commit_candidate`: an admitted proposal is the transformed state; a rejected
one keeps `c` unchanged, with `LearnedStepCorrectionReason` and
`AdmissibilityReason` bits in `FixedStepResult.transform_admissibility` and in
the stacked `transform_admissibility` of rollout results. There is no retry,
and rejection never fails the step; `c` stays under the method's own
acceptance. The checks are admissibility conditions, not an accuracy
certificate: the coarse method's residual or error does not certify `p`. A
model declaring ports binds only through the correction's declared `ports`
(distinct accepted-state and candidate ports, then the increment port, each of
shape `state_shape`) and an explicit `port_mapping` in that order.

```python
correction = phx.solver.LearnedStepCorrection(
    model,  # in_size == 2 * n, out_size == n
    state_shape=(n,),
    maximum_relative_correction=0.5,
    conserved=[[1.0] * n],
    lower_bounds=0.0,
)
method = phx.solver.SSPRK33FixedStepMethod(vector_field, transform=correction)
```

The model trains through discrete rollouts: partition the `FixedStepProblem`
with `partition_parameters` and differentiate a checkpointed
`FixedStepRolloutPlan` rollout. Rollout derivatives hold every accept/reject
decision frozen (`LearnedStepCorrection.derivative_contract`).

::: phydrax.solver.AbstractAcceptedStepTransform

---

::: phydrax.solver.AcceptedStepTransformResult

---

::: phydrax.solver.LearnedStepCorrection

---

::: phydrax.solver.LearnedStepCorrectionReason

## Prepared ETDRK and channel continuation

`ETDRKMethod.prepare` binds one complete `SemilinearDrift` identity and, when
supplied, one `HermitianSpectralCoordinates` contract. The resulting
`PreparedETDRKMethod` is an `AbstractFixedStepMethod`: each call accepts a finite
positive step and advances the live full-complex modal array. The coordinate contract
validates incoming and candidate Hermitian defects and projects only a successful
candidate back to the real-field subspace. It is not a packed live-state integrator;
independent-real coordinates are an optional checkpoint or backend encoding.

`ChannelSBDF2Method.prepare(dynamics, step_size)` binds both backward-Euler startup
and BDF2 Stokes preparations to one exact positive step. Its
`ChannelSBDF2State` contains previous/current velocity, previous/current nonlinear
rate, current pressure, affine pressure gradient, and history count, so the prepared
method can continue exactly from a checkpoint. It forbids step reduction and rejects
any step that is not exactly the prepared value. Consequently production `end_time`
and exact-output targets must lie on the restart state's step lattice, and a retry
policy may not request reduced steps.

### LES temporal contracts

`LESStabilityGuardedETDRKMethod` accepts only compiled periodic static algebraic
LES. It evaluates the first equation stage once, reuses that nonlinear rate, and
rejects unless the requested step is no larger than `safety_factor` times the
current `etdrk_selected` restriction. A guarded method is refused for no-LES
dynamics; LES production refuses ordinary prepared ETDRK.

With a positive static MAC algebraic coefficient, `MACIMEXEulerMethod` freezes
eddy viscosity from the accepted state once per attempt. `MACSBDF2Method` uses its
backward-Euler startup and then freezes from the projected `2*u[n]-u[n-1]` state at
the attempted time. Both use iterative variable-viscosity momentum and composite
pressure solves, retain coefficient state/time and inverse identities, roll back
atomically, and refuse dynamic or continuation-bearing closures. Compiled dynamic
LES instead uses `PreparedPeriodicDynamicETDRKMethod` or
`PreparedMACDynamicExplicitMethod`; both advance Lagrangian history only on
accepted steps. `DistributedPeriodicLESMethodPlan` supplies sharding-preserving
ETDRK/SSPRK, and `UnstructuredLowMachLESFixedStepMethod` owns fixed-step pressure
correction and complete restart continuation. See
[Large-eddy simulation](../../guides_large_eddy_simulation.md#production-restart-and-statistics).

## Bounded production execution

`ProductionRunPlan` supplies an absolute end time and absolute accepted-step
capacity, rather than a relative duration, and compiles fixed-length scan segments
through `PreparedProductionRun`. Accepted PyTree state, method/controller/RNG state,
schedule cursor, streaming moments, trigger state, and output cursor cross segment
and checkpoint boundaries together. `ExactTimeSchedule` emits accepted-endpoint
snapshots at declared targets; typed trigger bindings request checkpoint,
publication, or stop actions. Output is immutable and count/byte bounded, writer
failures fail the run, and checkpoint commit drains earlier publications.
An optional `step_controller` makes the accepted step adaptive within its
`minimum_step`/`maximum_step` bounds while output targets and `end_time` still land
exactly. The controller state lives in `ProductionRunState.controller_state` and is
checkpointed, so restart reproduces the uninterrupted run bitwise. See
[Runtime lifecycle](../../guides_solver_substrates.md#runtime-lifecycle).

`PreparedProductionRun(..., session=session)` emits accepted or rejected step
records after each compiled segment transaction. Session cursors and stop requests
are checkpointed with controller state. Host control stops at a committed
accepted-state boundary; terminal manifests retain the final session cursor.

Route assemblers expose the public constructor boundary:

- `PeriodicSpectralProductionPlan(dynamics, method, statistics, case, /, *,
  start_time, end_time, step_size, checkpoint_interval, ...)` requires
  `PeriodicSpectralProductionCase` to bind compiled dynamics and initial modal
  content. Static LES uses guarded ETDRK; dynamic LES installs transactional ETDRK.
- `SpectralChannelProductionPlan(method, velocity_coordinates,
  pressure_coordinates, statistics, *, problem_id, start_time, end_time,
  checkpoint_interval, ...)` derives the exact step from `method`.
- `StructuredMACProductionPlan(method, dynamics, statistics, *, start_time,
  end_time, step_size, checkpoint_interval, ...)` uses native real checkpoint
  state and may verify an already compiled constant pressure gradient.
- `DistributedPeriodicLESProductionPlan(problem, source_plan, method, /, *,
  case_id, initial_condition_id, ...)` uses device-resident distributed
  ETDRK/SSPRK and requires checkpoint capacity in the source resource plan.

Each route uses `plan.prepare(checkpoint_root, ...)` before
`prepared.initialize(...)`; the prepared object exposes the same
run/resume/step/checkpoint lifecycle and an instantaneous statistics snapshot.

::: phydrax.applications.incompressible_flow.PeriodicSpectralProductionPlan

---

::: phydrax.applications.incompressible_flow.SpectralChannelProductionPlan

---

::: phydrax.applications.incompressible_flow.StructuredMACProductionPlan

---

::: phydrax.solver.PreparedETDRKMethod

---

::: phydrax.solver.LESStabilityGuardedETDRKMethod

---

::: phydrax.solver.PreparedLESStabilityGuardedETDRKMethod

---

::: phydrax.solver.MACIMEXEulerMethod

---

::: phydrax.solver.MACSBDF2Method

---

::: phydrax.applications.incompressible_flow.PreparedPeriodicDynamicETDRKMethod

---

::: phydrax.applications.incompressible_flow.PreparedMACDynamicExplicitMethod

---

::: phydrax.applications.incompressible_flow.DistributedPeriodicLESMethodPlan

---

::: phydrax.solver.UnstructuredLowMachLESFixedStepMethod

---

::: phydrax.solver.PreparedChannelSBDF2Method

---

::: phydrax.solver.ChannelSBDF2State

---

::: phydrax.solver.ProductionRunPlan

---

::: phydrax.solver.AbstractStepSizeController

---

::: phydrax.solver.IncrementLimitedStepController

---

::: phydrax.solver.PreparedProductionRun

---

::: phydrax.solver.ProductionTriggerBinding

---

::: phydrax.solver.StreamingMomentPlan

---

::: phydrax.solver.RuntimeCheckpointEncodingPlan

## Differentiation

- Native `solve_differential` paths use the selected `AbstractTemporalAdjoint`:
  `OnlineBinomialAdjoint` (default; supports bounded `max_steps` and unbounded
  `max_steps=None` with `checkpoints >= 1`), `FrozenScheduleReplayAdjoint`,
  `ForwardModeAdjoint`, `BacksolveAdjoint`, or `ImplicitAdjoint`. Optional
  `DiffraxMethod` paths use the Diffrax adjoint supplied on the adapter.
- Fixed native implicit methods differentiate every converged root implicitly.
- Adaptive native BDF first realizes a mesh, then replays the accepted times, orders,
  and steps with those discrete choices stopped from differentiation.
- Adaptive Rosenbrock-W uses the same realize-then-replay frozen-grid derivative.
- Method coefficients, partitions, capacities, and requested grids are nontrainable.
- Static prepared LES coefficients and all route/filter/discretization identities are
  nontrainable. Algebraic invariant zero branches, dynamic clipping/history masks,
  frozen upwind/limiter branches, and acceptance are only branchwise differentiable.
  Failed LES stability, admissibility, or solver gates have no valid derivative claim.
- Failed adaptive primals have no valid derivative.
- Learned step corrections differentiate through checkpointed rollouts with each
  admission decision frozen; a rejected proposal contributes no correction.

## Stochastic compatibility

Phydrax validates solver interpretation, declared noise structure, and required
Levy-area depth. In particular, additive-only SRK methods reject commutative/general
noise and Milstein rejects undeclared general noise. Additive noise may use either an
Ito- or Stratonovich-marked solver because both interpretations coincide.

## Provenance

`DifferentialSolution.temporal_evidence` records the method capabilities, complete
solver/controller/adjoint/event configuration identity, backend, equation form,
adaptivity, dense-output choice, and step capacity. Runtime parameter values remain
ordinary JAX leaves rather than being folded into static identities.

## Particle conversion and reactive scheduling

::: phydrax.solver.ParticleConversionBackend

---

::: phydrax.solver.ParticleConversionSolverPlan

---

::: phydrax.solver.advance_particle_conversion

---

::: phydrax.solver.HybridGuardPlan

---

::: phydrax.solver.ScheduledHybridGuard

---

::: phydrax.solver.HybridEventPlan

---

::: phydrax.solver.localize_hybrid_event

---

::: phydrax.solver.ParticleConversionSensitivityPolicy

---

::: phydrax.solver.ReactiveParticleCouplingSchedulePlan

---

::: phydrax.solver.advance_reactive_cfd_dem_window

## Canonical hybrid schedule and Radau tableau

`HybridGuardPlan` is reusable metadata only: a scalar
`guard(time, state, args)`, direction, priority, terminal action, and stable
identity. `ScheduledHybridGuard` places that metadata in a bounded schedule.
`HybridEventPlan` is explicitly ODE-only and composes the guard with reset and
pre/post vector fields for action-first saltation JVP/VJP.

`prepare_hybrid_schedule` fixes event order, capacity, state shape/dtype, and
replay identity. Execution emits one `HybridEventTape` with active masks,
localized roots, pre/post states, transversality, terminal/overflow status, and
matrix-free derivative validity. Dense saltation/log-determinant diagnostics are
opt-in on `HybridEventPlan` and rejected above its declared small-state dimension
cap; normal execution does not materialize them. `replay_hybrid_schedule` accepts
only an identical schedule/tape identity. Grazing, unresolved ties, changed order,
or overflow invalidates `hybrid_event_jvp` and `hybrid_event_vjp`.

### Numerical roots versus physical saltation

`localize_numerical_event(state_at_time, guard, t0, t1, *,
iterations=48, tolerance=1e-10, grazing_tolerance=1e-8)` locates a scalar
guard on the actual numerical trajectory. `state_at_time(t)` receives absolute
physical time and may return an array or a PyTree; `guard(t, state)` must return a
scalar. An elapsed-time coordinate is also valid when both callbacks and bracket
use that coordinate consistently. Parameters are captured in the callbacks.

Writing `F(t, p) = guard(t, state_at_time(t))`, the root derivative on the selected
branch is `dt/dp = -partial_p F / partial_t F`. JAX differentiates both partials
through the supplied numerical segment map: a continuous vector field is never
substituted for its time derivative. The state result includes its direct
parameter derivative and the implicit event-time contribution. Bracket endpoints
select the root branch and do not themselves carry derivatives, unless they also
appear inside the callbacks.

The result exposes `event_time`, `state`, `guard_residual`, `transversality`,
`bracketed`, `crossing` (−1, 0, +1), `grazing`, `finite`, `successful`, and
`derivative_valid`. Primal success means a finite, bracketed root within the
absolute guard residual tolerance. Derivative validity additionally requires a
finite slope exceeding `grazing_tolerance` in magnitude. A grazing root can
therefore be a successful primal event with an invalid sensitivity. Invalid
sensitivities are NaN in forward and reverse mode; there is no epsilon
regularization. Nonfinite or reversed brackets fail qualification. Bisection
does not certify root uniqueness, hidden interior crossings, or stability under
a change of event order. Tolerances have guard and guard-per-time units,
respectively, and must be chosen for the callback's precision and physical scale.

`localize_hybrid_event_root` adds physical reset and transversality evidence
without constructing a reset Jacobian or determinant. `hybrid_event_jvp` and
`hybrid_event_vjp` apply physical fixed-epoch saltation using only directional
derivatives and pullbacks, with linear state storage. Their action is
`dR + (f_after - R_t - R_y f_before) * dg / (g_t + g_y f_before)`,
where `dR` and `dg` include the supplied state, time and parameter directions.
This physical action is distinct from the numerical root derivative above.
Nonfinite tangents/cotangents, grazing, off-guard states, and simultaneous
competing guards produce explicit invalid evidence and NaN inexact payloads.

`localize_hybrid_event` constructs dense saltation and native factorization only
when `HybridEventPlan.dense_diagnostics` is enabled for a declared small-state
density consumer. Otherwise it returns empty dense storage and no determinant
claim. `HybridSchedulePlan` and `HybridEventTape` record log-Jacobian evidence
only when available; a singular saltation can have a valid directional action
but has no valid density change-of-variables log determinant.

::: phydrax.solver.localize_numerical_event

::: phydrax.solver.localize_hybrid_event_root

`RadauIIAMethod` is the reusable immutable right-Radau tableau used by advanced
direct transcription. Stage count is static, stiff accuracy and polynomial order
are verified at construction, and method choice is an epoch boundary.

::: phydrax.solver.HybridReplayPolicy

---

::: phydrax.solver.PreparedHybridSchedule

---

::: phydrax.solver.execute_hybrid_schedule

---

::: phydrax.solver.replay_hybrid_schedule

---

::: phydrax.solver.RadauIIAMethod

## Additional fixed-schedule temporal methods

`RKCMethod` supplies first-order Runge–Kutta–Chebyshev stabilization for explicit
diffusive systems. `AdamsBashforthMoultonMethod` supplies fixed-step PECE orders
two through four. `ExponentialRosenbrockEulerMethod` uses the native phi-one
matrix-function action. `RadauIIAIntegrator` turns the verified tableau into a
bounded dense-array Newton stage solve, while `IMEXBDF2Integrator` keeps explicit
and implicit right-hand-side ownership separate.

`SHAKERATTLEPlan` owns static tolerances and resource bounds;
`plan.prepare(inverse_mass, potential_gradient, constraint)` returns the strict
`PreparedSHAKERATTLEPlan`. At every projection point the constraint Jacobian is
a native operator with explicit JVP and transpose actions. The mass-metric Gram
problem uses the native minimum-norm solve and reports numerical rank,
conditioning and linear status. `ConstrainedMechanicsEvidence` retains bounded
position iterations, position and velocity residuals, signed projection work,
acceptance and atomic rollback. `parareal` provides a deterministic
fixed-partition coarse/fine iteration. These methods expose finite candidate
execution; they do not imply adaptive schedules, higher-index reduction beyond
regular holonomic mechanics, or multi-host qualification.
