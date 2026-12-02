# Functional solver

`FunctionalSolver` optimizes named domain functions against one ordered collection
of scalar terms. Penalties and signed scalar functionals share that collection.
Its optional `enforcement` input accepts only a precompiled
`EnforcementProgram`; construct it with `phx.enforcement.compile(...)` before
creating the solver.

For a conceptual overview of loss evaluation, exact enforcement, and training-loop
behavior, see [Guides → Solvers and training](../../guides_solver.md). For the
four-layer model and integration-source choices, see
[Conditions, integration, terms, and enforcement](../../guides_conditions.md).
Stateful pseudo-transient, causal, balancing, NTK, checkpoint, sharding, and
time-window behavior is covered by
[Functional training runtime](../../guides_functional_training.md).

!!! note
    Key notes:

    - `loss(...)` evaluates the training `terms` and attached model losses at the
      current parameters. Signed terms such as `phx.terms.IntegralFunctional` are
      added directly rather than squared.
    - `evaluation_terms` are evaluated for diagnostics but do not contribute to
      optimizer updates.
    - `ansatz_functions()` applies the solver's precompiled `EnforcementProgram`,
      if supplied, before any term observes the fields.
    - Certified exact PDE trial fields reject generic hard enforcement because its
      correction need not preserve their solution space. Fit their boundary conditions
      with residual terms.
    - `partition_functions()` returns the `(parameters, model_state, fixed)` role
      lanes of `functions` (see [array roles](../phydrax.md#array-roles-and-lanes));
      `trainable_functions()` returns the parameters lane. `solve(...)` trains only
      declared PARAMETER leaves, never trains FIXED leaves, and carries
      MODEL_STATE unchanged. Undeclared inexact leaves raise `ValueError` naming
      `FunctionalSolver.solve` and each path before training; an explicit
      `parameter_subspace` is itself the parameter declaration.
    - `solve(...)` accepts standard and line-search Optax transformations,
      Phydrax-native [`soap(...)`](../optim.md#stateful-orthogonal-adaptive-preconditioning-soap),
      native scalar, least-squares, composite least-squares, Riemannian, and
      distribution-evolution methods, plus `phydrax.optim.kfac(...)`. Native
      methods receive the parameters lane returned by `partition_functions()`.
      KFAC and `solve_linear_trial_space(...)` require an empty MODEL_STATE lane.
      Population methods requiring a finite search-space contract remain owned by
      `DesignConstraintSystem.search(...)`.
    - `solve_linear_trial_space(...)` assembles directly bound
      `LinearTrefftzField` coefficients against fixed quadratic residual
      realizations, audits residual affinity, and routes the least-squares system
      through `phydrax.linalg`.
    - Optimizer choice changes the update backend, not objective semantics. All
      backends consume the same run controls and prepared objective lifecycle;
      `num_iter=0` is a no-op and negative values are rejected before dispatch.
    - `solve(..., evaluation_parameters=...)` keeps optimizer updates on raw
      training parameters while using the optimizer-prescribed view for diagnostics,
      selection, and returned functions.
    - Riemannian optimizers bind selected trainable leaves through
      [`ParameterGeometry`](../optim.md#parameter-pytree-binding); they reject
      `evaluation_parameters` transforms that could leave the manifold.
    - `solve(..., train_term_sample_size=k)` trains on an unbiased fixed-size
      subset of training terms per optimizer step.
    - Signed unbiased `RandomizedResidualTerm` and
      `RandomizedMomentPenalty` objectives require `keep_best=False`. Their
      individual estimates may be negative, so minimum sampled training loss is
      not a valid selection criterion.
      This conservative rule applies even when a particular derivative provider
      resolves the current batch to an exact singleton. Sampling-design
      declarations and finite-population correction survive compilation into
      term diagnostics; unavailable sampling error is not a false zero.
    - Every optimizer update prepares one immutable objective realization. Sampled
      batches, per-step integration realizations, adaptive weights, evaluation
      keys, and the iteration value are reused by every candidate evaluation and
      by term diagnostics for that update.
    - `FunctionalTrainingPlan` compiles optimizer-only residual transforms while
      retaining the authored physical objective. `loss(...)` never changes meaning.
    - Stateful or causal training with best-model selection requires independent
      fixed `evaluation_terms` and `FunctionalSelectionPolicy`.
    - Every optimizer route runs through Phydrax's internal training kernel:
      each step is one attempt that is accepted, rejected with only the
      optimizer's declared state committed (for example damping or KFAC
      curvature), or rolled back when nonfinite. More than 64 consecutive
      rejections raise `TrainingRejectionBudgetError`. Randomness is addressed
      by named site, attempt cursor, and microstep.
    - Accepted-update checkpoints retain the kernel state (parameters,
      optimizer state, targets, root key, cursors, role/objective/rule
      identities), current and best fields, previous pseudo-time fields,
      adaptive coefficients, collocation state, and progress. `resume=True`
      rejects mismatched plan, discretization, role, objective, or update-rule
      identities; pre-kernel checkpoints fail closed.
    - `FunctionalShardingPolicy` maps named native sample axes to a caller-owned
      JAX mesh. Placement follows array roles: parameter and model-state lanes are
      replicated, and fixed data shards its named sample axes. Global
      numerator/support reductions are used instead of averaging local means.
    - A constitutive energy that is defined only for admissible states can use
      `IntegralFunctional(source=..., nonfinite_integrand="propagate")` with a
      tested line-search optimizer such as native `phydrax.optim.lbfgs` (or
      optional `optax.lbfgs` via `phydrax[ml]`). The default remains strict.
      Propagation does not convert adaptive-budget or measure failures into
      optimizer trials.
    - Integration refresh is represented by typed `per_step`, `fixed`, or
      `caller` sources. A fixed randomized objective requires an explicitly
      materialized realization.
    - Fixed sampled signed energies should normally use `keep_best=False`.
      Selection against the same quadrature realization rewards quadrature
      overfitting; evaluate the returned field on a larger independent fixed
      realization instead.
    - KFAC and least-squares methods are not energy minimizers. Use them only when
      the training objective supplies the residual-root contract they require.

    - `solve(..., log_every=n, log_terms=True)` emits structured training events;
      configure sinks through `phydrax.logging`. `tensorboard_log_dir` independently
      enables TensorBoard scalar metrics.
    - KFAC accepts only `ResidualPenalty` training terms with a nonnegative
      quadratic residual reduction. It lowers the same prepared objective used by
      the other adapters to residual blocks, then reuses it across the gradient,
      curvature update, and line search; see
      [Optimization](../optim.md#structured-residual-optimization-kfac).
    - `GaussNewton` and `LevenbergMarquardt` require residual-only training objectives.
      `GeneralizedGaussNewton` combines those residual roots with signed
      `IntegralFunctional` terms and model-level scalar losses. It uses residual
      Gauss--Newton curvature plus exact scalar Hessian actions while replaying one
      frozen realization throughout the nonlinear solve.
    - With `jit=True`, native scalar, residual, and composite methods compile their
      per-update numerical kernel. The outer training controller remains responsible for
      logging, cancellation, immutable realization preparation, and best-model selection.
    - `save_onnx("u", ...)` exports one named ansatz function for deployment.
    - Data terms report data-fit diagnostics alongside their scalar values.
    - Enforcement compilation uses `gate_method="auto"` for the global,
      dimensionless CAD R-equivalence preservation gate. Select `"compact"` for
      the compact fallback and configure its transition with
      `gate_saturation_fraction` and `gate_linear_fraction`; a direct
      `enforce_dirichlet(...)` call accepts the same gate settings. These settings
      do not change derivative conditions.

## Hybrid coupling with classical owners

A physics-informed network that shares an interface with a classical owner
trains through the same `FunctionalSolver`; there is no separate hybrid solver.

- **Direct pretraining.** The network is bound once as
  `phx.ComponentBinding(network, authority=phx.ComponentAuthority.SURROGATE)`
  and wrapped with `domain.Model(...)` for training. Its region's physical
  residuals (interior operator, boundary fluxes, and an interface condition) are
  ordinary `ResidualPenalty` terms: direct physical-residual training, which the
  surrogate authority admits.
- **Fixed numerical field views.** In a Dirichlet–Neumann step, the classical
  owner's accepted solution enters the network's interface condition as a FIXED
  field: a `phx.discretization.DiscreteFieldFunctionView` of the owner's
  coefficients, queried with `view.query(points)` evidence at the interface
  sites and used as the target of a `phx.conditions.Observation` on the
  interface component. The view is `NonTrainableState`; only the network's
  PARAMETER lane trains. The view publishes its reconstruction's `value_port`,
  so the network must declare the same port (`model_ports()` plus a
  `domain.Model(..., port_mapping=...)` binding) before the two compose.
- **Accepted classical responses.** The derivative of a classical owner's
  response with respect to the network's parameters is not a `FunctionalSolver`
  term. It goes through `phx.optim.StateDesignProblem`,
  `prepare_state_design_linearization(..., component=StateDesignComponentAdmission(...))`,
  and `state_design_response_vjp`, which report accepted primal and adjoint
  evidence separately (see
  [Optimization](../optim.md#accepted-response-pullbacks-and-block-evidence)).

See [Hybrid PINN and classical responses](../../guides_numerical_interoperability.md#hybrid-pinn-and-classical-responses)
and `examples/hybrid_pinn_classical.py`.

## Eigen-PINN selection and strong residual refinement

For a self-adjoint eigenproblem, use separate terms for separate mathematical
roles:

1. `VariationalEigenspace` selects the lowest trial subspace through the block
   min--max objective.
2. `InvariantSubspaceResidual` applies the strong operator and minimizes
   `A U - B U H` with `H` projected from the same trial fields.
3. A distinct fixed realization evaluates the final Ritz values and relative
   strong residuals.

Both terms remove scale and trial-basis freedom through their mass matrix. Do
not add normalization or pairwise orthogonality penalties. Residual-only
training can converge to any invariant mode or cluster; it is not a low-mode
selection rule.

When both terms are active in one solver, construct one
`fixed(realization)` source and pass that source to both terms if their matrix
entries must use identical quadrature. Staged selection and refinement avoids
duplicate strong-operator work and is the recommended default.


## Typical usage

```python
import jax.random as jr
import phydrax as phx

space = phx.domain.Interval1d(0.0, 1.0)
interior = space.component()

model = phx.nn.models.MLP(
    in_size="scalar",
    out_size="scalar",
    width_size=16,
    depth=2,
    key=jr.key(0),
)
u = space.Model("x")(model)

condition = phx.conditions.Residual(
    "u",
    interior,
    lambda u: phx.operators.laplacian(u, var="x"),
)
source = phx.integration.per_step(
    phx.integration.mean_over(condition.on),
    phx.integration.MonteCarloPlan(128),
)
penalty = phx.terms.ResidualPenalty(condition, source)

solver = phx.solver.FunctionalSolver(
    functions={"u": u},
    terms=(penalty,),
    evaluation_terms=(),
    enforcement=None,
)
loss_before = solver.loss(key=jr.key(1))
solver = solver.solve(
    num_iter=20,
    optim=phx.optim.adam(1e-3),
    seed=0,
    log_terms=True,
    train_term_sample_size=1,
)
loss_after = solver.loss(key=jr.key(2))
```

`loss(...)` evaluates the sum of every term and model-attached loss at the
current parameters. `ansatz_functions()` returns the fields after exact
transforms, so all terms observe the same enforced field mapping.
`partition_functions()` returns the role lanes used by `solve(...)`, and
`save_onnx("u", ...)` exports one ansatz field.

## Experimental contraction precision

`solve(..., precision=FunctionalPrecisionPolicy(...))` scopes JAX matrix
contraction precision around every prepared objective evaluation, including
training loss, term diagnostics, data metrics, and final objective settling.
This experiment is deliberately restricted to standard Optax transformations;
line-search ExtraArgs transforms, native iterative/least-squares methods, KFAC,
Riemannian methods, and distribution evolution are rejected rather than
receiving a partial policy. Parameter leaves must share one dtype. The policy
defaults to `"highest"`, matching Phydrax's float32 contraction default; reduced
formats such as `"TF32_TF32_F32"`, `"BF16_BF16_F32"`, or JAX's backend
`"default"` must be requested explicitly.

The returned solver retains the policy and a content-addressed precision
evidence envelope. Its functional discretization records include that evidence
identity, and later `loss(...)` calls reuse the scoped contraction policy.

::: phydrax.solver.FunctionalPrecisionPolicy

---

::: phydrax.solver.FunctionalSolver
    options:
        members:
            - __init__
            - ansatz_functions
            - __getitem__
            - partition_functions
            - trainable_functions
            - loss
            - solve
            - save_onnx

---

::: phydrax.solver.FunctionalTrainingPlan

---

::: phydrax.solver.PseudoTransientPolicy

---

::: phydrax.solver.CausalResidualPolicy

---

::: phydrax.solver.FunctionalTermBalancePolicy

---

::: phydrax.solver.FunctionalSelectionPolicy

---

::: phydrax.solver.FunctionalCheckpointPolicy

---

::: phydrax.solver.FunctionalShardingPolicy

---

::: phydrax.solver.FunctionalTimeWindowPlan

## Multi-fidelity physics-informed stages

::: phydrax.solver.FidelityFieldTransfer

---

::: phydrax.solver.FidelityPINNStage

---

::: phydrax.solver.FidelityPINNResult

---

::: phydrax.solver.prepare_fidelity_pinn_stage

---

::: phydrax.solver.bind_fidelity_pinn_level

---

::: phydrax.solver.condition_fidelity_correction

---

::: phydrax.solver.evaluate_fidelity_pinn
