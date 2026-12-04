# Optimization

## Ownership and backend model

`phydrax.optim` is the sole namespace for optimization algorithms and configurations
owned by Phydrax. It is intentionally narrow: each object exposes a concrete numerical
contract, while the consuming workflow retains its geometry, sampling, objective,
reconstruction, validity, checkpoint, and result semantics.

Phydrax owns distribution evolution and does not mirror upstream optimizer APIs.
A workflow accepts an external optimizer only when it has an explicit adapter
for that optimizer family.

Native gradient transformations can be composed with `chain`. Workflows with a
gradient-transformation adapter also accept compatible transformations from an
already imported Optax installation; importing Phydrax does not import Optax.
Direct transformation users pass Euclidean gradients: for complex leaves,
conjugate the gradient that JAX returns for a real objective. The shared training
kernel does this conversion automatically.

`clip_by_global_norm` scales a finite update tree using a single global Euclidean
norm and preserves its leaf dtypes. `apply_updates` adds at the promoted
parameter/update precision before converting the result to the parameter dtype.

Native `lbfgs` uses a strong-Wolfe line search by default. A rejected search
does not move the parameters, and a zero gradient is an accepted no-op.

## Adam

`phydrax.optim.adam(learning_rate, *, b1=0.9, b2=0.999, eps=1e-8)` is the
native Adam transform. Initialize and update it with `init(params=...)` and
`update(updates=..., state=..., params=...)`.

Each leaf's moment arithmetic and bias corrections use an explicit static
precision policy, independent of JAX's promotion lattice: float16 and bfloat16
leaves retain float32 moments, while float32, float64, complex64, and complex128
retain their corresponding precision. Complex
first moments are complex; second moments accumulate the real squared magnitude
`real(g)**2 + imag(g)**2`. Bias corrections use
`-expm1(count * log(decay))` (one for zero decay), avoiding subtraction of a decay
rounded to one in half precision. Learning-rate scaling is applied before the
final explicit conversion to the gradient leaf's dtype.

The state is a two-element chain containing `AdamState` and `EmptyState`; its
scalar step counter is int32. A zero gradient history
produces finite zero updates, including for float16 and bfloat16. Learning rates
must be finite and nonnegative, decays must lie in `[0, 1)`, and epsilon must be
finite and positive. This transform does not refuse low-precision leaves or
silently change the returned update dtype.

::: phydrax.optim.adam


## Force-driven local relaxation

`FIRE`, `FIRE2`, and `TrustScaledLBFGS` provide native `init`/`step` state and
the ordinary `minimize` interface. The scientific workflow evaluates the current
`state.parameters`, then passes its values and gradient to `step`. Reported
accepted parameters, value, gradient, convergence and work belong to the same
evaluated point; an unevaluated proposal is not a converged result.

`OptimizerGroupLayout` declares independent groups and displacement sites over
a parameter PyTree. A group-index leaf covers the leading site axes; trailing
axes are one site vector. `-1` marks a fixed or padded site. Prepared sparse
relations own repeated group reductions and exclude those sites. A collective
axis explicitly completes shard-local group reductions; it is not an implicit
multi-device scheduler.

FIRE limits each site's displacement; FIRE2 applies its declared group-wide
scaling and uphill retreat. Trust-scaled L-BFGS retains bounded secant history
without a line search. These local methods do not certify a global minimum.
Use the returned status and physical or projected residual requested by the
workflow. Infinite absent bounds are admitted without forming invalid
infinity-minus-infinity activity thresholds.

`step(state, value, gradient, /, *, bounds=None, termination=None,
converged=None, active=None)` consumes one evaluation per group at
`state.parameters`. Groups outside `active` are left unchanged. A finite
evaluation of an active group becomes the accepted iterate. A group selected by
`converged`, or meeting `termination`, stays in place with
`OptimizationStatus.SUCCESS`. A nonfinite evaluation returns the group to its
accepted point with `NONFINITE_EVALUATION`, and `evaluation_accepted` reports
the outcome per group. Only `FIRE(downhill_check=True)` compares objective
values: a higher value than the accepted one is rolled back and the step restarts
from the accepted point. Trust-scaled L-BFGS admits a secant pair only when
`s·y > curvature_tolerance |s| |y|` (a precision-dependent floor when the
tolerance is `None`), and a non-descent two-loop direction discards that
group's history. Its step length `min(1, maximum_step / max_site
|d|)` caps every site displacement. Native atomistic relaxation and device NEB
consume these states through `active` and `converged`. NEB refuses a
downhill-checked FIRE, because its force is not a gradient. See the
[relaxation and reaction-path guide](../guides_atomistic_dynamics.md#native-relaxation).

::: phydrax.optim.FIRE

::: phydrax.optim.FIRE2

::: phydrax.optim.FIREState

::: phydrax.optim.TrustScaledLBFGS

::: phydrax.optim.TrustScaledLBFGSState

::: phydrax.optim.OptimizerGroupLayout

::: phydrax.optim.OptimizerGroupDim

::: phydrax.optim.OptimizationStatus

## Finite exhaustive search

`FiniteAxis` and `FiniteProductSpace` represent an explicit, array-backed finite
candidate set. A `FiniteAxis` stores one correlated catalog: every array leaf has the
same nonempty leading candidate dimension, while all trailing dimensions remain one
candidate payload. Use separate axes only for choices that should form a Cartesian
product.

!!! example
    ```python
    import jax.numpy as jnp
    import phydrax as phx


    # One correlated catalog of complete two-coefficient choices.
    coefficient_catalog = phx.optim.FiniteProductSpace(
        phx.optim.FiniteAxis(
            jnp.asarray(
                [
                    [0.0, 0.0],
                    [0.5, 0.5],
                    [1.0, 0.0],
                ]
            )
        )
    )

    # Two independent coordinate catalogs; this space has 3 × 2 candidates.
    coordinate_product = phx.optim.FiniteProductSpace(
        {
            "offset": phx.optim.FiniteAxis(jnp.asarray([-1.0, 0.0, 1.0])),
            "slope": phx.optim.FiniteAxis(jnp.asarray([0.0, 2.0])),
        }
    )
    assert coordinate_product.product_shape == (3, 2)
    assert coordinate_product.size == 6
    ```

The product is lazy: Phydrax stores the axis arrays, not a materialized Cartesian
candidate tensor. Candidate order follows deterministic JAX PyTree path order and the
last axis varies fastest. `ravel_index`, `unravel_index`, and `take` use this same
row-major convention. Checked public indexing rejects negative and oversized indices;
it never clips them. `signature()` hashes axis paths, grouping, shapes, dtypes, and
candidate bytes for content-sensitive provenance.

`FiniteExhaustiveSearch` configures exact enumeration for domain adapters such as
`phydrax.uq.search_map_candidates` and
`phydrax.control.search_control_candidates`. `batch_size=None` uses scalar streaming.
A positive batch size evaluates complete batches plus one exact-size remainder, so no
candidate is padded, repeated, or omitted. Every declared candidate is evaluated
exactly once. Invalid or nonfinite values are excluded before reduction, and equal
finite values select the lowest flat index deterministically.

The guarantee is the minimum over the declared finite set. It is not a certificate of
continuous global optimality, an integration method, or a marginalization rule.
Selection is discrete and gradients are stopped through the selected index and
reconstructed candidate. The current execution kernel is single-device; it makes no
GPU, TPU, or distributed-sharding scaling claim.

Factorized storage avoids materializing a candidate landscape, but it cannot remove
Cartesian growth. If axis lengths are `n₁, …, nₖ`, the evaluator still runs
`n₁ × ⋯ × nₖ` times. Batch size trades transient candidate/output storage for
throughput. Candidate payloads remain correlated within an axis; split them only when
the full cross product is intended.

Run the factorized-streaming and bounded dense-oracle benchmark with:

```bash
python tools/finite_search_benchmarks.py \
    --axes 3 --axis-length 16 --batch-size 64
```

The JSON report records candidate cardinality, stored and estimated dense bytes,
compilation and steady execution time, compiler-reported memory, exact evaluation
counts, and selected value/index agreement. Dense materialization is skipped when its
estimate exceeds `--max-dense-bytes`.

The array-backed lazy-product pattern was independently implemented after reviewing
[Brutax](https://github.com/michael-0brien/brutax) as design inspiration. Phydrax does
not depend on Brutax; its reducer, validity, evidence, provenance, domain adapters, and
result contracts are Phydrax-owned.

::: phydrax.optim.FiniteAxis

---

::: phydrax.optim.FiniteProductSpace

---

::: phydrax.optim.FiniteExhaustiveSearch


## Finite reducers, mixed search, and Pareto evolution

`search_finite` is the public reducer engine. `FiniteMinimum`, `FiniteTopK`, and
`FinitePareto` stream deterministic flat indices without materializing the product.
`FiniteLandscapePolicy` is the only route to full index-aligned retention and checks
entry and byte budgets first. Pareto archives have fixed capacity and report
`FRONTIER_CAPACITY_EXCEEDED` rather than claiming a truncated front is complete.
`FiniteAdaptiveSearch` delegates certified index-box pruning to the shared
branch-and-bound engine; without a `FiniteCertifiedLowerBound`, exhaustive evaluation
is the only exact route. Host callbacks run only between compiled batches.

`DifferentialEvolutionSpace` composes bounded continuous, integer, and categorical
leaves. Integer mutation uses explicit-key stochastic rounding, categorical mutation
uses equality and parent choices rather than label arithmetic, and Pareto selection
uses nondominated rank plus deterministic crowding. A pure `validity` predicate is
evaluated before guarded objectives; invalid callbacks are not executed and an
all-invalid population reports `NO_VALID_CANDIDATES`.

`MixedIntegerProgram` preserves the original bounded `LinearProgram`,
`QuadraticProgram`, or `ConicProgram` relaxation together with immutable
integer/binary coordinates. `MixedIntegerSolvePolicy` selects one explicit
`AbstractMixedIntegerMethod`; the default `NativeMixedIntegerBranchAndBound`
accepts lower bounds only from audited optimal convex relaxations and never
rounds an incumbent silently. Optional host MILP methods `SCIPMixedInteger`
(`phydrax[solvers]`) and `HiGHSMixedInteger` (`phydrax[highs]`, backed by
`phydrax.backends.HiGHSBackend`) consume the same canonical `LinearProgram`
representation and pass every returned incumbent through the same independent
mixed-integer audit. `MixedIntegerCandidate` values from callers or
learned systems pass `audit_mixed_integer_candidate` before they may initialize
the incumbent.

The mixed-integer lifecycle mirrors canonical continuous programming:
`plan_mixed_integer_program`, `prepare_mixed_integer_template`,
`bind_mixed_integer_numeric`, `refresh_mixed_integer_program`, and
`solve_prepared_mixed_integer_program` preserve topology while changing numeric
data. `MixedIntegerCertificate` separates primal feasibility, certified global
bounds, search completeness, provider-reported completion, and independently
certified optimality.

`ConicOuterApproximation` supports compact mixed-integer linear-conic programs.
Zero and nonnegative cone blocks enter the MILP master exactly; nonlinear cone
blocks generate independently audited dual-cone cuts. Its portable baseline is
iterative multi-tree OA with a prepared fixed-discrete conic subproblem.
Quadratic-conic objectives and callback single-tree OA remain outside this
method's initial contract.

`IntegerHullProblem` and `solve_integer_hull` minimize a declared smooth convex
objective over a boundable combinatorial space. Every restricted linear-oracle
atom is independently audited. The Frank–Wolfe gap supplies a node lower bound;
active atoms are filtered and reused across branches.

`ConvexMixedIntegerNonlinearProgram` and `solve_convex_minlp` expose ECP outer
approximation for compact problems with a declared convex objective,
convex-upper inequalities, concave-lower inequalities, and affine equalities.
The method does not accept generic nonlinear equalities or nonconvex tangent
cuts, and makes no global nonconvex MINLP claim.

::: phydrax.optim.HiGHSMixedInteger

## Canonical conic programming and interoperability

`ConicProgram` accepts dense arrays or fixed-topology
`AbstractSparseLinearOperator` values for `A` and a verified PSD sparse operator for
`P`. Sparse coefficient refresh preserves its exact relation and no method silently
densifies. `NativeHomogeneousConic` is the accelerator-resident JAX route over the
same built-in cone coordinates and independent result audit as host
`ClarabelInteriorPoint`.
Its unbatched execution uses the monotone homogeneous `(x, z, s, tau, kappa)`
embedding with the quadratic perspective term, affine and centered Newton directions,
cone-local barrier Hessians, and independent recovery/ray audits. Dense native bounds
are lowered into the same product cone; fixed-topology sparse actions remain sparse.
Orthant blocks use the primal-dual centrality `s_i z_i = mu`, so active nonnegative
constraints converge instead of stalling on diverging barrier curvature.

Sparse programs select their Newton solve explicitly with
`NativeHomogeneousConic(newton=...)` (`NativeConicNewtonRoute`). The default
`"factorized"` route eliminates slacks and every non-zero-cone multiplier into the
symmetric quasi-definite system `[[Q + A_Cᵀ W A_C, A_Zᵀ], [A_Z, 0]]` (`W = z/s` on
orthant rows, `mu ∇²F(s)` on barrier-form blocks) plus the standard two-right-hand-side
`tau`/`kappa` elimination. `prepare_convex_program` analyzes that pattern once per
program structure with the configured `SparseFactorizationPolicy` (default LU with
approximate-minimum-degree ordering) and refuses when it exceeds the declared factor or
symbolic budget; there is no silent route switch. Each iteration refreshes the numeric
factor of the statically regularized matrix (sqrt(eps) relative primal and sqrt(eps)
dual shifts), checks that its pivot inertia is exactly (n positive, zero-row count
negative), refines toward the unregularized system, and accepts the direction only by
its residual in the full embedding linearization: the requested Newton accuracy reports
`SUCCESS`, an inexact-Newton direction within the `1e-4` forcing bound (dependent or
numerically rank-deficient zero-cone rows) reports `STAGNATION`, and anything else is a
failed direction. Already-accepted directions are retained unchanged. For an otherwise
rejected direction `d` with valid factorization and inertia, the owner forms the
original full-equation defect `J d + r` and solves **one** additive correction using
the same reduced equations and regularized factor. The correction keeps the original
Jacobian action; explicit residual data does not replace that action with a constant.
Only the total direction is accepted against the original residual, requested target,
and forcing bound. There is no recursive correction or extra nonlinear iteration.
An unresolved inner correction can use native, right-preconditioned multi-RHS GMRES,
at most 32 steps and restart 32. Its target remains relative `16 * eps`, absolute zero;
a missed inner target is not relabeled as success. Sparse topology, factor analysis,
and correction/preconditioner planning are host preparation; Newton iterations only
bind coefficients and reuse the current factor. When `phydrax[compute]` is
installed, host symbolic pattern assembly for augmented sparse KKT and `Aᵀ W A`
quasi-definite matrices is accelerated natively while enforcing the same symbolic
budgets and deterministic ordering.
Reduced refinement and full-direction audits use the same scale-safe norm owner
as native Krylov and its independent residual certificate. Coordinate rescaling
prevents overflow or underflow in convergence norms without changing the
requested tolerance, forcing bound, or iteration budget; nonfinite evidence
still refuses the direction.
The quadratic perspective, its stationarity image, and Newton recovery gradients
share a stopped common evaluation scale for `(x, tau)`. Ratio-first multiplication
avoids forming the unscaled quadratic energy or `tau**2` in the gap and its
derivatives. This is ordinary JAX algebra, including differentiation with respect
to quadratic coefficients: it does not rescale the iterate, floor `tau`, introduce
a custom derivative, or alter certificate normalization.
Preparation admits the potential correction under the existing materialization,
factorization, preconditioner, Krylov-basis, and workspace budgets.
`"matrix-free"` keeps unpreconditioned native GMRES on the full
embedding, with orthant rows equilibrated by `1/(s_i + z_i)`. `primal_step`,
`dual_step`, and `extrapolation` only parameterize the first-order route used for
batched programs and sparse programs whose bounded constraint matrices cannot
be lowered as scalar edge relations.
Dense programs solve the full embedding by dense LU unless
`NativeHomogeneousConic(newton="reduced")` is selected. That route forms the same
reduced quasi-definite system as dense blocks, for programs whose cone blocks are
zero and nonnegative, and applies the same static regularization, refinement,
single full-equation correction, and acceptance gates as the factorized route. The
regularized matrix is factored as a block LDLᵀ by two native Cholesky
factorizations (`Q + A_Cᵀ W A_C` and the zero-row Schur complement); both
succeeding is its inertia evidence. Nothing in the compiled solve depends on a
sparsity pattern, so every dense program of one shape and identity shares one
executable. The route leaves vacuous orthant rows (zero coefficients and zero
right-hand side) out of the barrier and its degree: they constrain nothing and
have no interior slack, so a fixed-capacity program may pad its blocks with them
and follows the iterates of the unpadded program. Both block factors are retained
through the iteration, so preparation refuses a program whose two factors together
exceed `SolveResourcePolicy.factorization_bytes`. Sparse programs and other cone
blocks refuse `"reduced"`.
The embedding stops as soon as the original-coordinate audit certifies optimality or a
primal/dual ray, so infeasible and unbounded sparse programs return
`PRIMAL_INFEASIBLE`/`DUAL_INFEASIBLE` with a valid certificate instead of exhausting
the step budget. An uncertified stop after a failed Newton direction reports
`NUMERICAL_FAILURE`; an uncertified exhausted budget reports `ITERATION_LIMIT`. The
returned slack, cone multiplier, and bound multipliers are one consistent audited
witness, and `NativeHomogeneousConic` declares `implicit_differentiation` through
`prepare_conic_sensitivity`.

The coupled tetrahedral relocation consumer prepares two distinct native programs
when needed: its original sparse positive-definite QP and, only for an unresolved
primary, one bounded Farkas LP. The LP uses signed `[-1, 1]` equality multipliers
and `[0, 1]` inequality multipliers, with stationarity and box constraints in
the cone. Its candidate is independently audited in the original QP coordinates.
Neither an optimal primary nor an already valid primary ray invokes the LP.
Primary and certificate results and iteration counts retain separate provenance;
their actual counts can be summed to describe total work. Topological row support,
including structural zeros and explicit row roles, determines sparse preparation;
one primary and one certificate template may be retained per search under exact
structure and policy matching.

The host-only `import_cvxpy_problem` and `export_cvxpy_program` boundary is limited to
real continuous CVXPY problems that canonicalize to the supported LP/QP/product-cone
surface. `CVXPYProgramBinding` retains variable slices and parameter topology;
unsupported complex, custom, or integer graphs fail before execution.

`prepare_conic_sensitivity(..., representation="matrix-free")` constructs a reusable
`JacobianLinearOperator` and requires a caller-provided matching constructive or
verified `StabilityLowerBound`; asserted, stale, or mismatched evidence fails closed,
and a non-positive bound reports `SINGULAR_KKT`. JVP and VJP solve the undamped
operator and adjoint systems without basis materialization; a solution is accepted
only when its residual divided by the stability bound certifies the derivative within
`regularity_tolerance`. Sparse operators are differentiated through their numerical
coefficients with fixed topology. Bounds must be expressed as cone rows on this route.
`ConicGeneralizedDerivativePolicy` fixes an orthant zero selection and an optional
approach direction for selected SOC/rotated-SOC/PSD strata during preparation; the
result keeps status `AMBIGUOUS_ACTIVE_SET` and names the selection in
`generalized_selection`. Exponential and power boundary strata remain explicitly
unsupported.

## Local optimizer-state compression

`OptimizerStateCompressionPolicy` and `OptimizerStateCompressionPlan` prepare local
resident/checkpoint compression through `prepare_optimizer_state_compression`,
`compress_optimizer_state`, and `decompress_optimizer_state`.
`PreparedCompressedOptimizer` composes the same boundary with an optimizer.
Only moment/trace inexact leaves compress through canonical FP16, BF16, FP8, or MX
formats; counters, schedules, keys, and booleans remain exact. Conversion uses
deterministic round-to-nearest-even and is a stopped derivative boundary. The evidence
is a resident/checkpoint storage claim, not a peak-memory, communication, or collective
claim.
## Mirror descent

`ParameterMirrorGeometry` binds selected real PyTree leaves to explicit
`LegendreGeometry` instances. Unselected leaves use the Euclidean quadratic potential
and ordinary additive gradient descent. The binding records the complete tree
definition, every leaf shape, and every dtype; it never infers a mirror map from a
positive initial value.

For a selected potential `Φ` and coordinate gradient `g`, `mirror_descent` applies

`x⁺ = (∇Φ)⁻¹(∇Φ(x) - αg/w)`,

where `w > 0` is the optional static geometry weight. This is a direct dual-coordinate
translation. It does not calculate `∇²Φ`, solve a natural-gradient system, or project
an invalid result back into the domain.

!!! example
    ```python
    import phydrax as phx


    def train_mirror(solver, negative_entropy_geometry):
        parameters = solver.trainable_functions()
        paths = phx.optim.ParameterMirrorGeometry.array_leaf_paths(parameters)
        positive_path = next(path for path in paths if "positive" in path)

        geometry = phx.optim.ParameterMirrorGeometry.from_leaf_paths(
            parameters,
            {positive_path: negative_entropy_geometry},
        )
        optimizer = phx.optim.mirror_descent(
            geometry,
            learning_rate=1e-2,
        )
        return solver.solve(
            num_iter=1_000,
            optim=optimizer,
            keep_best=False,
        )
    ```

See [Hessian and Legendre information geometry](metrix/information_geometry.md) for a
complete negative-entropy construction. Its update is multiplicative:

`x⁺ = x · exp(-αg/w)`.

### Binding and product semantics

A selected leaf must:

- use real floating-point coordinates;
- end in the Legendre chart dimension;
- lie strictly inside the declared primal support at construction.

Leading axes are independent copies of the same potential. A potential may couple the
coordinates within one final-axis point, but it does not couple different leading
factors or different PyTree leaves. Split a genuinely coupled parameterization into one
explicit leaf and declare one geometry for that complete coordinate vector.

Scaling a leaf geometry by `w` scales both its potential and reported step divergence:

`D_{wΦ}(x⁺ ∥ x) = w DΦ(x⁺ ∥ x)`.

The corresponding dual displacement is `-αg/w`. Weights must be finite and strictly
positive.

### Failure and diagnostics

The initial fixed-step implementation accepts a positive scalar learning rate or a
callable schedule receiving the zero-based JAX step. A scheduled rate may be zero but
must remain finite and nonnegative. Momentum, clipping, adaptive moments, and
backtracking are deliberately absent: each requires a separate dual-coordinate
contract rather than ambient Optax composition.

If a translated dual point or its inverse leaves its declared support, execution fails.
There is no clipping, normalization, jitter, or hidden step reduction.
`evaluation_parameters` is rejected because an ambient transform need not preserve
Legendre support.

Console, TensorBoard, and returned diagnostics use the `optimizer/mirror/` namespace:

- coordinate-gradient norm;
- applied dual-displacement norm;
- Bregman step divergence;
- support residual;
- selected Legendre-leaf count.

The two norms are coordinate diagnostics, not invariant natural-gradient norms.

### Relation to simplex optimization

`ProbabilitySimplexManifold` plus `riemannian_sgd` already performs exact
negative-entropy mirror descent on the open normalized simplex. Its Fisher sharp map
and multiplicative retraction simplify to

`p⁺ = normalize(p · exp(-αg))`.

Use that existing manifold path for normalized probabilities. Use `SimplexIndicator`
when boundary solutions with exact zeros are required. Do not represent the affine
mass constraint as an unconstrained full-dimensional `LegendreGeometry`.

::: phydrax.optim.ParameterMirrorGeometry
    options:
        members:
            - from_leaf_paths
            - array_leaf_paths
            - validate
            - contains
            - constraint_residuals
            - maximum_constraint_residual

---

::: phydrax.optim.mirror_descent

## Riemannian optimization

`ParameterGeometry` binds complete trainable PyTree leaves to explicit
`AbstractRiemannianManifold` instances and can assign each selected leaf a positive
static product-metric weight. Fixed-step SGD, transported momentum, intrinsic
Adam/AMSGrad, frozen-objective Armijo search, Riemannian conjugate gradient, and
Riemannian L-BFGS all share this geometry. Unselected inexact-array leaves retain
ordinary Euclidean geometry.

!!! example
    ```python
    import phydrax as phx


    def train_riemannian(solver):
        parameters = solver.trainable_functions()
        paths = phx.optim.ParameterGeometry.array_leaf_paths(parameters)
        orthogonal_path = next(path for path in paths if "weight" in path)

        geometry = phx.optim.ParameterGeometry.from_leaf_paths(
            parameters,
            {
                orthogonal_path: phx.metrix.StiefelManifold(32, 8),
            },
        )
        optimizer = phx.optim.riemannian_sgd(
            geometry,
            learning_rate=1e-2,
            max_gradient_norm=1.0,
        )
        return solver.solve(
            num_iter=1_000,
            optim=optimizer,
            keep_best=False,
        )
    ```

### Parameter PyTree binding

Paths use the deterministic `jax.tree_util.keystr` representation returned by
`ParameterGeometry.array_leaf_paths`. A binding records the complete trainable tree
definition, every leaf shape, and every dtype. Reusing it with a different structure
fails before the objective is evaluated.

Selected leaves must:

- be real floating-point JAX arrays;
- have the manifold's `point_shape` as their trailing shape;
- satisfy manifold membership at construction.

Leading axes are a product of independent points. Selection currently applies to a
whole trainable leaf, not a slice inside a leaf. Phydrax does not infer Stiefel, SO,
SPD, or another geometry from shape or initial value.

The product metric is the sum of declared leaf metrics. Global gradient clipping uses
one scale for this norm; it does not clip each leaf independently.

Adaptive moments follow the same product decomposition. A selected leaf stores one
scalar second moment per independent leading-axis point, never one value per ambient
matrix or vector coordinate. An unselected Euclidean leaf is one whole factor and
therefore has one scalar moment. To request ordinary pointwise Euclidean Adam explicitly,
bind that leaf to `EuclideanManifold(())`; its array axes then become leading product
axes, with one scalar factor per element.

### Algorithms

`riemannian_sgd` performs metric gradient conversion, optional global clipping, and one
retraction per selected leaf. On Euclidean leaves it is exactly ordinary fixed-step
gradient descent.

`riemannian_momentum` implements heavy-ball momentum. The momentum is tangent at the
current point, determines the retraction step, and is transported to the destination
tangent space after every update. It is not ambient momentum followed by projection
only at output.

`riemannian_adam` transports its full tangent first moment after every retraction. Its
nonnegative second moment is the declared factor's weighted metric squared norm, with
standard exponential decay and bias correction. The resulting denominator scales the
whole tangent factor uniformly, so Stiefel columns, SPD matrices, and other represented
manifold points are never divided coordinatewise. Set `amsgrad=True` to use the running
maximum of each factor moment.

`riemannian_conjugate_gradient` implements Polak--Ribière+ directions. Previous
gradients and directions are transported to every accepted point; the method restarts
when conjugacy no longer defines descent.

`riemannian_lbfgs` stores transported tangent-space secant pairs in bounded,
static-shape history. Pairs with nonfinite or insufficient curvature are rejected.
Both line-search methods evaluate one frozen objective closure through Armijo
backtracking and return search counts and reduction diagnostics in optimizer state.

The fixed-step optimizers accept a positive scalar learning rate or a callable schedule
receiving the zero-based JAX step scalar. A scheduled value may be zero, but must remain
finite and nonnegative. Nonfinite metric gradient norms fail explicitly. Riemannian Adam
also accepts first- and second-moment decays in `[0, 1)`, a positive denominator
`epsilon`, and optional AMSGrad.

Arbitrary Optax transform composition is intentionally unsupported. Ambient
coordinatewise moments on a non-Euclidean factor, ambient weight decay, and momentum
without transport are not invariant under changes of representation.
`evaluation_parameters` is also rejected because an ambient evaluation transform need
not preserve membership.

### Supported surface

| Supported | Notes |
|---|---|
| Mixed trainable PyTrees | Selected leaves use manifold updates; all other inexact leaves are Euclidean. |
| Sphere, hyperbolic, simplex, Stiefel, Grassmann, oblique, fixed-rank, SO(n), affine-invariant SPD(n) | See [Array manifolds](metrix/manifolds.md) for exact metric and transport semantics. |
| Leading products/batches | Geometry dimensions are trailing; all leading axes are preserved. |
| `FunctionalSolver` terms and model losses | Existing term evaluation, sampling, adaptive collocation, enforcement, and best-parameter logic are reused. |
| Eager and JIT execution | SGD, momentum, Adam/AMSGrad, and the line-search update kernels are JAX-transformable. |

| Rejected | Reason |
|---|---|
| Automatic manifold discovery | Shapes do not determine intended geometry or metric. |
| Selected complex leaves | The current built-ins have real manifold contracts. |
| Subarray selection | It would introduce overlapping ownership and scatter semantics. Split the parameter into explicit leaves. |
| Arbitrary Optax chaining | Generic transform ordering does not preserve tangent-state semantics. |
| Manifold KFAC | No invariant curvature-factor contract is currently implemented. |

### Diagnostics and benchmark

Console and TensorBoard output include Riemannian gradient, tangent-step, and momentum
norms; clipping, constraint, tangent, and transport residuals; adaptive denominator
bounds; and Armijo evaluation, acceptance, reduction, conjugacy, and active-history
diagnostics. Returned `training_diagnostics` additionally records the number of selected
manifold leaves.

Run the invariant-aware smoke benchmark with:

```bash
python -m tools.riemannian_optim_benchmarks --smoke
```

It reports compile-plus-first and steady update times, explicit transport timings,
output bytes, objective progress, Armijo behavior, and sphere, Stiefel, SO, SPD, and
mixed-PyTree constraint diagnostics without comparisons to external libraries.

::: phydrax.optim.ParameterGeometry
    options:
        members:
            - from_leaf_paths
            - array_leaf_paths
            - validate
            - contains
            - constraint_residuals
            - maximum_constraint_residual

---

::: phydrax.optim.riemannian_sgd

---

::: phydrax.optim.riemannian_momentum

---

::: phydrax.optim.riemannian_adam

---

::: phydrax.optim.ArmijoLineSearch

---

::: phydrax.optim.riemannian_conjugate_gradient

---

::: phydrax.optim.riemannian_lbfgs

## Stateful orthogonal adaptive preconditioning: SOAP

`phydrax.optim.soap(...)` is the Phydrax-owned SOAP implementation. It combines
per-axis Shampoo covariance estimates with Adam moments maintained in the
covariance eigenbases. It is an ordinary Optax-compatible transformation and
therefore works with `FunctionalSolver`, explicit parameter subspaces, JIT, and
functional-training checkpoints without an optional provider.

!!! example
    ```python
    import phydrax as phx


    optimizer = phx.optim.soap(
        learning_rate=1e-3,
        b1=0.9,
        b2=0.999,
        preconditioner_decay=0.999,
        precondition_frequency=10,
        max_preconditioner_size=4096,
        weight_decay=1e-4,
    )
    trained = solver.solve(
        num_iter=10_000,
        optim=optimizer,
        training=training_plan,
    )
    ```

For a parameter with shape `(d0, ..., dn)`, SOAP maintains at most one
`di × di` covariance and orthogonal basis per axis. Axes larger than
`max_preconditioner_size` are skipped independently rather than forcing an
unbounded allocation. Rank-zero parameters use Adam coordinates. Rank-one
parameters do the same by default; set `precondition_1d=True` to allocate their
full covariance.

The first gradient call initializes the covariance bases and intentionally
returns a zero update. Adam moment count and learning-rate schedules begin with
the first subsequent parameter update. `precondition_frequency` counts those
effective updates. Decoupled weight decay is likewise inactive during basis
initialization.

`moment_dtype` controls Adam state. `preconditioner_dtype` controls retained
covariance and basis matrices; when omitted, half-precision parameters promote
this state to float32 while float32/float64 parameters retain their dtype. An
explicit preconditioner dtype below 32-bit precision is rejected because dense
eigendecomposition and QR do not provide the required numerical contract.
Mixed float64 parameters with float32 preconditioners retain branch-consistent
state and are JIT-safe.

`scale_by_soap(...)` exposes the unscaled adaptive direction for deliberate
Optax composition. `SOAPState` contains the exact update count, first and second
moments, covariance matrices, and orthogonal bases; all are checkpointed by the
functional runtime.

Run the bounded functional smoke campaign with:

```bash
python tools/pinn_training_strategy_campaign.py \
  --smoke --optimizer soap --strategy combined
```

::: phydrax.optim.soap

---

::: phydrax.optim.scale_by_soap

---

::: phydrax.optim.SOAPState

---

::: phydrax.optim.SOAPPreconditioner

## Structured residual optimization: KFAC

`phydrax.optim.kfac(...)` constructs the Phydrax-native structured optimizer used by
`FunctionalSolver.solve`. It targets nonnegative least-squares residual objectives and
uses a type-II generalized Gauss–Newton (GGN) curvature model.

!!! example
    ```python
    import phydrax as phx


    def train_with_kfac(solver):
        optimizer = phx.optim.kfac(
            damping=1e-3,
            factor_decay=0.95,
            factor_update_period=1,
            factor_chunk_size=32,
            approximation="expand",
            cg_max_steps=50,
            line_search=True,
        )
        return solver.solve(
            num_iter=100,
            optim=optimizer,
            seed=0,
            keep_best=True,
        )
    ```

### Curvature semantics

For square-root-weighted residual roots $r(\theta)$, KFAC models the type-II GGN
$J_r^\mathsf{T}J_r$. The curvature therefore remains nonzero when a residual value is
zero but its parameter Jacobian is not. Term scales, pointwise weights, masks, quadrature
masses, and mean/integral normalization are included exactly once when the residual roots
are formed.

Each supported affine weight-and-bias block is approximated independently. Contributions
from distinct `phydrax.terms.ResidualPenalty` terms retain separate
exponential-moving-average state and are combined as a sum of Kronecker products; no
artificial cross-term products are introduced. `approximation="expand"` retains every
singular mode of each
residual-event block Jacobian. `"reduce"` retains its leading mode and uses less work at
the cost of a coarser factorization. Both variants preserve the exact block trace.

Factor extraction differentiates bounded residual chunks with respect to one parameter
block at a time. The training path never constructs a residual-by-all-parameters
Jacobian. `factor_chunk_size` controls that memory/computation tradeoff. The summed
Kronecker operator is applied matrix-free and solved with diagonal-preconditioned
conjugate gradients. Damping is added once to the combined block operator.

### Differential residuals

The residual graph is differentiated as written, including hard-enforcement ansätze and
couplings between fields. First derivatives, pure and mixed second derivatives, and
contracted Laplacians are supported. Consequently, curvature includes parameter
sensitivities of the field derivatives, rather than treating derivative values as
ordinary activations.

Derivative requests above second order fail during optimizer setup. This boundary is
intentional: unsupported derivative curvature is never silently replaced with
first-order KFAC.

### Sampling and line search

Every optimizer step materializes one integration realization for each active term. The
same realizations—including adaptive-collocation weights—evaluation keys, and iteration
value are reused for the gradient, factor update, and all Armijo candidates. Adaptive
collocation is refreshed at most once before the step. When `train_term_sample_size` is
set, the first step warms all per-term factors; later steps update only the sampled terms
while retaining their stored factors.

`line_search=True` uses frozen-batch Armijo backtracking. A failed finite search returns a
zero step; a search whose every candidate is nonfinite raises an error. Set
`line_search=False` to apply `learning_rate` directly after checking the resulting loss.
`max_update_norm` optionally clips the direction in the quadratic model norm.

### Supported surface

| Supported | Notes |
|---|---|
| `FunctionalSolver` with one or more `phydrax.terms.ResidualPenalty` terms | Every training term must expose nonnegative quadratic residual roots. |
| Pointwise flat `phydrax.nn.models.MLP` fields | Scalar or tensor outputs; scanned execution, ordinary skip connections, and learned skip projections are supported. |
| Soft and hard-enforced PINNs | Hard ansätze remain in the differentiated residual graph. |
| Coupled fields and inverse scalar parameters | Small parameters outside affine MLP blocks use one exact dense block up to `exact_block_max_size`. |
| Mean and integral reductions | Component masks, quadrature masses, global weights, pointwise weights, and adaptive batch weights are preserved. |
| Term subsampling and adaptive collocation | Per-term factors persist across inactive steps. |

| Rejected by default | Reason or explicit alternative |
|---|---|
| Raw signed scalar terms and attached model losses | They do not provide nonnegative residual roots for KFAC's structured GGN blocks. Use `GeneralizedGaussNewton` for a mixed residual-plus-scalar solve, or express a genuinely nonnegative square as a `ResidualPenalty`. |
| Non-`ResidualPenalty` training terms | No structured residual-root contract. |
| Structured, blockwise, or axis-batched models | The initial implementation covers pointwise flat `MLP` fields only. |
| Random-weight-factorized, positive-weight, or complex affine layers | Their parameterization is not an ordinary real affine block. |
| Active dropout or other stochastic model execution | Gradient, curvature, and line search would not share a deterministic function. |
| Shared/reused affine parameters | Block ownership would be ambiguous. |
| More than `exact_block_max_size` uncovered scalars | Set `uncovered="diagonal"` for an explicit diagonal fallback, or raise the exact threshold deliberately. |
| Materially negative or nonfinite residual-reduction coefficients | They do not define real square-root-weighted residual roots; negative roundoff no smaller than `-1e-12` is clamped to zero. |

The `jit` argument to `FunctionalSolver.solve` remains API-compatible. KFAC currently uses
an eager Python control loop around compiled JAX kernels; diagnostics record whether JIT
was requested.

### Configuration

- `learning_rate`: initial Armijo step, or the fixed step when line search is disabled.
- `damping`: positive isotropic regularization for every block solve.
- `factor_decay`: EMA coefficient in `[0, 1)`; the first observation initializes a factor
  exactly.
- `factor_update_period`: optimizer steps between factor refreshes.
- `factor_chunk_size`: maximum number of residual roots differentiated together for one
  parameter block.
- `approximation`: `"expand"` for all residual-event modes or `"reduce"` for the leading
  mode.
- `cg_max_steps`, `cg_relative_tolerance`: matrix-free block-solve stopping controls.
- `exact_block_max_size`: largest jointly solved non-affine parameter block.
- `uncovered`: `"error"` or the explicit `"diagonal"` fallback for a larger uncovered
  block.
- `max_update_norm`: optional quadratic-model norm bound.
- `line_search`, `line_search_shrink`, `line_search_c1`, `line_search_max_steps`: frozen-
  batch Armijo controls.

### Diagnostics

The returned solver stores KFAC metrics in `training_diagnostics`, including factor-update
count, accepted step size, line-search steps, maximum PCG iterations and relative
residual, quadratic update norm, parameter and block counts, a damped factor-condition
estimate, and—when `profile_adaptive=True`—gradient, factor, linear-solve, line-search,
first-step, and steady-step wall times. Scalar optimization metrics are emitted to
TensorBoard when enabled; `log_terms=True` additionally emits the same per-term
training/evaluation values and data/adaptive metrics as the standard solver path.

### Benchmark campaign

`tools/kfac_pinn_campaign.py` provides matched Poisson, heat, Burgers,
high-dimensional, coupled-field, and inverse-problem cases for Adam,
native `phydrax.optim.lbfgs()` (and optional `optax.lbfgs()` via `phydrax[ml]`),
KFAC-expand, KFAC-reduce, and an explicit exact-GGN oracle limited to tiny models.

```bash
python tools/kfac_pinn_campaign.py \
  --cases poisson-1d heat-1d burgers-1d \
  --optimizers adam lbfgs kfac-expand kfac-reduce \
  --widths 16 32 --depths 2 3 --seeds 0 1 2
```

Each configuration runs in an isolated subprocess and emits one JSON line, so compilation
caches and backend peak-memory counters do not leak across sweep points. Records include
initial/final loss, relative loss, wall time, parameter count, logical collocation
point-steps, first- and steady-step times, first-step overhead, KFAC phase timings,
factor updates, a factor condition estimate, and peak device memory when the backend
reports it. First-step overhead is omitted when periodic KFAC factor updates make the
first- and post-first-step phase schedules structurally different. Use `--smoke` for a
bounded eight-point run.

::: phydrax.optim.kfac

## Typed nonlinear optimization

Phydrax exposes one status, diagnostics, and provenance model across its native scalar,
least-squares, constrained, state/design, and stochastic optimization algorithms.
`MinimizationProblem` owns a scalar objective, optional `Bounds`, optional
`NonlinearConstraint` objects, and a stable problem identifier. An objective returns
either a scalar value or `(value, auxiliary)`. `NonlinearLeastSquaresProblem` instead
owns a real residual PyTree and defines its objective as one half of the squared residual
norm.

A `MinimizationProblem` may also supply a matrix-free `hessian_action` together
with `hessian_action_kind="exact"`, `"gauss-newton"`, or `"approximate"`.
`NewtonKrylov` consumes that action directly while retaining the objective's AD
gradient, native linear status, forcing policy, and Armijo globalization. The
kind is required whenever an action is supplied so an approximate curvature
model cannot masquerade as the exact objective Hessian.

`OptimizationTermination` separates absolute and relative optimality, step, feasibility,
maximum-step, and evaluation-budget controls. `maximum_evaluations` is checked between
nonlinear iterations: one indivisible globalization step and the final result-packaging
evaluation may increase the reported counter beyond that gate. Large static step budgets
do not unroll Python; native runtimes stage their loops with JAX control flow.

Methods return `MinimizationResult` with accepted parameters, the corresponding objective
and auxiliary output, a typed `OptimizationStatus`, numerical
`OptimizationDiagnostics`, and `OptimizationProvenance`. Success is explicit; reaching a
step or evaluation limit, encountering nonfinite data, failing a linear solve, or failing
restoration never becomes a nominally successful result. Trial points never replace the
accepted point unless globalization accepts them.
Globalization distinguishes a finite trial that fails sufficient-decrease or
trust-region acceptance from a search whose every evaluated trial is nonfinite; the
latter returns `NONFINITE_EVALUATION` while preserving the last accepted point.

### Unconstrained scalar, residual, and composite methods

`minimize` dispatches only through a declared Phydrax method. `NewtonKrylov` uses
matrix-free Hessian-vector products, the shared linear-solve policy layer,
Eisenstat--Walker style inexact forcing, and frozen-objective Armijo globalization.
Indefinite or unusable Newton directions fall back to steepest descent and record that
decision. `NewtonTrustRegion` builds a matrix-free Hessian action and solves its
self-adjoint quadratic model with `SteihaugToint`; negative curvature and trust-boundary
termination are explicit evidence. It has no dense dimension cap. `DenseNewtonDogleg`
retains the former bounded-dimension dense eigendecomposition and dogleg route as an
explicit small-system method. `NonlinearConjugateGradient`
supports Fletcher--Reeves, Polak--Ribière+, Hestenes--Stiefel+, and Dai--Yuan beta
rules, with periodic, orthogonality, and lost-descent restarts. Its
`StrongWolfeLineSearch` reports the Armijo and curvature inequalities independently.
No unconstrained route silently drops bounds or nonlinear constraints.

`least_squares` accepts `GaussNewton`, `LevenbergMarquardt`,
`FiniteDifferenceGaussNewton`, `BoundedGaussNewton`, and
`BoundedLevenbergMarquardt`. The differentiated methods use matrix-free Jacobian
products over arbitrary real array PyTrees. Levenberg--Marquardt accepts or rejects
trial steps by the actual-to-predicted reduction ratio and updates damping accordingly;
rejected steps do not mutate the accepted iterate. The finite-difference method
constructs a deterministic coordinate Jacobian, accounts for every residual evaluation,
and does not advertise implicit differentiation.

Bounds on `NonlinearLeastSquaresProblem` are never converted to residual penalties.
Unbounded methods reject them. The bounded methods mask the active set, solve a
matrix-free free-variable Gauss--Newton trust model, project every candidate before
residual evaluation, and recompute predicted reduction for the actual projected
displacement.

!!! example
    ```python
    import jax.numpy as jnp
    import phydrax as phx


    problem = phx.optim.NonlinearLeastSquaresProblem(
        lambda x, _: jnp.asarray([x[0] ** 2 - 2.0]),
        problem_id="square-root",
    )
    result = phx.optim.least_squares(
        problem,
        jnp.asarray([1.0]),
        method=phx.optim.LevenbergMarquardt(),
        termination=phx.optim.OptimizationTermination(
            absolute_optimality=1e-10,
            maximum_steps=50,
        ),
    )
    assert result.successful
    ```

`CompositeLeastSquaresProblem` represents residual squares plus an optional
signed scalar objective. `GeneralizedGaussNewton` uses the residual Gauss--Newton
operator plus the exact signed scalar Hessian, native MINRES, and damped Armijo
globalization. The default route remains matrix-free.

`CompositeLeastSquaresProblem(..., residual_linearization=provider)` optionally
accepts a callable `(parameters, args) -> phydrax.linalg.PreparedLinearization`.
It is called once at each model-preparation point; its retained primal and native
JVP/VJP actions replace generic residual linearization, without replaying the primal
for validation. Trial objective evaluations still use `residual`. The provider owns
same-point and same-argument correctness and must represent that exact residual.
The artifact source must have the canonical `PyTreeSpace(parameters)` identity,
including tree, dtype, and pairing, rather than merely an equal coordinate count;
its target must validate the real floating residual tree. Named scientific spaces
inside a composed artifact may retain their own identities. Callback array leaves
remain dynamic Equinox leaves, not static closure storage. Supplying this hook
changes the represented callback/compiler identity; it does not change scalar
Hessian exactness, GGN curvature, solver policy, or work-count conventions.

Composite solve execution has two exact lifecycle phases: one native
`lax.while_loop` owns every optimization iteration, then one final-point model
evaluation owns status, diagnostics, and result construction. Public
`composite_least_squares` composes both without changing semantics. Qualification
and benchmarks may compile the phases separately so the final evidence evaluation
is not duplicated inside the recurrent executable; there is no host
synchronization inside the numerical iteration.
The historical expanded-operation and textual-loop regression ceilings belong to
the STEP executable that established them. Structurally distinct FIT iteration
and finalization phases report those counts but are admitted by the declared IR
byte ceiling, phase deadlines, explicit numerical working-set policies, and
official compiler memory evidence; they are not forced to equal a STEP graph.

For explicitly bounded parameter spaces, set
`curvature_materialization=phx.linalg.MaterializationPolicy(...)`. Native linalg
prepares the undamped current-point curvature once per active step; every damping
trial reuses that matrix with its declared diagonal shift. Accepted-point changes
prepare fresh curvature. Neither indefinite scalar curvature nor native linear
failure evidence is replaced by a positive-semidefinite approximation.

The policy limits matrix entries and bytes before allocation. It does not bound
the prepared derivative model, compiler workspace, or whole optimizer state.
The materialized route reports `matrix_free=False` and distinct method provenance;
its representation, compiler/PyTree identity, and floating-point reduction order
are not interchangeable with historical matrix-free templates. Derivative-work
counts charge the parameter-space basis actions once, not each subsequent dense
MINRES matrix-vector product.


### Composite proximal methods

`ProximalProblem` separates a differentiable scalar objective from one
`AbstractProximalFunctional`. `ProximalGradient`, accelerated proximal gradient, and
`ProximalNewton` all terminate on the composite gradient-mapping norm and return it as
`composite_stationarity`; they do not substitute the smooth gradient norm.

Built-in functionals cover L1, elastic net, box and callable indicators, simplex
projection, grouped L1/L2 penalties, and the nuclear norm. Their proximal maps act over
the complete declared PyTree leaves. Nuclear shrinkage uses singular values, group
shrinkage uses the declared axis, and indicator values are exactly zero or infinity.
The accelerated method restarts when its extrapolation ceases to be useful.

`FunctionalSolver.solve` accepts `GaussNewton`, `LevenbergMarquardt`, and
`GeneralizedGaussNewton`. It freezes the sampled objective realization for the complete
nonlinear solve and builds a residual vector from the same weighted residual roots used
by KFAC. Plain least-squares methods require residual-based terms and reject model-level
scalar losses. `GeneralizedGaussNewton` additionally retains signed
`IntegralFunctional` terms and model-level scalar losses as raw scalars: its curvature is
the residual Gauss--Newton operator plus the exact scalar Hessian action, never the square
root of an already reduced scalar objective.

### Block residual graphs and robust least squares

`ResidualGraphProblem` lowers explicit `ParameterBlock` and `ResidualBlock`
objects to the ordinary `NonlinearLeastSquaresProblem` contract. Blocks declare
parameter dependencies, weights/covariances, robust losses, bounds, manifold
retractions, and elimination groups. A one-callback residual lowers to one
parameter block and one residual block rather than creating a second convention.

Robust losses provide `rho`, first derivative, second derivative, and convex
model evidence. Native choices are identity, Huber, soft-L1, Cauchy, arctangent,
Tukey, and scaled composition. `linearize_residual_graph` assembles each factor
only over the parameter blocks it references. Its robust normal model retains
the radial second-order block curvature and clips only a negative radial
eigenvalue, with the number of clipped blocks retained as evidence.

`ResidualGraphLinearization.curvature` retains one linearization at each factor’s
projected tangent origin. It applies the Jacobian and its adjoint without storing
local Jacobians or Gram matrices. `jacobian_support_upper_bound` is the declared
factor incidence bound, not a measured count of nonzero derivatives. Use
`curvature.mv(direction)` for an action; dense output requires explicit admission.
`workspace_max_bytes` bounds the solver’s tape and trial storage before evaluation;
it does not bound intermediate storage inside an arbitrary residual callback.

A small admitted pivot is factored once and used in a stationary Schur complement.
A larger pivot is solved iteratively **as a preconditioner** for full-system FGMRES.
`prepare_schur_plan` binds the partition, precision and inner/outer policies.
`solve_schur_system` returns `SchurSolveResult`: inspect `successful`, `step`,
full residual norm and inner/outer work, including failed attempts.

`prepare_residual_graph` fixes block shapes, factor adjacency, and elimination
ordering. `plan_least_squares_route` selects dense QR/SVD, portable LSMR, stationary
Schur or block-preconditioned FGMRES from dimensions, budget, and elimination groups;
constant parameter blocks do not consume solve coordinates. `solve_residual_graph`
executes that plan, reports the route and plan IDs, and uses
`prepare_schur_plan`/`solve_schur_system` when Schur elimination is selected.
Route planning is therefore executable policy rather than advisory metadata.

The trust-region residual family includes traditional and subspace dogleg,
dogbox, trust-region reflective bounds, matrix-free bounded GN/LM, and POUNDERS
residual interpolation. `VariableProjectionProblem` eliminates a declared
linear coefficient block at every nonlinear point and differentiates the
reduced residual. `POUNDERS` is model-based derivative-free least squares; its
public success is independently recertified from finite-difference physical
stationarity and bounds, not from the interpolation model's stopping flag. It
is distinct from coordinate finite-difference Gauss--Newton.

Model-based and dense least-squares methods reuse `NonlinearPrecisionPolicy` for
parameter/model storage, direction arithmetic, widened reductions, certificate
decisions, and returned parameters. Interpolation fits, dogleg systems, POUNDERS,
variable projection, finite-difference Gauss--Newton, and Schur complements route
dense algebra through `phydrax.linalg`. `MinimizationResult` and
`LeastSquaresResult` retain the parent precision envelope; interpolation-model and
physical-certificate envelopes remain named children.

Factor graph lifecycle functions track changed factors, affected parameters,
relinearization thresholds, factor/parameter versions, and topology-changing
add/remove operations. `FactorGraphCertificate` checks objective stationarity,
finiteness, and manifold membership at the same returned parameters.

### Bounds and nonlinear constraints

`Bounds` materializes scalar or PyTree lower and upper values against the parameter tree,
broadcasts each bound to its corresponding leaf, and rejects incompatible or inverted
bounds. `ProjectedGradient`, `ProjectedLBFGS`, `ActiveSetNewton`, and
`BoundedNewtonTrustRegion` all preserve the closed box at every accepted iterate.
Projected L-BFGS stores curvature only from accepted projected steps. Active-set Newton
solves over free variables and reports active-set size, primal feasibility,
complementarity, and direction fallbacks. `BoundedNewtonTrustRegion` uses the shared
Steihaug--Toint kernel over a masked Hessian action, detects negative curvature, and
recomputes the local model for the displacement after projection.

`NonlinearConstraint` represents any differentiable residual bounded componentwise by
`lower <= c(x) <= upper`; equal finite bounds are equalities. `AugmentedLagrangian`
normalizes equality and inequality multipliers, increases its penalty only when
feasibility progress is insufficient, and delegates each frozen subproblem to an
unconstrained inner method. `SQP` forms explicit local QP subproblems through
`solve_quadratic_program`. Its optional filter keeps objective and violation dominance
separate; its second-order correction relinearizes constraints at the trial point to
address the Maratos effect. Elastic restoration has a distinct failure status.
`PrimalDualInteriorPoint` is the single native primal-dual method. Its explicit
`mode` selects dense filter, matrix-free centered, matrix-free predictor-corrector,
or exact sparse augmented KKT execution. The dense and matrix-free modes preserve
their original accepted-point, restoration, and transformed-execution contracts.
The dense filter mode batches objective/constraint values for all trial
alphas, then checks derivatives only for value-eligible trials, in the original
alpha order. `derivative_batch_size=1` is the low-memory default; larger
positive integer caps explicitly trade derivative scratch for parallelism.
The first derivative-finite admissible trial wins for every cap, including
when an earlier trial has finite values but nonfinite derivatives. Derivative
scratch is bounded by `O(B m n)` for cap `B`, constraint count `m`, and primal
dimension `n`, instead of all line-search trials' Jacobians. Gradient and
Jacobian diagnostics count the evaluated derivative lanes, including the
accepted batch's later lanes; the initial scaling evaluation is reused.
The matrix-free modes prepare one constraint linearization and one
Lagrangian-gradient linearization at each outer iterate. Their JVP/VJP and
Hessian actions are reused across Krylov products and both predictor/corrector
right-hand sides; a changed primal point or multiplier state gets fresh
preparation rather than a stale numerical tape.
The sparse mode consumes a prepared `StructuredNonlinearProgram`, retains one
bound-form slack per non-equality constraint component, and reuses one KKT
factorization across affine predictor and centering-corrector right-hand sides.

`MethodOfMovingAsymptotes` targets a different regime: a very large bounded
design vector and relatively few smooth inequalities. It requires finite
positive-width bounds and a feasible initial point, keeps the separable
subproblem matrix-free in design dimension, and solves only the small
constraint dual. Equality constraints are rejected. Final success is based on
the original objective and constraints through an active-KKT certificate, not
on convergence of the convex approximation alone. Setting
`MMAPolicy(globalization="gcmma", ...)` (`MMAGlobalization`: `"none"` or
`"gcmma"`) activates Svanberg's globally convergent MMA (GCMMA) inner
conservatism loop governed by `rho_initial`, `rho_minimum`, `rho_scale_factor`,
`max_inner_steps`, and `conservatism_tolerance`: each outer iteration increases
the objective and per-constraint conservatism parameters until the convex
approximating model majorizes the true objective and constraints at the trial
point (or `max_inner_steps` is reached), recording total inner steps in
`MMAEvidence.inner_iterations`. The default `globalization="none"` preserves
standard MMA behavior and canonical `MMAPolicy.policy_id`.

`prepare_constrained_model` remains the canonical dense equality/lower/upper
model. `SQP(hessian_update=...)` supports damped BFGS, SR1, and exact Lagrangian
Hessians. `FilterGlobalization` owns fixed-capacity objective-feasibility filter
semantics shared by constrained methods.

`plan_kkt` currently declares the actually executed `dense-augmented` form.
`factor_kkt` routes its factorization through `phydrax.linalg`;
`solve_factored_kkt` reuses it for additional right-hand sides. Sparse structured
execution separately uses `plan_sparse_augmented_kkt` and
`assemble_sparse_augmented_kkt`, which compile exact Hessian, Jacobian, barrier
diagonal, regularization, and slack-coupling routes into one full-symmetric
canonical sparse operator.

KKT inertia records its source and whether zero inertia is reliable. Dense
certification uses the Hermitian spectral precision path. A provider-reported
inertia is never silently treated as equivalent evidence. Final optimizer
success remains subordinate to an independently reconstructed KKT certificate.
An internal success whose stationarity, feasibility, regularity, or
complementarity misses tolerance is returned as explicit certification failure.
The current cuDSS capability declares zero inertia unreliable, so the
nonconvex structured IPM rejects it as a KKT provider. The sparse-augmented
representation remains executable through a certified dense provider; cuDSS
becomes eligible only when its zero-inertia evidence passes the provider gate.

!!! example
    ```python
    constraint = phx.optim.NonlinearConstraint(
        lambda x, _: jnp.asarray([x[0] + x[1]]),
        lower=1.0,
        upper=1.0,
    )
    constrained = phx.optim.MinimizationProblem(
        lambda x, _: jnp.sum(x**2),
        constraints=(constraint,),
        problem_id="minimum-norm-sum",
    )
    result = phx.optim.minimize(
        constrained,
        jnp.asarray([0.0, 0.0]),
        method=phx.optim.SQP(),
    )
    ```

### Structured sparse nonlinear programs

`StructuredNonlinearProgram` is the fixed-topology bound-form optimization IR.
It owns the scalar objective, constraint vector, variable and constraint bounds,
source identities, exact sparse Jacobian plan, optional exact sparse scalar
Lagrangian-Hessian plan, and structure identity.

`prepare_structured_template` freezes dimensions, argument signatures, bound
roles, and derivative topology. `bind_structured_numeric` binds dynamic args,
bound values, and scaling. `refresh_structured_nonlinear` changes numeric values
while rejecting every shape, dtype, finite-role, equality-role, or sparsity
change. `PreparedStructuredNonlinearProgram` is therefore reusable across
fixed-topology parameter families without rediscovering derivatives.

`AbstractStructuredNonlinearMethod` is the method-neutral execution boundary.
`solve_structured_nonlinear` accepts native `PrimalDualInteriorPoint` and
external `IpoptMinimize` implementations without domain-side backend tests.
`StructuredNonlinearResult` contains the generic `MinimizationResult`, exact
structured work, and the exact `numeric_binding_id` used for execution. Structured
JVP, VJP, and continuation operations require that identifier to match the prepared
numeric binding. Only `PrimalDualInteriorPoint(mode="sparse-augmented")` advertises
and accepts a portable `StructuredNonlinearWarmStart` containing the primal,
complete constraint multipliers, and direct variable-bound multipliers. Dense and
matrix-free routes reject supplied structured warm starts instead of silently
discarding their dual state.

`solve_pooled_structured_nonlinear` advances more independent structured tasks
than execution lanes while retaining input order, exactly-once completion,
failure results, completion placement, utilization, and one execution-signature
identity. Pooling is explicit and never splits mathematically coupled case axes.

`compile_structured_minimization` lowers a fixed-topology PyTree
`MinimizationProblem` into the same IR. `compile_structured_state_design` and
the control compilers reuse this path rather than defining alternate sparse NLP
representations.

`IpoptMinimize` implements the same structured method boundary through low-level
`cyipopt.Problem` callbacks. Install `phydrax[ipopt]` together with an external
Ipopt library, or use conda-forge's `ipopt` and `cyipopt` packages. The adapter
canonicalizes duplicate-free Jacobian coordinates and one lower-triangular
Hessian representative per symmetric pair. Without a Hessian plan it declares
limited-memory mode; an exact plan and an approximation override are mutually
exclusive. No backend is selected by problem size and no failure causes a
fallback.

`StructuredIpoptEvidence` retains mapped/raw status, complete callback and
host/device conversion counts, sparse plan identities, option identity, Hessian
mode, and a typed final `StructuredNonlinearWarmStart`. Warm starts require the
exact program and structure IDs and finite sign-valid bound multipliers. Final
multipliers are normalized into a `ConstrainedOptimalityCertificate`; Ipopt
backend success that misses the requested physical KKT tolerance is returned as
certification failure. This external route declares
`implicit_differentiation=False`; ordinary
`IpoptMinimize.solve(MinimizationProblem, ...)` remains separate.

`structured_solution_jvp` and `structured_solution_vjp` differentiate certified
fixed-active or barrier KKT equations. `structured_parameter_continuation`
exposes a certified fixed-active KKT branch to `phydrax.continuation`.

::: phydrax.optim.StructuredNonlinearProgram

::: phydrax.optim.PreparedStructuredNonlinearProgram

::: phydrax.optim.StructuredNonlinearWarmStart

::: phydrax.optim.StructuredNonlinearResult
::: phydrax.optim.IpoptCallbackCounts

::: phydrax.optim.IpoptStatusEvidence

::: phydrax.optim.StructuredIpoptEvidence

### Implicit solution maps

`implicit_minimize` and `implicit_least_squares` expose converged unconstrained
solutions as differentiable functions of `args`. Their derivatives solve the
stationarity or normal-equation tangent system rather than differentiating through
optimizer iterations. The initial guess selects the local solution branch and has zero
implicit sensitivity.

`implicit_constrained_minimize` applies the same contract to bounds, nonlinear
inequalities, and equalities. It canonicalizes every finite lower and upper side, solves
the primal problem through any method declaring `implicit_differentiation`, and
differentiates the locally fixed active-set KKT system with the configured
`LinearSolvePolicy`. Native projected methods, `AugmentedLagrangian`, `SQP`, and
`PrimalDualInteriorPoint` return the multiplier, slack, activity, and
stationarity certificate required by this path.

The constrained derivative is classical only at a successful regular KKT point with a
strictly complementary active set. A failed primal solve, ambiguous activity, or
singular active KKT matrix raises an explicit runtime error; Phydrax does not choose a
subgradient at an active-set transition. The solution map supports forward and reverse
mode, filtered JIT, nested parameter and argument PyTrees, and batching. Constraint
topology and bound roles remain static across transformed calls.

`constrained_solution_jvp` and `constrained_solution_vjp` expose both
`fixed-active` and `barrier` derivative systems with condition and active-set
evidence. The fixed-active route uses only the certified active inequalities;
the barrier route differentiates positive slack-multiplier complementarity.

Their default `route="matrix-free"` prepares the KKT residual once and solves
its Jacobian actions. Constraint multiplier recovery also uses transpose
actions; structured derivatives use the program's sparse Jacobian plan and
identity rows for variable bounds. `route="dense-svd"` is an explicit
alternative, bounded by `materialization=MaterializationPolicy(...)`.
The selected route, native `linear_diagnostics`, and matrix-free
`regularity_evidence` are retained on the sensitivity result.

Matrix-free regularity is not inferred from one finite solve. A streaming
all-direction inverse-residual certificate proves invertibility when
`norm(I - A B, infinity) < 1`; it retains only linear-capacity row sums.
`condition_estimate` is then a conservative upper bound on the 2-norm
condition, rather than the dense SVD estimate. This certificate requires
one additional solve per KKT coordinate and may refuse uncertain or
ill-conditioned points. Dense SVD additionally requires full numerical
rank. Both routes return `regular=False` and NaN sensitivities for failed,
nonconverged, singular, or uncertified solves; neither weakens the existing
`1e12` condition threshold.

!!! example
    ```python
    import jax
    import jax.numpy as jnp
    import phydrax as phx


    problem = phx.optim.MinimizationProblem(
        lambda x, target: 0.5 * jnp.sum((x - target) ** 2),
        bounds=phx.optim.Bounds(-jnp.inf, 1.0),
    )

    def solution(target):
        return phx.optim.implicit_constrained_minimize(
            problem,
            jnp.asarray([0.0]),
            args=target,
        )[0]

    active_sensitivity = jax.grad(solution)(jnp.asarray(2.0))
    assert jnp.allclose(active_sensitivity, 0.0)
    ```


### State/design optimization

`StateDesignProblem` keeps the state equation, scalar design objective, design
bounds, optional `StateDesignConstraint` values, state solver, and physical
acceptance policy separate. `ReducedAdjoint` solves the state for each accepted
unconstrained design and obtains the reduced gradient with one transpose solve.
`ReducedMMA` adds scalar inequalities, reuses the accepted state linearization,
and computes one objective adjoint plus only the state-dependent constraint
adjoints. It supports the same `MMAPolicy(globalization="gcmma")` inner
conservatism loop over accepted state solves. It requires at least one finite inequality and does not accept vector
constraints or equalities. `SimultaneousKKT` is the unconstrained coupled
state/adjoint/stationarity alternative.

Every reduced method returns `StateDesignResult` with the state and design kept
separate and with residual, optimality, feasibility, state-acceptance, and
linear-solve evidence. A failed candidate state solve is rejected rather than
differentiated; `ReducedMMA` also shrinks its move limit. None of these local
methods claims a global optimum.

#### Accepted response pullbacks and block evidence

`prepare_state_design_linearization(problem, design, initial_state, *,
args=None, linear_policy=None, component=None)` solves and independently accepts
one physical state, then stores an immutable matrix-free residual linearization.
One joint `PreparedLinearization` of `(state, design)` supplies the residual,
state tangent/transpose actions, and design pullback. Repeated responses at
that immutable point share its prepared derivative work.
Changing the design, arguments, or realization requires a new preparation; this
function does not run a design optimizer.

When the design is the PARAMETER lane of a bound model, pass the owner's
`StateDesignComponentAdmission(binding, *, kind, surfaces=(MODEL_PARAMETER,),
policy=None)` as `component`. The admission forms the binding's contract for
`DifferentiationRequest(surfaces, authority=binding.authority)` under `policy`,
requires the model's `DIRECT` route, and requires
`authority_admits(binding.authority, DIRECT, kind)`: a `SURROGATE` network
supplies a `PHYSICAL_RESIDUAL` or `DATA_FIT` design and is refused for
`SOLUTION_MAP`. `kind` is the caller's declaration of the objective's meaning;
it is not inferred from the response. `admission.design(binding)` returns the
admitted lane and refuses a binding whose authority, slot, or model execution
contract differs from the admitted binding. Arrays carry no binding identity, so
`prepare_state_design_linearization` checks only that the design has the
admitted lane's PyTree structure, shapes, and dtypes before the state solve;
obtain the design through `admission.design(binding)`.
`StateDesignLinearization.component` and
`StateDesignResponseVJP.component` carry the admission beside the separate
accepted-primal (`state_acceptance`) and accepted-adjoint
(`adjoint_acceptance`) evidence. The owner's accepted response never widens
what the component's authority admits.

`state_design_response_vjp(linearization, response=None, cotangent=None, *,
depends_on_state=True)` pulls a response cotangent back to the design through
the accepted fixed realization. The response signature is
`response(state, design, args)`. Omitting it selects the scalar objective; a
nonscalar response requires a matching cotangent PyTree. State-dependent
responses solve the transpose state system, while `depends_on_state=False`
computes only the direct design VJP and performs no adjoint solve. The result is
a first-order response derivative, not a derivative of an optimizer trajectory.

Use `StateDesignResponseVJP.design_cotangent` only when its `accepted` flag is
true. That flag jointly requires accepted state and adjoint evidence, an
unchanged realization, and finite response, cotangent, and gradient leaves;
backend success or finite fallback values alone are insufficient.
`StateAcceptanceEvidence.from_blocks` and
`AdjointAcceptanceEvidence.from_blocks` retain named child evidence and combine
it with the maximum dimensionless defect. Every block must pass its own
physical-scale tolerance, finiteness, admissibility, realization, and accepted
status gates, so a small-scale failed equation cannot disappear inside one
aggregate norm.

#### Structured all-at-once physical acceptance

`compile_structured_state_design(problem, initial_state, initial_design, *,
sample_args=None, exact_hessian=True, compiler="auto", chunk_size=None)` lowers
the state equation as an equality alongside all design constraints in the
fixed-topology `StructuredNonlinearProgram`. This is the route for composed
vector constraints and equalities. `solve_structured_state_design` decodes the
returned state/design pair and then calls the original
`StateDesignProblem.state_evidence` on the final physical residual. The
result's status becomes `CERTIFICATION_FAILED` when the structured optimizer
reports success but this independent final acceptance fails. Solver KKT
success is therefore not substituted for physical acceptance, and named block
evidence remains available in `StructuredStateDesignResult.state_acceptance`.

#### Multipoint shared and local designs

`StateDesignCase(case_id, problem, initial_state, design_binding, *, args=None)`
defines one independent operating point. Its binding receives only
`(shared, own_local, case_args)` and returns the complete child design.
`MultipointStateDesignProblem(cases, *, objective=None, constraints=(),
design_bounds=None, has_aux=False, problem_id=...)` lowers through
`to_state_design_problem()`, with

```text
state  = (state_0, ..., state_n)
design = {"shared": shared_tree, "local": (local_0, ..., local_n)}
```

The default objective sums child objectives; an explicit multipoint objective
or constraint sees the complete state/design and outer `args`. Child
constraints and physical design bounds are always retained. A child's bound
through an arbitrary binding becomes a nonlinear constraint rather than a
projected bound on unrelated shared coordinates. State and adjoint acceptance
are case-ID block compositions, and a trial commits or rejects the complete
case tuple. Cases may be heterogeneous, but there is no cross-case state
coupling or execution pool.

After lowering, use the ordinary reduced or structured paths. `ReducedAdjoint`
requires the composed problem to have no constraints. `ReducedMMA` retains its
scalar-inequality-only limitation, which includes child bounds after
composition; use the structured all-at-once path for vector constraints or
equalities.

#### Frozen state/design reparameterization

`reparameterize_state_design(problem, decode, latent_template,
physical_template, *, decoder_id, realization_id, latent_bounds=None,
design_admissibility=None)` composes one deterministic frozen decoder through
the physical residual, objective, certification, and constraints. Templates
fix the latent and physical PyTree structures, leaf shapes, and dtypes.
`decoder_id` identifies fixed code/weights and `realization_id` identifies the
fixed geometry, mesh, and schema realization. Array leaves captured by an
Equinox decoder are stop-gradient at preparation; mutable weights, random
keys, and evolving geometry are outside the contract.

Latent bounds constrain the latent problem but never replace original physical
bounds. Physical bounds are retained as composed, state-independent
constraints, and `design_admissibility` can reject an invalid decoded geometry
before a physical solve. `StateDesignParameterization.response_vjp(...)`
composes the accepted physical response VJP with the decoder pullback and
returns `LatentStateDesignVJP`. Optimization of
`parameterization.problem` certifies stationarity only within the decoder
image: latent stationarity is not stationarity, feasibility, or optimality in
the unrestricted physical design space.

To precondition latent updates by the physical geometry of the decoder image,
call `pullback_natural_gradient(decode_or_parameterization, latent,
physical_gradient, *, policy=None, physical_metric=None, weight_mask=None,
initial_step=None)` or `StateDesignParameterization.natural_gradient(...)`.
The routine prepares `prepare_linearization(decode, latent)` once and solves
the damped pullback-metric SPD system `(J^T M_w J + lambda I) step = J^T
physical_gradient` matrix-free through `phydrax.linalg` (defaulting to `PCG`),
reusing the tangent (`jvp`) and cotangent (`vjp`) actions across every Krylov
iteration without forming `J` or a dense latent metric matrix. An optional
symmetric PSD `physical_metric` (`AbstractLinearOperator` or callable) and
non-negative `weight_mask` (applied symmetrically as `W^(1/2) M W^(1/2)` to
preserve self-adjointness and PSD for non-diagonal metrics such as consistent
FE mass matrices) weight the physical space, and `initial_step` supplies a
Krylov warm start when `PullbackMetricPolicy.use_warm_start=True`.
`PullbackMetricPolicy` configures `damping`, `damping_mode`
(`PullbackDampingMode`: `"fixed"` or `"rayleigh_relative"`, which scales
`damping` by the Rayleigh quotient `<J g, M_w J g> / ||g||^2` floored at
`minimum_damping`), and `linear_policy`. The returned
`PullbackNaturalGradientResult` exposes `step`, `raw_gradient`,
`effective_damping`, `linear_result`, `metric_norm`, and `accepted`.

#### Anchored physical target matching

`AnchoredTargetProblem` matches a nonempty vector of named fine-model responses
to fixed targets over a bounded real design vector. Both the physical evaluator
and `AnchoredResponseModel.predict` return
`(responses, valid, evidence)` with fixed evidence PyTree structure. Target
success is the maximum absolute scaled response error plus physical constraint
feasibility; inner least-squares stationarity is not success.
An implicit predictor's `valid` flag must include its own physical state
acceptance. Evaluators and `args` must be deterministic or use one explicitly
frozen realization for the solve. Each declared `NonlinearConstraint` receives
`(design, responses)` as its parameter PyTree: actual merit uses fine responses
and predicted merit uses corrected responses. Stochastic resampling is outside
this contract.


At an accepted anchor \((x_k,y_k)\), the fixed correction is either

\[
\widehat y(x)=y_k+m(x)-m(x_k)
\]

or

\[
\widehat y(x)=y_k\,m(x)/m(x_k).
\]

`correction="multiplicative"` requires an explicit strictly positive
`minimum_denominator` in response units. An unsafe anchor is rejected: no
epsilon is inserted and the method never switches correction models.

```python
import jax.numpy as jnp
import phydrax as phx


def response(design, args):
    del args
    values = jnp.asarray([design[0] ** 2])
    return values, jnp.all(jnp.isfinite(values)), {"defect": jnp.asarray(0.0)}


problem = phx.optim.AnchoredTargetProblem(
    response,
    phx.optim.AnchoredResponseModel(response, correction="additive"),
    targets=jnp.asarray([1.0]),
    response_names=("load",),
    scales=jnp.asarray([1.0]),
    bounds=phx.optim.Bounds(0.1, 2.0),
)
result = phx.optim.solve_anchored_target(
    problem,
    jnp.asarray([0.5]),
    method=phx.optim.AnchoredTargetMethod(maximum_evaluations=8),
)
```

Each inner bounded solve freezes one accepted fine/model anchor. Actual and
predicted reductions use the same scaled least-squares merit, including
canonicalized physical constraints. Invalid, non-improving, or unevaluated
trials cannot replace the accepted anchor; their evidence remains separately
observable. `maximum_evaluations` counts the initial and every attempted fine
evaluation, while predictor residual evaluations are reported separately.
`AnchoredTargetResult.accepted` means that its retained fine anchor is valid;
only `successful` also certifies target tolerance and feasibility. The returned
result is stop-gradient, and differentiating the outer trajectory is
unsupported.

`execution="native"` uses a JAX outer loop and pure JAX callbacks and may be
JIT-compiled. `execution="host"` keeps the same acceptance policy but calls the
physical evaluator outside tracing while the predictor and inner solve remain
native; it cannot be JIT-transformed. Host exceptions propagate, so expected
physical failures must be reported by the evaluator as `valid=False`.

### Stochastic objectives and decomposition

`StochasticProblem` combines a scenario loss, an explicit `AbstractSamplingPolicy`, a
law-invariant risk, optional bounds, and optional chance constraints. `FixedSampling` and
`MonteCarloSampling` make frozen versus per-iteration refresh semantics explicit.
`ExpectationRisk`, `MeanVarianceRisk`, `CVaRRisk`, and `EntropicRisk` operate on
normalized nonnegative scenario weights.

`StochasticAdam` is the stochastic-gradient baseline. `ProgressiveHedging` and
`ConsensusADMM` own scenario-local variables, consensus updates, and duals, and report
primal and dual consensus residuals. `ChanceConstraint` exposes both empirical
feasibility and a differentiable smooth estimate. The smooth estimate is converted into
a `NonlinearConstraint` only through `StochasticProblem.frozen`; stochastic-gradient
methods reject chance constraints rather than silently adding an undocumented penalty.

`ProgressiveHedging` and `ConsensusADMM` deliberately keep scenario orchestration on
the host because their public contract accepts an arbitrary typed inner optimization
method and retains each inner result's provenance. Their fixed-shape
consensus/dual/residual algebra is compiled; the outer arbitrary-method workflow is not
advertised as one whole-program `jit`/`vmap` kernel.
If an inner method reports incomplete counts, consensus workflows may still run without
an evaluation budget, but they never add negative sentinel counts and reject
`maximum_evaluations` because that budget cannot be enforced truthfully.

### End-to-end workflow examples

#### Residual plus signed scalar

`CompositeLeastSquaresProblem` represents the objective
`0.5 * ||residual(parameters)||**2 + scalar(parameters)` without forcing the scalar term
into a residual square:

```python
import jax.numpy as jnp
import phydrax as phx


problem = phx.optim.CompositeLeastSquaresProblem(
    lambda x, _: x - 1.0,
    lambda x, _: -0.1 * x[0],
)
result = phx.optim.composite_least_squares(
    problem,
    jnp.zeros(1),
    method=phx.optim.GeneralizedGaussNewton(),
)
assert result.successful
assert jnp.allclose(result.parameters, jnp.array([1.1]), atol=1e-7)
```

#### Differentiable bilevel solve

Use an implicit solution map inside the outer objective. Its reverse-mode derivative
solves the stationarity tangent system rather than storing the inner iterations:

```python
import jax
import jax.numpy as jnp
import phydrax as phx


def validation_loss(training_target):
    fitted = phx.optim.implicit_minimize(
        lambda weight, target: (
            0.5 * jnp.sum((weight - target) ** 2)
            + 0.1 * jnp.sum(weight**2)
        ),
        jnp.zeros(1),
        args=training_target,
    )
    return jnp.sum((fitted - 1.5) ** 2)


hypergradient = jax.grad(validation_loss)(jnp.array([2.0]))
```

#### Constrained solve

```python
import jax.numpy as jnp
import phydrax as phx


constraint = phx.optim.NonlinearConstraint(
    lambda x, _: jnp.array([x[0] + x[1]]),
    lower=1.0,
    upper=1.0,
)
problem = phx.optim.MinimizationProblem(
    lambda x, _: jnp.sum(x**2),
    bounds=phx.optim.Bounds(0.0, 1.0),
    constraints=(constraint,),
)
result = phx.optim.minimize(
    problem,
    jnp.array([0.2, 0.8]),
    method=phx.optim.SQP(),
)
assert result.successful
assert result.diagnostics.primal_feasibility < 1e-7
```


### Iteration evidence and stopping

`minimize` and `least_squares` accept `iteration=IterationPlan(...)`.
Native accepted-point scalar and least-squares drivers expose their existing
`IterativeStepMetrics` at `attempt` or accepted `step` granularity. Pure stop
rules run after an accepted point; an uncertified early result reports
`OptimizationStatus.USER_STOPPED`.

External and specialized methods expose terminal evidence unless their adapter
owns an exact intermediate contract. `search_finite` instead accepts an
`IterationSession`: it emits typed records between compiled exhaustive-search
batches and consults separate host control at those boundaries. Adaptive
branch-and-bound accepts terminal sinks but rejects host stopping.

### Runtime and benchmark evidence

Native scalar, residual, composite, bounded, nonlinear-constrained, state/design, and
stochastic-gradient numerical loops are JAX-staged. Explicit iterations support eager
execution, filtered JIT, forward-mode JVPs, dynamic arguments, `vmap`, large maximum-step
budgets, and partitioned Equinox parameter PyTrees. Reverse-mode solution sensitivities
use `implicit_minimize`, `implicit_least_squares`, or
`implicit_constrained_minimize`; they do not reverse an unbounded dynamic iteration tape.

Curvature methods prepare one symbolic linear-solve template, then refresh only numeric
state. `setup_refreshes` counts template preparations; `numeric_refreshes` counts every
numeric bind and rebind of that template, including the initial bind. The
`prepared_refresh` capability is true only for methods using this lifecycle.
Refresh state exposes only array leaves to JAX; immutable template and callable
preconditioner structure is held as explicit static Equinox metadata rather than a
dynamic loop carry.

Run the benchmark suite with:

```bash
python -m tools.nonlinear_optimization_benchmarks
```

Use `--smoke` for a bounded contract check. JSON records report eager execution, separate
JIT compilation, first and steady compiled execution, first versus steady optimizer
steps, prepared setup/refresh counts, matrix-free scaling at multiple sizes, dense-memory
counterfactuals, frozen-objective line-search accounting, constrained and state/design
solves, and stochastic common-random-number behavior. Timings are descriptive
single-process measurements, not backend-independent performance claims.

::: phydrax.optim.MinimizationProblem

---

::: phydrax.optim.NonlinearLeastSquaresProblem

---

::: phydrax.optim.OptimizationTermination

---

::: phydrax.optim.MinimizationResult

---

::: phydrax.optim.OptimizationCapabilities

---

::: phydrax.optim.OptimizationProvenance

---

::: phydrax.optim.ConstrainedOptimalityCertificate

---

::: phydrax.optim.NewtonKrylov

---

::: phydrax.optim.NewtonTrustRegion

---

::: phydrax.optim.DenseNewtonDogleg

---

::: phydrax.optim.SteihaugToint

---

::: phydrax.optim.TrustRegionQuadraticProblem

---

::: phydrax.optim.solve_trust_region_subproblem

---

::: phydrax.optim.BoundedNewtonTrustRegion

---

::: phydrax.optim.NonlinearConjugateGradient

---

::: phydrax.optim.StrongWolfeLineSearch

---

::: phydrax.optim.GaussNewton

---

::: phydrax.optim.LevenbergMarquardt

---

::: phydrax.optim.FiniteDifferenceGaussNewton

---

::: phydrax.optim.BoundedGaussNewton

---

::: phydrax.optim.BoundedLevenbergMarquardt

---


::: phydrax.optim.ProximalProblem

---

::: phydrax.optim.ProximalGradient

---

::: phydrax.optim.AcceleratedProximalGradient

---

::: phydrax.optim.ProximalNewton

---

::: phydrax.optim.CompositeLeastSquaresProblem

---

::: phydrax.optim.CompositeLeastSquaresResult

---

::: phydrax.optim.GeneralizedGaussNewton

---

::: phydrax.optim.composite_least_squares

---

::: phydrax.optim.Bounds

---

::: phydrax.optim.NonlinearConstraint

---

::: phydrax.optim.ProjectedGradient

---

::: phydrax.optim.ProjectedLBFGS

---

::: phydrax.optim.ActiveSetNewton

---

::: phydrax.optim.AugmentedLagrangian

---

::: phydrax.optim.SQP

---

::: phydrax.optim.FilterGlobalization

---

::: phydrax.optim.PrimalDualInteriorPoint

---
::: phydrax.optim.MethodOfMovingAsymptotes

---

::: phydrax.optim.MMAGlobalization

---

::: phydrax.optim.MMAPolicy

---

::: phydrax.optim.MMAEvidence

---


::: phydrax.optim.implicit_minimize

---

::: phydrax.optim.implicit_least_squares

---

::: phydrax.optim.implicit_constrained_minimize

---

::: phydrax.optim.StateDesignProblem

---
::: phydrax.optim.StateDesignConstraint

---

::: phydrax.optim.ReducedMMA


---

::: phydrax.optim.StateAcceptancePolicy

---

::: phydrax.optim.StateAcceptanceEvidence

---

::: phydrax.optim.AdjointAcceptanceEvidence

---

::: phydrax.optim.StateDesignComponentAdmission

---

::: phydrax.optim.StateDesignLinearization

---

::: phydrax.optim.StateDesignResponseVJP

---

::: phydrax.optim.prepare_state_design_linearization

---

::: phydrax.optim.state_design_response_vjp

---

::: phydrax.optim.StructuredStateDesignCompilation

---

::: phydrax.optim.StructuredStateDesignResult

---

::: phydrax.optim.compile_structured_state_design

---

::: phydrax.optim.solve_structured_state_design

---

::: phydrax.optim.StateDesignCase

---

::: phydrax.optim.MultipointStateDesignProblem

---

::: phydrax.optim.StateDesignParameterization

---

::: phydrax.optim.StateDesignParameterization.natural_gradient

---

::: phydrax.optim.LatentStateDesignVJP

---

::: phydrax.optim.reparameterize_state_design

---

::: phydrax.optim.PullbackDampingMode

---

::: phydrax.optim.PullbackMetricPolicy

---

::: phydrax.optim.PullbackNaturalGradientResult

---

::: phydrax.optim.pullback_natural_gradient

---

::: phydrax.optim.AnchoredResponseModel

---

::: phydrax.optim.AnchoredTargetProblem

---

::: phydrax.optim.AnchoredTargetMethod

---

::: phydrax.optim.AnchoredTargetResult

---

::: phydrax.optim.solve_anchored_target
---


::: phydrax.optim.StochasticProblem

---


## Canonical linear and quadratic programs

`LinearProgram` and `QuadraticProgram` share one audited mathematical-programming
contract. Both accept optional equalities `Ax = b`, inequalities `Gx ≤ h`, and
native `Bounds`. Bounds do not appear on the public equality or inequality axes:
their lower and upper multipliers are reported separately. Fixed bounds are treated
as equalities internally without exposing synthetic rows.

`LinearProgram` stores no dense zero Hessian. A selected dense QP method creates its
temporary zero quadratic only at execution; sparse LP backends can consume the linear
form directly.

!!! example
    ```python
    import jax.numpy as jnp
    import phydrax as phx


    lp = phx.optim.LinearProgram(
        jnp.asarray([-1.0, -0.5]),
        inequality_matrix=jnp.asarray([[1.0, 1.0]]),
        inequality_rhs=jnp.asarray([1.0]),
        bounds=phx.optim.Bounds(0.0, jnp.inf),
        problem_id="bounded-lp",
    )
    lp_result = phx.optim.solve_linear_program(lp)
    assert lp_result.status == phx.optim.ConvexProgramStatus.OPTIMAL

    qp = phx.optim.QuadraticProgram(
        jnp.asarray([[2.0, 0.0], [0.0, 2.0]]),
        jnp.asarray([-2.0, -5.0]),
        equality_matrix=jnp.asarray([[1.0, 1.0]]),
        equality_rhs=jnp.asarray([2.0]),
        bounds=phx.optim.Bounds(0.0, jnp.inf),
        problem_id="bounded-qp",
    )
    policy = phx.optim.ConvexSolvePolicy(
        phx.optim.DensePrimalDualQP(),
        termination=phx.optim.ConvexTermination(absolute=1e-7),
    )
    qp_result = phx.optim.solve_quadratic_program(qp, policy=policy)
    assert qp_result.successful
    ```

Convexity remains an explicit mathematical contract. Array-valued `Q` is symmetrized
and carries asserted positive-semidefinite evidence; Phydrax never projects an
indefinite matrix onto the PSD cone. Control compilers attach verified evidence after
their explicit cost checks.

### Policies and methods

`ConvexSolvePolicy` separates the method, termination thresholds, regularization,
materialization permission, resource budgets, and failure mode. Available methods are:

- `DensePrimalDualQP`, the native dense predictor-corrector method;
- optional `HiGHSConvex`, host HiGHS LP, convex QP, and zero/nonnegative conic solver (`phydrax[highs]`, `phydrax.backends.HiGHSBackend`);
- optional `MPAXraPDHG`, restarted-average PDHG for assembled LP/QP;
- optional `MPAXr2HPDHG`, reflected restarted Halpern PDHG for LP.

No method fallback occurs. Dense resource rejection is a terminal configuration error,
not a request to select another backend.

Dense planning and direct QP solves check the assembled KKT entry count,
factorization bytes, and workspace estimate against the declared limits before
execution. `FailurePolicy("status")` returns audited terminal evidence;
`FailurePolicy("error")` raises when that audit is nonoptimal. These policies never
select a different method.

`ConvexTermination.absolute + relative * scale` is the original-data KKT audit
threshold; providers that expose relative stopping receive both components.
`primal_infeasible` and
`dual_infeasible` are direct tolerances for independently audited dual and primal
rays; they are not inferred from a provider status.

The native dense method solves with the explicit regularized Hessian
`Q + regularization * I`; the result audits that equation separately from
stationarity for the original `Q`. Its interior-point kernel is compiled once per
static layout (batch shape, dimensions, dtype, termination, regularization, step
fraction, and warm-start use), so repeated solves at fixed structure reuse it. MPAX
retains its scaling and first-order iteration evidence while Phydrax re-audits the
original unscaled program.

### Prepared lifecycle and warm starts

Repeated programs use:

1. `plan_convex_program`;
2. `prepare_convex_template`;
3. `bind_convex_numeric`;
4. `refresh_convex_program`;
5. `solve_convex_program`.

Refresh preserves dimensions, bound roles, constraint topology, dtype, batch shape,
method, and problem identity. It changes only numeric coefficients, increments
`numeric_version`, and creates a new runtime-unique `numeric_binding_id`.

The returned execution and provenance record the public program's `problem_id` and
`structure_id`, exact policy fingerprint, prepared numeric version, and numeric binding
identity. The binding identity distinguishes independently prepared programs that have
the same structure, policy, and version. Lowering an LP to a dense QP or conic provider
representation does not leak that internal identity.

`ConvexWarmStart` stores primal, equality-dual, inequality-dual, slack, and
bound-dual arrays for one exact `structure_id`. The native dense method requires
strictly positive inequality slacks and multipliers.
`ConvexWarmStart.from_result` explicitly interiorizes dual/slack arrays; a
primal on an active variable bound still requires a problem-aware shift into
the interior.

### Differentiation

`solve_quadratic_program_primal` is the differentiable, primal-only surface.
`ConvexDifferentiationPolicy("active-set-kkt")` differentiates the locally
fixed active KKT system in both forward and reverse mode. Every inequality
must be either strictly active or strictly inactive under the separate active
and strict-complementarity tolerances, and the resulting KKT matrix must be
numerically full rank. Weakly active or dependent active systems return NaN
derivatives rather than a selected minimum-norm generalized derivative.

`ConvexDifferentiationPolicy("barrier-kkt", barrier=...)` differentiates a
finite, explicitly centered primal-dual barrier system. It returns the
finite-barrier solution and never hides its smoothing scale.
`prepare_qp_sensitivity` retains one prepared linearization with reusable JVP
and VJP actions and reports whether the solution map is regular, one `regular`
flag per batched program case. MPAX exposes
only explicitly requested algorithmic differentiation: the selected method
must use `unroll=True` and the differentiation policy must be `"algorithmic"`.

`PreparedQPSensitivity` carries no solver status; pair it with the audited
`ConvexProgramResult` of the same program. `phydrax.control.prepare_receding_horizon_mpc_sensitivity`
does exactly that for every receding-horizon window: it composes one
`prepare_qp_sensitivity` per window through the exact affine state handoffs and
refuses the complete derivative unless every window is valid, OPTIMAL, and
`regular`. It admits only dense programs with zero regularization and no warm
start, and `"barrier-kkt"` there yields the explicitly smoothed window derivative
at the audited window solution.

### Results, audits, and certificates

`ConvexProgramResult` retains:

- primal variables;
- user equality and inequality multipliers/slacks;
- lower and upper bound multipliers;
- original and regularized stationarity;
- feasibility, complementarity, and KKT residuals;
- backend convergence and iteration evidence;
- `ConvexProgramCertificate`;
- `ConvexProgramProvenance`.

Public constraint arrays never include synthetic bound rows. The independent audit does
include native bounds when computing primal feasibility and stationarity.

`ConvexProgramStatus` distinguishes `OPTIMAL`, `ITERATION_LIMIT`,
`PRIMAL_INFEASIBLE`, `DUAL_INFEASIBLE`, `NONFINITE_INPUT`, `NONFINITE_OUTPUT`,
`NUMERICAL_FAILURE`, `BACKEND_FAILED`, and `INVALID_PROBLEM`. Infeasible or unbounded
statuses require an independently validated dual or primal ray. A backend status alone
is never promoted.

::: phydrax.optim.LinearProgram
    options:
        members:
            - __init__

---

::: phydrax.optim.QuadraticProgram
    options:
        members:
            - __init__

---

::: phydrax.optim.ConvexProgramResult
    options:
        members:
            - successful

---

::: phydrax.optim.ConvexSolvePolicy

---

::: phydrax.optim.ConvexTermination

---

::: phydrax.optim.DensePrimalDualQP

---

::: phydrax.optim.HiGHSConvex

---


::: phydrax.optim.prepare_convex_program

---

::: phydrax.optim.refresh_convex_program

---

::: phydrax.optim.solve_convex_program

---

::: phydrax.optim.solve_linear_program

---

::: phydrax.optim.solve_quadratic_program

---

::: phydrax.optim.solve_quadratic_program_primal

## Canonical conic programs

`ConicProgram` represents
`min 0.5 xᵀPx + qᵀx` subject to `Ax + s = b`, `s ∈ K`, and native variable
bounds. The public cone product supports:

- `ZeroCone`;
- `NonnegativeCone`;
- `SecondOrderCone`;
- `RotatedSecondOrderCone`;
- `PositiveSemidefiniteCone`;
- `ExponentialCone`;
- `PowerCone`;
- `ProductCone`.

Every cone exposes primal/dual projection, membership residual, interior margin,
dual-projection smoothness margin, and complementarity. Cone topology is static across
program batches and numeric refreshes.

`PositiveSemidefiniteCone(matrix_size)` uses Clarabel's Frobenius-isometric `svec`
coordinates: the upper triangle is stacked by column, diagonal entries are unchanged,
and off-diagonal entries are multiplied by `sqrt(2)`. For a three-by-three matrix the
order is `(00, 01, 11, 02, 12, 22)`. `pack` rejects materially nonsymmetric real
matrices; `unpack` reconstructs the symmetric matrix. Projection clips matrix
eigenvalues at zero and uses a stable spectral Fréchet rule. Repeated nonzero
eigenvalues are regular; any zero eigenvalue makes the ordinary projection derivative
unavailable.

`ExponentialCone()` has canonical coordinates `(x, y, z)` and the closed primal region
`y > 0, y exp(x/y) <= z`, together with the face `y = 0, x <= 0, z >= 0`.
`PowerCone(exponent)` has coordinates `(x, y, z)`, static
`0 < exponent < 1`, and constraint
`x^exponent y^(1-exponent) >= abs(z)` with nonnegative `x` and `y`.
Both asymmetric cones derive dual projection from Moreau decomposition,
`project_dual(v) = v + project(-v)`.
EXP membership and boundary products are evaluated in log form,
`log(y) + x/y`, before reconstructing a representable product. This preserves valid
float64 points with tiny positive `y` and ratios beyond the direct `exp` overflow
threshold; unrepresentable products remain explicit infinity/failure rather than a
clipped finite value.
For float32 POW projection, primal/polar classification is evaluated in original
coordinates at float64 working precision. General inputs are promoted before
normalization, so normalization preserves every representable float32 coordinate; the
scalar root and KKT derivative are then formed in normalized float64 coordinates and
cast back to float32. The normalized scalar and cone-boundary residual is bounded by
`512 * eps`. Qualification compares against a 100-digit reference over exponents
`0.01` through `0.99`, positive scales `1e-30` through `1e30`, and mixed-magnitude
coordinates spanning `1e-30` through `1e30`, with relative projection, scaled
feasibility, and JVP error bounded by `5e-5`. This is a bounded numerical contract, not
a uniform high-accuracy claim at every exponent/input combination.

The EXP and POW projectors use JAX-native, fixed-topology safeguarded
Newton-bisection roots. An accepted root must retain a sign bracket and satisfy
scale-aware residual and bracket-width evidence. Failed roots return nonfinite
projections, causing membership audits and conic sensitivities to fail closed. Their
custom JVPs differentiate the locally regular projection KKT system rather than the
finite root iteration schedule. Axis, face, spectral-zero, and region-transition points
have zero smoothness margin and are not ordinary differentiability claims.

The optional [Clarabel host backend](backends.md#clarabel-conic-programming) is
selected explicitly with `ConvexSolvePolicy(ClarabelInteriorPoint())`.
PSD, EXP, and POW blocks map directly to
the provider's native coordinates; rotated cones alone use a documented SOC isometry.
Native variable bounds are represented separately in the public result. Clarabel is
not a JIT or differentiation boundary and is never selected automatically. Its public
Phydrax program surface is dense even though the adapter passes assembled CSC matrices
to the host provider.

### Regular conic primal sensitivity

`prepare_conic_sensitivity` binds one `PreparedConvexProgram` to the exact
`ConvexProgramExecution` produced from its current `numeric_version`. It rejects stale
or structurally different executions before forming derivatives. The prepared object
contains only JAX numerical state and static cone topology; the Clarabel provider does
not enter the derivative kernel.

The derivative is defined by the direct projection-KKT residual. With
`s = b - Ax` and dual variable `y`, conic complementarity is equivalent to
`y = project_dual(y - s)`. Phydrax therefore differentiates

`H(x, y) = (P_effective x + q + Aᵀy, y - project_dual(y + Ax - b))`,

where `P_effective = P + λI` includes the solve policy's explicit regularization.
One solve with `D H` computes a JVP; one adjoint solve with `(D H)ᵀ` computes a VJP.
No homogeneous scale variable or solver iteration is differentiated.

`ConicProgramData` is the fixed-topology numerical data space. It contains tangents or
cotangents for `P`, `q`, `A`, `b`, lower bounds, and upper bounds. Cone identity and
block topology remain static. `conic_primal_jvp` maps one `ConicProgramData` tangent
to a primal tangent. `conic_primal_vjp` maps a primal cotangent back to
`ConicProgramData`.

Preparation classifies the audited slack and multiplier witnesses into a
`ConicActiveSetEvidence` record. Rows follow the lowered order (original cone rows,
then fixed, finite-lower, and finite-upper bound rows). Each row carries a
`ConicConstraintRole`: `EQUALITY`, `ACTIVE`, `INACTIVE`, `BOUNDARY` (nonpolyhedral
block with slack and multiplier on the boundary), or `AMBIGUOUS`. The record also
publishes the strict-complementarity margin of `multiplier - slack` and its threshold,
and the primal, dual, complementarity, and projection-KKT residual norms in original
coordinates with the scale-aware KKT tolerance.

Every `ConicSensitivityResult` carries a per-case `ConicSensitivityStatus`, an
`available` mask, and the evidence record. The value is published only where
`available` is true and is NaN elsewhere in status mode; error-mode linear policies
raise instead.

- `REGULAR_FIXED_ACTIVE`: the forward witness is optimal, finite, and KKT-consistent in
  original coordinates, strictly complementary, has the declared roles, and the
  derivative system is nonsingular and solved. The value is the classical derivative
  of the locally fixed-active solution map.
- `AMBIGUOUS_ACTIVE_SET`: weak complementarity, an SOC apex or transition surface, a
  zero PSD eigenvalue, or an EXP/POW projection transition. No derivative is
  published by default. Only an explicitly selected `ConicGeneralizedDerivativePolicy`
  (matrix-free route) publishes its selected generalized element.
- `ACTIVE_SET_CHANGED`: `prepare_conic_sensitivity(..., fixed_active_set=previous.active_set)`
  declared roles frozen at an earlier preparation of the same program structure, and
  the new forward witness has different roles.
- `SINGULAR_KKT`: the projection-KKT system has no nonsingularity or solve evidence,
  for example LICQ failure with nonunique multipliers; `linear_status` separates rank
  deficiency from iterative non-convergence.
- `FORWARD_FAILED`: the forward result is unsuccessful, non-finite, or its witness
  violates the original KKT conditions beyond tolerance.

Native bounds are lowered into fixed, finite-lower, and finite-upper cone rows. A fixed
bound has one valid tangent, so JVP inputs require equal lower and upper perturbations.
The VJP splits its cotangent equally between the two public bound arrays. Infinite
bounds accept only zero tangents and receive zero cotangents.

The dense derivative solve requires undamped `DenseSVD`, so full-rank and
condition evidence are available before any derivative is accepted. Tikhonov
damping would change the derivative equation and is rejected; regularize the
executed convex program through `ConvexSolvePolicy.regularization` instead.
Existing materialization and resource budgets bound this dense path.
Matrix-free conic sensitivity is separately available through
`prepare_conic_sensitivity(..., representation="matrix-free")` when its
operator-stability and preconditioning evidence passes.

Preparation and Clarabel execution remain host operations. Once prepared,
`conic_primal_jvp` and `conic_primal_vjp` are JIT-compatible JAX kernels, but this does
not make the forward Clarabel solve device-resident. The API provides first-order
mathematical solution sensitivity only; higher-order differentiation is unsupported.

```text
import equinox
import phydrax

prepared = phydrax.optim.prepare_convex_program(problem, policy)
execution = phydrax.optim.solve_convex_program(prepared)
sensitivity = phydrax.optim.prepare_conic_sensitivity(prepared, execution)

tangent = phydrax.optim.ConicProgramData.zeros_like(problem)
tangent = equinox.tree_at(
    lambda data: data.constraint_rhs,
    tangent,
    rhs_direction,
)
forward = phydrax.optim.conic_primal_jvp(sensitivity, tangent)
reverse = phydrax.optim.conic_primal_vjp(sensitivity, primal_cotangent)
```

::: phydrax.optim.ConicProgram

---

::: phydrax.optim.ConicProgramData

---

::: phydrax.optim.PreparedConicSensitivity

---

::: phydrax.optim.ConicSensitivityResult

---

::: phydrax.optim.ConicSensitivityStatus

---

::: phydrax.optim.ConicConstraintRole

---

::: phydrax.optim.ConicActiveSetEvidence

---

::: phydrax.optim.ZeroCone

---

::: phydrax.optim.NonnegativeCone

---

::: phydrax.optim.SecondOrderCone

---

::: phydrax.optim.RotatedSecondOrderCone

---

::: phydrax.optim.PositiveSemidefiniteCone

---

::: phydrax.optim.ExponentialCone

---

::: phydrax.optim.PowerCone

---

::: phydrax.optim.ProductCone

---

::: phydrax.optim.ClarabelInteriorPoint

---

::: phydrax.optim.solve_conic_program

---

::: phydrax.optim.prepare_conic_sensitivity

---

::: phydrax.optim.conic_primal_jvp

---

::: phydrax.optim.conic_primal_vjp


## Bounded global search: differential evolution

`DifferentialEvolutionSearch` configures a fixed-dimensional, bounded population
search. It supports `"best1bin"` and `"rand1bin"`, requires a population of at least
four, and uses a typed `phydrax.sampling` reference design for initialization. Latin
hypercube is the default; scrambled Sobol and the other supported designs are available
when their design guarantees fit the requested population size.

The root PRNG key determines initialization and every generation. The current point is
inserted as population member zero. Mutation overshoot is repeatedly reflected into the
closed box, the whole population is evaluated with `jax.vmap`, and non-finite objective
values are counted and treated as positive infinity for selection. Population
convergence means finite objective dispersion satisfies:

`standard_deviation <= absolute_tolerance + relative_tolerance * abs(mean)`.

It is not evidence that every basin was covered or that the global optimum was proved.
Exact generation, objective-evaluation, and invalid-evaluation counts are reported by the
consuming adapter.

Use the domain adapter matching the objective contract:

- `DesignConstraintSystem.search(...)` for compiled geometry design states;
- `phydrax.uq.search_map(...)` for full-data posterior densities in unconstrained
  posterior-position coordinates.

The configuration is not a generic callback-based public optimizer. New workflows should
expose explicit bounds, reconstruction, validity, and result semantics rather than
bypassing their domain contract.

::: phydrax.optim.DifferentialEvolutionSearch
    options:
        members:
            - __init__

### Model-based and multistart search

`BOBYQA` and `COBYQA` share the same quadratic interpolation, poisedness, trust
region, and polling kernel. BOBYQA accepts bounds only; COBYQA evaluates the
physical objective plus explicit feasibility merit and independently reports
the final physical objective and feasibility. Neither method claims global
optimality.

`MultiStartPolicy` deterministically generates bounded-uniform or normal starts,
divides the declared work budget across local solves, retains every status and
objective, and returns the best certified local result. `POUNDERS` is the
residual-wise counterpart for black-box least squares.

`nonlinear_peer_manifest.json` freezes source revisions and exact runtime
identities. Peer runners reject runtime-identity, revision, and complete
case-fingerprint mismatches before comparison. Root fingerprints cover the
relation, numeric parameters, initial state, validity domain, scaling,
termination, and implementation eligibility.

`best_nonlinear_campaigns.py` writes ordinary flat JSON rows. Backend outcomes
and independent mathematical certificates remain separate; root certificates
recompute the original relation and gate the physical residual norm, finiteness,
validity, and any declared known-root invariant. A solver-scaled residual is
secondary evidence, never the physical root certificate. Scaling preparation
time and its residual evaluation are included in scaled-route work.

Unavailable evidence uses `null` rather than non-finite sentinels, and lowering,
compilation, first execution, warmup, and every repeated steady sample remain
distinct where the backend exposes those phases. Performance comparisons
require identical runtime fingerprints and combine a declared practical
threshold with uncertainty over raw samples. Performance profiles are formed
per family and compatible work unit. Global rows certify a known global target
gap rather than relabeling local stationarity as global evidence.

## Gradient transformations and external optimizer compatibility

| Object | Standalone nonlinear API | `FunctionalSolver` | `fit_operator` | Geometry/UQ search |
|---|---:|---:|---:|---:|
| Native `phydrax.optim` transformations (`sgd`, `adam`, `adamw`, `rprop`, `lbfgs`, `chain`) | No | Yes | Yes | No |
| Optional Optax transformations (`phydrax[ml]`) | No | Yes | Yes | No |
| `phydrax.optim.soap` | No | Yes | Yes | No |
| `phydrax.optim.kfac` | No | Yes | No | No |
| Phydrax scalar, least-squares, and composite methods | Yes | Yes | No | No |
| Phydrax constrained/state-design/stochastic methods | Yes | No | No | No |
| Phydrax Riemannian optimizers | No | Yes | No | No |
| `DifferentialEvolutionSearch` | No | No | No | Yes, through semantic adapters |
| `SciPyMinimize` | Yes, host-only | No | No | No |
| `NLoptMinimize` | Yes when NLopt is installed | No | No | No |
| `IpoptMinimize` | Yes when cyipopt is installed (`phydrax[ipopt]`) | No | No | No |
| `ceres_least_squares` | Explicit callback boundary | No | No | No |

`FunctionalSolver.solve` accepts native `phydrax.optim` gradient
transformations (`sgd`, `adam`, `adamw`, `rprop`, `lbfgs`, `chain`,
`clip_by_global_norm`, `scale`, `identity`, `apply_updates`), optional
user-supplied Optax transformations (via `phydrax[ml]`, with passive interop
that never imports `optax` unless already loaded), native SOAP, Phydrax KFAC
and Riemannian optimizers, and native scalar, least-squares, and composite
iterative methods. Operator fitting accepts native and Optax-compatible
transformations, including SOAP. Resumable `fit_operator` runs require a stable
`optimizer_id` whenever the transformation is supplied externally so checkpoint
identity does not depend on an opaque Python object.

`phydrax.optim.adam(learning_rate, /, *, b1=0.9, b2=0.999, eps=1e-8)`
is the canonical strict-dtype Adam transformation used by native defaults and
`StochasticAdam`. It retains the ordinary Adam equations, native `AdamState`
chain layout, and int32 update count while explicitly converting count to moment
dtype for bias correction. This avoids implicit integer/floating promotion under
strict JAX without changing optimizer semantics.

::: phydrax.optim.adam

---

::: phydrax.optim.adamw

---

::: phydrax.optim.sgd

---

::: phydrax.optim.rprop

---

::: phydrax.optim.lbfgs

---

::: phydrax.optim.chain

---

::: phydrax.optim.apply_updates


An explicit `ParameterSubspace` may be supplied to `FunctionalSolver.solve` or
`fit_operator`. In the initial contract this restriction is supported only by
standard and extra-argument gradient transformations (native `phydrax.optim` or
optional Optax). KFAC, distribution evolution,
mirror, Riemannian, scalar, least-squares, and composite backends reject it
rather than silently optimizing the complete ambient PyTree.

`OpenEvolutionStrategy` is the native antithetic distribution-search method
accepted by `FunctionalSolver`. One training step is one accepted generation:
the population and the proposed mean are scored on one prepared objective
payload. A generation with no finite member fitness, or with a nonfinite mean,
mean value, or method state, commits nothing and is retried with a fresh
population; more than 64 consecutive rejected generations raise
`TrainingRejectionBudgetError`. Population methods requiring an explicit finite
search-space contract remain owned by `DesignConstraintSystem.search(...)`.

## Metric-aware density transforms

`AbstractDensityFilterPlan` and `AbstractPreparedDensityFilter` define the
common differentiable spatial-filter contract consumed by
`DensityTransformPlan` and topology-design workflows. Two concrete filter
families implement this contract:

- `ConicDensityFilterPlan` / `PreparedConicDensityFilter` prepare a sparse,
  positive, row-normalized conic filter from physical sample coordinates, an
  optional positive measure, and explicit design/fixed-region values. The
  radius is a physical distance rather than a grid-index count. Zero radius is
  the identity, fixed values participate in boundary context, and fixed
  locations are restored after filtering.
- `HelmholtzDensityFilterPlan` / `PreparedHelmholtzDensityFilter` solve the
  homogeneous-Neumann Helmholtz PDE `(r^2 K + M) rho_tilde = M rho` on one
  scalar finite-element field of a `FiniteElementDiscretization` using the
  Lazarov–Sigmund (2011) physical feature-radius convention
  `r = R_min / (2 * sqrt(3))` (`helmholtz_length = radius / (2 * sqrt(3))`).
  Because filtering acts on the finite-element mesh, it respects domain
  topology and never bleeds across exterior gaps or cavities. Preparation
  assembles a reusable SPD `PreparedLinearSolve` requiring
  `DifferentiationPolicy("mathematical")` so forward and reverse gradients
  differentiate implicitly through the linear solve; zero radius reduces to
  the exact masked identity, fixed regions supply boundary context and are
  restored after filtering, and nonfinite or nonconverged solves fail
  explicitly.

`TanhDensityProjectionPlan` applies a finite-beta monotone tanh projection.
`DensityTransformPlan` composes filtering and projection while leaving density
and beta as differentiable numeric arrays. Hard binarization is a separate
`threshold_density` operation with stopped derivatives; it is not an
optimization-gradient claim.

::: phydrax.optim.AbstractDensityFilterPlan

---

::: phydrax.optim.AbstractPreparedDensityFilter

---

::: phydrax.optim.ConicDensityFilterPlan

---

::: phydrax.optim.PreparedConicDensityFilter

---

::: phydrax.optim.HelmholtzDensityFilterPlan

---

::: phydrax.optim.PreparedHelmholtzDensityFilter

---

::: phydrax.optim.TanhDensityProjectionPlan

---

::: phydrax.optim.DensityTransformPlan

---

::: phydrax.optim.PreparedDensityTransform

---

::: phydrax.optim.threshold_density

## Multi-objective gradient and update geometry

::: phydrax.optim.ConflictFreeGradientPolicy

---

::: phydrax.optim.ConflictFreeGradientResult

---

::: phydrax.optim.conflict_free_gradient

The implementation uses the real Hilbert pairing of congruent real or complex
parameter PyTrees and a small rank-aware objective-space pseudoinverse. It
records norms, cosine matrix, rank, condition estimate, conflicts, and final
projections. Rank deficiency is not automatically failure: identical gradients
remain feasible, while opposite gradients fail their projection check.

Experimental `ConflictFreeUpdatePolicy` applies the same
simultaneous-nonascent contract to the optimizer proposal rather than assuming
a stateful transform preserves its input geometry. One-to-three objective
projections use exact active-set solves; larger problems use the canonical
Phydrax quadratic-program substrate; the parameter PyTree is never flattened.

---

::: phydrax.optim.ConflictFreeUpdatePolicy

---

::: phydrax.optim.ConflictFreeUpdateStatus

---

::: phydrax.optim.ConflictFreeUpdateResult

---

::: phydrax.optim.ConflictFreeUpdateStatistics

---

::: phydrax.optim.project_conflict_free_direction

The public projector consumes a positive descent proposal. Its optional
`metric_diagonal` is the positive diagonal of the projection metric; functional
and operator training currently use the Euclidean metric and do not inspect
optimizer state. Results distinguish feasible identity, projection, zero
proposal, no effective objectives, nonfinite input, invalid metric, dual-solve
failure, and failed post-certification.

## Resource allocation and WMMSE beamforming

See the [Factor-Graph Coding & Allocation Guide](../guides_factor_graph_coding_allocation.md)
for batched alpha-fair utility maximization with implicit dual derivatives and multi-user
MIMO WMMSE beamforming.

::: phydrax.optim.AlphaFairAllocationPlan

---

::: phydrax.optim.AlphaFairAllocationResult

---

::: phydrax.optim.solve_alpha_fair_allocation

---

::: phydrax.optim.WMMSEBeamformingPlan

---

::: phydrax.optim.WMMSEBeamformingResult

---

::: phydrax.optim.solve_wmmse_beamforming
