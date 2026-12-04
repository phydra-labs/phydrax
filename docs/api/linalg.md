# Linear algebra runtime

`phydrax.linalg` is the shared finite-dimensional linear algebra substrate for
Phydrax. Control, dynamics, interpolation, sparse derivatives, uncertainty
quantification, and PDE semidiscretizations use the same contracts rather than
maintaining subsystem-specific operator and solve APIs.

The design separates six concerns:

1. **spaces and pairings** define vectors, coordinates, and inner products;
2. **operators** define linear actions, certified properties, and executable
   capabilities;
3. **problems** state exact-system, least-squares, or minimum-norm semantics;
4. **preconditioning** separates setup operators, builders, and prepared
   approximate-inverse actions;
5. **policies and plans** select a feasible provider without probing traced
   values;
6. **prepared artifacts** own reusable numerical state and provenance.

A solve returns `LinearSolveResult`: value, status, diagnostics, and static
provenance. A failed numerical method never masquerades as a successful value.

`LinearSolveResult.derivative_contract` is the canonical `DerivativeContract`
of the executed `DifferentiationPolicy`. The right-hand side is the
`SOLVER_ARGUMENT` surface and the operator arrays are the `PHYSICAL_PARAMETER`
surface:

| Mode | Route | Surfaces | Condition |
|---|---|---|---|
| `"mathematical"` | implicit | right-hand side, operator | `solve-converged` |
| `"rhs-only"` | implicit | right-hand side (operator stopped) | `solve-converged` |
| `"algorithmic"` | unrolled | right-hand side, operator | `decisions-frozen` |
| `"none"` | stopped | none | none |

`LinearSolveResult.derivative_valid` reports per right-hand side whether that
contract holds for this solve: implicit contracts require convergence (the same
evidence that guards the returned value's derivative), unrolled contracts
require finite arithmetic, and a stopped contract is never valid.

## Explicit covariance condition targets

`condition_target_covariance(matrix, ConditionTargetPolicy(target, bound=...))`
is an opt-in model transformation, not a preconditioner or factorization retry.
For the complete covariance C, form D = diag(diag(C)) and
B = D⁻¹ᐟ² C D⁻¹ᐟ². The transformed covariance is C + ηD, where
η = upper_bound(B) / (target − 1). `"gershgorin"` uses absolute row sums;
`"trace"` uses the ideal PSD trace bound. Positive singletons remain unchanged.

The native verifier checks numerical PSD and symmetry in normalized coordinates.
Nonfinite data, indefinite matrices beyond tolerance, zero-diagonal normalization,
and targets unresolved by the dtype are refused. Verification uses a dense
eigendecomposition. Its diagnostic eigenvalues are stopped for differentiation;
covariance normalization and η remain differentiable.

`ConditionTargetResult.normalized_upper_bound` is the ideal PSD bound used for η.
`normalized_condition_bound` additionally accounts for native eigenvalue tolerance
in the lower bound and, for trace, the upper bound. It can exceed the requested
ideal target near singularity. This evidence concerns diagonal-normalized
coordinates only; it is not a raw-coordinate condition certificate.
`applied_diagonal`, `normalization_scale`, `normalized_row_sums`, and
`property_evidence` retain the transformation and verification evidence.

::: phydrax.linalg.ConditionTargetPolicy

::: phydrax.linalg.ConditionTargetResult

::: phydrax.linalg.condition_target_covariance

`PreparedFactorization.inverse_columns(indices, max_workspace_bytes=...)` solves
selected identity columns without allocating a complete identity or inverse.
It returns native `LinearSolveResult` evidence and refuses out-of-domain indices
or insufficient selected-RHS workspace. The limit excludes retained factors and
opaque backend scratch. All-column exact contractions still require cubic dense
work; this API does not approximate the inverse.

## Apple GPU iterative execution

The [Metal candidate profile](../guides_metal_execution.md) exercises native
float32 iterative operator solves. Preparation is reusable, operator actions
remain in their declared representation, and true residual, termination status,
and derivative validity still reach the caller. A finite answer is not evidence
of convergence, and a failed derivative is not replaced by zeros.

This is not a GPU LAPACK or direct-factorization support claim. Selecting an
unsupported native operation fails rather than executing numerical CPU fallback;
CUDA-specific cuDSS, AmgX, and QUDA providers remain separate.

## Certified banded spectral brackets

The native certificate substrate never materializes a dense matrix. Scalar bands
use the `BandedLinearOperator` convention
`bands[upper_bandwidth + row - column, column] = A[row, column]`.
Inputs are unbatched real or complex arrays with float32 or wider components.
Block-banded matrices are supplied in their scalar band layout; rectangular
matrices additionally declare `rows`. All results are immutable `StrictModule`
objects with scalar JAX leaves, usable under `jit` and `vmap`.

```python
banded_definiteness_certificate(
    bands, /, *, bandwidth, shift=0.0, upper=False
)
banded_eigenvalue_brackets(
    bands, /, *, bandwidth, relative_tolerance=1e-8, max_steps=80
)
banded_singular_value_brackets(
    bands, /, *, rows, lower_bandwidth, upper_bandwidth,
    relative_tolerance=1e-8, max_steps=80
)
banded_singular_value_certificate(
    bands, /, *, rows, lower_bandwidth, upper_bandwidth, threshold
)
```

Hermitian functions require both exactly conjugate triangles in
`(2*bandwidth+1, n)` storage. `banded_definiteness_certificate` tests
`H-shift*I ≻ 0`, or `shift*I-H ≻ 0` when `upper=True`.
`BandedDefinitenessCertificate` returns `certified`, `status`, `minimal_pivot`,
and `rounding_margin`: the pivot is the smallest observed lower interval
endpoint and the margin is the largest propagated Schur-entry radius.
Interval-enclosed band Cholesky scans rows, using O(n b²) work and O(n b)
memory. Positive lower pivot endpoints certify definiteness; a strictly negative
upper pivot endpoint after positive previous pivots certifies a negative
direction. A pivot interval containing zero proves neither.

`BandedEigenvalueBrackets` and `BandedSingularValueBrackets` report
`minimum_lower`, `minimum_upper`, `maximum_lower`, `maximum_upper`, `status`,
`steps`, `minimum_width`, `maximum_width`, `minimal_pivot`,
`minimum_rounding_floor`, and `maximum_rounding_floor`.
The singular-value result additionally exposes `condition_upper_bound`
(infinity when the minimum lower bound is zero). Gershgorin initializes
outward enclosures; bounded, traceable interval subdivision tightens them.
Convergence requires both endpoint widths to be at most the larger of the
requested relative tolerance times the smaller endpoint magnitude and the
attainable arithmetic floor. Each floor starts with the outward-rounding scale
and incorporates twice the largest Schur-entry radius of inconclusive tests
for that endpoint. This acknowledges when refinement has reached its arithmetic
resolution; it never changes or weakens the enclosing endpoints. Applications
requiring a tighter width must inspect the explicit width and floor evidence.
Singular-value subdivision uses this criterion on the squared spectrum before
outward-rounded square roots; its reported floors are converted to singular
value units at the lower endpoint.
`max_steps=0` returns the initial bounds.

Singular certificates form interval-enclosed `AᴴA` bands of bandwidth at most
`lower_bandwidth + upper_bandwidth`, including Gram-formation rounding error.
This also accepts upper-banded triangular QR factors without a special route.
`banded_singular_value_certificate` uses only one definiteness test of the
shifted Gram matrix to prove `σ_min ≥ threshold`; `threshold` is nonnegative.
The minimum is the column-map minimum: wide matrices have minimum zero and
cannot receive a positive-threshold full-column-rank certificate.

`BandedSpectrumStatus.CERTIFIED` (0) means the query was proved or both brackets
converged. `BRACKET_NOT_CONVERGED` (1) means the step limit, rounding uncertainty,
or invalid dynamic input prevented certification. `INDEFINITE_AT_SHIFT` (2)
means a negative direction was proved for a definiteness query. In particular,
a false direct certificate is not automatically a rank-deficiency claim.
Unconverged brackets remain valid enclosures and finite condition upper bounds
remain certified; invalid Hermitian/nonfinite inputs return unbounded brackets.
Normal-equation rounding can prevent tight small-singular-value bounds for very
ill-conditioned matrices: consumers must retain and honor this evidence.

## Replayable positivity and sensitivity proofs

`certify_interval_psd` gives a sufficient Gershgorin bound for **symmetric
realizations** of a matrix of decimal intervals. A negative lower bound is
inconclusive, not a negative direction. For one exact rational matrix use
`certify_exact_psd` instead: its witness is either a positive-weight Gram
decomposition, including the rank-zero case, or a rational vector of negative
quadratic form. `verify_exact_psd(matrix, receipt)` replays that mathematical
claim without eliminating the matrix again. A valid negative witness therefore
replays successfully; inspect `receipt.positive_semidefinite` for its meaning.

`certify_linear_solve_enclosure` is an opt-in **host** qualification of a
small prepared real dense LU solve, not a JAX derivative or a replacement for
`solve`. Specify nonnegative componentwise matrix and RHS uncertainty radii;
the proof concerns the represented binary coefficients and this declared family.
It cannot recover a model's physical uncertainty from its printed decimals.
The native route requires status-returning dense LU. A pullback uses a plan
without a fixed RHS layout, so one factorization can serve both the primal
witness columns and the single transpose seed. A primal-only plan can instead
declare exactly `dimension + 1` trailing columns. Target PyTree containers
must support these extra RHS axes; an axis-tagged target whose metadata forbids
the additional rank is explicitly refused.
The primal proof bounds the weighted maximum norm of `I − R A` with the
coefficient uncertainty included. Only a strict contraction proves uniform
invertibility. A zero residual alone does not.

Passing a coordinate covector `seed` requests a separate proof for `Aᵀ λ = seed`.
It uses the transpose's weights and its own contraction bound. Cotangent boxes
for `b` and `A` enclose `λ` and `−λ xᵀ` respectively and are released only when
both proofs succeed. Primal-only success remains useful evidence. Overlap of an
interval with zero does not establish an actual sign change. Replay against the
current prepared operator, RHS, seed and uncertainty; a matching hash alone
does not prove an enclosure. See `examples/certified_compliance_sensitivity.py`.

`ExactProofResources` bounds dimension, logical workspace entries and integer
bit growth, including intermediate products. An exhausted budget is not
mathematical evidence against the claim. No automatic densification or fallback
to a nominal gradient is part of either proof.
`verify_linear_solve_enclosure` raises `ExactProofResourceError` if the replay
budget is insufficient; `False` denotes a mismatch or absence of a replayable claim.
`DecimalInterval` supports integer exponents; only operations needed for the
requested power can trigger a directed arithmetic overflow.

## Verified block-forest rank certificates

`phydrax.linalg` also proves full numerical row rank of a block-forest operator
without forming it. A forest operator `J` has one column block of width `c` per
vertex and, for every non-root vertex `w`, one incoming row block
`A_w x_w + B_w x_parent(w)` (`B_w` absent for an anchored edge whose other end
carries no columns). `BlockForestTopology(parent_vertices, row_counts,
column_width=..., row_capacity=...)` validates the rooted forest on the host:
parents are `-1` or another vertex, no cycles, `0 <= rows <= row_capacity <=
column_width`, and every vertex with a parent has rows.
`prepare_block_forest(topology, child_blocks, parent_blocks,
workspace_bytes=...)` binds real float32-or-wider blocks of shape
`(vertices, row_capacity, column_width)` after admitting the rounding model and
the logical workspace; `refresh_block_forest` rebinds new numbers to the same
topology, dtype and budgets and increments `numeric_version`.

`certify_block_forest_rank(prepared, relative_cutoff=..., absolute_cutoff=0.0)`
stores approximate local right inverses `Q_w` and the propagation coefficients
`C_w = Q_w B_w` actually held in memory, which define the right-inverse
candidate `x_root = 0`, `x_w = Q_w y_w - C_w x_parent(w)`. With verified bounds
`a_w >= ||Q_w||`, `b_w >= ||C_w||`, `u_w >= ||A_w Q_w - I||` and
`v_w >= ||B_w - A_w C_w||`, forest recurrences give `||R|| <= V` and
`||J R - I|| <= eps`. If `eps < 1`, an exact right inverse of norm at most
`V / (1 - eps)` exists, so `sigma_min(J) >= L = (1 - eps) / V`; a Schur
row/column-sum test gives `sigma_max(J) <= U`. Full row rank under the strict
rule `sigma > absolute + relative * sigma_max` is certified only when
`L > absolute + relative * U`. Every scalar carries an outward rounding pad, and
preparation refuses topologies whose operation counts exceed the pad model
(`16 k eps <= 1/4`). Pointer doubling keeps device work `O(n log depth)`.

`BlockForestRankStatus` reports the first failing stage: `INVALID_BLOCKS`,
`LOCAL_BOUND_UNRESOLVED`, `GLOBAL_BOUND_OVERFLOW`, `RESIDUAL_NOT_CONTRACTIVE`,
`THRESHOLD_NOT_SEPARATED`, else `CERTIFIED`. Every non-certified outcome is
inconclusive: `rank_lower_bound` is `0` and the certificate never claims rank
deficiency. `minimum_singular_value_lower_bound` is always a valid lower bound
(`0` without a contractive right inverse) and `condition_upper_bound = U / L` is
infinite when `L` is zero; neither is a computed singular value or condition
number. Long chains, unequal component scales and large lever arms can make the
bound pessimistic. The dense SVD (`require_exact_svd_rank`, `SVDRankEvidence`)
is unchanged; rigid-constraint consumers select this certificate explicitly
through `phydrax.discretization.RigidConstraintRankAudit("certified-forest")`.

## Hermitian matrix functions and isotropic spectral maps

`hermitian_log`, `hermitian_exp`, `hermitian_sqrt`, and
`hermitian_inverse_sqrt` accept real symmetric or complex Hermitian matrices
with arbitrary leading batch axes. Their `HermitianFunctionResult.value`
has an exact first-order custom JVP and its transposed VJP: for
`A = Q diag(λ) Qᴴ`, the directional derivative is
`Q (L ∘ (Qᴴ Ê Q)) Qᴴ`, where `Ê = (E + Eᴴ)/2` and `L` is the
stable divided-difference matrix, including the confluent `f′(λ)` limit.
Repeated and nearly repeated spectra do not require differentiating an
eigenvector basis. The value supports `jit`, `vmap`, `jvp`, `vjp`, `jacfwd`,
`jacrev`, and `grad`; complex inputs use real-linear Hermitian derivatives,
not a holomorphic extension. `HermitianPrecisionPolicy` governs compute,
factorization, and output dtypes in both primal and derivative paths.

`valid` reports the value domain and numerical evidence. `derivative_valid`
also requires `minimum_eigenvalue > tolerance` for log, inverse square root,
and square root; exp uses its value validity. In particular, the square root
of a singular positive-semidefinite matrix can be value-valid while its true
derivative is unbounded and `derivative_valid` is false. Eigenvalues are not
clipped to repair invalid states.

**Diagnostics are nondifferentiable.** Every function result's `spectrum`
(including eigenvectors, gaps, rank, condition number, and precision evidence)
is computed from a stopped input. Do not reconstruct differentiable matrix
values from these eigenvectors: call the matrix function or spectral map.
Standalone `HermitianSpectrum(matrix)` retains its original semantics and is
not an alternative repeated-spectrum derivative API.
The spectrum's immutable precision envelope is static PyTree metadata, not a
device leaf, so complete function and spectral-map results can cross `jit` and
`vmap` boundaries without discarding precision evidence.

Consumers keep spectrum accesses diagnostic-only. Cardiovascular growth uses
`hermitian_exp(-log_growth_tensor).value` for the inverse growth action rather
than reconstructing it from stopped eigenvectors. The exact learned sampler's
standalone prepared `HermitianSpectrum` is unaffected by this result cutover.

For coupled principal-space laws, use the generic map:

```python
def hermitian_spectral_map(
    matrix,
    eigenvalue_map,
    parameters,
    /,
    *,
    function_id,
    tolerance=1e-10,
    precision=None,
):
    ...
```

`eigenvalue_map(λ, parameters)` receives one `(n,)` eigenvalue vector and returns
`(principal, invariants)`. `principal` has shape `(k, n)`, with `k ≥ 1`;
`invariants` is any PyTree of array leaves, including integer and Boolean
leaves. `HermitianSpectralMapResult[Q]` returns `values` of shape
`(..., k, n, n)`, the same invariant PyTree with leading matrix batch axes,
stopped `spectrum`, `valid`, `derivative_valid`, and static `function_id`.
Its constructor is
`HermitianSpectralMapResult(values, invariants, spectrum, /, *, valid, derivative_valid, function_id)`;
the elementary result constructor is
`HermitianFunctionResult(value, spectrum, /, *, valid, derivative_valid, function_id)`.

The callback must be a static, hashable callable (for example, a module-level
function), not an array-capturing closure or bound method. Numerical
`parameters` are a dynamic PyTree differentiated normally. Internal batching
shares parameters across matrices; use an outer `vmap` for per-element
parameters. The caller guarantees **permutation equivariance** of every
principal output and **permutation invariance** of every invariant.
The callback must be smooth on the chosen branch. Generic map validity
reports finite-domain evidence, not certification of callback branch kinks;
constitutive callers own branch admissibility and tangent validity.

The map differentiates both eigenvalues and parameters, using `jacfwd` of
the principal law. Off-diagonal response uses
`Γᵢⱼ = (gᵢ − gⱼ)/(λᵢ − λⱼ)`, or the confluent
`∂gᵢ/∂λᵢ − ∂gᵢ/∂λⱼ` when
`|λᵢ − λⱼ| ≤ √eps · max(|λᵢ|, |λⱼ|, 1)`.
Invariant tangents include eigenvalue and parameter terms; integer/Boolean
leaves carry JAX `float0` tangents. Principal maps may call
`phydrax.nonlinear.LocalRootPlan` or `VectorLocalRootPlan`; their implicit
first derivatives compose with the spectral derivative.

```python
import jax.numpy as jnp
from phydrax.linalg import hermitian_spectral_map

def principal_law(eigenvalues, parameters):
    scale, offset = parameters
    principal = jnp.stack((scale * eigenvalues**3, eigenvalues + offset))
    invariants = {"trace": jnp.sum(eigenvalues)}
    return principal, invariants

result = hermitian_spectral_map(
    jnp.eye(3, dtype=jnp.float64),
    principal_law,
    (jnp.asarray(2.0, dtype=jnp.float64), jnp.asarray(0.1, dtype=jnp.float64)),
    function_id="scaled-cube-and-shift",
)
```

Only first-order AD is guaranteed. Forward-over-reverse second derivatives at
degenerate spectra are unsupported; no second-order API is provided.
`python -m benchmarks.hermitian_spectral` records synchronized value, JVP,
and VJP phases for batches of 1, 1,000, and 100,000 3×3 matrices, separating
lowering, compilation, first execution, and steady samples. Pass `--contended`
when other workloads are active so the measurement condition is retained.

## First workflow

```python
import jax.numpy as jnp
import phydrax as phx

properties = phx.linalg.OperatorProperties(
    self_adjoint=True,
    positive_definite=True,
    evidence={
        "self_adjoint": "construction",
        "positive_definite": "construction",
        "positive_semidefinite": "construction",
    },
)
operator = phx.linalg.DenseLinearOperator(
    jnp.array([[4.0, 1.0], [1.0, 3.0]]),
    properties=properties,
)
problem = phx.linalg.LinearSystem(operator)
result = phx.linalg.solve(problem, jnp.array([1.0, 2.0]))

assert result.successful
solution = result.value
```

Auto planning chooses dense Cholesky here because the operator is explicit,
positive definite, and its factorization fits the declared resource budgets.
No numerical symmetry or definiteness test is run while tracing.

## Spaces, pairings, and axes

`ArraySpace`, `PyTreeSpace`, `AxisArraySpace`, `BlockSpace`,
`TensorProductSpace`, and `DualSpace` preserve mathematical structure while
exposing canonical coordinates to providers.

Every vector space owns a Riesz pairing. `EuclideanPairing` is the default.
`DiagonalPairing` represents a positive weighted inner product:

```python
space = phx.linalg.ArraySpace(
    (3,),
    dtype=jnp.float64,
    pairing=phx.linalg.DiagonalPairing(jnp.array([1.0, 2.0, 4.0])),
)
```

`transpose(operator)` is the algebraic transpose. `adjoint(operator)` is the
Hilbert adjoint induced by the source and target pairings. They coincide only
when the corresponding Riesz maps make them coincide.

Three axis classes remain distinct:

1. operator batch axes;
2. vector event axes declared by the space;
3. shared trailing right-hand-side axes.

For a batched dense operator with matrix shape `(batch, m, n)`, a target value
has shape `(batch, m)`. An unbatched target `(m,)` broadcasts across the
operator batch. `solve_many` accepts unbatched event axes followed by one or
more shared RHS axes and broadcasts them across an operator batch:

```python
prepared = phx.linalg.prepare(problem)
right_hand_sides = jnp.array([[1.0, 0.0], [0.0, 1.0]])  # event (2,), RHS (2,)
result = phx.linalg.solve_many(prepared, right_hand_sides)
```

When an array shape could denote either an operator batch or trailing RHS axes,
pass `rhs_layout=RHSLayout(...)` to `solve`. Shape inference never overrides an
exact operator-batch match.

## Operators, properties, and capabilities

Common operators include:

- `DenseLinearOperator`, `DiagonalLinearOperator`, and
  `IdentityLinearOperator`;
- `FunctionLinearOperator` and `JacobianLinearOperator` for matrix-free
  actions;
- `BlockLinearOperator`, `StackedLinearOperator`, and
  `BlockDiagonalLinearOperator`;
- triangular, tridiagonal, banded, permutation, Kronecker, Kronecker-sum,
  low-rank, diagonal-plus-low-rank, arbitrary-base-plus-low-rank, and
  Schur-complement operators;
- `TwoSidedScaledLinearOperator` for explicit coordinate scalings and
  `TransformDiagonalLinearOperator` for FFT- or DCT-diagonal actions.
Local LU and metric-weighted Cholesky compare pivots to the scale of each block, not an absolute unit floor. `relative_pivot_tolerance=0.0` removes numerical rank screening when an application explicitly requires any finite, nonzero pivot; failed solves still report per-block evidence.

`LocalBlockDiagonalLinearOperator` stores one dense local block per disjoint
canonical block and applies all blocks without constructing a global matrix.
It supports exact structured solves and fixed-size block extraction.
`BorderedBlockAssemblyPlan` probes every declared coordinate action. Resolved
off-local or outside-band couplings are refused. An owner may declare a
nonnegative roundoff multiplier; the admissible relative omission is then
`multiplier * coordinate_count * machine_epsilon`, measured independently for
each column. The assembled operator exposes maximum absolute/relative omission,
the limit, exactness, and acceptance as `BorderedAssemblyEvidence`. The default
multiplier is zero and retains exact structural admission.

`mv_block`, `transpose_mv_block`, and `adjoint_mv_block` retain the canonical
column axis even for one column. Fused actions use their declared block route;
generic single-column actions apply the ordinary vector action directly rather
than introducing a size-one `vmap`. Multiple columns remain vectorized, with
the same space, pairing, validation, dynamic-capture, and effect contracts.

Addition, scalar multiplication, and `@` construct lazy sum, scaled, and
composed operators. Materialization is explicit and bounded:

```python
dense = phx.linalg.materialize(
    operator,
    phx.linalg.MaterializationPolicy(
        max_entries=4, max_bytes=4096, max_workspace_bytes=64 * 1024 * 1024
    ),
)
```
`MaterializationPolicy.require(entries, dtype)` applies the same entry and byte
limits to a dense array that a caller forms itself, such as a stored Jacobian,
and raises `LinearCapabilityError` before allocation when either limit is
exceeded.

`max_workspace_bytes` independently bounds the logical dense/gather workspace
(64 MiB by default); `require_workspace(bytes)` refuses it before execution.
The policy-aware operator hook `_materialize_admitted(policy)` admits the full
route by default. Specialized selected blocks use bounded parent actions instead.
The workspace field participates in plan/preconditioner identities just like
the existing entry and output-byte limits.

`assemble_diagonal` and `assemble_uniform_blocks` expose exact structural
extraction independently of dense materialization. An operator advertises
diagonal assembly through `OperatorCapabilities.diagonal_assembly`; Jacobi uses
that route directly and falls back to bounded materialization only when the
capability is absent. Uniform blocks use a retained sparse-assembly recipe when
one is supplied, otherwise the extraction is bounded by
`SparseAssemblyPolicy`.


`OperatorProperties` records mathematical claims such as self-adjointness,
positive definiteness, triangularity, and known rank. Evidence is attached per
claim: `construction`, `transformed`, `verified`, `asserted`, or `unknown`.
`properties.certifies(name)` is true only for a claimed property with
non-unknown evidence. Certified positive-definite or positive-semidefinite
evidence also certifies the implied self-adjoint claim.

Derived operators preserve the weakest input evidence: an `unknown` claim is
never upgraded merely by scaling, summing, transposing, taking an adjoint, or
forming a block/Kronecker operator. Certified-only methods, spectral routines,
matrix-function specializations, and backend tags reject such claims.

`OperatorCapabilities` separately records whether transpose, adjoint, and
materialization actions actually exist. A property does not synthesize a
missing executable action.

## Problem semantics

Choose the problem before choosing the algorithm:

- `LinearSystem(A)` means solve the exact square system `A x = b`;
- `LeastSquaresProblem(A, weights=..., regularizer=...)` means minimize a
  weighted residual with an optional zero-target regularizer;
- `MinimumNormProblem(A)` means satisfy every equation of a consistent exact
  system while minimizing the source-space norm. Source and target sizes are
  unrestricted, so redundant rows (including more rows than source coordinates)
  are admitted; solver damping is refused because it would replace the exact
  constrained objective.

Square direct methods may solve an equal-dimensional map between distinct
source and target spaces. Krylov recurrences repeatedly reapply the operator,
so square iterative methods require compatible source and target spaces rather
than silently identifying unrelated coordinate geometries.

Known left and right nullspaces are represented by `LinearSubspace` and
`NullspacePolicy`. Compatibility behavior (`error` or `project`) and gauge
behavior (`minimum-norm` or `project`) are explicit. The diagnostics report the
removed incompatible component, the remaining projected residual, and the
final gauge residual separately.

### Minimum-norm evidence

Every `MinimumNormProblem` solve returns `result.minimum_norm`, a
`MinimumNormEvidence` with the true constraint residual `||b - A x||`, the
normal residual `||A*(b - A x)||`, and a left-null witness `z = r / ||r||` with
`left_null_residual = ||A* z||` and `incompatibility_margin = |<z, b>|`. Every
source vector `x'` satisfies `||b - A x'|| >= margin - left_null_residual ||x'||`;
`incompatibility_radius` is the norm below which no vector meets the constraint
tolerance. This is a bounded-ball exclusion, not a proof that the right-hand side
is outside the complete operator range. `LinearSolveStatus.INCOMPATIBLE_RHS`
requires an exact null action or independently certified retained-range
separation; a matched full-row-rank certificate rules out that classification.
Unresolved ill-conditioned directions retain nonconvergence/refusal evidence.
Planning refusals raise before execution.

Zero-start `LSMR`/`GeneralizedLSMR` additionally runs an adjoint witness solve
`min ||A* y - x||` with native actions: `stationarity_residual = ||x - A* y||`
bounds the null-space component of `x` (the norm excess over the minimum-norm
solution). A converged constraint with an unverified stationarity witness is
`LinearSolveStatus.STATIONARITY_RESIDUAL_TOO_LARGE`. Dense routes report the
stationarity witness as unavailable (NaN).

Rectangular rank certificates retain the complete certified operator and numeric
pairing PyTree as `revision_operator`; exact leaf equality binds a certificate
to its numeric revision. A single probe image is not a revision certificate.
Minimum-norm derivative columns require the true constraint residual or an
independent retained-spectrum bound resolving the out-of-range action. Finite
stagnation alone is not derivative acceptance. Native DenseSVD factors can supply
that spectrum without a second decomposition.

Dense-SVD least-squares solution derivatives apply economy factors directly.
The fixed-rank JVP retains range and nullspace terms without materializing a
pseudoinverse merely to apply it or constructing square source complements.

Minimum-norm LSMR stops only on true quantities: when its recurrence estimates
suggest convergence it spends one forward and one adjoint action to compute the
true residual and normal residual, and stops on a true residual within
`absolute + relative ||b||` or on a confirmed least-squares stationary point
`||A* r|| <= max(relative, eps) ||A|| ||r||` (reported as `STAGNATION`, then
classified by the incompatibility audit). An absolute tolerance never stops on
the normal residual. These confirmation actions are counted in the diagnostics
and in the plan's action bounds.

Least-squares `LSMR`/`GeneralizedLSMR` uses the same criterion for stopping and
for its status: the true stationarity residual `||A*(b - A x) - d^2 x||` must
reach `absolute + relative ||A* b||`, confirmed with true actions before the
iteration stops. When `||A* b||` is so small that this target lies below the
evaluation roundoff of `A* r`, the point is accepted at the floor
`4 sqrt(max(m, n)) eps ||A|| ||r||` (`||A||` the recurrence Frobenius
estimate) rather than reported as `MAXIMUM_STEPS_REACHED`.

`Craig(assembly=None)` is the preconditioned normal-equation route for
`MinimumNormProblem`: it solves `B B* y = b` for the multiplier `y` with
preconditioned MINRES from zero and returns `z = B* y`, which lies in
`range(B*)` exactly, so the stationarity residual is zero and acceptance rests
on the true constraint residual. `RowGramLinearOperator(B)` is the matrix-free
`B B*` (self-adjoint and positive semidefinite by construction; positive
definite only when `B` certifies full row rank) with an exact diagonal from
dense, sparse and diagonally scaled entries, so `JacobiPreconditionerBuilder`
works without assembly. `Craig(assembly=SparseAssemblyPolicy(...))` assembles
`B B*` exactly under those explicit limits for setup-heavy preconditioners such
as `SmoothedAggregationHierarchyBuilder` (which must be given
positive-definite `properties`); the assembly policy is part of the plan id.
Craig requires a linear, stationary, self-adjoint positive-definite
preconditioner in the target pairing. Planning selects Craig automatically for
`MinimumNormProblem` when preconditioning is configured; unpreconditioned
problems keep LSMR. On an inconsistent right-hand side MINRES approaches the
preconditioned least-squares point and stops there once
`||B* M r|| <= max(relative, sqrt(4 sqrt(m) eps)) ||M^1/2 B|| ||r||_M` is
confirmed with true actions (the floor is the square root of LSMR's roundoff
floor, because Craig reaches `B` only through `B B*`); the iteration never
continues into the roundoff growth along `null(B*)`. The preconditioned
residual `M r` is then a candidate left-null witness. Global incompatibility
still requires the independent range evidence described above; an approximate
stationary iterate or finite exclusion radius cannot classify an invertible
problem as incompatible. Its value is the `M`-weighted least-squares point,
which equals the minimum-norm least-squares solution only without preconditioning.

Every native Krylov primal loop (PCG, MINRES, LSMR, FGMRES and the witness
solves) is a `lax.while_loop` bounded by `max_steps` that exits on the first
step where every right-hand-side column has stopped, so execution cost follows
the steps taken rather than `max_steps`. Without a declared `max_steps`, the
other loops keep a dimension-derived bound (`n`; `10 n` for BiCGStab).
Restarted `GMRES`/`FGMRES` have no `n`-step termination once `restart < n`, so
their default is no step cap: they run until the true residual is decided —
converged, stagnant at binary64 resolution for `stagnation_iterations` steps
(`STAGNATION`), broken down, or nonfinite. Algorithmic differentiation
(`DifferentiationPolicy("algorithmic")`) needs a static trip count and keeps
the `n`-step default.

Rank is separate evidence owned by the native SVD lifecycle.
`certify_rectangular_rank(A, svd.SVDSolvePolicy(...), key=...)` runs one native
SVD solve in the operator's declared pairings and returns a scoped
`RectangularRankCertificate` carrying that solve's `SVDRankEvidence`, or an
explicit `route="unavailable"` refusal (with the refused `SVDCostEstimate`) when
the SVD exceeds its materialization or resource budgets. `RandomizedSVD` policies
keep their rank bounds and `failure_probability` label. `fixed_rank` holds only
for deterministic exact evidence (`DenseSVD`, or `RandomizedSVD` with full
coverage of a resident dense operator) whose retained and discarded singular-value
bounds clear the cutoff interval by more than the SVD backward-error bound, and
`matches(A)` rebinds the certificate to the certified numeric revision on device.
`svd.DenseSVD(algorithm=...)` declares the dense driver: `"divide-and-conquer"`
(fast on CPU and ROCm) or `"qr"` (robust on exactly clustered spectra, where
divide and conquer can fail to converge). Omitting `algorithm` selects `"qr"`
on the current default CUDA device and `"divide-and-conquer"` elsewhere. This
construction-time choice is stored in the method and its plan identity; rebuild
the default method when moving a policy between platforms. CPU defaults retain
their existing driver and plan identity. Explicit divide-and-conquer on CUDA
raises `ValueError` at planning, using dense operand placement when known and
the current default device otherwise; preparation rechecks materialized placement.
The randomized method's compressed SVD uses the same platform-aware default;
its singular-vector lift and diagonal-metric orthogonality evidence retain full
coordinate precision rather than reduced-precision tensor-core products. Operator
actions continue to honor the caller's matmul-precision policy.
`certify_rectangular_rank` defaults to `"qr"`.
A driver that does not converge reports its `SVDSolveStatus` in the
certificate's `svd_status`, with `rank == -1`, NaN singular-value bounds, and
`converged=False`.
The `"mathematical"` derivative of a minimum-norm solve is
admitted only with fixed-rank evidence: the factorization of a `DenseSVD` route,
or a matching `MinimumNormProblem(A, rank_certificate=...)` on iterative routes.
Otherwise `result.derivative_regular` and `derivative_valid` are false and the
operator derivative is refused (NaN, or an error under `FailurePolicy("error")`).
The right-hand-side derivative (`"rhs-only"`) needs no rank evidence. Implicit
tangents and cotangents apply the pseudoinverse through zero-start LSMR, never a
KKT matrix or global nullspace. Undamped `DenseSVD` solves of a
`LeastSquaresProblem` follow the same rule: their `"mathematical"` derivative is
the exact fixed-rank tangent of the weighted pseudoinverse, including its
nullspace term, and is refused unless the factorization's singular-value gap
certifies a locally constant rank.

Weighted, regularized, or damped least-squares implicit derivatives apply the
stationarity action `A* W A + R* R + damping**2 I` to one RHS column at a
time, retaining the executed DenseSVD active-space projection where applicable.
Independent column certification does not embed each column in a full RHS
block. Full pseudoinverse derivatives apply their Moore–Penrose tangent
complements associatively on the smaller coordinate side, without square
identity buffers; complex conjugation and fixed-rank admission are unchanged.


The metric transform `B = A S` of a weighted objective is
`A @ DiagonalLinearOperator(s)`, and the relaxed objective
`0.5 ||z||^2 + rho/2 ||D^-1 (B z - b)||^2` is
`LeastSquaresProblem(StackedLinearOperator((DiagonalLinearOperator(sqrt(rho) / d) @ B,
IdentityLinearOperator(B.source))))` with right-hand side
`(sqrt(rho) b / d, 0)`. A stacked block certified full rank (the identity
block) certifies the stack's rank, and plan cost estimates report the executed
`row_blocks`, per-right-hand-side forward/adjoint action bounds, and
certificate storage.

## Policies and deterministic planning

`LinearSolvePolicy` combines:

- numerical method;
- relative, absolute, and iteration tolerances;
- numerical-rank requirements;
- bounded materialization;
- a `PreconditioningPolicy` with a prepared action or setup-time builder;
- an optional fixed-capacity `RecyclingPolicy`;
- differentiation semantics;
- failure behavior;
- an optional, capability-checked `MixedPrecisionPolicy`;
- independent factorization, workspace, Krylov-basis, preconditioner, and recycling
  byte budgets.

`plan(problem, policy)` returns an immutable `LinearSolvePlan`. Its candidates
contain accepted or rejected cost estimates and reasons. Numerical state is
not stored in the plan.

`prepare_template(problem, policy)` freezes the symbolic selection independently
of coefficients; `bind_numeric(template, problem)` then creates the reusable
`PreparedLinearSolve`. This split is useful when many coefficient realizations
share spaces, operator identity, property evidence, and method configuration.
Binding rejects structural drift rather than silently replanning. The ordinary
`prepare` entry point performs both stages.

Native coordinate-norm convergence checks and the independent solve certificate
rescale coordinates before evaluating their declared inner product. Large or small
finite coordinates therefore do not become an infinite tolerance or a false zero
through unscaled squaring. Weighted and complex pairings retain their semantics;
rescaling does not repair nonfinite data or unsafe arithmetic inside a custom
pairing. Exact-zero norms retain the finite zero derivative used by fixed-trip
Krylov differentiation. Requested tolerances and iteration limits are unchanged.
A collective `DistributedPairing` rescales by the largest coordinate magnitude
over every member (`collective_inner()`), so all members evaluate one norm.

### Per-invocation Krylov controls

`LinearSolveControl` changes only dynamic tolerances and the effective step cap for
one prepared native-Krylov invocation:

```python
rhs = jnp.array([1.0, 2.0])
forcing = jnp.asarray(1e-5)
remaining_work = jnp.asarray(2, dtype=jnp.int32)
prepared = phx.linalg.prepare(
    problem,
    phx.linalg.LinearSolvePolicy(
        phx.linalg.GMRES(),
        tolerance=phx.linalg.TolerancePolicy(max_steps=100),
    ),
)
result = phx.linalg.solve(
    prepared,
    rhs,
    control=phx.linalg.LinearSolveControl(
        relative_tolerance=forcing,
        maximum_steps=remaining_work,
    ),
)
```

The control values may be traced scalars. They cannot increase
`TolerancePolicy.max_steps`, alter a plan, rebuild prepared state, or change
provenance identity. Nonempty controls are capability-rejected for providers whose
compiled loop cannot honor them. This is the solver-facing contract used by adaptive
inexact Newton methods and segregated outer sweeps (`LinearSolveControl.minimum_steps`
can dynamically enforce a lower iteration bound up to `maximum_steps` without
recompilation).

`TolerancePolicy` also supports three residual scaling modes via
`ResidualScalingKind`:

- `"rhs-norm"` (default): Hilbert pairing norm `||r||_H <= atol + rtol * ||b||_H`.
- `"initial-residual"`: relative reduction from the warm-started initial residual
  `||r||_H <= atol + rtol * ||b - A x_0||_H`.
- `"l1-mean-shifted"`: shift-invariant coordinate L1 scaling
  `||r||_1 / norm_factor <= max(atol, rtol * init_scaled)` where
  `norm_factor = ||(b - A x_bar) - r_0||_1 + ||b - A x_bar||_1 + floor` (requiring
  one extra SpMV `A x_bar` on the constant mean vector `x_bar` before the Krylov
  loop).

Static `min_steps >= 0` and `check_frequency >= 1` control the earliest eligible
stopping step and how frequently convergence is checked inside native Krylov loops.
Post-solve runtime certification stays in exact lockstep with the active
`residual_scaling` mode. Non-default `residual_scaling`, `min_steps > 0`, and
`check_frequency > 1` are admitted for `"native-krylov"` linear-system plans and
refused fail-closed for direct providers, external backends, recycling plans, and
least-squares/minimum-norm problems.

### Mixed precision and iterative refinement

`MixedPrecisionPolicy` names the arithmetic requested for operator storage,
factorization, preconditioning, Krylov work, residual certification, and correction
accumulation. Lowered precision stages must embed in the coordinate format under
the exact value-set partial order (`format_embeds`: e.g., `float16` and
`bfloat16` both embed in `float32`, `float32` embeds in `float64`, and
`float16`/`bfloat16` are mutually incomparable). The finite numerical values
of `float8_e5m2` embed strictly in `float8_e5m2fnuz`; this does not promise
preservation of signed-zero bits, infinities, or NaN payloads. A provider must
either implement every requested stage or reject the policy during planning.
Prepared inverse factors belong to their bound operator instance, not merely its
structural ID. Rebind or refresh after changing coefficients.

Direct mixed-precision `DenseLU` keeps the operator and certified residual in
stored precision, forms a lower same-kind LU factor with an `O(n^2)`
Hager--Higham 1-norm condition screen, applies exact power-of-two residual
scaling across the low-precision triangular solve, and accumulates iterative
refinement corrections in stored precision. Native `GMRES`/`FGMRES` keeps
operator actions, Arnoldi inner products, Hessenberg solves, convergence
decisions, and final residuals in coordinate precision while optionally storing
Krylov and preconditioned basis vectors in `krylov_dtype`. Lowered
preconditioner builders (`JacobiPreconditionerBuilder`,
`BlockJacobiPreconditionerBuilder`, `GaussSeidelPreconditionerBuilder`,
`ILUPreconditionerBuilder`,
`ILUTPreconditionerBuilder`, `IncompleteCholeskyPreconditionerBuilder`,
`SparseFactorizationPreconditionerBuilder`, and
`LinearSolvePreconditionerBuilder`) prepare factors in `preconditioner_dtype`
(accumulating sub-`float32` sparse factorizations in `float32`) and wrap linear
actions in exact power-of-two cast adapters (`PrecisionCastScaling`) while
leaving nonlinear preconditioners unscaled.

`IterativeRefinement` composes arbitrary `LinearSolvePolicy` children, optional
lowered precision (`child_dtype` via `lower_space`/`lower_operator`), optional
equilibration (`EquilibrationPolicy`), committed-displacement residual or
certified-PD energy acceptance (`RefinementAcceptancePolicy`), compensated or
promoted `float64` residual accumulation (`ResidualAccumulationMode`), optional
shared-factor GMRES-IR (`gmres_fallback`), and an optional lazy Tier-2 fallback
(`fallback`) inside the standard `plan`/`prepare`/`refresh`/`solve` lifecycle.
Nested refinement cascades compose recursively and expose full
`RefinementDiagnostics` and nested `PrecisionEvidenceEnvelope` trees, support
`solve_transpose`/`solve_adjoint` and all four `DifferentiationPolicy` modes
(including `route="primal-factors"` for direct children), and reuse prepared
direct factors without redundant matrix copies (`reuse_direct_factors_only=True`).

Planning rejects unsupported methods, providers, real/complex-kind changes, or
incomparable/wider low-precision stages before execution. Resource estimates use
the actual factor, basis, equilibration, and preconditioner item sizes, including
cast workspace. Provenance retains both requested and resolved effective dtypes.

Standalone Hermitian eigendecompositions, matrix functions, and Sylvester
inverses use `HermitianPrecisionPolicy` rather than pretending they are ordinary
linear solves. It separates compute, eigendecomposition/factorization,
accumulation, certification, and output precision; spectra and Sylvester results
retain effective evidence.

`KernelCertificate` and `SpectralInterval` attach auditable evidence to one
operator structure or numerical value. Numerical certificates include an array
fingerprint and reject changed coefficients. Structural certificates explicitly
assert validity across coefficient refreshes. `ProjectedPCG` is available only
for a certified self-adjoint positive-semidefinite system with an explicit,
nonempty, complete kernel certificate and matching nullspace policy; it solves
on the certified quotient space instead of perturbing a singular operator.

`OperatorActionCostEstimate` reports deduplicated resident operator state and
structural apply scratch per right-hand side. `estimate_operator_action_cost`
walks composite, block, sparse, low-rank, and tensor operators without
materializing them. Its `exact` flag distinguishes fully modeled structural
actions from opaque callbacks, autodiff kernels, or nested inverse actions whose
implementation may require additional scratch.

`LinearCostEstimate` separates already-resident operator storage, additional
materialization, factorization storage, `preparation_workspace_bytes`,
`solve_workspace_bytes_per_rhs`, `operator_apply_workspace_bytes_per_rhs`,
and `krylov_basis_bytes_per_rhs`. Operator-batch multiplicity is included.
Planning checks that preparation and one canonical right-hand side are feasible.
`solve` and `solve_many` multiply the executed per-RHS workspace, and the Krylov
basis of Krylov primal backends, by the actual number of shared right-hand sides
before execution; a direct primal solve is not charged for derivative-only
Krylov basis. Implicit tangent and cotangent solves enforce the derivative basis
budget for their actual right-hand-side count when the derivative executes.
Input and output arrays are caller-owned and are not counted as solver scratch.

`PreconditionerCostEstimate` separately accounts for prepared action storage,
setup workspace, apply workspace per right-hand side, and setup operator
applications. Candidate costs propagate the last quantity as
`preconditioner_setup_matvec_count`; setup work is therefore visible beside
solve-time operator actions. `SolveResourcePolicy.preconditioner_bytes` bounds
persistent preconditioner state; preparation and apply scratch remain part of
the shared workspace budget. Planning rejects an over-budget preconditioner
before any numeric setup runs.


### Provider and method map

| Method | Provider | Main contract |
| --- | --- | --- |
| `StructuredDirect` | `jax-structured` | Recognized exact diagonal, triangular, tridiagonal, rooted-tree, banded, block-diagonal, Kronecker, or diagonal-plus-low-rank structure; any dense fallback is included in materialization and resource checks |
| `DenseLU`, `DenseCholesky`, `DenseQR`, `DenseSVD` | `jax-dense` | Explicitly materializable operators within entry, byte, factor, and workspace budgets |
| `SparseQR(provider="jax-cuda")` | `jax-sparse` | Canonical CSR square system, including shared-pattern batches and complex coordinates, on CUDA through native JAX sparse QR with 32-bit indices. A singular system raises from the native call instead of returning failure status, so automatic planning selects it only under `FailurePolicy("error")` |
| `SparseLU(provider="jax-cpu")` | `jax-sparse` | Canonical CSR square system through JAX's JIT-compatible CPU lowering to SciPy sparse LU; mathematical solve derivatives are supported, algorithmic factorization derivatives are not |
| `SparseLDLT(provider="cudss", factor_cache_capacity=8)` | `cudss` / `cudss-mgmn` | CUDA 13 real symmetric solves: local canonical CSR, explicit full-input single-process MG, or site-MPI rank-local MGMN; ownership and memory contracts below are separate |
| `SparseLU`, `SparseCholesky`, `SparseQR(provider="spqr")` | `host-sparse` | Explicit non-JIT host sparse direct providers |
| `GMRES`, `PCG`, `MINRES`, `FGMRES`, `BiCGStab`, `LSMR`, `GeneralizedLSMR` | `native-krylov` | Pairing-aware native JAX Krylov methods; `BiCGStab` requires Euclidean or diagonal-metric coordinates, and `LSMR` retains the real Euclidean unweighted envelope |
| `ConjugateGradient` | `native-krylov` | Native PCG-backed Euclidean or diagonal-metric CG with real coordinates |

Host sparse prepared state retains shape/batch metadata and provider factors,
not a second CSR copy. SuperLU and CHOLMOD accept matrix RHS blocks using one
prepared factorization. UMFPACK retains a numeric factorization and applies its
vector-only solve to each column without refactoring. SPQR's public matrix-RHS
backslash factors once per solve block; it does not provide a reusable solve
handle, so a later call factors again. These host routes remain non-JIT and
non-differentiable; JAX's sparse route keeps its device CSR and per-column solve.


`DenseLU` solves canonical coordinates and accepts any declared Hilbert pairing.
`DenseCholesky`, `DenseQR`, and `DenseSVD` currently require the metric used by
their factor transformation to be Euclidean or coordinate-diagonal;
`ConjugateGradient` has the same metric restriction. Auto planning routes general pairings
to dense LU when materialization is feasible, or to native `FGMRES` and
`GeneralizedLSMR` otherwise.

Native `PCG` and `ProjectedPCG` stop only on the true residual. When the
recurrence residual meets `absolute + relative * ||b||`, the runtime evaluates
`b - A x` with one extra operator action and stops only if that also meets the
threshold. Otherwise the recurrence restarts from the true residual (residual
replacement; van der Vorst & Ye, *SIAM J. Sci. Comput.* 22 (2000) 1035–1062). The
stop test and the certified status are one test on one quantity. The extra
actions are counted in `matvec_count`.

Native `BiCGStab` uses fixed linear right preconditioning. It confirms
convergence of the alpha half-step before evaluating the omega stabilization,
so an exact zero intermediate residual is successful convergence, not a
`0 / 0` breakdown. Both half-step and full-step nominations are checked against
`b - A x`; a failed confirmation restarts the recurrence from the true residual.
Genuine scalar breakdowns retain the last valid iterate and report failure.
The default iteration limit remains ten times the source dimension, and
`matvec_count` includes every executed convergence confirmation.

Native `GMRES` and `FGMRES` also certify each restart-cycle candidate against
`b - A x`. Projected convergence can end an Arnoldi cycle early, but if the
original residual still exceeds the unchanged tolerance, execution restarts
from that residual using the remaining iteration budget. A shortened cycle
consumes its actual Arnoldi steps, not the full restart length. This applies
to both early-exit and algorithmic fixed-trip execution, including Float32
learned corrections transferred between distinct field spaces.

`TreeTopology(parent_index)` prepares one rooted tree and its elimination order.
`TreeLinearOperator(diagonal, lower, upper, topology)` stores linear-size
coefficients; for each nonroot child, `lower[child]` is the child-parent entry
and `upper[child]` the parent-child entry. Structured direct execution performs
postorder elimination and back substitution for vectors or shared multiple
right-hand sides. Transpose solving swaps edge directions without materializing
a matrix, and mathematical implicit JVP/VJP actions reuse the same tree solves.
Nonfinite or numerically unusable reduced pivots fail closed; there is no hidden
perturbation or dense pivoting fallback.

::: phydrax.linalg.TreeTopology

---

::: phydrax.linalg.TreeLinearOperator

`DiagonalPlusLowRankLinearOperator(..., nonsingular_diagonal=True)` validates
the declared diagonal as finite and nonzero and lets planning budget only the
Woodbury path, proportional to the diagonal, low-rank factors, and small core.
Without that certificate, planning reserves a dense fallback for a zero
diagonal; it never assumes nonsingularity from traced values.

`DenseQR` is a full-column-rank least-squares method. It estimates rank from
the singular values of its triangular factor and reports `RANK_DEFICIENT`
rather than presenting an unstable triangular solve as successful. Use
`DenseSVD` when rank-deficient minimizers or a numerical rank cutoff are part
of the intended contract.

`solve_block_banded_least_squares(samples, targets, lower, upper,
coupling_targets, regularization=...)` solves diagonal sample blocks and adjacent
coupling rows by exact local QR elimination and reverse triangular substitution.
Samples have `(segments, sample_rows, width)`; coupling matrices have
`(segments - 1, width, width)`. The diagonal and upper QR blocks remain linear in
segment count. There is no normal-equation solve or hidden global design.

`BlockBandedLeastSquaresResult` exposes the solution, midpoint estimates of the
unregularized singular-value brackets, a conservative condition upper bound,
native `SVDRankEvidence`, residual, status, and finiteness. Numerical-full-rank
certification is a separate threshold test; a small mode can be certified even
when the condition upper bound is infinite because the minimum bracket is wide.
Native certificates fail closed: rank uncertainty names the explicit `dense-svd`
alternative instead of inventing a truncated minimum-norm solution.
Regularization augments local QR rows but does not alter the diagnostic operator.


Auto selection is deterministic:

1. recognized exact structure;
2. CUDA sparse direct for canonical CSR square systems;
3. dense Cholesky or LU when explicit storage and budgets permit;
4. PCG for certified positive-definite systems;
5. MINRES for certified self-adjoint indefinite systems;
6. FGMRES when a general square system has a preconditioner, otherwise GMRES;
7. dense SVD for explicit rectangular problems when budgets permit;
8. native LSMR for its real-Euclidean envelope;
9. generalized pairing-aware LSMR otherwise.

An explicit infeasible method raises during planning. Phydrax does not silently
change the mathematical problem, discard weights, materialize an operator
outside policy, or reinterpret a failed factorization as another method.

## Explicit inverse and pseudoinverse matrices

An inverse action is a solve. Code that needs `A⁻¹ b` must use `solve`, a
prepared factorization, or a structured operator action. `inverse` exists for
the narrower case where the dense inverse matrix is itself an observable result
or an intentionally cached transform.

```python
matrix = jnp.array([[3.0, 1.0], [0.5, 2.0]])
result = phx.linalg.inverse(matrix)

inverse_matrix = result.value
successful = result.successful
residual = result.diagnostics.relative_residual
```

`inverse` accepts an array or an `AbstractLinearOperator`. Array inputs become
dense Euclidean-coordinate operators. The default path uses partial-pivot LU.
A certified positive-definite operator selects Cholesky, or callers may request
it explicitly:

```python
properties = phx.linalg.OperatorProperties(
    self_adjoint=True,
    positive_definite=True,
    evidence={
        "self_adjoint": "construction",
        "positive_definite": "asserted",
    },
)
result = phx.linalg.inverse(
    information,
    phx.linalg.FactorizationPolicy("cholesky"),
    properties=properties,
)
```

The Cholesky request is a static mathematical assertion. Failure does not fall
back to LU. A singular LU inverse likewise does not fall back to a
pseudoinverse.

`pseudoinverse` computes the Moore-Penrose result through an economy SVD. A
certified self-adjoint square operator uses the Hermitian decomposition path.
Rank deficiency is successful unless `require_full_rank=True`:

```python
policy = phx.linalg.FactorizationPolicy(
    "svd",
    rank=phx.linalg.RankPolicy(
        relative_cutoff=1.0e-10,
        absolute_cutoff=1.0e-12,
    ),
)
result = phx.linalg.pseudoinverse(rectangular_matrix, policy)
```

The retained-mode condition is

```text
singular_value > absolute_cutoff + relative_cutoff * largest_singular_value
```

When a cutoff is omitted, the resolved absolute cutoff is zero and the
resolved relative cutoff is `max(rows, columns) * eps(dtype)`. The resolved
cutoff, numerical rank, retained-mode condition estimate, and singular values
are retained in diagnostics.

Both functions return `MatrixInversionResult`:

- `value` is the canonical coordinate matrix;
- `status` has the operator batch shape;
- `diagnostics` carries residual, rank, condition, finite, convergence, and
  precision evidence;
- `provenance` identifies the selected method, provider, plan, and numeric
  version;
- `operation` is `"inverse"` or `"pseudoinverse"`;
- `successful` is a JAX boolean array.

Reusable factors expose the same materialization operations:

```python
factorization = phx.linalg.factorize(operator)
inverse_result = factorization.materialize_inverse()

svd_factorization = phx.linalg.factorize(
    rectangular_operator,
    phx.linalg.FactorizationPolicy("svd"),
)
pseudoinverse_result = svd_factorization.materialize_pseudoinverse()
```

Prepared dense factorizations support leading operator batches. Explicit
`LinearSubspace` nullspace artifacts remain unbatched, so a batched
factorization truthfully reports `nullspaces=False`.

`determinant_sign()` and `log_abs_determinant()` reuse prepared LU or Cholesky
factors. Cholesky evaluates `2 * sum(log(abs(diag(L))))`, including for leading
batches and diagonal metric similarities, without refactoring the matrix.
Its mathematical derivative uses the prepared solve. An invalid Cholesky
factor reports NaN determinant values and its solve retains failure status;
it never substitutes an indefinite matrix's otherwise finite `slogdet`.


### Pairings

For a raw array, `pseudoinverse` has ordinary Euclidean coordinate semantics.
For an operator between declared Hilbert spaces, Phydrax transforms both
pairings. With source Riesz matrix `Gx` and target Riesz matrix `Gy`, the
Euclidean reduced matrix is

```text
B = Gy^(1/2) A Gx^(-1/2)
```

and the canonical operator pseudoinverse is

```text
A+ = Gx^(-1/2) B+ Gy^(1/2)
```

This gives the minimum-source-norm solution among target-metric
least-squares minimizers. Dense execution currently supports Euclidean and
coordinate-diagonal pairings for this path.

### Differentiation and failure

Mathematical differentiation of an inverse uses
`d(A⁻¹) = -A⁻¹ (dA) A⁻¹`. Pseudoinverse differentiation uses the fixed-rank
Moore-Penrose derivative. Rank masks are locally constant; a cutoff crossing is
a nondifferentiable boundary.

For rectangular rank-deficient matrices, both source- and target-complement
terms of the fixed-rank Moore-Penrose derivative are retained. A term may be
elided only when full row or full column rank makes its projector identically
zero; matrix shape alone is not rank evidence.

`DifferentiationPolicy("algorithmic")` differentiates the selected numerical
factorization. `"none"` stops output gradients. `"rhs-only"` is rejected for
matrix materialization because there is no independent user right-hand side.

`FailurePolicy("status")` returns evidence without hiding the value.
`FailurePolicy("error")` raises through JAX-compatible runtime checks. Ordinary
rank deficiency is not a pseudoinverse failure; nonfinite input/output,
factorization failure, an explicitly required full rank, or an excessive
certification residual is.

### Tiny matrices and host construction

`inverse_small_linear` is the specialized 1x1 through 4x4 path. It scales
before determinant/cofactor evaluation, reports determinant/rank/condition and
residual evidence, and applies residual-decreasing refinement. Geometry and
mechanics kernels with statically tiny matrices should use it rather than
duplicating local adjugate formulas.

`determinant_small_linear` evaluates the corresponding scaled determinant
without routing through an unscaled backend determinant. Use it when
orientation, folding, or measure evidence needs the determinant but no inverse
action is required.

`polar_rotation3(frame, /, *, plan=None)` returns the rotation factor `R` of
the polar decomposition `F = R U` of one real `3 x 3` frame (vmap for
batches) as a `PolarRotation3Result`: `value`, `singular_values` (descending),
`determinant`, `condition_estimate` (`s₁/s₃`),
`derivative_condition_estimate`, `successful`, and a `PolarRotation3Status`.
The `SmallLinearSolvePlan(3)` (default plan when `None`) owns every admission
threshold, checked in order: finite entries (`NONFINITE`; a non-finite frame
never reaches the SVD), `s₃ > singular_tolerance·s₁` (`SINGULAR`),
`s₁/s₃ ≤ maximum_condition` (`ILL_CONDITIONED`), `det F > 0` (`IMPROPER`),
and the plan's own small-solve admission of the derivative operator
`tr(U) I − U` (`DERIVATIVE_OPERATOR_FAILED`). An inadmissible frame has a NaN
value; no reflection or singular frame is repaired into a rotation. Wrong
shape, dtype kind, or plan dimension raises `ValueError`/`TypeError`.
Orientation is checked on the scale-free orthogonal factor. The separate raw
`determinant` evidence can underflow to zero or overflow even for an admitted,
well-conditioned frame; consumers use `successful` and `status` for admission.

The value is `W Vᵀ` of the economy SVD `F = W S Vᵀ`, but its derivative never
differentiates SVD factors, which are singular at repeated singular values
(`F = I` and every isotropic or uniaxial frame). With `X = Rᵀ dF`, the tangent
is `dR = R [ω]ₓ` where `(tr(U) I − U) ω = vee(X − Xᵀ)`, the axial form of
`[ω]ₓ U + U [ω]ₓ = X − Xᵀ`; that operator has eigenvalues `sᵢ + sⱼ` and is
applied by a symmetric `custom_linear_solve` with the native small solve,
whose failure poisons the tangent with NaN rather than zero. The rule
re-enters the factorization, so `jvp`, `vjp`, `jacfwd`, `jacrev`, and higher
derivatives (forward-over-reverse curvature included) are exact at repeated
spectra. Evidence fields are nondifferentiable. The rigid crystal symmetry
chart uses this action. NorSand retains the native Hermitian inverse square
root because its absolute positive-spectrum floor is a different constitutive
admission contract.

NumPy/SciPy plan construction remains host-native. Host code should solve
against its actual right-hand side, retain a factor when reused, and form an
explicit inverse only for a protocol value or persistent transform. It must not
route fixed host preprocessing through JAX merely to share spelling.

## Preconditioning as a prepared subsystem

Preconditioning has its own plan, preparation, refresh, property, and
provenance contracts. A `PreconditioningPolicy` accepts either:

- an `AbstractPreconditioner`, meaning an already-prepared frozen action; or
- an `AbstractPreconditionerBuilder`, meaning a symbolic recipe that consumes
  a setup operator during `prepare`.

The system operator and setup operator are deliberately separate. This allows a
matrix-free or matrix-expensive operator to remain the true residual action
while a sparse approximation, assembled surrogate, block extraction, or
low-order discretization builds the approximate inverse:

```python
setup = phx.linalg.DiagonalLinearOperator(
    jnp.array([4.0, 3.0]),
    properties=properties,
    operator_id="assembled-setup",
)
policy = phx.linalg.LinearSolvePolicy(
    phx.linalg.PCG(),
    preconditioning=phx.linalg.PreconditioningPolicy(
        phx.linalg.JacobiPreconditionerBuilder(),
        setup_operator=setup,
    ),
)
prepared = phx.linalg.prepare(problem, policy)
```

### Randomized Nyström preconditioning

`RandomizedNystromPreconditionerBuilder` prepares a shifted fixed-rank inverse
from matrix-free actions of an unbatched, certified self-adjoint positive-semidefinite
operator. The setup operator may differ from the solved shifted system. Preparation
uses a deterministic Gaussian sketch, retains a fixed number of Ritz directions, and
records sketch rank, stabilization, captured sketch energy, core conditioning, and
exact setup matvec work.

```text
builder = phx.linalg.RandomizedNystromPreconditionerBuilder(
    24,
    oversampling=8,
    shift=1e-3,
    seed=0,
)
policy = phx.linalg.LinearSolvePolicy(
    phx.linalg.PCG(),
    preconditioning=phx.linalg.PreconditioningPolicy(
        builder,
        setup_operator=positive_semidefinite_operator,
    ),
)
```

The initial implementation requires Euclidean `ArraySpace` or `PyTreeSpace`
coordinates and a strictly positive shift. `probe_refresh="reuse"` recomputes
numeric factors from the same probes; `"redraw"` folds the refresh count into the
seed without changing capacity. It never retries an indefinite small core or falls
back to another preconditioner. Mixed preconditioner storage precision is not yet
supported.

::: phydrax.linalg.RandomizedNystromPreconditionerBuilder

::: phydrax.linalg.RandomizedNystromPreconditioner

::: phydrax.linalg.RandomizedNystromDiagnostics

`PreconditionerProperties` records `linear`, `stationary`, `self_adjoint`, and
`positive_definite` claims with the same evidence vocabulary as operator
properties. Planning uses only certified claims. It never infers solver safety
from a class name or a Boolean without evidence.

| Method | Side | Required preconditioner contract |
| --- | --- | --- |
| `PCG`, `ConjugateGradient` | left | fixed, linear, self-adjoint, and positive definite |
| `MINRES` | left | fixed, linear, self-adjoint, and positive definite |
| `GMRES` | right | fixed and linear |
| `BiCGStab` | right | fixed and linear |
| `FGMRES` | right | variable, iteration-dependent, or nonlinear actions are allowed |

An incompatible explicit side or property contract fails during planning.
Direct methods and the current least-squares providers reject solve
preconditioning rather than silently ignoring it.

`LinearSolvePlan.preconditioner_plan` records the setup identity, builder or
action identity, side, refresh policy, certified properties, and static cost
estimate. `PreparedLinearSolve.preconditioning_state` owns the prepared action
and its numeric version. Solve provenance reports the preconditioner
plan/action IDs, side, refresh outcome, current solve version, and version at
which the action was built.

Builders default to an explicit refresh policy. `JacobiPreconditionerBuilder`
and `DenseInversePreconditionerBuilder` refresh their numeric state.
`MultigridHierarchyBuilder` freezes the complete hierarchy by default because
its coarse operators are independently owned values; reuse remains visible in
provenance. Callers may request `refresh="rebuild"` only when the stored coarse
levels remain numerically valid, or construct a new hierarchy policy when
coarse coefficients change. If a builder uses a distinct setup operator, a
numerical solve refresh must pass the updated setup explicitly:

```python
changed_operator = phx.linalg.DenseLinearOperator(
    jnp.array([[5.0, 1.0], [1.0, 4.0]]),
    properties=properties,
    operator_id=operator.operator_id,
)
changed_problem = phx.linalg.LinearSystem(
    changed_operator,
    problem_id=problem.problem_id,
)
changed_setup = phx.linalg.DiagonalLinearOperator(
    jnp.array([5.0, 4.0]),
    properties=properties,
    operator_id=setup.operator_id,
)
refreshed = phx.linalg.refresh(
    prepared,
    changed_problem,
    setup_operator=changed_setup,
)
```

Omitting it is an error for a non-frozen distinct setup. A deliberately frozen
prepared action remains reusable, but provenance exposes that reuse.

### Sparse symbolic analysis and incomplete factors

Sparse triangular and factorization lifecycles consume canonical
`AbstractSparseLinearOperator` storage. `analyze_sparse_triangular` builds a fixed
level schedule from the sparsity pattern; `solve_sparse_triangular` changes only
numeric values and right-hand sides. The schedule orders each orientation's rows
by dependency level, then row index. It packs rows that share a level into
fixed-width blocks, and the solve substitutes one block per sequential step, so
the step count follows the level count rather than the row count. The analysis
picks the block width from the host level histogram with a static cost model.
One block's gather is capped at 65,536 entries per right-hand side, and the
padded schedule is capped at twice the row count. Single-row blocks always
satisfy both caps; a chain with one row per level executes row by row. Each row
still reduces its stored entries in CSR column order, so the primal solution
does not depend on the block width. The solve is JAX-native and returns explicit
status evidence: any nonfinite stored value, pivot, right-hand side, or resulting
solution is `NONFINITE`, while a finite pivot whose magnitude is at or below the
declared tolerance is `ZERO_PIVOT`. Prepared factor solves preserve that
distinction in their lower, upper, and aggregate statuses.

`SparseFactorizationPolicy` separates ordering and fill construction from numeric
factorization. `prepare_sparse_factorization` computes immutable symbolic LU or
Cholesky routes and binds the first values; `refresh_sparse_factorization` reuses
those routes only when the canonical pattern identity matches. Fill level, numerical
drop tolerance, maximum retained entries per row, diagonal shift, and pivot
replacement are declared policy. A replacement is never enabled implicitly.
Symbolic construction is bounded incrementally by `max_factor_nnz`,
`max_factor_bytes`, and `max_symbolic_work`. Factoring stored sparse values is not
a dense materialization, so `MaterializationPolicy` does not tighten these ceilings;
a solve plan charges a sparse-factor preconditioner's retained bytes to
`SolveResourcePolicy.preconditioner_bytes`. Seed and
fill insertions are refused before their host dictionaries exceed a ceiling, with
observed and allowed nonzeros, retained bytes, and logical work in the refusal.
Admitted plans retain the same three quantities as static resource evidence.
Numeric diagnostics separately report minimum pivot, rejected pivots (a positive
count refutes definiteness), dropped entries, replacement count, realized factor
nonzeros, and fill ratio.

Complete Cholesky plans (`fill_level=None`, no dropping or per-row cap) are
supernodal. Symbolic analysis computes the elimination tree of the ordered
pattern, an elimination-tree postorder (fill-equivalent, composed after the
ordering), Gilbert–Ng–Peyton column counts, fundamental supernodes, and relaxed
amalgamation with the CHOLMOD default thresholds, all in O(nnz(A)) work before
any row structure or value exists; column counts give the exact `factor_nnz`,
so the caps refuse at that point. The resulting `SupernodalAnalysis` stores one
dense column-major `rows x columns` panel per supernode (`plan.factor_size`
values), the input scatter into those panels, the multifrontal parent/child
relations, and `factor_flops`. Numeric refresh is multifrontal: each front is
assembled from the input values and its children's update matrices and factored
with dense LAPACK/BLAS `potrf`, `trsm`, and `syrk`/`herk` blocks; a front whose
blocked factorization meets a rejected or non-finite pivot is refactored pivot by
pivot under the policy's tolerance, replacement, and status rules. Triangular
solves sweep the same panels with dense blocks for all right-hand sides at once.
Refresh and solve are host kernels reached through `jax.pure_callback` with fixed
result shapes, so one analysis serves every refreshed value set under JIT and
`vmap`; the plan identity covers the analysis identity, and equal inputs give
bit-identical factors.

Supernodal derivatives never differentiate through the factorization and never
refactor. A solve `x = A⁻¹b` is an implicit linear solve: its tangent
`A⁻¹(db − dA x)` and its cotangent are solves with the same prepared panels
(the Cholesky factor is self-adjoint), so forward, reverse, and nested
derivatives of every order are exact and one numeric factorization serves a whole
nested derivative evaluation. The panels and minimum pivot carry exact
forward-mode derivatives of every order: a panel tangent solves the linearized
identity `tril(dL Lᴴ + L dLᴴ) = dA` by one multifrontal sweep over the stored
panels (replaced or continued pivots are constants), and each higher order
solves the same identity with the product of lower-order tangents moved to the
right-hand side. Reverse mode through the panels or minimum pivot raises
`SparseFactorDerivativeError` at trace time.

Incomplete factors and static-pivot LU keep a `SparseEliminationSchedule`: the
CSR rows of `L + U` and a column-major index of the strictly lower entries. That
numeric kernel is right-looking. For each pivot it derives the update targets at
runtime from the stored rows through a dense column marker and a fixed
`column_width x row_width` window. Plan and prepared bytes therefore scale with
`nnz(L + U)`, not with the number of elimination updates, and
`SparseFactorizationPreconditionerBuilder` charges exactly those bytes. Every
pivot's targets are unique, so the scatter is deterministic.

`SparseFactorizationPolicy.ordering` selects one symmetric ordering of the graph
of `A + Aᵀ`: `"natural"` (identity, no graph work), `"reverse-cuthill-mckee"`,
`"approximate-minimum-degree"`, or `"nested-dissection"`. Approximate minimum
degree shares the quotient-graph engine (approximate external degrees, element
absorption, supervariables, dense rows postponed) that `analyze_sparse_lu` uses
for the columns of `AᵀA`. Nested dissection removes a minimum vertex cover of the
cut between BFS levels rooted at a pseudo-peripheral vertex, or, when
`prepare_sparse_ordering(..., coordinates=points)` receives finite `(n, d)`
coordinates, of the median cut along the widest axis; parts at or below
`SparseOrderingPolicy.leaf_capacity` are ordered by minimum degree, and a
separator above `separator_capacity` refuses. `NestedDissectionEvidence` reports
the separator and leaf sizes, so an indivisible part larger than the leaf
capacity remains visible. Ties break by the smallest original index, so a
`PreparedSparseOrdering` (validated `permutation`/`inverse_permutation`, pattern
identity, `ordering_id`, and metered `work`) is a pure function of the pattern,
policy, and coordinates. Standalone preparation refuses above
`max_ordering_work`. `prepare_sparse_factorization(operator, policy,
ordering=prepared)` reuses a prepared ordering of the same pattern and method
without recomputing it; either way the ordering work is charged to
`max_symbolic_work` before any factor entry is reserved, and the plan records
`ordering_id` and `ordering_work`. Numeric refresh never reorders. Ordering
changes fill, not admissibility: the factor caps still refuse an unaffordable
factor.

`ILUPreconditionerBuilder`, `ILUTPreconditionerBuilder`, and
`IncompleteCholeskyPreconditionerBuilder` expose these factors through the ordinary
prepared-preconditioner lifecycle. Incomplete Cholesky requires certified
self-adjoint structure and only claims positive definiteness when the setup operator
provides that evidence. Symbolic analysis remains host-side; numeric refresh and
triangular actions have static storage under JIT.

Host `SparseLU` (provider `"auto"` or `"scipy-superlu"`) owns its column ordering.
Planning runs `analyze_sparse_lu` on the canonical pattern: an approximate
minimum-degree ordering `Q` of `AᵀA` built from the rows of `A` (the COLAMD
formulation), the column elimination tree, and Gilbert–Ng–Peyton column counts of
`(AQ)ᵀ(AQ)`, all without forming `AᵀA`. By George and Ng (1985), every
partial-pivoting sequence of a structurally nonsingular `AQ` keeps `L` and `U`
inside the Cholesky factor `R` of `(AQ)ᵀ(AQ)`, so `2 nnz(R)` bounds the stored
factor before any value is read. The plan carries the result as
`LinearSolvePlan.sparse_lu_analysis`; its `factorization_bytes` estimate is that
bound's values and SuperLU indices, and `SolveResourcePolicy.factorization_bytes`
refuses above it. SuperLU then factors `A[:, Q]` with its natural ordering, so the
bound describes the executed factorization. A structurally singular pattern keeps
the dense `n²` bound, as do `SparseLU(provider="jax-cpu")` and `"umfpack"`, whose
orderings are chosen inside the provider.

`SPARSE_PROVIDER_CATALOG` is an immutable declaration of optional CUDA, SuperLU,
UMFPACK, CHOLMOD, and SPQR capabilities. Availability inspection is deterministic and
never imports or registers a runtime plugin. Host/device placement, transpose support,
complex support, and JIT support remain explicit, so an unavailable provider cannot
silently change the selected algorithm.

When the optional `phydrax[compute]` companion (`phydrax-compute`) is installed,
host sparse symbolic and numeric kernels accelerate transparently while preserving
the same deterministic tie-breaking, budgets, and status contracts:

- symmetric graph orderings (AMD, RCM, nested dissection, and COLAMD / `analyze_sparse_lu` column counts);
- supernodal Cholesky symbolic analysis, multifrontal numeric factorization, and triangular solves (invoking SciPy's LP64 BLAS/LAPACK capsules at runtime);
- incomplete factorizations (ILU(k), IC(k), ILUT) and level-scheduled sparse triangular solves (SpTRSV).

On NVIDIA CUDA 13 hosts with the `cusparse_precond` companion component
(`PHYDRAX_CUDA_CUSPARSE_PRECOND_LIBRARY` for development builds), canonical sorted
32-bit CSR (`int32`) `float32`/`float64`/`complex64`/`complex128` operators with
zero fill (`fill_level=0`, `drop_tolerance=0.0`, no pivot replacement or shift)
admit cuSPARSE ILU(0), IC(0), and triangular solves with bounded, rebuildable
native memo tokens. A batch of matrices has independent pivots, solutions and
statuses. Multiple right-hand sides for one factor reuse that factor and run
in bounded SpSM tiles; a single right-hand side uses SpSV.

### Composable corrections, polynomials, and field splits

`SubspaceCorrectionTerm` couples a restriction, prolongation, and typed local
preconditioner source. `AdditiveSubspaceCorrectionBuilder` covers block Jacobi,
overlapping Schwarz, patch correction, and explicit coarse correction through
one sum of local actions. `MultiplicativeSubspaceCorrectionBuilder` executes a
forward, backward, or symmetric defect-correction sweep. Local setup operators
are derived as `R A E`, where `E` is the prolongation unless the term declares a
separate `local_extension`; restricted and partition-of-unity Schwarz solve the
unweighted block `R A Rᵀ` but correct with the weighted `Rᵀ D`. No local dense
matrix is materialized unless its own builder and materialization policy permit
it.

Neural-operator data never enters `phydrax.linalg` directly. The higher-level
`phydrax.nn.operator.prepare_operator_subspace_correction` bridge lowers
physical basis samples and an explicit field transfer to native prolongation,
Hilbert-adjoint restriction, and `SubspaceCorrectionTerm` objects. Linalg then
derives and solves the Galerkin operator through its ordinary preparation and
refresh lifecycle. This preserves package direction and prevents model
architecture, training, or artifact semantics from becoming solver semantics.

Likewise, a task-bound direct learned correction is exposed to linalg only as
an `AbstractPreconditioner` with conservative properties. Its default contract
is stationary but nonlinear and therefore eligible for `FGMRES`, not GMRES,
PCG, or MINRES. Regardless of preconditioner provenance, success is certified
against the original `LinearSystem` residual.

`AbstractPreconditioner` is the neutral `ACCELERATOR` component slot
(`slot_semantic_id="phydrax.linalg.preconditioner"`). An accelerator may change
how fast a Krylov or fixed-point solve converges, never the equation it solves.
Built-in analytic actions such as `DiagonalPreconditioner`,
`IncompleteFactorizationPreconditioner`, and `GaussSeidelPreconditioner` are
fixed leaves. Composites stay neutral: `MultigridLevel` smoothers,
`SubspaceCorrectionTerm` local solvers, the Schur action of
`BlockFactorizationPreconditioner`, and the inner action of a precision-cast
adapter keep the roles of their children. A learned action that holds its model
as a dynamic child therefore contributes PARAMETER arrays even inside a
multigrid hierarchy, while every operator, transfer, and analytic sibling stays
FIXED under `partition_parameters`. A learned action must claim linearity only
with construction evidence; without it, hierarchies and block factorizations
derive a nonlinear contract and remain `FGMRES`-only.

`BlockJacobiPreconditionerBuilder(block_size, ...)` extracts fixed-size
canonical diagonal blocks, factors them once, and returns a
`LocalBlockPreconditioner`. Dense and structured operators use exact block
assembly; sparse and compositional operators use the same bounded symbolic
sparse recipe as Galerkin construction. Numeric refresh retains the symbolic
routes and refactors only changed coefficients.


`ChebyshevPreconditionerBuilder` prepares a fixed-degree inverse polynomial from
an explicit or estimated positive spectral interval. Optional symmetric Jacobi
scaling transforms the polynomial problem without claiming self-adjointness in
an incompatible pairing. The prepared action has fixed memory and operator
counts, so the same object can serve as a Krylov preconditioner or multigrid
smoother.

`BlockFactorizationPreconditionerBuilder` consumes typed pivot and Schur
preconditioner sources for an explicit 2 by 2 `BlockLinearOperator`. Diagonal,
lower, upper, and LDU forms preserve block PyTree structure. Pivot refresh
precedes Schur reconstruction and Schur-action refresh, preventing stale Schur
state. Triangular forms remain nonsymmetric unless the complete action has
independent valid evidence.

The prepared `BlockFactorizationPreconditioner` retains its dynamic `pivot_action`
and `schur_action`, plus `lower_block` and/or `upper_block` only when its declared
form applies them. The constructor still admits a transient
`SchurComplementLinearOperator` for validation and scientific provenance;
`schur_operator_id` and the array-free `schur_input_ids` binding record that input
identity without retaining the setup diagonal or an unused operator graph.
Schur construction, factor preparation, application order, and native
failure/property evidence for the same scientific binding are unchanged.

Storage estimates charge the execution-required state. Builder preparation
workspace still charges setup-only operator storage while the factors are
prepared, rather than silently dropping it from resource admission. Refresh
reconstructs the current Schur setup from the supplied setup operator and the
refreshed pivot action.
Cost reconstruction preserves the original declared Schur ID only when the
current diagonal, lower, pivot-action, and upper input identities match the
recorded binding, in that order. A different binding gets its current canonical
Schur identity, not an old name inferred from equal dimensions or values.
An identity-sensitive component may legitimately refuse that new binding;
unchanged refusal behavior across genuinely different bindings is not claimed.

This action-only state is an intentional prepared/PyTree representation cutover.
Default and builder-generated identities change; an explicitly supplied
`preconditioner_id` remains the caller's declared action ID. Whole-container,
source, runtime, and persistence identities still bind the current representation.
Old prepared field inventories are refused by the owning decoder: rebuild with
current constructors and templates, not historical whole-object restores or an
alias for the removed `schur_operator` field.

### Named block coordinates

`BlockSelection` names members of an existing `BlockSpace` by path, so nested
fields are addressed as `("fluid", "velocity")` rather than by position. A member
is one path, a tuple of paths (a named group whose inner names are the
`"/"`-joined paths), or a `CoordinateBlock` that identifies explicit canonical
coordinate ranges of any source space with another member space. Selections are
coordinate identifications: `BlockRestrictionLinearOperator` gathers members,
`BlockProlongationLinearOperator` embeds them with zeros elsewhere, and each is the
exact coordinate transpose of the other. Hilbert adjoints are evaluated against the
declared pairings. Path members keep the source member spaces, so their embedding
is also the Hilbert adjoint; a `CoordinateBlock` onto a differently paired space
keeps its transpose and adjoint distinct.

`assemble_block_operator` builds an explicit `BlockLinearOperator` from
`(row_path, column_path, operator)` entries, including entries whose row and
column paths end at different depths. `select_block_operator(A, rows, columns)`
returns the exact block grid `restrict(rows) @ A @ prolong(columns)`. It indexes
explicit grids instead of composing them, descends identity-ordered
`MappedBlockLinearOperator` values and the canonical coordinate view used by
Newton solves, and wraps only opaque leaves. Selected leaves retain transpose
capabilities and can materialize even when the parent forbids dense output.
A selection covering every block regroups an N-field operator into the explicit
2 by 2 grid consumed by
`BlockFactorizationPreconditionerBuilder`. A principal compression by one path
selection inherits self-adjoint and definiteness claims.

Selected-block materialization gathers only the requested parent action columns
and rows, preserving selection order. At most 32 columns run together, further
bounded by `max_workspace_bytes`; a single column that does not fit is refused
before any parent action. The gathering workspace is O(B × (source + target)),
not the size of the parent matrix. This bounds gathering buffers, not opaque
scratch internal to a user-supplied action. Direct private materialization of a
selected leaf also uses parent actions, one column at a time.

`ConstraintOperatorPlan` and `prepare_constraint_operator` solve canonical
identity columns in blocks bounded by both materialization and solve workspace
policies. Their certificates incrementally reduce `||MRM-M||`, `||MR-I||`, and
`||MR||` without a target-dimension-squared identity/projector. Full-row-rank
constraints explicitly check `MR-I`; generalized constraints retain its norm via
the scalar trace identity. Nullspace, pairing minimum-norm, compatibility, and
native failed-solve checks remain enforced. The retained generalized right
inverse is still source-dimension × target-dimension.

`SubspaceCorrectionTerm` consumes named transfers directly. When its restriction
and prolongation are named block transfers, the local setup operator is that exact
block grid, so block-structured local solvers receive their pivot and coupling
blocks. A path restriction paired with the prolongation of the same selection is
recognized as a Hilbert-adjoint pair when certifying self-adjoint corrections.

```python
space = la.BlockSpace((fluid, multiplier), names=("fluid", "multiplier"))
split = la.BlockSelection(
    space,
    (
        ("pivot", (("fluid", "velocity"), ("fluid", "pressure"))),
        ("constraint", (("multiplier",),)),
    ),
)
term = la.SubspaceCorrectionTerm(
    la.BlockRestrictionLinearOperator(split),
    la.BlockProlongationLinearOperator(split),
    la.BlockFactorizationPreconditionerBuilder(pivot_builder, schur_builder, "ldu"),
)
preconditioner = la.AdditiveSubspaceCorrectionBuilder((term,))
```

`MappedBlockLinearOperator(block, row_map=..., column_map=...)` applies a named
block operator to native coordinates through two bijective `BlockSelection` maps.
Its coordinate transpose applies the reversed maps around the block transpose, and
`coordinate_transpose()` returns that operator with an explicit transposed grid.
Its Hilbert adjoint uses the native pairings. `with_inactive_identity` blends
every block leaf with the matching canonical identity piece for identity-ordered
maps, which keeps the named structure available for the inactive replay roots of
the DAE runtime; DAE stage and event setups returning permuted mapped operators
use the runtime's generic inactive-root identity instead.

### Explicit multigrid hierarchy

`MultigridLevelBuilder` owns a level operator, restriction/prolongation pair,
smoother or coarse-solve builder, and pre/post smoothing counts.
`MultigridHierarchyBuilder` validates every transfer space before preparing
immutable `MultigridLevel` and `MultigridHierarchy` values. The resulting
`MultigridPreconditioner` executes one JAX-native V-cycle; hierarchy setup stays
outside the compiled iteration loop.

The coarsest level is an ordinary preconditioner source, so a small
`DenseInversePreconditionerBuilder` can provide an exact coarse solve without a
special solver path. Symmetry and positive-definiteness of a full V-cycle must
be supplied as explicit `PreconditionerProperties`; they are not inferred from
individual level names.
The hierarchy derives linearity and stationarity conservatively from every
level source. An explicit whole-cycle certificate cannot override an
incompatible variable or nonlinear level contract.

`GalerkinHierarchyBuilder` derives coarse operators as `R A P` around the same
immutable V-cycle. Each product is one symbolic row-merge sparse product,
planned once; the numeric phase is a device gather, product, and sorted
scatter in a fixed ascending inner-index order. With
`refresh_mode="reuse-symbolic-sparse-products"` the hierarchy retains each
`PreparedSparseAssembly` and refreshes coarse coefficients through those
routes. Dense construction is an explicit bounded fallback; a matrix-free route
remains matrix-free at downstream levels.

`SmoothedAggregationHierarchyBuilder` implements Vaněk–Mandel–Brezina smoothed
aggregation for explicit dense or canonical sparse inputs. For scalar problems
(`SmoothedAggregationPolicy(block_size=1)`), a connection is strong when
`|a_ij| >= theta_l sqrt(|a_ii a_jj|)`, symmetrized, with
`theta_l = strength_threshold * 2**-l` (default `0.08` on the finest level).
Setting `SmoothedAggregationPolicy(block_size=b)` with `b > 1` (for example,
`block_size=3` for 3D vector elasticity) activates nodal-block amalgamation:
each contiguous `b`-DOF node collapses into one supernode, strength is computed
from off-diagonal block Frobenius norms
`||A_IJ||_F >= theta_l sqrt(||A_II||_F ||A_JJ||_F)`, aggregation runs on the
nodal supernode graph, and each supernode aggregate label is broadcast back to
all constituent DOFs so vector components at a node stay co-aggregated; coarser
levels automatically track each aggregate's retained candidate basis rank as
its supernode block size. Aggregation makes three deterministic passes in index order: free
neighbourhood roots, attachment to the most strongly connected first-pass
aggregate, and new aggregates from the rest. Nodes with no strong connection,
such as decoupled Dirichlet rows, stay unaggregated (`-1` in
`aggregate_assignments`) and are left to the smoother. Candidate-aware
tentative interpolation is smoothed by
`P = (I - omega / rho D^-1 A) T`, where `omega = prolongation_damping`
(default `4/3`) and `rho` is a deterministic Arnoldi estimate reported in
`MultigridSetupDiagnostics.prolongation_spectral_radii`. Restrictions are
pairing-aware, and coarse operators use the same planned sparse Galerkin
products. `MultigridSetupDiagnostics` reports
level dimensions, known nonzero counts, grid/operator complexity, prepared
bytes, peak setup workspace, construction mode, transfer identities, retained
aggregate assignments, spectral-radius estimates, the builder-dependency
fingerprint, and every reuse decision. When `phydrax[compute]` is installed,
host AMG setup accelerates strength-of-connection graphs, pairwise and
Vaněk–Mandel–Brezina aggregation, tentative prolongator construction, Arnoldi
spectral-radius estimation, and symbolic/numeric Galerkin `R A P` assembly
without altering hierarchy identities or V-cycle semantics.

A solve plan costs a builder through `plan_setup`, which returns a
`PlannedPreconditionerSetup` carried by the `PreconditionerPlan`; preparation
calls `prepare_planned` and reuses that construction when the setup operator
has the planned exact content. Neither hierarchy builder repeats its
construction between costing and preparation. The construction is a cache of
the planned content: setups compare and hash by cost and `content_id` alone, so
identical plans and templates share one compiled program, while flattening a
setup across a JIT boundary still carries its construction to preparation.

Hierarchy refresh distinguishes full rebuild, aggregate reuse, transfer reuse,
and symbolic sparse-product reuse. Every numeric refresh recomputes
fine-dependent coarse coefficients. Transfer and symbolic-product reuse read no
host values: static patterns keep the accepted level costs. The refresh, with
Jacobi, dense-inverse, or Gauss–Seidel level actions, therefore runs inside
`jax.jit`. Pattern or builder-dependency changes invalidate structural reuse.
A Galerkin route rejected by cumulative materialization limits remains
permanently matrix-free, so a downstream level builder cannot rematerialize
it. Symbolic sparse-product reuse requires the retained route map; a mode name
never licenses stale coarse values.


`PairwiseAggregationHierarchyBuilder` builds unsmoothed piecewise-constant
injection hierarchies by multi-pass merged pairwise matching
(`PairwiseAggregationPolicy(merge_levels=2, matching_strategy="heavy-edge" | "notay-double")`).
Each coarsening level composes `merge_levels` deterministic heavy-edge pairwise
matching passes purely by integer index composition on host (zero intermediate
`P_1 P_2` sparse matrix products), yielding near-1.0 operator complexity and
low memory overhead on 3D anisotropic elliptic and pressure-Poisson matrices.
It supports all four `MultigridRefreshMode` policies, nodal `block_size > 1`,
and cumulative complexity/storage refusal bounds, recording
`prolongation_spectral_radii=()`.

`MultigridCyclePolicy("v", coarse_correction_scaling="rayleigh-jacobi")`
activates Rayleigh–Jacobi coarse-correction scaling: each prolonged coarse
correction `d = P e_c` is scaled by `sf = <d, r> / <d, A d>` and fused with one
Jacobi correction on the remaining defect `r - sf A d` using the per-level
`coarse_scale_inv_diagonal`. Because `sf` depends nonlinearly on the incoming
residual `r`, `MultigridPreconditioner` certifies
`PreconditionerProperties(linear=False, stationary=False, self_adjoint=False, positive_definite=False)`
so planning automatically admits `FGMRES` and standalone multigrid while
refusing rigid `PCG`, `MINRES`, `GMRES`, and `BiCGStab`.

`multigrid_hierarchy_from_pyamg` is an optional host-only converter. It consumes
a supplied PyAMG multilevel solver, converts its SciPy level and transfer
matrices into canonical Phydrax sparse operators, prepares JAX Jacobi smoothers
and a dense coarse inverse, and returns ordinary Phydrax hierarchy values.
PyAMG is never called by the compiled V-cycle.

## Preparation, repeated solves, and refresh

Use the lifecycle API when structure is reused:

```python
policy = phx.linalg.LinearSolvePolicy(phx.linalg.DenseCholesky())
selected = phx.linalg.plan(problem, policy)
prepared = phx.linalg.prepare(problem, selected)
first = phx.linalg.solve(prepared, jnp.array([1.0, 2.0]))

changed_operator = phx.linalg.DenseLinearOperator(
    jnp.array([[5.0, 0.5], [0.5, 2.0]]),
    properties=properties,
    operator_id=operator.operator_id,
)
changed_problem = phx.linalg.LinearSystem(
    changed_operator,
    problem_id=problem.problem_id,
)
refreshed = phx.linalg.refresh(prepared, changed_problem)
second = phx.linalg.solve(refreshed, jnp.array([1.0, 2.0]))
```

`refresh` preserves the symbolic plan and increments `numeric_version`. It
rejects changed spaces, operator structure, weights, regularizers, nullspace
policies, method configuration, or property/capability evidence. Use stable,
meaningful `operator_id` and `problem_id` values when coefficients are expected
to change.

`factorize` exposes a reusable `PreparedFactorization` when users need rank,
singular values, determinant or pseudodeterminant, nullspaces, or transformed
solves in addition to `solve`. `refresh_factorization` applies the same symbolic
identity rule and numerical versioning.

## Initial-guess providers

`solve(..., initial_guess=...)` accepts either a raw guess, used exactly as
given, or an `AbstractInitialGuessProvider`. A provider is the neutral
`ACCELERATOR` slot of solves: it may change how much work a solve performs but
never the equation it solves. `propose(data, baseline)` receives the
right-hand side and the native zero guess. Before dispatch, the runtime
evaluates the proposal's true residual on device and uses it only when it is
finite with a strictly smaller residual than the zero guess; otherwise the solve
visibly starts from the zero guess. The selected guess is stopped, so no
derivative flows through the proposal or the branch. `result.initial_guess`
is an `InitialGuessDiagnostics` with the proposal and baseline residual norms,
proposal validity, the accepted branch, and the provider identity, one entry
per right-hand side. Native Krylov providers accept guesses;
operator-batched and minimum-norm solves reject providers.

```python
history = phx.linalg.HistoryInitialGuess(operator, "shifted-family", capacity=3)
history = history.update(operator, previous_solution, time=0.0)
result = phx.linalg.solve(prepared, rhs, initial_guess=history)
history = history.update(operator, result.value, time=1.0, accepted=result.successful)
```

`HistoryInitialGuess` stores accepted solutions and their operator images with
explicit operator-family, constraint, and nullspace identities. Its strategies
are `"zero"`, `"last-solution"`, `"projection"` (paired RHS-image projection),
`"rolling-qr"`, and `"stabilized-extrapolation"`, which extrapolates in accepted
times to `history.at_time(time)`. Updates are immutable and require an explicit
acceptance decision; a rejected update is bitwise inert.

`LearnedInitialGuess(function)` holds a callable module containing at least one
model; every model is bound to the provider slot with `ACCELERATOR` authority
and keeps its parameters. A model declaring ports cannot be a bare child: the
callable module, which owns the values it passes, holds it as
`bind_component(model, LearnedInitialGuess, owner_ports=..., port_mapping=...)`.
Production solves treat its proposal like any other.
Training instead differentiates the raw `provider.propose(rhs, baseline)`
passed as an ordinary guess to an `"algorithmic"` solve, whose executed work is
the objective (see `AlgorithmicWorkObjective` in `phydrax.solver`).
`phydrax.nonlinear.select_initial_state` applies the same guarded selection to
nonlinear initial states with the original residual and domain validity.

## Iteration evidence

All solve entry points accept `iteration=IterationPlan(...)`. Native scalar
Krylov methods emit exact residual, relative-residual, work, condition, and
breakdown records for a single right-hand side. Native block methods emit one
vector record for the complete declared RHS block. Pseudo-block scalar solves
reject inner-iteration observation rather than inventing a merged order.

Direct, structured, sparse-host, and other opaque providers support
terminal evidence only. `solve_many`, transpose/adjoint solves, checked solves,
provider-guessed solves, and recycled solves forward the same contract.
Device stop rules on native Krylov methods preserve the latest complete update;
an uncertified result has `LinearSolveStatus.USER_STOPPED`.

`solve_checked` and `solve_adjoint_checked` recompute the declared physical
residual. When their check policy carries a matching positive
`StabilityLowerBound`, `forward_error_upper_bound` is the residual norm divided
by that lower bound. Availability is independent of convergence. Bounds backed
by `construction` or `verified` evidence are marked certified; an `asserted`
bound remains explicitly conditional.

### Streaming inverse-residual certificates

`inverse_residual_certificate(operator, inverse_action, block_size=8)` checks
every canonical coordinate direction of a nonempty square operator. The
inverse action accepts a bounded `(dimension, block_size)` RHS block and
returns `(approximate_inverse_columns, per_column_validity)`. Native
`solve_many` values and its success, convergence, and finiteness diagnostics
provide this contract without a second factorization.
`accumulation_dtype` optionally widens row-sum and certificate arithmetic
without changing the declared action/RHS dtype; the rounding allowance
still accounts for the action's own precision.

The certificate streams row sums of `A`, `B`, and `I - A B` in a scan that
does not archive intermediate blocks. It never retains a dense identity or
inverse; scratch is O(dimension × block_size). A residual infinity-norm
bound below one gives a Neumann-series invertibility certificate and the
conservative 2-norm condition upper bound
`dimension * norm(A, infinity) * norm(B, infinity) / (1 - residual_bound)`.
Row sums and product residuals include a conservative floating-point
rounding allowance. Evidence is numerical verification, not an
interval-arithmetic theorem for arbitrary user-provided action kernels.

This is distinct from `ConstraintOperatorEvidence`: constraint preparation supports
rectangular and rank-deficient maps, retains a generalized right inverse, and checks
Frobenius norms of `MRM - M`, `MR - I`, the nullspace residual, and the pairing
minimum-norm residual. Those projector and compatibility checks do not certify
square-operator invertibility or provide a Neumann condition bound. Both certificates
stream coordinate blocks, but their norms, admissible operators, retained state,
and refusal contracts differ; neither substitutes for the other.

`InverseResidualCertificate` exposes status, residual/condition bounds,
rank, validity, operator identity, and evidence scope. Unknown rank is `-1`,
not an asserted rank deficiency. Action failure, nonfinite arithmetic,
residual bounds at or above one, and the configured condition limit all
fail closed. The last block's padded columns are excluded from certification.


## JIT behavior

Planning and preparation are host-side lifecycle operations. They validate
static structure and allocate reusable numerical state. Prepare before a hot
loop, then pass the artifact through `jax.jit`:

```python
import jax

prepared = phx.linalg.prepare(problem, policy)
compiled_solve = jax.jit(lambda rhs: phx.linalg.solve(prepared, rhs).value)
value = compiled_solve(jnp.array([1.0, 2.0]))
```

Device dense, structured, native Krylov, native CUDA sparse QR, and
local/MG cuDSS execution are JIT-compatible. Host sparse providers are
intentionally non-JIT and require `DifferentiationPolicy("none")`.
Local/MG cuDSS preparation uses bounded per-plan native factor memos; call
`phx.linalg.release(prepared)` to retire entries early.
`SparseLDLT.factor_cache_capacity` defaults to 8, must be positive, and changes
policy/plan identity. Evicted factors rebuild from their dynamic CSR operands;
solve provenance reports exact int32 `native_rebuilds`. Failed numeric refresh
retires the affected memo without changing the original prepared value's
coefficients or suppressing the provider error.
Resident solves validate current CSR shape, placement, and structure identity
without rebinding the factorized descriptor to transient caller storage.
Numeric refresh owns coefficient-pointer replacement and refactorization.
Public dense factorizations and matrix-function/spectral artifacts are currently
unbatched; only local shared-pattern sparse LDLT values admit matrix-batch axes.

### cuDSS memory and execution ownership

`SparseLDLT` keeps `memory_mode="device" | "hybrid"` as its only memory-mode
selector. The existing hybrid flag is not a certified capacity contract.
`CudssMemoryPolicy(hybrid_device_limit_bytes=...)` sets the vendor's device
limit **after analysis and before factorization**, and refuses a limit below
`CUDSS_DATA_HYBRID_DEVICE_MEMORY_MIN`. It does not bound analysis, pinned host
pages, host factor storage, other live factors, or retired work. Requests using
`host_limit_bytes` or `require_certified_bounds=True` are refused before vendor
allocation: cuDSS 0.8 supplies a device allocator interface, not an enforceable
all-phase host/device bound. RSS or available host RAM is not a replacement.
Hybrid-plus-MG/MGMN and hybrid execute mode are not admitted.

```python
method = phx.linalg.SparseLDLT(
    memory_mode="hybrid",
    memory_policy=phx.linalg.CudssMemoryPolicy(
        hybrid_device_limit_bytes=2**30,
    ),
)
```

`CudssExecutionPolicy` selects a different ownership contract, not a second
memory mode:

- `"local"` preserves the existing canonical CSR lifecycle and shared-pattern
  matrix batches.
- `"mg"` requires an existing `ExecutionGroupSpec` with an explicitly ordered
  set of 2, 4, or 8 GPUs in one process. Full CSR and RHS buffers must already
  reside on its first, initiating device. One vendor MG factorization/solve
  owns all peer scratch and streams; this is not one duplicate solve per JAX
  shard. Distributed/replicated multi-device inputs, matrix-batch `vmap`,
  capture, and conflicting live vendor reservations are refused. The group is
  a declared execution reservation, not an OS-exclusive GPU allocation.
  Phase return drains configured streams and provider-owned device work across
  the reservation. Handle destruction performs a second device-wide drain;
  failures in that drain or in device restoration reach the component channel.
- `"mgmn"` requires `DistributedCSRStorage` and
  `DistributedCSRLinearOperator`, one GPU per participating process on the same host, an exact
  site-MPI communication-library path/SHA256/build identity, and a live
  group-bound collective lease. It is not included by merely installing cuDSS.
  The admitted supervisor authenticates same-host descendants only; the vendor
  mode name does not imply Phydrax multi-host support.
  Local rows form disjoint contiguous nonempty intervals from the existing
  `DistributedCoordinateLayout`; columns are global int32 coordinates.
  Unequal row counts are unpadded. Global JAX row-sharded arrays are not
  reinterpreted as rank-local storage. `DistributedCSRStorage` precomputes
  local `row_indices` once at construction, and the native distributed CSR
  exchange caches off-diagonal MPI exchange patterns and reusable scratch
  buffers per `(lease_id, structure_id)` for the lifetime of the collective
  lease, releasing them deterministically on lease retirement.

```python
mg_method = phx.linalg.SparseLDLT(
    execution=phx.linalg.CudssExecutionPolicy("mg", group=group),
)
```

MGMN preparation, binding, solve, refresh, derivatives, and release run through
the execution lease owner's explicit `lease.invoke(program, *arguments)`.
Use the public execution facade for lease creation and program preparation:

```python
from phydrax.execution import create_collective_lease, prepare_collective_program
```

Create the host-only `phydrax.execution.CollectiveProgram` at the explicit
`prepare_collective_program(callable, *example_arguments, lease_key=...)`
preparation boundary. See [execution ownership](execution.md) for authenticated
supervision, MPI provenance, and lease creation. Staging may execute user Python
code; it is not a
side-effect-free numerical dispatch boundary. The owner derives the actual
transformed collective schedule from the staged graph and compiles that exact
graph once. Invocation accepts only the associated prepared artifact, never
an arbitrary callback or an opaque cached executable. Keep this live compiled
artifact outside scientific PyTrees and serialization. Pass prepared numerical
state as dynamic arguments rather than closing over an old live binding.
The owner agrees the schedule, rebinds dynamic invocation tickets, executes
the exact prepared program, drains device work/effects, and retires the ticket.
Bare cached
executables, closed/stale tickets, foreign leases, concurrent host ownership,
unadmitted control flow, and rematerialization are refused. Communicator
retirement is explicit and collective; rank loss belongs to the bounded coupled
process supervisor, not a speculative recovery status collective.

MGMN residual/refinement and sparse sensitivities exchange needed remote vector
coordinates, not a full-vector all-gather. Norms and failure status reduce owned
contributions globally. Mathematical tangents solve `A dx = db - dA x`; adjoints
use the transpose solve and accumulate each owned CSR value contribution once.
True RHS blocks use block exchange and the vendor block solve, not one solve per
column. In MGMN the vendor descriptors carry global dimensions and local dense
leading dimensions.
All ranks must execute the same admitted transformed program and AD activity.
Materialized numerical-zero tangents/cotangents are distinct from
rank-asymmetric symbolic-zero activity, which can erase a JAX collective and is
refused by schedule admission. Algorithmic factorization AD and matrix batching
are not implied by multiple RHS support.

`result.diagnostics.external_memory` retains `CudssMemoryEvidence`: exact
post-analysis vendor estimates encoded as uint32 low/high byte words, so
float32 execution does not require narrowing 64-bit byte counts. The six
columns are permanent device, peak device, permanent host, peak host, hybrid
minimum device, and hybrid maximum host memory. Unknown entries stay unknown;
the query uses one analysis RHS column and is not a bound for changed RHS
counts. MG queries each calling device separately. The vendor does not specify
that host entries from those queries are additive, so no per-host sum is
inferred. `host_estimates()` is an explicit host observation boundary.
`resource_evidence(caller_device_bytes=...)` supplies a conservative uniform
device estimate with `memory_basis="provider_estimate"` and unknown host peak;
the caller must separately charge cache/overlap/retired factors and other
resident buffers. Provider estimates cannot satisfy a certified memory envelope.
Each record also identifies its process and the reserved group device count.
A rank-local table cannot claim remote device capacity: `resource_evidence`
refuses incomplete group evidence until the owner explicitly aggregates actual
all-rank observations.

Only the preserved local mode reports its existing partial positive/negative
inertia. MG/MGMN report unknown inertia rather than inheriting an unsupported
diagonal query. No mode claims reliable zero inertia or gains structured-IPM
admission from distributed execution.

`benchmarks.cudss_execution.cudss_execution_case` generates equal global matrix
and RHS inputs for local/device/hybrid/MG/MGMN phase comparisons. Compare only
matching input hashes, precision, RHS count, and tolerances. Analysis, numeric
binding, synchronized steady solves, refresh, and release are timed separately;
the independent dense host oracle is outside those phases. MGMN uses the
existing supplied lease, never a second distributed initializer.

These contracts do not certify a machine's CUDA peer integrity or MPI transport.
Qualification must exercise the selected device set, site ABI, actual data
copies, repeated invocations, failures, and derivatives.
See NVIDIA cuDSS 0.8
[advanced features](https://docs.nvidia.com/cuda/cudss/0.8.0/advanced_features.html),
[memory/data query definitions](https://docs.nvidia.com/cuda/cudss/0.8.0/types.html),
and [MG/distribution functions](https://docs.nvidia.com/cuda/cudss/0.8.0/functions.html).

### Iterative compiled execution

All iterative methods use fixed-capacity states with dynamic iteration counts
and breakdown status, so compiled shapes do not depend on convergence.
Diagnostic history and residual-check frequency are explicit policy costs.

An eager `solve` with a native Krylov or block-Krylov provider executes
everything after preparation (provider loops, residual and minimum-norm audits,
and the implicit-derivative rule) through one stable module-level compiled
entry. Prepared arrays, right-hand sides, and guesses are dynamic arguments, so
repeated solves, `refresh`/`bind_numeric` numeric updates with unchanged
operator identity and shapes, and repeated `jax.grad`/`jax.jvp` evaluations
reuse one compiled program instead of re-tracing the loops on every call.
Changing static structure (plan, operator or problem identity, policy, shapes,
RHS layout) compiles a new program for that structure.

`LinearSolveDiagnostics.matvec_count` and `adjoint_matvec_count` report the
provider algorithm's actual top-level forward and adjoint operator applications,
including its initialization and final checks. Direct methods report zero. The
separate provider-neutral residual verification performed after a solve is not
charged to these counters.

## Differentiation semantics

`DifferentiationPolicy` distinguishes four contracts:

| Mode | Meaning |
| --- | --- |
| `mathematical` | Differentiate the exact mathematical solution map with an implicit linear/root rule, independent of finite iteration history |
| `rhs-only` | Use the mathematical rule while stopping gradients through operator/problem coefficients |
| `algorithmic` | Differentiate the actually executed finite algorithm where the selected provider exposes that path |
| `none` | Stop gradients through the solve result |

Unsupported provider/mode combinations fail in planning. In particular, a
provider is never treated as algorithmically differentiable merely because its
forward pass is JIT-compatible. Transpose and adjoint rules use the declared
pairings and conjugation semantics.

`"algorithmic"` native `PCG`, `ProjectedPCG`, `GMRES`, and `FGMRES` run a
fixed-trip loop driver: the executed steps are the same gated steps as the
default early-exit route, placed inside static-length scans so reverse mode
differentiates the executed iteration, including across FGMRES restart
boundaries. Gram-Schmidt and Givens loops run the static restart length with
exact-zero masks beyond the active basis, so active work keeps the early-exit
floating-point order and iterates, iteration counts, and status agree with the
early-exit route. Each FGMRES restart cycle and each Arnoldi step are
`jax.checkpoint` units, and PCG uses square-root block checkpointing, so
reverse-mode storage is bounded by the cycle carries plus the step carries of
one restart cycle (or one PCG block). All other modes keep the
data-dependent early-exit loops. To run a fixed amount of work, set zero
tolerances and `TolerancePolicy(max_steps=k)`; only an exact breakdown ends
the iteration early.

The implicit rule supports one or many right-hand sides and operator-batched
dense solves. `rhs-only` stops every problem coefficient while retaining the
right-hand-side derivative. Minimum-norm differentiation uses the same
source-space pairing and active numerical-rank subspace as the forward solve.

Implicit tangent and adjoint systems follow the declared
`LinearDerivativeSolvePolicy`, whose `route` (`DerivativeSolveRoute`) selects
how they execute. The default `route="krylov"` runs the callable GMRES route:
its tolerances and bounded step capacity (`maximum_steps`, default the system
dimension) are checked against the true derivative residual. Its restart is at
least the declared `restart` of a `GMRES` or `FGMRES` primal (at most the step
capacity), is unrestarted under the step capacity for `BlockCG` and
`BlockGMRES`, and is 30 for every other method, so a system the primal solves
within its Krylov basis is not differentiated with a shorter, stalling restart.
In status mode an unsuccessful primal or
derivative solve leaves the primal result inspectable but produces NaN
derivatives; error mode raises. Matrix-free implicit actions use this checked
native callable Krylov route; tree factorizations retain their native direct
tangent and transpose solves.

Omitted derivative tolerances are represented by `None`: the relative tolerance
resolves to `max(1e-8, 10 * eps)` in the real derivative coordinate dtype, and
the absolute tolerance resolves to `1e-10`. Float64 and complex128 retain the
previous effective defaults; float32 and complex64 use a relative tolerance
of approximately `1.19e-6`, avoiding a sub-roundoff true-residual requirement.
Explicit values, including zero or tighter-than-roundoff requests, are honored
verbatim. These defaults apply consistently to Krylov, primal-factor, and
minimum-norm derivative routes and checked adjoint acceptance.
`result.provenance.derivative_relative_tolerance` and
`derivative_absolute_tolerance` expose the resolved requirements for the solve.
Default-constructed derivative policies now carry `None` rather than fixed
numbers, so their policy structure and linear plan identities intentionally
change; provenance also gains the two effective-tolerance fields.

An implicit right-hand side with one independent batch and one column projects
directly into the same native vector GMRES and restores its complete canonical
shape, including leading singleton batch axes. It does not allocate a full
zero embedding or introduce size-one batching. Multiple batches/columns retain
their existing routing; preconditioning, tolerances, effects, and independent
residual acceptance or failure poisoning are unchanged.

`route="primal-factors"` declares that the derivative solves reuse the primal
square direct factorization. The linearized residual of a linear system is the
operator itself, so tangent solves reuse the prepared factors and cotangent
solves reuse them for the algebraic transpose (`lu_solve(..., trans=1)` for
LU, the conjugated triangular factors for Cholesky). No refactorization or
Krylov iteration runs, which makes the derivative exact to roundoff for
indefinite operators such as coupled saddle systems, where a restarted Krylov
derivative solve can stall; mixed-precision LU applies its iterative
refinement to the tangent or transposed system. Each derivative column is still
accepted by its true residual against the declared relative and absolute
tolerances, with NaN in status mode and an error in error mode. Planning
refuses the route unless the selected method is `DenseLU` or `DenseCholesky`
on a `LinearSystem` without a declared `nullspace_policy`, and the policy
refuses `maximum_steps` (no iteration runs) and `require_nullspace` (the route
serves systems without a declared nullspace).

```python
policy = phx.linalg.LinearSolvePolicy(
    phx.linalg.DenseLU(),
    derivative_solve=phx.linalg.LinearDerivativeSolvePolicy(route="primal-factors"),
)
```

Prepared nonlinear linearizations use `prepare_linearization`, then
`JacobianLinearOperator`. The artifact stores one primal evaluation plus JVP and
VJP actions, so repeated products do not retrace an opaque callable. Sparse
Jacobian and Hessian plans use the same prepared-linearization contract.

Native transformation boundaries use short-lived named applications of their
existing dynamic callables. Debug/source labeling does not stringify the whole
stored-Jaxpr-bearing module. This avoids preparation-only work without adding a
primal tape, eagerly preparing a transpose for forward-only consumers, hiding
captured arrays as static data, or changing numerical/status/effect semantics.
The callback/compiler identity changes intentionally; historical executable
templates are not reused as current identities.

The native implicit-root shape probe also uses a transient named application of
its already closure-converted residual. It retains JAX's shape evaluation and
invalid-output refusal semantics; hoisted residual arrays still enter the primal
and derivative rules dynamically. Shape preparation does not execute residual
effects or format the complete converted Jaxpr.

`FunctionLinearOperator` reuses preparation when its forward and explicitly
supplied transpose actions are the same callable object and both spaces are
the same owner object. Distinct callables or distinct space owners retain
independent conversion and shape validation, including shape-polymorphic
actions. No equality-by-dimension or inferred self-adjointness is used; dynamic
captures and application effects remain visible.

## Matrix-free Krylov, block methods, and recycling

`phydrax.linalg.krylov` exposes reusable Arnoldi, Lanczos, Golub–Kahan, and block
Arnoldi decompositions. Artifacts retain projected operators, dynamic effective
dimension, orthogonality error, matvec counts, and breakdown status. Block
Arnoldi performs rank deflation instead of inserting invalid normalized
columns.

`BlockGMRES` and `BlockCG` are explicit true-block methods. A nonempty
`RHSLayout` becomes part of the solve plan and prepared identity; execution must
match it exactly. True-block methods form one shared block Krylov space, use
rank-revealing deflation for dependent residual columns, and report effective
block rank separately from operator/problem rank. Ordinary scalar methods
continue to use the distinct pseudo-block path for multiple right-hand sides.
Auto planning does not select a block method without an explicit RHS contract.

`prepare_recycling_subspace(A, basis)` remains the low-level coarse-correction
primitive. Solver-integrated recycling uses the pure functional
`solve_recycled` API: it returns an ordinary solve result together with a new
immutable `RecyclingState`. The state stores source vectors and their current
orthonormal images, capacities, plan/operator identities, numeric version, and
update count.

GCRO-DR solves first apply the retained coarse correction, project the residual
away from the retained image space, build an augmented Krylov space, and
extract a bounded harmonic-Ritz recycle space. `refresh_recycling` may reuse
source vectors across a coefficient-only refresh, but always recomputes their
images. Structure or plan changes reject the state. Extraction and rank
decisions are algorithmic state and are stopped from mathematical
differentiation.
`solve_recycled` accepts the same `LinearSolveControl` as an ordinary native Krylov
solve, so nonlinear forcing and aggregate iteration limits remain dynamic while the
recycling capacity stays structural.
Planning charges both the retained recycling state and the transient augmented
Arnoldi, search-basis, pseudoinverse, and harmonic-Ritz eigensolve storage before
preparation.

Saddle-point helpers assemble the block operator `[[A, B*], [B, -C]]`, its
`LinearSystem`, and the matrix-free dual Schur complement. The block space and
pairings are retained, and self-adjoint evidence is inferred only when the
primal and stabilization blocks certify it.

## Eigen, SVD, Schur, and invariant subspaces

### Self-adjoint eigenproblems

`phydrax.linalg.eigen` provides a sibling plan/prepare/refresh/result lifecycle
for standard and generalized self-adjoint eigenproblems. `LOBPCG` handles
blocked smallest or largest modes, including an SPD generalized metric and an
excluded `LinearSubspace`. `RestartedLanczos` supplies a thick-restart
matrix-free alternative. `DenseEigh` provides the bounded Phydrax-native full
dense route for standard and generalized Hermitian problems. Generalized
problems use a certified Cholesky reduction before the JAX Hermitian solve.
Standard problems in an explicitly Euclidean coordinate pairing use the operator
matrix directly: the identity metric needs no Cholesky factorization, triangular
reduction, or basis backsolve. Non-Euclidean standard and generalized problems
retain their pairing/metric reductions. Both routes compute the same original
residual, orthogonality, normalization, status, resource, and provenance evidence.
The complete smallest-algebraic route keeps `eigh`'s native ascending order
without a redundant sort. For a Euclidean prepared spectrum the density kernel
is the spectral operator itself, including the same attached Fréchet action;
other pairings retain the covariant density construction.

Every route retains per-mode residuals, convergence masks, pairing-aware
orthogonality error, effective count, operator/metric application counts,
status, cost, and provenance. Generalized eigenvectors are normalized in the
declared metric; preparation rejects an uncertified or numerically invalid
positive-definite metric.

Eigenvalue differentiation is deliberately narrower than dense `eigh`.
`EigenSolvePolicy(differentiation="none")` stops all outputs. Eigenvalue-only
mode requires a certified converged isolated simple mode and uses the standard
or generalized pairing-aware derivative while stopping eigenvectors. Repeated
or unresolved clusters reject individual gradients rather than returning
values. Algorithmic differentiation through locking, deflation, ordering, and
restart decisions is not exposed.

Closure-converted `FunctionLinearOperator` actions may capture differentiable
arrays. Filtered derivative boundaries preserve their callable and static
leaves, so singular-value, isolated-eigenvalue, projector, density-kernel, and
smooth spectral-function derivatives support these matrix-free problems under
JIT, JVP, and reverse mode. The same convergence, isolation, selection-gap, and
domain requirements still apply.

### Prepared self-adjoint spectra and differentiable spectral calculus

`prepare_self_adjoint_spectrum` materializes one bounded dense standard or
generalized self-adjoint problem, solves its complete spectrum once, and retains
the result for repeated subspace, projector, density-kernel, and smooth
spectral-function evaluations. `refresh_self_adjoint_spectrum` rebuilds only
the numerical spectrum while preserving the symbolic problem and plan
identities. Full-spectrum preparation rejects excluded constraints, partial
dense capacity, nonconvergence, nonfinite output, an invalid generalized
metric, or a retained-state budget violation; it never switches to an
iterative or broadened-eigenvector fallback.

For a generalized problem `A x = λ B x`, let `R` be the source-space Riesz map,
`G = R B`, and let the retained coordinate basis satisfy `Vᴴ G V = I`. The
prepared inverse basis is therefore `V⁻¹ = Vᴴ G`. For selected columns `Vₛ`,
the invariant projector and covariant density kernel are
`P = Vₛ Vₛᴴ G` and `D = Vₛ Vₛᴴ`, with `P = D G`. This distinction is observable
for non-Euclidean pairings and generalized metrics.

`self_adjoint_spectral_subspace` applies a `SpectralSelection` to that prepared
spectrum and returns fixed-shape selected/complement eigenvalues and bases,
`P`, `D`, the certified selected/complement gap, residual evidence, status, and
provenance. `expected_dimension` is required so JIT output shapes do not depend
on data. Repeated eigenvalues inside either block are valid; a cluster crossing
the selection boundary is rejected. `self_adjoint_spectral_projector_derivative`
computes the exact selected/complement cross-block Sylvester derivative of
`P` and `D`, including perturbations of the generalized metric. It does not
differentiate individual eigenvectors.

```python
problem = phx.linalg.eigen.Eigenproblem(operator)
prepared = phx.linalg.eigen.prepare_self_adjoint_spectrum(problem)
selection = phx.linalg.eigen.SpectralSelection.real_below(
    3.0,
    expected_dimension=1,
)
subspace = phx.linalg.eigen.self_adjoint_spectral_subspace(
    prepared,
    selection,
    policy=phx.linalg.eigen.SelfAdjointSpectralSubspacePolicy(
        differentiation="projector",
    ),
)
```

Smooth functions use the basis-invariant Loewner Fréchet rule. In the prepared
eigenbasis, off-diagonal entries use
`(f(λᵢ) - f(λⱼ)) / (λᵢ - λⱼ)`, while coincident values use the declared
`f′(λᵢ)`. Exact repeated eigenvalues are therefore regular for matrix
exponentials, logarithms, square roots, inverse square roots, fractional
powers, resolvents, polynomials, and finite-temperature Fermi–Dirac
occupations. Trainable polynomial coefficients, chemical potential, and
temperature contribute their ordinary parameter tangents in addition to the
operator perturbation. Logarithm, square-root, inverse-square-root, fractional
power, and resolvent domain failures are explicit statuses; eigenvalues are
never clipped to manufacture a value.

`self_adjoint_spectral_operator` returns the operator matrix, density kernel,
trace, function values, residual/domain diagnostics, status, and provenance.
Its policy chooses `"none"` or exact `"frechet"` differentiation. Raw
`eigensolve(..., differentiation="eigenvalues")` remains the isolated
eigenvalue-only API: individual eigenvectors are still stopped, and batched raw
eigenvalue differentiation is rejected rather than silently applying a
different contract.

Dense `DenseEigh` preparation, solve, diagnostics, prepared-spectrum
consumers, and exact spectral derivatives support arbitrary leading operator
batch axes. Every batch member has independent residuals, convergence flags,
selection counts, gaps, domain validity, and status; selected dimensions and
all array shapes remain static across the batch. Resource estimates multiply
retained storage, workspace, materialization, and action counts by the batch
cardinality. Iterative `LOBPCG` and `RestartedLanczos` routes continue to reject
operator batches during planning.

### Pairing-aware exact and randomized singular subspaces

`phydrax.linalg.svd` owns `SVDProblem`, `SVDSolvePolicy`, `plan_svd`,
`prepare_svd`, `refresh_svd`, and `svd`. These are unbatched native maps between
declared source and target Hilbert spaces; equal dimensions never identify those
spaces. `linalg.svd.DenseSVD` is distinct from the linear-solve `linalg.DenseSVD`.

| Method | Spectrum and pairing support | Preparation |
| --- | --- | --- |
| `DenseSVD()` (default) | Complete economy spectrum; largest or smallest selection; diagonal or bounded general SPD metrics | Compact vector scales for Euclidean/diagonal pairings; bounded Cholesky factors for general pairings |
| `RandomizedSVD(oversampling=8, power_iterations=2, probe_refresh="reuse")` | Leading approximation only; admitted Euclidean/diagonal and supported composite pairings | Source sketch, QR in both directions of each fixed power step, retained range `Q` and compressed `B=(C*Q)*`; no materialization or dense fallback |

For `m` target and `n` source coordinates, the fixed width is
`ell=min(count+oversampling,m,n)`. Requested and effective oversampling are
separate plan facts. A full-size compressed route remains the requested
randomized algorithm, not a fallback. Arbitrary non-diagonal randomized metrics
and `which="smallest"` are refused before work. Boolean and fractional capacities
are refused rather than coerced.

#### Keys, refresh, and stage resources

Randomized preparation/direct execution requires an explicit scalar typed
`jax.random.key`; legacy `uint32[2]` keys are refused. Planning draws nothing.
Dense preparation refuses an extraneous key, prepared execution refuses a
replacement key, and refresh preserves the root key and symbolic plan. `reuse`
addresses the construction sketch at version zero; `redraw` uses the current
numeric version. Both rebuild `Q/B` after coefficient changes. Independent audits
always use the current version and a distinct semantic `SampleAddress`.
Root key, numerical version, sketch version, and audit version remain numerical
provenance, not host-hashed callable identity. Version overflow is refused.

`plan.cost` reports original operator residency separately from added retained
storage, preparation/refresh workspace, and solve/output workspace. It reports
forward/adjoint column-equivalent work, fused block call counts, deterministic
residual-scan entries, and provider workspace exactness. An opaque provider's
unknown scratch estimate stays inexact. With `q` power iterations, construction
uses `(q+1)ell` forward and adjoint columns, shell auditing adds `audit_probes`
forward columns, and triplet diagnostics add `count` forward and adjoint columns.
Retained randomized state contains only `Q/B`, vector scales, keys/versions, and
small evidence; neither sketches/iterates nor square projectors are retained.
Requested randomized differentiation also reserves its fixed-pass reverse tape in
the stage workspace budgets; it is not retained fitted state. Diagnostic action
counts describe the admitted nominal route; a failed preparation skips work.

#### Approximation, leading ordering, and global rank

Triplet acceptance uses unchanged `SVDTolerancePolicy`: forward residuals are
scaled by an operator-norm bound times `||v||` plus `sigma||u||`, with the analogous
adjoint scale. Both metric-orthogonality errors remain visible. Accurate null
modes can succeed in primal mode without fabricated rank or derivative claims.

`SVDApproximationPolicy(audit_probes=8, failure_probability=1e-6,
numerical_allowance=64.0, require_leading=False)` owns independent range evidence.
The numerical allowance multiplies dimension-scaled machine roundoff and the
measured action/operator scale; it is reported separately, not hidden in the
triplet tolerance. The residual allowance and `spectrum_numerical_allowance` are
separate evidence; the latter expands compressed-spectrum intervals
conservatively. Resident dense data uses direct tiled Frobenius residual
accumulation of `(I-QQ*)C`, never cancellation of total/captured energies or a
duplicate full transformed matrix. A shell uses fresh unnormalized independent
Gaussian audit columns. For audit maximum `z`, count `s`, and version allowance
`delta_v`, the real bound is `sqrt(2/pi)*delta_v**(-1/s)*z`; the circular-complex
bound is `z/sqrt(-log1p(-delta_v**(1/s)))`, with numerical allowances included.
The lifetime schedule is `delta/((v+1)(v+2))` with conservative representable
roundoff; repeated execution of unchanged preparation is not another confidence
event. The independence assumption and unknown provider action error remain
explicit. Deterministic replay does not establish independence for an adversarial
operator chosen from its audit key.

`range_evidence` reports represented singular intervals, omitted-spectrum and
factor-residual bounds, certificate kind, allowance, confidence, and optional
known total energy. Shell total energy is `None`, not a fake zero/NaN fraction.
`leading_evidence` separately reports a strict selected/discarded gap lower bound
and certification. `require_leading=True` refuses an uncertified requested
leading cluster even if its triplets have tiny residuals. Numerical approximation
acceptance, strict leading certification, and derivative admission are distinct.
No universal small rank-`k` reconstruction-tail tolerance is imposed.
Smallest-mode dense selections are not leading-subspace certificates; a partial
smallest request cannot set `require_leading=True`. Their factor-residual bound
uses the largest actually discarded value, not the leading-selection tail.
Audit and original-triplet norms use scaled coordinates so small or large
representable real/complex amplitudes cannot turn omitted energy into false
zero-residual or exact-rank evidence.


`rank_evidence: SVDRankEvidence` replaces the obsolete native `numerical_rank`
scalar. It reports global lower/upper bounds, threshold intervals, coverage,
availability, and deterministic exact availability. The threshold remains
`absolute + relative*largest_value`. Partial bounds account for uncertainty in
both the largest value and unobserved modes; a positive compressed spectrum
never proves full global rank. Coincident probabilistic bounds remain
confidence-qualified. `require_exact_svd_rank(result_or_evidence)` consumes only
available deterministic complete equal bounds, independently of a policy
`RANK_DEFICIENT` or derivative refusal. It refuses unavailable/partial or merely
probabilistic evidence. Full-rank randomized planning requires full coverage and
an admitted deterministic route; numerical interval resolution is still checked.

Native factor energy describes `Q B_k`. `diagnostics.projection_energies` instead
measures `||C v_i||²` by original actions, as required by ML's actual right-basis
encoder/decoder. These need not equal compressed singular values squared.

#### First-order modes and compact actions

`differentiation` is one canonical selector:

| Mode | Fit outputs and response |
| --- | --- |
| `none` | All fit-derived numerical outputs stopped |
| `singular-values` | Positive individually isolated selected values differentiate; frames stopped |
| `projector` | Raw representatives/individual values stopped; compact invariant frame and covariance corrections differentiate across selected/discarded blocks; internal retained/discarded repetitions allowed |
| `basis` | Canonical selected triplets differentiate with positive isolation and measured unique right-pivot margins |

Exact dense responses include ambient null complements and moving source/target
metric terms without normal matrices or Hermitian dilation. The right-vector
pivot in caller coordinates determines a shared phase for both frames, preserving
`A V = U Sigma`. A full square ambient projector is identity, including zero
selected values. Tall/wide side-specific null complements remain explicit.

Randomized responses differentiate the fixed finite QR/power algorithm and its
compressed rectangular decomposition, not an exact-original-operator formula.
Provenance uses `DerivativeRoute.UNROLLED`; every QR needs a measured
full-column-rank/conditioning margin for differentiation. A deficient sketch may
still give a useful finite primal result; no redraw, jitter, clipping, or retry
silently repairs its derivative. First-order finite differences must reuse the
same key, address/version, and pass count. No higher-order guarantee is made.

`left_coordinates`/`right_coordinates` and their `SingularSubspaceResponse`
carriers are compact columns **in caller coordinates**. Each correction has
identically zero primal and carries the admitted invariant tangent.
`projector_action(frame, response, covector)` and
`covariance_action(frame, values, response, covector)` avoid full projectors.
The caller applies its metric Riesz map: a native source projection is
`projector_action(result.right_coordinates, result.right_response,
operator.source.riesz(probe))`, not an unweighted Euclidean dot for a weighted
space. Independent prediction-input/current-basis derivatives remain ordinary;
fit-through-basis-reparameterization is not certified.

#### Status and an explicit approximation example

`primal_status`, `derivative_status`, `derivative_valid`, and aggregate `status`
remain distinct. Status-mode failed numerical preparation skips unavailable
decompositions and keeps fixed-shaped NaN fit payloads with unavailable evidence
under eager/JIT execution. It never sanitizes failure into a successful zero
solution. `FailurePolicy("error")` attaches native JIT-safe errors to consumed
status/numerical roots. Wrong kinds, shapes, selectors, capabilities, missing keys,
and resource budgets always remain contract errors.

```python
import jax
import jax.numpy as jnp
import phydrax as phx

native = phx.linalg.svd
problem = native.SVDProblem(phx.linalg.DenseLinearOperator(jnp.eye(16)))
policy = native.SVDSolvePolicy(
    native.RandomizedSVD(oversampling=4, power_iterations=1),
    count=3,
    tolerance=native.SVDTolerancePolicy(residual=0.1, orthogonality=1e-5),
    approximation=native.SVDApproximationPolicy(require_leading=True),
    failure=phx.linalg.FailurePolicy("status"),
)
result = native.svd(problem, policy=policy, key=jax.random.key(7))
# An identity has no strict partial leading cluster: inspect refusal, do not
# infer a leading-subspace certificate from finite triplets.
assert not result.leading_evidence.certified
assert result.status == native.SVDSolveStatus.LEADING_UNCERTIFIED
```

The range algorithm is an independent native implementation of the mathematics
in [Halko, Martinsson, and Tropp](https://arxiv.org/abs/0909.4061) and the audit
theorem in [Halko, Martinsson, Shkolnisky, and Tygert](https://arxiv.org/abs/1007.5510),
not copied upstream implementation code.

### General dense Schur problems and spectral projectors

`SchurEigenproblem` handles a general real or complex dense endomorphism. Its
host-side preparation computes an ordered complex Schur form with explicit
unitarity, residual, finite-value, separation, resource, refresh, and backend
evidence. `schur_spectral_observables` derives determinant, trace, spectral
radius/abscissa, numerical abscissa, nonnormality, and continuous/discrete-time
stability without pretending a nonnormal matrix has an orthogonal eigenbasis.

`SpectralSelection` defines a protected half-plane or disk cluster.
`prepare_spectral_subspace` constructs its right basis, left dual basis, Riesz
projector, orthogonal projector, exact-or-bounded Sylvester separation, and
projector-condition evidence. A Riesz projector for a nonnormal operator is not
generally orthogonal. `spectral_projector_derivative` solves the differentiated
Sylvester equations and returns commutator and projector-tangent residuals.
Refresh preserves the selected dimension and rejects eigenvalue crossings.

### Restarted Arnoldi: Krylov–Schur, sparse-factor shift-invert, right pairs

`general_eigensolve` with `RestartedArnoldi` is the one owner of matrix-free
nonsymmetric eigenvalue estimates. `RestartedArnoldi(restart=...)` selects the
restart strategy (`ArnoldiRestart`): `"block-ritz"` (default) runs block Arnoldi
with one block per requested mode and resolves semisimple repeated eigenvalues up
to the block size; `"krylov-schur"` runs single-vector Arnoldi with Stewart's
Krylov–Schur thick restart, keeping `count + (subspace - count) // 2` vectors of
the retained Ritz eigenvector span (invariant under the projected matrix, so the
restarted Krylov decomposition stays exact) and spending at most `max_steps`
transformed actions.

`transform_solve` is either the device-bound GMRES `LinearSolvePolicy` or a
`SparseFactorizationPolicy`. The sparse-factor route assembles `A - sigma B` once,
plans its symbolic factorization in `plan_general_eigensolve`, factors it in
`prepare_general_eigensolve`, and refreshes the values on the same pattern in
`refresh_general_eigensolve`; each shift-invert action is one pair of sparse
triangular solves. It requires canonical sparse pencil operators and
`vectors="right"`, and it is bounded by its own fill/work limits instead of the
dense `max_dimension` cap. `GeneralEigenSolvePolicy(vectors="right")`
(`GeneralEigenVectors`) skips the adjoint iteration: no transpose capability or
biorthogonality is required, the left-vector diagnostics are NaN, and
`capabilities.returns_left_eigenvectors` is false.

Every result carries residual evidence on the original pencil:
`diagnostics.backward_errors[i] = ‖A x - λ B x‖ / ‖x‖` makes `λ` an exact eigenvalue
of `(A + E, B)` with `‖E‖₂` equal to it. `diagnostics.enclosure`
(`GeneralEigenEnclosure`) is `"bauer-fike"` only for a standard problem whose
operator is certified self-adjoint in Euclidean coordinates, where the same number
is a forward radius containing an eigenvalue of `A`; otherwise it is `"estimate"`.
`diagnostics.norm_upper_bound = sqrt(‖A‖₁ ‖A‖∞) >= ‖A‖₂` comes from sparse storage
(NaN for matrix-free operators) and `diagnostics.factorization_status` reports the
sparse-factor transform (`SparseFactorizationStatus`).

```python
policy = la.eigen.GeneralEigenSolvePolicy(
    la.eigen.RestartedArnoldi(restart="krylov-schur"),
    transform=la.eigen.ShiftInvertTransform(0.0),
    selection=la.eigen.GeneralEigenSelection.closest(0.0, 16),
    transform_solve=la.SparseFactorizationPolicy("lu", ordering="approximate-minimum-degree"),
    vectors="right",
    failure=la.FailurePolicy("status"),
)
result = la.eigen.general_eigensolve(la.eigen.GeneralEigenproblem(A_sparse), policy=policy)
unstable = result.diagnostics.converged_mask & (result.eigenvalues.real <= 0)
```

### Cross-resolution spectra, resolvents, and operator polynomials

`compare_general_eigen_resolutions` matches homogeneous `(alpha, beta)` pairs
with scale-invariant chordal distance and one-to-one assignment. Finite,
infinite, and indeterminate modes remain distinct. Residuals, local separation,
conditioning, convergence, and repeated clusters contribute independent
evidence; ordinal position alone never certifies a mode.

`ResolventScanProblem` prepares one pairing-canonical dense Schur form and
computes the smallest singular value of `A - z I` at every declared shift.
Singular shifts return an explicit mask and infinite resolvent norm. The initial
contract is a standard dense endomorphism with Euclidean or positive diagonal
pairing; generalized-pencil pseudospectra remain unsupported because their
perturbation model is not unique.

`PolynomialEigenproblem` represents `A0 + lambda*A1 + ... + lambda**d*Ad`.
The prepared lifecycle builds a first Frobenius companion pencil from canonical
block operators and routes it through the general homogeneous eigensolver.
Physical right vectors are selected from the largest homogeneous companion block,
so an infinite mode cannot collapse to the zero first block. Diagnostics record
the selected block and its pre-normalization norm. Results verify the original
homogeneous polynomial residual, including infinite modes; a small residual is
never inferred from the companion-pencil residual.

## Reusable projections, shifted systems, and rational actions

`prepare_krylov_projection(A, v, policy)` binds one fixed-capacity Arnoldi or
Lanczos basis to the complete numerical operator and starting-vector
fingerprints. Matrix-function calls can consume that projection repeatedly
without applying `A` again. `refresh_krylov_projection` rebuilds only the
numerical basis while preserving the symbolic plan and capacity.

`ShiftedLinearSystemFamily` represents all systems `(z_j I - A) x_j = b`.
Its optional `SpectralInterval` binds real spectral evidence to `A`.
`ShiftedSolvePolicy.method` selects Arnoldi or Lanczos; the separate
`execution` field selects the storage/execution regime:

- `retained`, the default, prepares a reusable full Krylov projection and
  evaluates new shifts without further operator actions. It retains complex
  shifts, projected rank/conditioning evidence, refresh, and derivatives with
  respect to runtime shift values.
- `streaming` runs one three-term multi-shift Lanczos recurrence without
  retaining the basis. It requires certified self-adjoint structure,
  `orthogonalization="three-term"`, and `differentiation="none"`. A matching
  spectral interval with lower endpoint `ell` admits finite real-valued shifts
  `z_j < ell`; certified positive-semidefinite structure supplies the fallback
  `ell = 0`. Complex coordinates and right-hand sides remain valid, but every
  shift must have exactly zero imaginary part.

Streaming uses `z_ref = max(z_j)`, solves the positive-definite families
`(A - z_j I) y_j = b` through one reference recurrence, and returns
`x_j = -y_j`. It directly recomputes every original-system residual before
assigning success. Recurrence residuals remain estimates. The direct residual
and stability gap `ell - z_j` provide the conditional forward-error bound
`||x_j - x_j*|| <= ||r_j|| / (ell - z_j)`. Result evidence distinguishes an
available bound from one backed by construction or verified evidence.

```python
interval = phx.linalg.SpectralInterval(
    operator,
    0.5,
    4.0,
    evidence="verified",
)
family = phx.linalg.ShiftedLinearSystemFamily(
    operator,
    jnp.array([0.0, -1.0, -3.0]),
    spectral_interval=interval,
)
policy = phx.linalg.ShiftedSolvePolicy(
    "lanczos",
    execution="streaming",
    differentiation="none",
    orthogonalization="three-term",
    max_dimension=32,
)
shifted = phx.linalg.solve_shifted(family, right_hand_side, policy=policy)
```

Streaming preparation binds the stopped right-hand side but performs no
operator actions. Execution costs at most one operator action per Lanczos step
plus one direct certification action per shift. It has no generic warm-start,
preconditioner, Arnoldi, nonreal-shift, or recurrence-differentiation route;
unsupported explicit requests fail instead of falling back.

`PartialFractionRationalFunction` uses the same pole-minus-operator convention.
`rational_function_action(..., spectral_interval=interval)` propagates
per-shift bounds and the conservative solve-induced action bound
`sum_j |residue_j| * ||r_j|| / (ell - z_j)`. The existing
`residual_indicator` remains a distinct residual-weighted indicator. Polynomial
actions and measured rational-approximation error are reported separately and
are not relabeled as part of the solve certificate. Plans account separately
for preparation, recurrence, direct certification, retained storage, and
transient workspace; refresh rejects changed pole count, polynomial degree,
spaces, operator structure, or spectral-evidence structure.

## Adaptive stochastic spectral estimation

`adaptive_stochastic_trace` and `adaptive_stochastic_log_determinant` execute
fixed-capacity probe batches under `jax.jit` while stopping dynamically at
batch boundaries. Their result distinguishes statistical uncertainty from
Lanczos projection error and reports the combined error, tolerance, active
probe count, per-probe status, iterations, and exact forward/adjoint matvec
counts. The policy fixes minimum and maximum probes, batch size, projection
dimension, confidence level, and absolute/relative stopping tolerances.
Self-adjoint evidence is mandatory; log determinants additionally require
positive-definite evidence.

Unbatched adaptive SLQ generates only the current probe batch. Each probe is
addressed by `jax.random.fold_in(key, absolute_probe_index)`, so changing the
batch size does not change its sample (historical keyed samples intentionally
change). Workspace evidence charges the batch's probe/Krylov/action storage
plus retained scalar samples and diagnostics, not a maximum-capacity probe bank.

## Linear matrix equations

`MatrixEquationTerm` represents `c A X B`; `MatrixEquationProblem` sums such
terms in row-major coordinates. Convenience constructors cover Sylvester and
continuous/discrete Lyapunov equations. Planning lowers the matrix equation to
an ordinary Phydrax linear problem, so provider selection, resources,
factorization reuse, status, provenance, JIT execution, and differentiation all
follow the shared runtime:

```python
A = jnp.array([[-1.0, 0.2], [0.0, -2.0]])
Q = jnp.eye(2)
problem = phx.linalg.continuous_lyapunov_equation(A, Q)
prepared = phx.linalg.prepare_matrix_equation(problem)
result = phx.linalg.solve_matrix_equation(prepared)
```

Residuals are evaluated against the original matrix equation. A declared
self-adjoint solution is checked explicitly and receives a separate structure
status rather than being symmetrized after the fact.

### Factored continuous Lyapunov equations

For a large equation `A X + X A* = -B B*`, the factored path accepts `B` directly
and returns `X` as a fixed-capacity `Z Z*` factor:

```python
factored_space = phx.linalg.ArraySpace((4,), dtype=jnp.float64)
stable_diagonal = jnp.asarray([-1.0, -2.0, -4.0, -8.0])
operator = phx.linalg.FunctionLinearOperator(
    lambda value: stable_diagonal * value,
    source=factored_space,
    target=factored_space,
    properties=phx.linalg.OperatorProperties(
        self_adjoint=True,
        evidence={"self_adjoint": "construction"},
    ),
    operator_id="stable-generator",
)
problem = phx.linalg.factored_continuous_lyapunov_equation(
    operator,
    jnp.ones((4, 1)),
    problem_id="factored-gramian",
)
policy = phx.linalg.FactoredMatrixEquationPolicy(
    (-1.0, -2.0, -4.0, -8.0),
    shifted=phx.linalg.ShiftedSolvePolicy("lanczos", max_dimension=4),
    maximum_rank=4,
)
prepared = phx.linalg.prepare_factored_matrix_equation(problem, policy)
result = phx.linalg.solve_factored_matrix_equation(prepared)
assert bool(result.successful)
```

The low-rank ADI lifecycle never forms `B B*`, materializes the operator, or
constructs dense `X`. It delegates each shift to the reusable shifted-Krylov
contract, compresses the accumulated factor, and reports effective/raw rank,
truncation loss, per-shift status/residual/iterations, factor storage, avoided
explicit-solution storage, and an original-equation Frobenius residual computed on
the QR-reduced low-rank residual core, so it reaches working precision rather than
the square-root-of-epsilon floor of a squared Gram trace. Numeric refresh preserves
the symbolic shifted plan.

This route currently supports only unbatched Euclidean vector spaces and continuous
Lyapunov structure with explicit open-left-half-plane shifts. Real-coordinate
operators require real shifts. Generalized, Sylvester, discrete, dense-forcing, and
general `U V*` equation solves are rejected without a dense fallback; the general
`FactoredMatrixSolution` type is a representation contract, not a claim that those
solvers exist.

## Low-rank updates, equilibration, and structure compilation

`BasePlusLowRankLinearOperator` represents `B + U C V*` for any reusable base
operator. Its dedicated plan/prepare/refresh/solve lifecycle factors the base
once and then applies the Woodbury correction with explicit base
nonsingularity, correction conditioning, rank, storage, workspace, residual,
and provenance policies. It does not densify the base as an implicit fallback.

`PreparedLowRankSequence` extends that owner to a fixed-capacity stream of exact
algebraic updates `A + L Rᵀ`. Complex bilinear updates are lowered through the
adjoint-form operator without changing their transpose semantics. Determinant
proposals return signed-log ratios, compact and aggregate conditioning, native
solve evidence, an accept-ready prepared state, and an explicit rebase signal.
Indexed row, column, and joint skew row/column updates retain indices until the
provider boundary rather than storing one-hot factors. Repeated inverse actions
remain prepared solves; the sequence never materializes a matrix inverse.

`propose_pfaffian_update` evaluates the rank-two skew compact Pfaffian through
the native Pfaffian factorization and certifies that its square agrees with the
same proposal's determinant ratio. Capacity or conditioning failure is reported
and requires a caller-owned full rebase; it is never silently treated as a
successful local update.

The portable Pfaffian lifecycle uses a pivoted skew factorization with explicit
shape/resource admission, require-or-project skew policy, signed-log output,
singularity and derivative evidence, arbitrary leading batches, and reusable
numeric refresh. Require-mode validation applies the larger of the declared
tolerance and a dimension-scaled machine-roundoff floor while retaining the raw
antisymmetry residual; it does not alter the matrix. Independent
determinant-identity certification is opt-in because it requires another
factorization; ordinary-value overflow does not invalidate a finite signed-log
result.

Regular-matrix value/sign/log JVPs reuse the prepared solve. At singular
matrices, sign/log derivatives remain undefined; division-free value
derivatives, including nested second derivatives, are supported through
dimension four and reported by `value_derivative_valid`. Larger singular
matrices return invalid derivative evidence rather than an unbounded minor
expansion.


`EquilibrationPolicy` (`EquilibrationMode`) provides `"none"`, `"explicit"`
two-sided scaling, `"ruiz"`, `"symmetric-ruiz"`, and `"symmetric-jacobi"`
scaling. Sparse operators execute `"ruiz"` and `"symmetric-ruiz"` directly in
`O(nnz)` without dense materialization and scale sparse coefficients in place
while sharing sparsity plans. `"symmetric-jacobi"` extracts the exact diagonal
via `assemble_diagonal` without dense materialization, forms
`D = diag(clip(|diag(A)|^(-1/2), minimum_scale, maximum_scale))` (with unit
scale on zero diagonal entries), and preserves congruence on real compatible
spaces with diagonal pairings. `diagnose_condition=False` (the default) avoids
dense condition-number evaluation during equilibration. Composing
`EquilibrationPolicy` with `IterativeRefinement` executes equilibrated child
solves, certifies residuals in the original coordinates, and records
`RefinementDiagnostics` (initial residual, backward error, accepted/rejected
sweeps, active tier, escalations, contraction ratios, equilibration spread,
condition estimates, and recursive `PrecisionEvidenceEnvelope`).

`compile_linear_structure` is an explicit host-side optimizer for materializable
endomorphisms. In declared candidate order it can recognize exact diagonal,
permutation, tridiagonal, triangular, banded, DCT-diagonal, or FFT-diagonal
structure, otherwise applying the configured dense/error fallback. Approximate
projection requires explicit consent and nonzero tolerances. The result records
the projected error, route, exactness, operator identity, and numeric version;
`refresh_linear_structure` preserves the selected variant or rejects structural
drift.

## Spectral analytics and matrix functions

The spectral API provides:

- numerical range, operator norm, spectral-radius, condition-number, and
  self-adjoint spectral-bound estimates;
- fixed-count and adaptive stochastic trace/log-determinant estimates, plus
  diagonal and inverse-diagonal estimates;
- `exp`, `phi1`, `phi2`, trigonometric, logarithm, square root, inverse square
  root, fractional power, and resolvent actions;
- explicit spectral representations and reusable Krylov projections.

`MatrixFunctionResult` exposes `.value`, a portable `.status`, nested
`.diagnostics`, and typed `.provenance`. Diagnostics distinguish an error
indicator from an available or certified bound and retain convergence,
derivative validity, Krylov breakdown, effective dimension, Taylor
degree/scaling, setup/action/transpose work, and retained/workspace bytes.
`.successful` is true only for `MatrixFunctionStatus.SUCCESS`.

`stochastic_trace(..., execution="batched", batch_size=4)` bounds simultaneous
Lanczos work. The closed `StochasticProbeExecution` selector also admits
`"parallel"` for a fully vectorized probe route; the result's method records
the chosen route. `stochastic_log_determinant` exposes the same controls.
`estimate_inverse_diagonal(..., batch_size=4)` prepares the solve once and
solves probe columns in bounded native multi-RHS chunks; its returned
`samples` intentionally occupies O(probes × dimension) storage. Solve failures
remain visible per probe and are excluded from successful statistics.
All stochastic trace, log-determinant, diagonal, inverse-diagonal, and adaptive
probes now share absolute-index `fold_in` addressing. Historical keyed samples
intentionally change; replay and probe values are independent of the execution
batch size and requested probe capacity. Fixed trace and inverse-diagonal routes
generate only the current probe batch rather than retaining a probe bank.

Batched `matrix_function_action` defaults to actions: certified self-adjoint
Euclidean operators project RHS blocks into the eigenspace; non-Euclidean
self-adjoint operators use pairing-aware Lanczos actions. Non-self-adjoint
operators use bounded Arnoldi actions with their convergence evidence, and resolvents
solve the shifted system directly against the RHS block rather than an identity.
`MatrixFunctionPolicy("dense", max_workspace_bytes=...)` explicitly requests
the dense exact matrix-function route. It refuses before execution when the
conservative function-workspace estimate exceeds the byte budget (64 MiB by
default). Batched `auto` therefore intentionally changes numerical method and
provenance; it no longer implicitly constructs a dense exact function matrix.
The eigenspace action has a divided-difference first-order JVP, including the
confluent limit at repeated eigenvalues, without reconstructing a dense function
matrix. Resolvent RHS-action workspace is O(n × RHS count); the native dense
factorization still owns O(n²) factor storage, reported separately in benchmarks.

`TaylorExponentialPolicy` selects the explicit scaled full-degree Taylor route
for `matrix_exponential_action`. It is not selected by
`MatrixFunctionPolicy("auto")`. Dense, diagonal, identity, and sparse-coordinate
operators use native coordinate one-norm bounds without materialization.
Opaque matrix-free operators use caller-keyed, fixed-capacity block one-norm and
power-norm estimates and report that the error evidence is not certified.
Pass a scalar typed key from `jax.random.key`; legacy `uint32[2]` arrays are refused.
Generated theta values are downward-rounded roots of a finite 1224-term
backward-error majorant; they do not certify the unbounded series tail.

`prepare_taylor_exponential_action` binds an operator-only plan, so one
preparation applies to different right-hand sides and scalar scales.
`refresh_taylor_exponential_action` recomputes numerical norm and trace evidence
for changed coefficients with the same declared operator and vector-space
identity. The initial route supports float32, float64, complex64, and complex128
coordinates. It rejects batched operators, half precision, unbounded time
arrays, and mathematical differentiation without a Fréchet rule.

`matrix_exponential_phi_combination_action` evaluates one matrix-free augmented
exponential for `exp(hA)v0 + sum_k h^k phi_k(hA)vk`, through order three. The
augmentation scales the physical operator, coefficient coupling, and nilpotent
chain together, so zero scale returns `v0` exactly. Affine, activation, and
semilinear exponential updates use this route instead of independent
exponential and phi projections.

Spectral representations and reusable Krylov projections remain bound to
numerical operator content, not only an `operator_id`. Explicit dense operator
batches accept shared or exactly batched actions; stochastic samples use
probe-first layout. No leading axis is guessed to be an action/RHS or time
axis.

```python
operator = phx.linalg.DenseLinearOperator(matrix, operator_id="generator")
policy = phx.linalg.TaylorExponentialPolicy(error_tolerance=1e-9)
prepared = phx.linalg.prepare_taylor_exponential_action(operator, policy)

first = phx.linalg.matrix_exponential_action(prepared, state, 0.1)
second = phx.linalg.matrix_exponential_action(prepared, another_state, 0.2)
affine = phx.linalg.matrix_exponential_phi_combination_action(
    operator,
    (state, forcing),
    0.1,
)
```

### Lanczos resolvent forms

`lanczos_resolvent_form` evaluates the scalar quadratic form
`<v, (z I - A)^-1 v>` over a scalar or rank-one shift family from one
`PreparedKrylovProjection`. It requires a certified self-adjoint operator and a
Lanczos projection. Unlike `matrix_function_action`, it does not lift a full
source-space vector for every shift.

For Lanczos diagonal coefficients `alpha_k`, couplings `beta_k`, and starting
norm `||v||`, evaluation uses the backward Jacobi fraction
`||v||^2 / (z - alpha_0 - beta_1^2 / (z - alpha_1 - ...))`. The fixed-capacity
loop carries only one array with the shifts shape; it does not materialize one
dense projected matrix per frequency.

```python
operator = phx.linalg.DenseLinearOperator(
    jnp.asarray([[2.0, 0.4], [0.4, 1.0]]),
    properties=phx.linalg.OperatorProperties(
        self_adjoint=True,
        evidence={"self_adjoint": "construction"},
    ),
)
initial = jnp.asarray([1.0, -0.25])
projection = phx.linalg.prepare_krylov_projection(
    operator,
    initial,
    phx.linalg.KrylovProjectionPolicy("lanczos", max_dimension=2),
)
omega = jnp.linspace(-1.0, 4.0, 256)
eta = 0.05
green = phx.linalg.lanczos_resolvent_form(projection, omega + 1j * eta)
spectral_density = -jnp.imag(green.value) / jnp.pi
```

The convention is always `shift-minus-operator`. For an upper-half-plane shift
and an exact self-adjoint projection, the imaginary part of the resolvent form
is non-positive. `LanczosResolventStatus.SUCCESS` requires happy Lanczos
breakdown or the complete source dimension. A finite unresolved projection
returns `TRUNCATED`; it remains usable but is never reported as converged.
`SINGULAR`, `NONFINITE`, and `KRYLOV_FAILURE` remain lane-local.

With no terminal value, the unresolved chain is closed by the finite zero tail.
An explicit `terminal_resolvent` instead applies the Schur-complement closure
`g_(m-1) = 1 / (z - alpha_(m-1) - beta_m^2 g_m)`. It must be scalar or have
exactly the shifts shape. Supplying a terminal model does not certify that model
against the original operator, so an otherwise unresolved projection remains
`TRUNCATED`.

For the zero-tail path, diagnostics report `|G_m - G_(m-1)|` and its relative
counterpart. These are truncation indicators, not rigorous error bounds. They
are unavailable for explicit terminal models because the same tail is not a
consistent closure one level earlier.

Prepared projections stop gradients through their bound operator and basis.
The fixed backward recurrence remains differentiable with respect to shifts and
explicit terminal values. Use a fresh matrix-function action or an implicit
linear solve when derivatives with respect to operator parameters are required.
See [NIST DLMF section 3.10](https://dlmf.nist.gov/3.10) for numerical
continued-fraction background and
[Pinna, Lunt, and von Keyserlingk (2025)](https://journals.aps.org/prb/pdf/10.1103/lsl4-4lb4)
for Lanczos Green-function truncation and tail analysis.

### Matrix-valued continued fractions

`matrix_continued_fraction` evaluates the leading resolvent block of a finite
block-tridiagonal chain. For diagonal blocks `D_k`, upper couplings `U_k`, and
lower couplings `L_k`, it applies the ordered backward Schur-complement
recurrence
`G_k = (z I - D_k - U_k G_(k+1) L_k)^-1`. Matrix multiplication order is part
of the contract: the blocks need not commute.

`diagonal_blocks` has shape `(block_count, block_size, block_size)`;
`upper_couplings` and explicit `lower_couplings` have shape
`(block_count - 1, block_size, block_size)`. Omitting `lower_couplings` selects
the Hermitian block-Jacobi convention `L_k = U_k^H`. Coefficient batching is not
guessed. A scalar shift returns one `(block_size, block_size)` matrix, while a
rank-one shift family returns `(num_shifts, block_size, block_size)`.

```python
diagonal_blocks = jnp.asarray(
    [
        [[1.0, 0.2], [0.2, 1.5]],
        [[2.0, -0.1], [-0.1, 2.5]],
    ]
)
upper_couplings = jnp.asarray([[[0.3, 0.1], [-0.2, 0.25]]])
shifts = jnp.linspace(-1.0, 4.0, 256) + 0.05j

surface_green = phx.linalg.matrix_continued_fraction(
    diagonal_blocks,
    upper_couplings,
    shifts,
)
spectral_blocks = -(
    surface_green.value
    - jnp.conj(jnp.swapaxes(surface_green.value, -1, -2))
) / (2.0j * jnp.pi)
```

The default deepest correction is zero, which exactly represents the supplied
finite block chain. `terminal_self_energy` replaces that correction directly:
`G_(m-1) = (z I - D_(m-1) - Sigma_tail)^-1`. It must be one shared block or
have the exact shift-family block shape. Callers with a tail Green function
construct `Sigma_tail = U_tail G_tail L_tail` explicitly; this prevents hidden
noncommutative ordering.

`MatrixContinuedFractionStatus` distinguishes successful evaluation, singular
active Schur complements, and nonfinite input/arithmetic per shift. Diagnostics
report the first failing block level and the maximum scale-normalized inverse
residual across the backward sweep. Near-singular but finite blocks are not
clipped. The recurrence differentiates with respect to shifts, blocks,
couplings, and terminal self-energies away from singularities. The
adjoint-coupling shorthand contains conjugation; use explicit independent lower
couplings when a holomorphic coefficient parameterization is required.

This operation consumes block-Jacobi coefficients directly and makes no claim
that the existing block-Arnoldi decomposition is block tridiagonal. A future
rank-deflation-aware block-Lanczos artifact can produce the same coefficient
contract without changing the evaluator. See
[Damanik, Pushnitski, and Simon (2008)](https://web.ma.utexas.edu/mp_arc/c/07/07-278.pdf)
for block Jacobi matrices and matrix-valued resolvents.

### Batched factor artifacts and numerical inertia

`factorize` accepts static leading dense batches and returns one immutable
`PreparedFactorization`, never a Python list of factors. Rank, singular values,
determinants, pseudodeterminants, status, and fixed-capacity nullspaces retain
the batch axes. `solve`, `solve_transpose`, and `solve_adjoint` accept
`rhs_layout` so trailing independent actions remain distinct from operator
batches. Native sparse LU/Cholesky similarly accepts one canonical shared CSR
pattern with `batch_shape + (nnz,)` values and retains per-member diagnostics.
Refresh rejects changed spaces, patterns, index width, or batch shape.

`factorization_inertia(prepared, InertiaPolicy(...))` reports
`InertiaEvidence`. The bounded-dense source verifies Hermiticity and encloses
every eigenvalue using reconstruction and orthogonality defects. Certification
is for the declared numerical zero threshold only, not exact symbolic nullity.
cuDSS remains truthful partial evidence: its positive and negative
counts do not make its unavailable zero count reliable.

### FP8 and microscaling

The canonical precision plane includes scalar FP8 plus
`MicroscalingFormat` payloads for MXFP8, MXFP6, and MXFP4.
`quantize_mx`/`dequantize_mx` use deterministic RNE, E8M0 block scales,
fixed zero padding, packed payloads, and explicit error-or-saturation overflow
policy. Accumulation, residual, and certification roles reject FP8/MX.
`contract_block_scaled` is the portable correctness path: it dequantizes to
float32 or wider and contracts through `phydrax.ein.contract`; fused execution
fails closed unless a concrete provider contract is added.

`prepare_precision_rewrite` inspects a finite public-JAX primitive set and binds
input/output avals, equation fingerprints, rules, and public device identity.
Effectful or unknown equations fail unless recorded pass-through is explicitly
requested. Dot/convolution precision and bounded reduction accumulation are
executed under the prepared rule. `prepare_precision_selection` evaluates only
the caller's finite ordered candidates and records compilation/numerical
rejections and workload-local latency. Its claim is never universal hardware
optimality or scientific-accuracy selection across other shapes or devices.

## Sparse interoperability

`phydrax.sparse.SparseLinearMap` implements the canonical sparse linear-operator
contract. COO-like relations are canonicalized to coalesced CSR storage for
providers. Provider preparation validates finite coefficients, pointer
monotonicity, bounds, ordering, and duplicate freedom, including under JAX
tracing. Invalid storage never reaches a factorization.
Sparse operators count their coalesced canonical entries once from the concrete
host relation at construction and keep that count as static structure, so
planning and resource estimation never read topology from device data and work
unchanged when a host-prepared operator is passed through `jax.jit`. An
operator built from a traced relation needs an explicit `operator_id`, and
cost estimation and canonical storage refuse it with a `ValueError` unless it
carries a storage plan prepared from concrete topology.
`plan_sparse_assembly` recognizes sparse leaves and exact algebraic recipes for
supported identity, diagonal, permutation, banded, local-block, scaled,
two-sided-scaled (`"two-sided-scale"` for `TwoSidedScaledLinearOperator`,
preserving the child sparsity pattern while scaling each entry by
`left_scale[row] * value * right_scale[col]`), summed,
composed, transpose, and adjoint operators. `SparseAssemblyPolicy` independently
bounds nonzeros, resident bytes, contribution count, symbolic workspace, and
any explicit fallback. `prepare_sparse_assembly` evaluates one immutable CSR
operator while retaining its symbolic recipe; `refresh_sparse_assembly`
accepts only the same operator identity, spaces, and structural pattern, then
updates coefficients without rebuilding routes.

`ConstraintMap` extends this sparse-assembly substrate to affine subspace and
multipoint constraints `u = P z + g`. `ConstraintMap.reduce_sparse_operator(
operator, policy=...)` assembles the reduced sparse operator `P^T A P` without
densifying `A` or `P`: pure coordinate-selection prolongations (strong
Dirichlet elimination) take an `O(nnz)` renumbering fast path, while general
structurally sparse prolongations (hanging nodes, periodic couplings, and
linear multipoint constraints) form `P^T A P` through exact symbolic sparse
Galerkin products, preserving symmetry and positive semidefiniteness (and
certifying positive definiteness when `P` has certified full column rank or
independent unit-row pivots). For repeated numeric solves on fixed constraint
topology, `ConstraintMap.plan_sparse_reduction`,
`ConstraintMap.prepare_sparse_reduction`, and
`ConstraintMap.refresh_sparse_reduction` manage a reusable
`PreparedConstraintReduction` whose numeric refresh updates reduced entries in
`O(nnz)` work and increments `numeric_version` without repeating symbolic
analysis.


`compile_sparse_jacobian` and `compile_sparse_hessian` return reusable derivative
plans. A supplied structural pattern uses native coloring; omitting it invokes
native global JAXPR dependency tracing and coloring once during preparation.
Repeated coefficient evaluation and operator application remain native JAX.
The evaluated sparse operators enter the same exact-system, least-squares,
preconditioner, planning, and diagnostics APIs as every other operator.

See [Sparse derivatives](sparse_derivatives.md) for compiler-specific workflows.

## Reproducible benchmark harnesses

`tools/linalg_benchmarks.py` measures the core solve, preconditioner, sparse
derivative, sparse assembly, and structured-direct paths:

```console
python tools/linalg_benchmarks.py \
  --dense-size 256 \
  --right-hand-sides 8 \
  --iterative-size 4096 \
  --repeats 20 \
  --seed 0
```

`tools/linalg_advanced_benchmarks.py` measures the reusable Krylov,
scalar and matrix-valued continued fractions, shared shifted/rational,
matrix-equation,
spectral-projector derivative, arbitrary-base low-rank,
equilibration/refinement, and adaptive stochastic paths:

```console
python tools/linalg_advanced_benchmarks.py \
  --size 64 \
  --shift-count 12 \
  --frequency-count 2048 \
  --repeats 20 \
  --seed 0
```

Both commands emit one JSON document. `configuration` and `environment` record
dimensions, repeat count, seed, Python/JAX versions, backend, and device.
Preparation is timed separately from warmed execution. Every timed device
result is synchronized before the clock stops. Each advanced record includes a
dense, exact, finite-difference, or invariant reference as applicable, status
and diagnostics, and an individual `passed` flag. The top-level `passed` flag
requires every workload to satisfy its numerical contract. `--smoke` on the
advanced harness executes a small single-repeat end-to-end check.

Compare steady-state values only between reports with compatible `environment`
and `configuration`; preparation and cold compilation are intentionally not
presented as warmed execution.

## Structured partition-aware line solves

`StructuredSolveTopologyPlan` separates `transverse-batch` ownership of complete
lines from `split-line` ownership of contiguous intervals, including uneven tails.
Complete-line batches wrap an existing `PreparedTransformLineSolve` and remain exact
local direct solves. Split lines select `partitioned-thomas`, `spike`, or `pcr`;
SPIKE is bounded by the declared reduced-interface size and PCR requires balanced
power-of-two partitions. `DistributedLineSolvePlan.prepare()` freezes coefficients,
factors, pivot/reduced-interface evidence, communication counts, deterministic
reductions, resources, and optional left/right null vectors. `solve()` returns
compatibility correction, gauge and original-equation residuals; a failed candidate is
not presented as a solution.

These classes model partition algebra and communication evidence over caller-provided
arrays. They do not allocate a JAX mesh or perform inter-device transport, so the
current executable route is in-process unless a higher-level owner supplies the
communication layer.

`MultiblockExtrudedReductionPlan` requires a certified invariant extruded axis. It
solves the coupled block/mortar system iteratively with PCG. Per-block tridiagonal
factors and the mortar diagonal are **preconditioners only**; they are not an exact
direct solution of the global multiblock operator.

::: phydrax.linalg.StructuredSolveTopologyPlan

---

::: phydrax.linalg.StructuredLineNullspacePolicy

---

::: phydrax.linalg.DistributedLineSolvePlan

---

::: phydrax.linalg.PreparedDistributedLineSolve

---

::: phydrax.linalg.DistributedLineSolveResult

---

::: phydrax.linalg.PreparedTransverseBatchLineSolve

---

::: phydrax.linalg.ExtrudedAxisInvarianceCertificate

---

::: phydrax.linalg.MultiblockExtrudedReductionPlan

---

::: phydrax.linalg.PreparedMultiblockExtrudedReduction

---

::: phydrax.linalg.MultiblockExtrudedReductionResult

## Ownership-aware distributed linear algebra

`DistributedCoordinateLayout` records an exact canonical ownership partition
and fixed local capacity. `DistributedPairing` masks ghosts and padded entries
before forming inner products. With `axis_name=None`, ordinary JAX global-array
semantics supply global reductions; inside a local `shard_map`, `axis_name`
adds the explicit collective reduction.

`DistributedLinearOperator` binds a matrix-free forward and transpose action to
declared local or global shapes. `solve_distributed_pcg` reuses the native PCG
kernel with ownership-aware products and all-member finite/convergence
consensus. It can run directly on globally sharded arrays or inside a manual
local-shard region. A transpose action is required rather than inferred from
communication.

::: phydrax.linalg.DistributedCoordinateLayout

---

::: phydrax.linalg.DistributedPairing

---

::: phydrax.linalg.DistributedLinearOperator

---

::: phydrax.linalg.DistributedKrylovPolicy

---

::: phydrax.linalg.solve_distributed_pcg

## Capability limitations

Current boundaries are deliberate and reported before execution:

- iterative providers require an unbatched operator; use explicit outer
  `vmap`/batch policy rather than accidental batch semantics;
- native device sparse QR requires CUDA canonical CSR;
- cuDSS requires the CUDA 13 companion on Linux x86-64 or aarch64 and int32
  canonical CSR; local partial inertia is not reliable zero inertia, while
  MG/MGMN inertia is unknown;
- host sparse direct providers are non-JIT and non-differentiable;
- provider-owned sparse LDLT resources require explicit release;
- public dense factorization artifacts remain unbatched;
- matrix functions and stochastic spectral estimators require unbatched
  endomorphisms;
- mixed-precision execution supports capability-checked dense `DenseLU`
  refinement plus native `GMRES`/`FGMRES` compressed bases and lower-precision
  Jacobi preconditioning; other stage/provider combinations are rejected;
- factored matrix-equation execution currently covers only unbatched continuous
  Lyapunov equations with explicit ADI shifts;
- Tensor-product spaces require factors with explicit positive coordinate-
  diagonal pairings;
- Schur-complement operators expose only the supplied forward inverse action,
  not an invented transpose or adjoint;
- generic distributed vectors use ordinary global JAX arrays or explicit
  owner/ghost local arrays; `DistributedPairing` excludes ghosts and padding,
  while structured line solves retain their specialized partition algebra;
- sparse-direct provider extensibility remains deliberately static until a
  second concrete backend is selected; current providers are device JAX sparse
  and host SciPy SuperLU;
- mathematical property claims require per-property evidence and are never
  inferred from sampled traced values.

## Migration from the former solver-local API

The linear algebra namespace is a clean cutover:

| Former usage | Current usage |
| --- | --- |
| `phx.solver.AbstractLinearOperator` and solver-local operators | `phx.linalg.AbstractLinearOperator` and `phx.linalg.*LinearOperator` |
| `phx.solver.matrix_exponential_action(...)` | `phx.linalg.matrix_exponential_action(...).value` |
| `phx.solver.MatrixFunctionPolicy(..., num_matvecs=n)` | `phx.linalg.MatrixFunctionPolicy(..., max_dimension=n)` |
| `update(prepared, problem)` | `phx.linalg.refresh(prepared, problem)` |
| one global `evidence="construction"` string | a mapping from each claimed property to its evidence |
| subsystem-specific sparse or Jacobian solve wrappers | one `LinearSystem`, `LeastSquaresProblem`, or `MinimumNormProblem` passed to `phx.linalg.solve` |

No deprecated aliases remain. Migrate call sites atomically rather than mixing
old and new plan identities.

## API reference

### Spaces and pairings

::: phydrax.linalg.AbstractVectorSpace

---

::: phydrax.linalg.ArraySpace

---

::: phydrax.linalg.PyTreeSpace

---

::: phydrax.linalg.BlockSpace

---

::: phydrax.linalg.TensorProductSpace

---

::: phydrax.linalg.AxisArraySpace

---

::: phydrax.linalg.DualSpace

---

::: phydrax.linalg.AbstractPairing

---

::: phydrax.linalg.EuclideanPairing

---

::: phydrax.linalg.DiagonalPairing

---

::: phydrax.linalg.RHSLayout

### Operators and structure

::: phydrax.linalg.AbstractLinearOperator

---

::: phydrax.linalg.DenseLinearOperator

---

::: phydrax.linalg.FunctionLinearOperator

---

::: phydrax.linalg.JacobianLinearOperator

---

::: phydrax.linalg.BlockLinearOperator

---

::: phydrax.linalg.BlockSelection

---

::: phydrax.linalg.CoordinateBlock

---

::: phydrax.linalg.BlockPath

---

::: phydrax.linalg.BlockRestrictionLinearOperator

---

::: phydrax.linalg.BlockProlongationLinearOperator

---

::: phydrax.linalg.MappedBlockLinearOperator

---

::: phydrax.linalg.select_block_operator

---

::: phydrax.linalg.assemble_block_operator

---

::: phydrax.linalg.KroneckerLinearOperator

---

::: phydrax.linalg.EmbeddedTensorProductLinearOperator

---

::: phydrax.linalg.KroneckerSumLinearOperator

---

::: phydrax.linalg.LowRankLinearOperator

---

::: phydrax.linalg.DiagonalPlusLowRankLinearOperator

---

::: phydrax.linalg.BasePlusLowRankLinearOperator

---

::: phydrax.linalg.SymmetricLowRankLinearOperator

---

::: phydrax.linalg.TwoSidedScaledLinearOperator

---

::: phydrax.linalg.TransformDiagonalLinearOperator

---

::: phydrax.linalg.StructureCompilationPolicy

---

::: phydrax.linalg.StructureCompilationResult

---

::: phydrax.linalg.compile_linear_structure

---

::: phydrax.linalg.refresh_linear_structure

---

::: phydrax.linalg.LocalBlockDiagonalLinearOperator

---

::: phydrax.linalg.SchurComplementLinearOperator

---

::: phydrax.linalg.OperatorProperties

---

::: phydrax.linalg.OperatorCapabilities

---

::: phydrax.linalg.MaterializationPolicy

---

::: phydrax.linalg.materialize

---

::: phydrax.linalg.assemble_diagonal

---

::: phydrax.linalg.assemble_uniform_blocks

---

::: phydrax.linalg.OperatorActionCostEstimate

---

::: phydrax.linalg.estimate_operator_action_cost

### Empirical feature geometry

`EmpiricalGramLinearOperator` applies a weighted feature Gram or centered covariance
without materializing a parameter-by-parameter matrix. Its feature operator maps a
parameter tangent into an array with one leading sample axis. Zero weights are valid
masks; weights are normalized internally, and damping is applied in the declared
source-space pairing.

For centered features `J`, weights `W`, and sample-centering map `C`, the action is
`J† C† W C J + λI`. The result is an ordinary `AbstractLinearOperator` and therefore
uses the existing linear-system, minimum-norm, nullspace, planning, and diagnostic
runtime.

::: phydrax.linalg.EmpiricalGramLinearOperator

---


### Problems, policies, and runtime

::: phydrax.linalg.LinearSystem

---

::: phydrax.linalg.LeastSquaresProblem

---

::: phydrax.linalg.MinimumNormProblem

---

::: phydrax.linalg.MinimumNormEvidence

---

::: phydrax.linalg.RectangularRankCertificate

---

::: phydrax.linalg.certify_rectangular_rank

---

::: phydrax.linalg.LinearSubspace

---

::: phydrax.linalg.NullspacePolicy

---

::: phydrax.linalg.KernelCertificate

---

::: phydrax.linalg.SpectralInterval

---

::: phydrax.linalg.ProjectedPCG

---

::: phydrax.linalg.LinearSolveTemplate

---

::: phydrax.linalg.prepare_template

---

::: phydrax.linalg.bind_numeric

---

::: phydrax.linalg.LinearSolvePolicy

---


::: phydrax.linalg.LinearSolveControl

---

::: phydrax.linalg.MixedPrecisionPolicy

---

::: phydrax.linalg.IterativeRefinement

---

::: phydrax.linalg.RefinementAcceptancePolicy

---

::: phydrax.linalg.RefinementDiagnostics

---

::: phydrax.linalg.LinearSolvePreconditionerBuilder

---

::: phydrax.linalg.lower_space

---

::: phydrax.linalg.lower_operator

---

::: phydrax.linalg.CastLinearOperator

---

::: phydrax.linalg.PrecisionCastScaling

---

::: phydrax.linalg.LoweringKind

---
::: phydrax.linalg.HermitianPrecisionPolicy

---

::: phydrax.linalg.HermitianFunctionResult

---

::: phydrax.linalg.HermitianSpectralMapResult

---

::: phydrax.linalg.hermitian_spectral_map

---

::: phydrax.linalg.LinearPrecisionEvidence

---

---

::: phydrax.linalg.BlockGMRES

---

::: phydrax.linalg.BlockCG

---

::: phydrax.linalg.TolerancePolicy

---

::: phydrax.linalg.ResidualScalingKind

---

::: phydrax.linalg.RankPolicy

---

::: phydrax.linalg.DifferentiationPolicy

---

::: phydrax.linalg.FailurePolicy

---

::: phydrax.linalg.SolveResourcePolicy

---

::: phydrax.linalg.LinearSolvePlan

---

::: phydrax.linalg.PreparedLinearSolve

---

::: phydrax.linalg.LinearSolveResult

---

::: phydrax.linalg.AbstractInitialGuessProvider

---

::: phydrax.linalg.HistoryInitialGuess

---

::: phydrax.linalg.LearnedInitialGuess

---

::: phydrax.linalg.InitialGuessDiagnostics

---

::: phydrax.linalg.plan

---

::: phydrax.linalg.prepare

---

::: phydrax.linalg.refresh

---

::: phydrax.linalg.solve

---

::: phydrax.linalg.solve_many

---

::: phydrax.linalg.solve_transpose

---

::: phydrax.linalg.solve_adjoint

### Preconditioners and factorizations

::: phydrax.linalg.AbstractPreconditioner

---

::: phydrax.linalg.PreconditionerProperties

---

::: phydrax.linalg.PreconditioningPolicy

---

::: phydrax.linalg.AbstractPreconditionerBuilder

---

::: phydrax.linalg.PreconditionerPlan

---

::: phydrax.linalg.PreparedPreconditioner

---

::: phydrax.linalg.PreconditionerCostEstimate

---

::: phydrax.linalg.LinearCostEstimate

---

::: phydrax.linalg.ChebyshevPreconditionerBuilder

---

::: phydrax.linalg.ChebyshevPreconditioner

---

::: phydrax.linalg.SubspaceCorrectionTerm

---

::: phydrax.linalg.AdditiveSubspaceCorrectionBuilder

---

::: phydrax.linalg.AdditiveSubspaceCorrectionPreconditioner

---

::: phydrax.linalg.MultiplicativeSubspaceCorrectionBuilder

---

::: phydrax.linalg.MultiplicativeSubspaceCorrectionPreconditioner

---

::: phydrax.linalg.BlockFactorizationPreconditionerBuilder

---

::: phydrax.linalg.BlockFactorizationPreconditioner

---

::: phydrax.linalg.JacobiPreconditionerBuilder

---

::: phydrax.linalg.BlockJacobiPreconditionerBuilder

---

::: phydrax.linalg.LocalBlockPreconditioner

---

::: phydrax.linalg.DenseInversePreconditionerBuilder

---

::: phydrax.linalg.DiagonalPreconditioner

---

::: phydrax.linalg.BlockDiagonalPreconditioner

---

::: phydrax.linalg.IncompleteFactorizationPreconditioner

---

::: phydrax.linalg.SparseTriangularAnalysis

---

::: phydrax.linalg.SparseTriangularFactor

---

::: phydrax.linalg.analyze_sparse_triangular

---

::: phydrax.linalg.solve_sparse_triangular

---

::: phydrax.linalg.SparseFactorizationPolicy

---

::: phydrax.linalg.SparseFactorizationPlan

---

::: phydrax.linalg.PreparedSparseFactorization

---

::: phydrax.linalg.SparseFactorDerivativeError

---

::: phydrax.linalg.prepare_sparse_factorization

---

::: phydrax.linalg.SparseOrderingPolicy

---

::: phydrax.linalg.PreparedSparseOrdering

---

::: phydrax.linalg.NestedDissectionEvidence

---

::: phydrax.linalg.prepare_sparse_ordering

---

::: phydrax.linalg.refresh_sparse_factorization

---

::: phydrax.linalg.factorize_sparse

---

::: phydrax.linalg.SparseLUSymbolicAnalysis

---

::: phydrax.linalg.analyze_sparse_lu

---

::: phydrax.linalg.SparseFactorizationPreconditioner

---

::: phydrax.linalg.SparseFactorizationPreconditionerBuilder

---

::: phydrax.linalg.ILUPreconditionerBuilder

---

::: phydrax.linalg.ILUTPreconditionerBuilder

---

::: phydrax.linalg.IncompleteCholeskyPreconditionerBuilder

---

::: phydrax.linalg.SparseProviderCapabilities

---

::: phydrax.linalg.SparseProviderAvailability

---

::: phydrax.linalg.available_sparse_providers

---

::: phydrax.linalg.LowRankWoodburyPreconditioner

---

::: phydrax.linalg.MultigridPreconditioner

---

::: phydrax.linalg.MultigridLevelBuilder

---

::: phydrax.linalg.MultigridLevel

---

::: phydrax.linalg.MultigridHierarchyBuilder

---

::: phydrax.linalg.MultigridHierarchy

---

::: phydrax.linalg.multigrid_hierarchy_from_pyamg

---

::: phydrax.linalg.GalerkinHierarchyBuilder

---

::: phydrax.linalg.SmoothedAggregationPolicy

---

::: phydrax.linalg.SmoothedAggregationHierarchyBuilder

---

::: phydrax.linalg.CoarseCorrectionScalingKind

---

::: phydrax.linalg.PairwiseMatchingKind

---

::: phydrax.linalg.PairwiseAggregationPolicy

---

::: phydrax.linalg.PairwiseAggregationHierarchyBuilder

---

::: phydrax.linalg.MultigridSetupDiagnostics

---

::: phydrax.linalg.SparseAssemblyPolicy

---

::: phydrax.linalg.SparseAssemblyPlan

---

::: phydrax.linalg.PreparedSparseAssembly

---

::: phydrax.linalg.plan_sparse_assembly

---

::: phydrax.linalg.prepare_sparse_assembly

---

::: phydrax.linalg.refresh_sparse_assembly

---

::: phydrax.linalg.ConstraintMap

---

::: phydrax.linalg.PreparedConstraintReduction

---

::: phydrax.linalg.OperatorPreconditioner

---

## Factored block-tridiagonal lines and stencil-colored line preconditioning

`factor_block_tridiagonal`, `solve_factored_block_tridiagonal`, and
`solve_block_tridiagonal_lines` factor and solve batched block-tridiagonal systems along
a chosen line axis using `TridiagonalLineMethod` (`"cyclic-reduction"` for O(log L)
depth LDU cyclic reduction or `"thomas"` for sequential LDU Thomas). The factored LDU
representation applies both the primal solve and its exact transpose/adjoint without
re-factorization. `ProbedBlockTridiagonalPreconditionerBuilder` extracts tridiagonal
line blocks from matrix-free operators via stencil coloring (`LineProbingStencil`:
`"isolated-1d"`, `"star-1"`, `"moore-1"`, or `"diamond-2"`) and constructs a
`BlockTridiagonalLinePreconditioner` (implementing `LinearSolvePreconditioner`).
`GMRES` and `FGMRES` accept `orthogonalization` (`KrylovOrthogonalization`: `"cgs2"`
or `"mgs2"`).

::: phydrax.linalg.LinearSolvePreconditioner

---

::: phydrax.linalg.BlockTridiagonalFactor

---

::: phydrax.linalg.BlockTridiagonalLineSolveResult

---

::: phydrax.linalg.factor_block_tridiagonal

---

::: phydrax.linalg.solve_factored_block_tridiagonal

---

::: phydrax.linalg.solve_block_tridiagonal_lines

---

::: phydrax.linalg.BlockTridiagonalLinePreconditioner

---

::: phydrax.linalg.ProbedBlockTridiagonalPreconditionerBuilder

---

::: phydrax.linalg.FactorizationPolicy

---

::: phydrax.linalg.factorization_policy_from_linear_solve

---

::: phydrax.linalg.PreparedFactorization

---

::: phydrax.linalg.factorize

---

::: phydrax.linalg.refresh_factorization

### Linearization, recycling, and saddle points

::: phydrax.linalg.LinearizationPolicy

---

::: phydrax.linalg.PreparedLinearization

---

::: phydrax.linalg.prepare_linearization

---

::: phydrax.linalg.RecyclingSubspace

---

::: phydrax.linalg.prepare_recycling_subspace

---

::: phydrax.linalg.saddle_point_operator

---

::: phydrax.linalg.saddle_point_system

---

::: phydrax.linalg.saddle_point_schur_complement

### Spectral and matrix-function APIs

::: phydrax.linalg.MatrixFunctionStatus

---

::: phydrax.linalg.MatrixFunctionDiagnostics

---

::: phydrax.linalg.MatrixFunctionProvenance

---

::: phydrax.linalg.MatrixFunctionPolicy

---

::: phydrax.linalg.MatrixFunctionResult

---

::: phydrax.linalg.TaylorExponentialResourcePolicy

---

::: phydrax.linalg.TaylorExponentialPolicy

---

::: phydrax.linalg.TaylorExponentialPlan

---

::: phydrax.linalg.PreparedTaylorExponentialAction

---

::: phydrax.linalg.plan_taylor_exponential_action

---

::: phydrax.linalg.prepare_taylor_exponential_action

---

::: phydrax.linalg.refresh_taylor_exponential_action

---

::: phydrax.linalg.TransformDiagonalRepresentation

---

::: phydrax.linalg.matrix_function_action

---

::: phydrax.linalg.matrix_exponential_action

---

::: phydrax.linalg.matrix_exponential_phi_combination_action

---

::: phydrax.linalg.matrix_phi1_action

---

::: phydrax.linalg.LanczosResolventStatus

---

::: phydrax.linalg.LanczosResolventDiagnostics

---

::: phydrax.linalg.LanczosResolventProvenance

---

::: phydrax.linalg.LanczosResolventResult

---

::: phydrax.linalg.lanczos_resolvent_form

---

::: phydrax.linalg.MatrixContinuedFractionStatus

---

::: phydrax.linalg.MatrixContinuedFractionDiagnostics

---

::: phydrax.linalg.MatrixContinuedFractionProvenance

---

::: phydrax.linalg.MatrixContinuedFractionResult

---

::: phydrax.linalg.matrix_continued_fraction

---

::: phydrax.linalg.estimate_numerical_range

---

::: phydrax.linalg.estimate_operator_norm

---

::: phydrax.linalg.estimate_spectral_bounds

---

::: phydrax.linalg.estimate_spectral_radius

---

::: phydrax.linalg.estimate_condition_number

---

::: phydrax.linalg.stochastic_trace

---

::: phydrax.linalg.stochastic_log_determinant

---

::: phydrax.linalg.estimate_diagonal

---

::: phydrax.linalg.estimate_inverse_diagonal

### Reusable Krylov projections

::: phydrax.linalg.KrylovProjectionPolicy

---

::: phydrax.linalg.KrylovProjectionResourcePolicy

---

::: phydrax.linalg.KrylovProjectionPlan

---

::: phydrax.linalg.PreparedKrylovProjection

---

::: phydrax.linalg.plan_krylov_projection

---

::: phydrax.linalg.prepare_krylov_projection

---

::: phydrax.linalg.refresh_krylov_projection

### Shifted systems and rational functions

::: phydrax.linalg.ShiftedLinearSystemFamily

---

::: phydrax.linalg.ShiftedSolvePolicy

---

::: phydrax.linalg.ShiftedSolvePlan

---

::: phydrax.linalg.PreparedShiftedSolve

---

::: phydrax.linalg.ShiftedSolveResult

---

::: phydrax.linalg.plan_shifted_solve

---

::: phydrax.linalg.prepare_shifted_solve

---

::: phydrax.linalg.refresh_shifted_solve

---

::: phydrax.linalg.solve_shifted

---

::: phydrax.linalg.PartialFractionRationalFunction

---

::: phydrax.linalg.RationalFunctionPolicy

---

::: phydrax.linalg.RationalFunctionPlan

---

::: phydrax.linalg.PreparedRationalFunctionAction

---

::: phydrax.linalg.RationalFunctionResult

---

::: phydrax.linalg.plan_rational_function_action

---

::: phydrax.linalg.prepare_rational_function_action

---

::: phydrax.linalg.refresh_rational_function_action

---

::: phydrax.linalg.rational_function_action

### Adaptive stochastic estimators

::: phydrax.linalg.AdaptiveStochasticPolicy

---

::: phydrax.linalg.AdaptiveStochasticEstimate

---

::: phydrax.linalg.adaptive_stochastic_trace

---

::: phydrax.linalg.adaptive_stochastic_log_determinant

### Low-rank solves

::: phydrax.linalg.LowRankSolvePolicy

---

::: phydrax.linalg.LowRankSolvePlan

---

::: phydrax.linalg.PreparedLowRankSolve

---

::: phydrax.linalg.LowRankSolveResult

---

::: phydrax.linalg.plan_low_rank_solve

---

::: phydrax.linalg.prepare_low_rank_solve

---

::: phydrax.linalg.refresh_low_rank_solve

---

::: phydrax.linalg.solve_low_rank

::: phydrax.linalg.PreparedLowRankSequence

---

::: phydrax.linalg.LowRankDeterminantResult

---

::: phydrax.linalg.LowRankPfaffianResult

---

::: phydrax.linalg.prepare_low_rank_sequence

---

::: phydrax.linalg.prepare_factorized_low_rank_sequence

---

::: phydrax.linalg.propose_low_rank_update

---

::: phydrax.linalg.propose_pfaffian_update

---

::: phydrax.linalg.accept_low_rank_update

---

::: phydrax.linalg.refresh_low_rank_sequence

---

::: phydrax.linalg.rebase_low_rank_sequence

---

::: phydrax.linalg.solve_low_rank_sequence

### Pfaffian factorization

::: phydrax.linalg.PfaffianPolicy

---

::: phydrax.linalg.PfaffianPlan

---

::: phydrax.linalg.PreparedPfaffian

---

::: phydrax.linalg.PfaffianResult

---

::: phydrax.linalg.plan_pfaffian

---

::: phydrax.linalg.prepare_pfaffian

---

::: phydrax.linalg.refresh_pfaffian

---

::: phydrax.linalg.evaluate_pfaffian

### Equilibration and iterative refinement

::: phydrax.linalg.EquilibrationMode

---

::: phydrax.linalg.EquilibrationPolicy

---

::: phydrax.linalg.DiagonalSystemTransform

---

::: phydrax.linalg.RefinementCriterion

---

::: phydrax.linalg.RefinementViolationAction

---

::: phydrax.linalg.ResidualScalingMode

---

::: phydrax.linalg.ResidualAccumulationMode

---

::: phydrax.linalg.ZeroResidualGuard

### Matrix equations

::: phydrax.linalg.MatrixEquationTerm

---

::: phydrax.linalg.MatrixEquationProblem

---

::: phydrax.linalg.MatrixEquationPolicy

---

::: phydrax.linalg.MatrixEquationPlan

---

::: phydrax.linalg.PreparedMatrixEquation

---

::: phydrax.linalg.MatrixEquationResult

---

::: phydrax.linalg.plan_matrix_equation

---

::: phydrax.linalg.prepare_matrix_equation

---

::: phydrax.linalg.refresh_matrix_equation

---

::: phydrax.linalg.solve_matrix_equation

---

::: phydrax.linalg.sylvester_equation

---

::: phydrax.linalg.continuous_lyapunov_equation

---

::: phydrax.linalg.discrete_lyapunov_equation

---

::: phydrax.linalg.FactoredMatrixSolution

---

::: phydrax.linalg.FactoredMatrixEquationProblem

---

::: phydrax.linalg.FactoredMatrixEquationPolicy

---

::: phydrax.linalg.FactoredMatrixEquationCostEstimate

---

::: phydrax.linalg.FactoredMatrixEquationPlan

---

::: phydrax.linalg.PreparedFactoredMatrixEquation

---

::: phydrax.linalg.FactoredMatrixEquationResidualCertificate

---

::: phydrax.linalg.FactoredMatrixEquationDiagnostics

---

::: phydrax.linalg.FactoredMatrixEquationProvenance

---

::: phydrax.linalg.FactoredMatrixEquationResult

---

::: phydrax.linalg.FactoredMatrixEquationStatus

---

::: phydrax.linalg.factored_continuous_lyapunov_equation

---

::: phydrax.linalg.plan_factored_matrix_equation

---

::: phydrax.linalg.prepare_factored_matrix_equation

---

::: phydrax.linalg.refresh_factored_matrix_equation

---

::: phydrax.linalg.solve_factored_matrix_equation

### Self-adjoint eigenproblems

::: phydrax.linalg.eigen.Eigenproblem

---

::: phydrax.linalg.eigen.GeneralizedEigenproblem

---

::: phydrax.linalg.eigen.DenseEigh

---

::: phydrax.linalg.eigen.LOBPCG

---

::: phydrax.linalg.eigen.RestartedLanczos

---

::: phydrax.linalg.eigen.EigenSolvePolicy

---

::: phydrax.linalg.eigen.EigenSolvePlan

---

::: phydrax.linalg.eigen.PreparedEigenSolve

---

::: phydrax.linalg.eigen.EigenSolveResult

---

::: phydrax.linalg.eigen.plan_eigensolve

---

::: phydrax.linalg.eigen.prepare_eigensolve

---

::: phydrax.linalg.eigen.refresh_eigensolve

---

::: phydrax.linalg.eigen.eigensolve

### Trial-subspace Rayleigh--Ritz and warm starts

`block_rayleigh_trace` evaluates a Hermitian block quotient with a native
Cholesky solve and explicit mass-rank, conditioning, Hermitian, and finite-value
evidence. `solve_reduced_ritz` feeds the same matrices to the ordinary dense
generalized eigensolver.

`rayleigh_ritz` accepts coordinate columns in any Phydrax vector space,
projects declared excluded constraints, applies the physical operator and
metric, solves the reduced pencil, lifts its modes, and reports full-space
absolute and relative residuals. `warm_started_eigensolve` first records that
trial-space certificate, then refines its Ritz vectors through the selected
authoritative eigensolver.

::: phydrax.linalg.eigen.BlockRayleighEvaluation

---

::: phydrax.linalg.eigen.block_rayleigh_trace

---

::: phydrax.linalg.eigen.solve_reduced_ritz

---

::: phydrax.linalg.eigen.TrialSubspaceRitzResult

---

::: phydrax.linalg.eigen.rayleigh_ritz

---

::: phydrax.linalg.eigen.WarmStartedEigenResult

---

::: phydrax.linalg.eigen.warm_started_eigensolve


### Self-adjoint spectra, invariant subspaces, and spectral functions

::: phydrax.linalg.eigen.SelfAdjointSpectrumPolicy

---

::: phydrax.linalg.eigen.SelfAdjointSpectrumPlan

---

::: phydrax.linalg.eigen.PreparedSelfAdjointSpectrum

---

::: phydrax.linalg.eigen.plan_self_adjoint_spectrum

---

::: phydrax.linalg.eigen.prepare_self_adjoint_spectrum

---

::: phydrax.linalg.eigen.refresh_self_adjoint_spectrum

---

::: phydrax.linalg.eigen.self_adjoint_spectrum

---

::: phydrax.linalg.eigen.SelfAdjointSpectralSubspacePolicy

---

::: phydrax.linalg.eigen.SelfAdjointSpectralSubspace

---

::: phydrax.linalg.eigen.SelfAdjointSpectralDerivativeResult

---

::: phydrax.linalg.eigen.self_adjoint_spectral_subspace

---

::: phydrax.linalg.eigen.self_adjoint_spectral_projector_derivative

---

::: phydrax.linalg.eigen.AbstractSpectralFunction

---

::: phydrax.linalg.eigen.PolynomialSpectralFunction

---

::: phydrax.linalg.eigen.FermiDiracSpectralFunction

---

::: phydrax.linalg.eigen.ExponentialSpectralFunction

---

::: phydrax.linalg.eigen.LogarithmSpectralFunction

---

::: phydrax.linalg.eigen.SquareRootSpectralFunction

---

::: phydrax.linalg.eigen.InverseSquareRootSpectralFunction

---

::: phydrax.linalg.eigen.FractionalPowerSpectralFunction

---

::: phydrax.linalg.eigen.ResolventSpectralFunction

---

::: phydrax.linalg.eigen.SelfAdjointSpectralOperatorPolicy

---

::: phydrax.linalg.eigen.SelfAdjointSpectralOperator

---

::: phydrax.linalg.eigen.self_adjoint_spectral_operator

### Dense Schur problems and spectral subspaces

::: phydrax.linalg.eigen.SchurEigenproblem

---

::: phydrax.linalg.eigen.SchurSolvePolicy

---

::: phydrax.linalg.eigen.PreparedSchurSolve

---

::: phydrax.linalg.eigen.SchurSolveResult

---

::: phydrax.linalg.eigen.prepare_schur_eigensolve

---

::: phydrax.linalg.eigen.refresh_schur_eigensolve

---

::: phydrax.linalg.eigen.schur_eigensolve

---

::: phydrax.linalg.eigen.schur_spectral_observables

### Resolution, resolvent, and polynomial evidence

::: phydrax.linalg.eigen.GeneralEigenResolutionPolicy

---

::: phydrax.linalg.eigen.GeneralEigenResolutionReport

---

::: phydrax.linalg.eigen.compare_general_eigen_resolutions

---

::: phydrax.linalg.eigen.HermitianEigenspaceTrackingPolicy

---

::: phydrax.linalg.eigen.HermitianEigenspaceTrackingPlan

---

::: phydrax.linalg.eigen.HermitianEigenspaceTrackingResult

---

::: phydrax.linalg.eigen.plan_hermitian_eigenspace_tracking

---

::: phydrax.linalg.eigen.track_hermitian_eigenspaces

---

::: phydrax.linalg.eigen.ResolventScanProblem

---

::: phydrax.linalg.eigen.ResolventScanPolicy

---

::: phydrax.linalg.eigen.PreparedResolventScan

---

::: phydrax.linalg.eigen.ResolventScanResult

---

::: phydrax.linalg.eigen.resolvent_scan

---

::: phydrax.linalg.eigen.PolynomialEigenproblem

---

::: phydrax.linalg.eigen.PolynomialEigenSolvePolicy

---

::: phydrax.linalg.eigen.PreparedPolynomialEigenSolve

---

::: phydrax.linalg.eigen.PolynomialEigenSolveResult

---

::: phydrax.linalg.eigen.polynomial_eigensolve

---

---

::: phydrax.linalg.eigen.SpectralSelection

---

::: phydrax.linalg.eigen.SpectralSubspacePolicy

---

::: phydrax.linalg.eigen.PreparedSpectralSubspace

---

::: phydrax.linalg.eigen.SpectralSubspace

---

::: phydrax.linalg.eigen.prepare_spectral_subspace

---

::: phydrax.linalg.eigen.refresh_spectral_subspace

---

::: phydrax.linalg.eigen.spectral_subspace

---

::: phydrax.linalg.eigen.spectral_projector_derivative

### Singular value decompositions

::: phydrax.linalg.svd.SVDProblem

---

::: phydrax.linalg.svd.DenseSVD

---

::: phydrax.linalg.svd.RandomizedSVD

---

::: phydrax.linalg.svd.SVDApproximationPolicy

---

::: phydrax.linalg.svd.SVDRankEvidence

---

::: phydrax.linalg.svd.SVDRangeEvidence

---

::: phydrax.linalg.svd.SVDLeadingEvidence

---

::: phydrax.linalg.svd.require_exact_svd_rank

---

::: phydrax.linalg.svd.projector_action

---

::: phydrax.linalg.svd.covariance_action

---

::: phydrax.linalg.svd.SVDSolvePolicy

---

::: phydrax.linalg.svd.SVDSolvePlan

---

::: phydrax.linalg.svd.PreparedSVDSolve

---

::: phydrax.linalg.svd.SVDSolveResult

---

::: phydrax.linalg.svd.plan_svd

---

::: phydrax.linalg.svd.prepare_svd

---

::: phydrax.linalg.svd.refresh_svd

---

::: phydrax.linalg.svd.svd

### Block-forest rank certificates

::: phydrax.linalg.BlockForestTopology

---

::: phydrax.linalg.PreparedBlockForest

---

::: phydrax.linalg.prepare_block_forest

---

::: phydrax.linalg.refresh_block_forest

---

::: phydrax.linalg.certify_block_forest_rank

---

::: phydrax.linalg.BlockForestRankCertificate

---

::: phydrax.linalg.BlockForestRankStatus

---

::: phydrax.linalg.ForestVertexDim

---

::: phydrax.linalg.ForestRowDim

---

::: phydrax.linalg.ForestColumnDim

---

::: phydrax.linalg.ForestLevelDim

## Explicit-norm generalized-pencil pseudospectra

`PencilPerturbationNorm(a, b)` declares the only supported perturbation model:
the weighted joint unstructured complex Frobenius norm of `(delta A, delta B)` in
pairing-square-root coordinates. A zero scale freezes that pencil member; both scales
cannot be zero.

`PencilPseudospectrumProblem` uses nonzero homogeneous shifts `(alpha, beta)`.
Preparation computes one complex generalized Schur decomposition and certifies both
reconstructions and unitary factors. Execution scans
`sigma_min(beta*S-alpha*T) / sqrt(abs(beta)**2*a**2 + abs(alpha)**2*b**2)`, including
infinite shifts and frozen directions. Homogeneous rescaling is invariant. Structured,
real-only, componentwise, sparse, low-rank, and user-defined perturbation norms are
rejected rather than approximated.

::: phydrax.linalg.eigen.PencilPerturbationNorm

---

::: phydrax.linalg.eigen.PencilPseudospectrumProblem

---

::: phydrax.linalg.eigen.PreparedPencilPseudospectrum

---

::: phydrax.linalg.eigen.pencil_pseudospectrum

## Geophysical composite preconditioners

These constructors compose already-prepared native actions. They do not inspect a PDE
or infer a block structure. Hiptmair–Xu builds coordinate-space smoothing and
vector/potential subspace corrections from a Hilbert complex; degree2 supports
recursive ADS interpolation. Shifted Helmholtz solves an explicitly damped system.
The CPR route applies a local stage, forms the true residual through the supplied
system operator, then applies the pressure restriction/inverse correction.

::: phydrax.linalg.hiptmair_xu_preconditioner_builder

::: phydrax.linalg.shifted_helmholtz_preconditioner

::: phydrax.linalg.porous_cpr_preconditioner

## Dense matrix property verification

`verify_dense_properties` performs one request-driven Hermitian spectral audit and
returns finite, symmetry, rank, condition, PSD, and PD evidence together with verified
`OperatorProperties`. Domain policies retain ownership of scientific tolerances and
admissibility; this substrate owns only the numerical matrix evidence.

::: phydrax.linalg.DensePropertyVerificationPolicy

---

::: phydrax.linalg.DensePropertyEvidence

---

::: phydrax.linalg.verify_dense_properties

## Exterior algebra and Hilbert complexes

`compound_matrix(matrix, degree, /, *, maximum_minor_entries=1 << 24)` returns
lexicographically ordered exterior powers for rectangular/batched matrices.
Degree0 retains `(1,1)` axes, out-of-range exterior dimensions are zero-extent,
and the resource budget is checked before allocation. Singular-minor derivatives
are determinant derivatives, not an assumed zero from a log-determinant.

`HilbertComplex(spaces, differentials, /, *, complex_id)` and
`ComplexMap(source, target, maps, /, *, map_id, degree_offset=0)` require scientific
identities and matching degree spaces. Adjoint uses the space pairing and
conjugation. Coordinate mass/stiffness/mixed forms are Euclidean endomorphisms;
semantic V→Dual(V) views carry no inappropriate SA/PD certification.

`prepare_hodge_decomposition(complex, degree, /, *, harmonic,
lower_harmonic=None, policy=None)` prepares repeated mixed solves. For degree>0
the lower-degree harmonic space is required, not assumed empty.
Prepared decomposition and harmonic projection extend real metric actions to
complex states through reused real/imaginary solves and full sesquilinear defect
checks. A complex harmonic basis itself requires complex-coordinate Hilbert
complex admission; it is not silently attached to a real coordinate contract.

`python -m tools.exterior_linalg_benchmarks --capacities 8 32 128 --repeats 3`
records lowering/compile/first/warm, compiler temporary/output/code and retained
bytes, with Cauchy–Binet, singular-adjugate and decomposition-evidence gates.
The producer structure is not an empirical timing claim before execution.


::: phydrax.linalg.compound_matrix

::: phydrax.linalg.HilbertComplex

::: phydrax.linalg.ComplexMap

::: phydrax.linalg.coordinate_space

::: phydrax.linalg.coordinate_operator

::: phydrax.linalg.mass_form

::: phydrax.linalg.stiffness_form

::: phydrax.linalg.hodge_laplacian_form

::: phydrax.linalg.mixed_hodge_laplacian

::: phydrax.linalg.harmonic_subspace

::: phydrax.linalg.prepare_hodge_decomposition

::: phydrax.linalg.hodge_decomposition

## Covariance shrinkage

`CovarianceShrinkagePlan` and `shrink_covariance` provide closed-form Rao–Blackwell
Ledoit–Wolf (`"rblw"`), Oracle Approximating Shrinkage (`"oas"`), and
`"diagonal-loading"` Hermitian covariance regularization with optional native Cholesky
factors and whitening. See the [RF Sensing & SAR Guide](../guides_rf_sensing_sar.md).

OAS and RBLW shrinkage intensities are invariant under a positive rescaling
of the sample covariance. Diagonal loading is expressed in covariance units
and should be rescaled with the input when changing units.

::: phydrax.linalg.ShrinkageEstimatorKind

---

::: phydrax.linalg.CovarianceShrinkagePlan

---

::: phydrax.linalg.CovarianceShrinkageResult

---

::: phydrax.linalg.shrink_covariance

## Spectral filters

`SpectralFilterOperator` represents `g(A)` as a composable
`AbstractLinearOperator` across five closed `SpectralFilterKind` families:
`"chebyshev"`, `"rational"`, `"heat"`, `"monomial"`, and `"modal"`.

- `chebyshev_filter_action` evaluates `sum_{k=0}^K c_k T_k(A_tilde) v` via the
  exact three-term recurrence after rescaling `A` from `spectral_bounds=(a, b)`
  onto `[-1, 1]`.
- `monomial_filter_action` evaluates the unbounded monomial baseline
  `sum_{k=0}^K c_k A^k v`; prefer Chebyshev or rational filters at higher
  degrees where monomial powers become ill-conditioned.
- `heat_filter_action` evaluates the multi-scale heat filter
  `sum_j w_j exp(-t_j A) v`. When a `TransformDiagonalRepresentation` is
  supplied via `spectral`, the combined spectral response executes in a single
  transform round-trip; otherwise each scale delegates to
  `matrix_exponential_action` and retains per-scale `MatrixFunctionResult`
  evidence.
- `rational_filter_action` evaluates a `PartialFractionRationalFunction` filter
  `r(A) v` and returns native `RationalFunctionResult` solve evidence.
- `modal_filter_action` applies an exact modal response
  `T^{-1} diag(g(lambda)) T v` directly through a
  `TransformDiagonalRepresentation`.

::: phydrax.linalg.SpectralFilterKind

---

::: phydrax.linalg.SpectralFilterOperator

---

::: phydrax.linalg.chebyshev_filter_action

---

::: phydrax.linalg.monomial_filter_action

---

::: phydrax.linalg.heat_filter_action

---

::: phydrax.linalg.rational_filter_action

---

::: phydrax.linalg.modal_filter_action
