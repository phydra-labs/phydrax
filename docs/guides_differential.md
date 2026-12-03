# Differential operators

This page documents Phydrax's core differential operators from a mathematical point of view
and explains how they interact with **labeled product domains** and **structured sampling**.

## Notation and conventions

Let the domain be a labeled product \(\Omega = \Omega_x \times \Omega_t \times \cdots\).
Phydrax represents functions as `DomainFunction` objects, which conceptually define a map

$$
u:\Omega\to\mathbb{R}^{m_1\times\cdots\times m_k}.
$$

For a *geometry* label (typically `"x"`) with spatial dimension \(d\), write
\(x=(x_1,\dots,x_d)\in\mathbb{R}^d\). For a *scalar* label (typically `"t"`), write
\(t\in\mathbb{R}\).

Phydrax adopts the convention that **derivative dimensions are appended on the right**:

- if \(u\) is scalar-valued, then \(\nabla_x u\) has a trailing axis of length \(d\);
- if \(u\) is vector-valued with trailing size \(m\), then \(\nabla_x u\) has trailing shape \((m,d)\);
- higher-rank tensor values are differentiated componentwise, appending derivative axes.

## Gradient / Jacobian

`phydrax.operators.grad(u, var="x")` constructs the gradient/Jacobian with respect to a labeled variable.

### Geometry variables

For a geometry variable \(x\in\mathbb{R}^d\):

If \(u:\Omega\to\mathbb{R}\) is scalar-valued, then

$$
\nabla_x u = \left(\frac{\partial u}{\partial x_1},\dots,\frac{\partial u}{\partial x_d}\right).
$$

If \(u:\Omega\to\mathbb{R}^m\) is vector-valued, then `grad` returns the Jacobian
\(J\in\mathbb{R}^{m\times d}\) with entries \(J_{ij}=\partial u_i/\partial x_j\).

### Scalar variables

For a scalar label \(t\), `grad(u, var="t")` reduces to the partial derivative \(\partial u/\partial t\).

## Hessian, Laplacian, Bi-Laplacian

### Hessian

`phydrax.operators.hessian(u, var="x")` returns the matrix of second derivatives.
For scalar-valued \(u\),

$$
H_{ij}(x)=\frac{\partial^2 u}{\partial x_i\,\partial x_j}.
$$

For vector-valued \(u\), the Hessian is taken componentwise, producing a trailing shape \((m,d,d)\).

### Laplacian

`phydrax.operators.laplacian(u, var="x")` computes

$$
\Delta u \;=\; \nabla\cdot\nabla u \;=\; \sum_{i=1}^{d}\frac{\partial^2 u}{\partial x_i^2}
        \;=\; \text{tr}(\nabla^2 u).
$$

### Bi-Laplacian

`phydrax.operators.bilaplacian(u, var="x")` computes the fourth-order operator

$$
\Delta^2 u \;=\; \Delta(\Delta u).
$$

## Divergence and curl

### Divergence

For a vector field \(v:\Omega\to\mathbb{R}^d\), `phydrax.operators.div(v, var="x")` computes

$$
\nabla\cdot v = \sum_{i=1}^{d}\frac{\partial v_i}{\partial x_i} = \text{tr}(\nabla v).
$$

If \(v\) has additional leading value axes (e.g. multiple vector fields stacked), divergence is applied
componentwise over those leading value axes.

### Curl (3D only)

For \(v:\Omega\to\mathbb{R}^3\), `phydrax.operators.curl(v, var="x")` computes

$$
\nabla\times v =
\begin{pmatrix}
  \partial_y v_z - \partial_z v_y \\
  \partial_z v_x - \partial_x v_z \\
  \partial_x v_y - \partial_y v_x
\end{pmatrix}.
$$

## Vector-field Lie bracket

For vector fields $X,Y:\Omega_x\to\mathbb R^d$,
`phydrax.operators.lie_bracket(X, Y, var="x")` constructs

$$
[X,Y]=D_XY-D_YX.
$$

Both outputs must be vectors whose size equals the dimension of the selected geometry
variable. This is the geometric Lie bracket of vector fields, not the matrix
`commutator` used for quantum operators. See
[Quantum operators and dynamics](guides_quantum.md) for the distinction among
vector-field, matrix, and canonical Poisson brackets.

## Stochastic generators and adjoints

For \(dX=b\,dt+\sigma\,dW\), set
\(a=\sigma\sigma^\mathsf T\). The backward generator and its density
adjoint are

$$
\mathcal Lu=b_i\partial_i u+\frac12a_{ij}\partial_{ij}u,
\qquad
\mathcal L^\ast p
=-\partial_i(b_i p)+\frac12\partial_i\partial_j(a_{ij}p).
$$

`kolmogorov_generator` and `fokker_planck_operator` differentiate with
respect to the selected state geometry while retaining time/parameter
dependencies. Observable outputs may be scalar or tensor-valued; the generator
acts componentwise. Densities must be scalar-valued.

When a diffusion factor is supplied, the drift term uses one exact directional
JVP along the evaluated drift, and the second-order term contracts factor HVPs.
No observable Jacobian is needed for the drift action. The drift and diffusion
remain evaluated at the same state; scalar, vector, and tensor observable shapes
are preserved, including differentiation through their parameters.

For Stratonovich input, Phydrax applies the Euclidean drift correction

$$
b_i^I=b_i^S+\frac12\sum_{j,k}\sigma_{jk}\partial_j\sigma_{ik}.
$$

The diffusion factor is required in this mode; covariance alone does not
identify the correction. See
[API → Operators → Differential](api/operators/differential.md) for shapes and
[API → Conditions](api/conditions/index.md) for stationary and time-dependent
residual constructors.

## Backends: autodiff, finite differences, spectral/basis

Many differential operators accept a `backend` keyword:

- `backend="ad"` uses autodiff and works for both point sampling and coord-separable sampling.
- `backend="jet"` uses Taylor-mode AD ("jets") for higher-order derivatives with respect to a single variable.
- `backend="fd"` uses finite differences on coord-separable grids (and falls back to autodiff for point inputs).
- `backend="basis"` uses basis-aware methods on coord-separable grids (and falls back to autodiff for point inputs).

With `backend="ad"` and `ad_engine="auto"`, contracted operators use exact
directional actions rather than materializing derivatives they immediately
discard. `directional_derivative` uses one JVP; `div`, `curl`, and
`div_tensor` retain one linearization and evaluate only the required coordinate
columns; and `laplacian` accumulates diagonal second directional derivatives.
Full `grad` and `hessian` requests still materialize their documented outputs.
Existing derivative rules and structured model providers take precedence over
generic JVP execution.

`plan_derivative_execution` returns a static recommendation from the traced
request shape. Contracted and automatic higher-order AD use nested JVPs.
Taylor-mode Jet is selected only when a request explicitly asks for
`backend="jet"`; unsupported Jet primitives fail honestly rather than causing
an unreported backend change. `evaluate_fused_coordinate_derivatives` returns
the route it actually executes together with the primal value and coordinate
actions. Deterministic automatic selection never chooses a randomized trace
estimator.

`ResidualPenalty` traces and deduplicates requests by source field and the complete
ordered `DerivativeStep` path. Partial and Laplacian operations retain their
interleaving; execution recommendations bind to that path, not a sorted variable
set. Native whole-path providers are attempted before generic Taylor execution,
and their operands remain live numerical leaves through pointwise binding.

!!! note
    For `LatentContractionModel` wrapped via `domain.Model(...)`, `partial`,
    `partial_n`, `dt_n`, and `laplacian` may take an exact latent-factor derivative
    contraction route. Structured derivative rules are attempted before generic
    AD for automatic execution. If their preconditions are not met, Phydrax applies
    the model's configured fallback policy (`warn`, `error`, or `silent`) before
    using the selected exact generic route.

### Jet backend (Taylor-mode / derivative jets)

The jet backend propagates a *truncated derivative jet* through the computation graph. Concretely, for a smooth
map \(f\) and a direction \(v\), it computes the derivatives of the 1D curve \(y(\epsilon)=f(x+\epsilon v)\) at
\(\epsilon=0\), i.e. the coefficients of the Taylor expansion

$$
f(x+\epsilon v)
= \sum_{k=0}^{K}\frac{\epsilon^k}{k!}\,D^k f(x)[v,\dots,v] + O(\epsilon^{K+1}).
$$

Under the hood, higher-order chain rules are governed by the Faà di Bruno formula. In one dimension, for a
composition \(f\circ g\),

$$
(f\circ g)^{(n)}(x)
= \sum_{k=1}^{n} f^{(k)}(g(x))\,B_{n,k}\bigl(g'(x),g''(x),\dots,g^{(n-k+1)}(x)\bigr),
$$

where \(B_{n,k}\) are the (partial) Bell polynomials. Jet-mode AD implements these combinatorics automatically,
which is why it can be more direct than nesting `jax.jacfwd`/`jax.jacrev` when you need \(n\ge 2\) derivatives
with respect to the *same* variable.

The `basis` keyword (used when `backend="basis"`) selects a 1D method along each coord-separable axis:

- `basis="fourier"`: FFT-based spectral derivatives on periodic grids;
- `basis="sine"` / `basis="cosine"`: FFT-based derivatives via odd/even extension;
- `basis="poly"`: polynomial (barycentric) differentiation on generic 1D grids.

!!! note
    FFT-based bases (`fourier`/`sine`/`cosine`) assume a uniformly-spaced coordinate axis.

### Certified Taylor contractions

`plan_taylor_contractions` prepares selected directional contractions without a
Jacobian, Hessian, or dense multivariate Taylor tensor. Each
`TaylorContractionRequest` supplies explicit direction IDs and positive
multiplicities; IDs are local bindings, not identity inferred from equal shapes
or numerical values. `evaluate_taylor_contractions` receives the current
callable, point arguments, and direction values dynamically.

```python
import jax.numpy as jnp
from jax import Array
from phydrax.operators.differential import (
    TaylorContractionRequest,
    evaluate_taylor_contractions,
    plan_taylor_contractions,
)

def field(point: Array) -> Array:
    return point[0] ** 2 * point[1] + point[0] ** 5

plan = plan_taylor_contractions(
    (TaylorContractionRequest(("x", "y"), (2, 1)),)
)
point = jnp.asarray([0.3, -0.4], dtype=jnp.float64)
directions = {
    "x": (jnp.asarray([1.0, 0.0], dtype=jnp.float64),),
    "y": (jnp.asarray([0.0, 1.0], dtype=jnp.float64),),
}
result = evaluate_taylor_contractions(field, (point,), directions, plan)
# result.values is request-first; this mixed contraction is 2.
```

The prepared policies select certified linear inclusion–exclusion, deterministic
curved jets, or bounded prime-based candidates. Automatic selection compares
shared schedule work, evaluation count, peak order, storage, and cancellation
weights. Every accepted curved coefficient has an exact integer-partition
certificate; prime placement alone does not establish isolation. Exhausted
candidate/proof/evaluation limits refuse rather than execute an unchecked recipe.

The new kernel uses normalized polynomial curves and
`jax.experimental.jet(..., factorial_scaled=False)`. For an isolated target,
the output coefficient is the requested contraction divided by the product of
direction-multiplicity factorials. Existing derivative-scaled Jet helpers retain
their convention. Mathematical derivative order and executed scalar-jet order
are different: regularity admission uses the composed curve, including its
polynomial degree bound, continuity, conditions, and support. Undeclared or
almost-everywhere admission remains visible in `result.evidence`.

`TaylorContractionResources` bounds preparation and derivative-owned logical
buffers; it is not a bound on model activations, reverse-mode tapes, or compiler
temporary memory. Nominal input/output precision must represent normalization and
extraction weights in their normal range. Wider precision may be necessary for
high multiplicities. Finite values and an exact coefficient certificate are not
a floating-point accuracy guarantee; cancellation and source precision require
independent qualification. Unsupported Jet primitives propagate their failure;
there is no silent backend fallback.

Nested `partial_n(..., backend="jet")` calls retain their original source and
coordinate path. Untouched data/PyTree arguments remain live and are not coerced
into Taylor coordinates. Explicit/native derivative rules retain precedence,
including through `Domain.Function`'s pointwise adapter.

The constructions follow [STDE](https://arxiv.org/abs/2412.00088) and
[STDE++, Sections 5–6](https://jmlr.org/papers/volume27/25-1474/25-1474.pdf).
The bounded implementation does not claim polynomial-time preparation or a
dimension-independent model evaluation cost. Source code is not vendored.
See `examples/taylor_derivative_contractions.py` and the phase-separated
`tools/differential_operator_benchmarks.py` campaign.
The campaign clears executable caches between records and separates forward and
reverse-gradient qualification. `--gradient-order-limit` bounds the executed
scalar Jet order admitted for contraction-gradient compilation; refused records
retain the order, limit, and reason instead of invented timings. A successful
high-order forward result does not qualify that route's reverse-gradient cost.


## Grid sampling and axis-aware evaluation

`GridSampling` materializes a `GridBatch`. Selected labels provide tuples of
one-dimensional coordinate axes instead of point clouds. A two-dimensional
geometry label `"x"` contributes `(x_axis, y_axis)`; a scalar label such as
`"t"` contributes one axis. This is the preferred mode for spectral operators
and axis-native neural operators.

!!! example
    Laplacian on a periodic 1D grid using the basis backend:

    ```python
    import jax.random as jr
    import jax.numpy as jnp
    import phydrax as phx

    geom = phx.domain.Interval1d(0.0, 1.0)


    @geom.Function("x")
    def u(x):
        return jnp.sin(2.0 * jnp.pi * x[0])


    lap_u = phx.operators.laplacian(u, var="x", backend="basis", basis="fourier")

    batch = geom.component().sample(
        phx.domain.GridSampling({"x": phx.discretization.FourierAxisSpec(64)}),
        key=jr.key(0),
    )
    out = lap_u(batch)
    ```

## Surface differential operators

Here **surface** means one smooth boundary component of an embedded geometry.
This is distinct from the additive face collection returned by a product domain's
`boundary()` method and from signed simplicial/cochain boundary maps. Normal-based
surface operators require a single `DomainComponent`, not a `ComponentSum`.

Let \(\Gamma=\partial\Omega_x\) be embedded in \(\mathbb{R}^d\), with outward
unit normal \(n\) and tangent projector

$$
P = I - n n^\top.
$$

For an ambient scalar field \(u\) and vector field \(v\), Phydrax defines

$$
\nabla_\Gamma u = P\nabla u,
\qquad
\nabla_\Gamma\cdot v = \operatorname{tr}(P\nabla v).
$$

These are exposed as `surface_grad` and `surface_div`; use
`tangential_component` to apply \(P\) directly to a vector field. In three
ambient dimensions, the two surface-curl conventions are explicit:

$$
\operatorname{curl}_\Gamma u = n\times\nabla_\Gamma u,
\qquad
\operatorname{curl}_\Gamma v = n\cdot(\nabla\times v),
$$

implemented by `surface_curl_scalar` and `surface_curl_vector`.

Operator composition follows the normal provider's autodiff contract. Analytic
normal fields may contribute curvature derivatives; mesh-derived normals are
intentionally nondifferentiable. Use metric-coordinate calculus whenever an
exact curved-manifold identity is required.

`ambient_surface_hessian_trace(u, component)` computes
\(\operatorname{tr}(P(\nabla^2u)P)\). This is an **ambient,
extension-dependent contraction**. It equals the intrinsic
Laplace--Beltrami operator only when the ambient extension is compatible with
the surface, such as a closest-point extension or a flat surface.

For a field expressed in local manifold coordinates, the intrinsic operator is

$$
\Delta_g u =
\frac{1}{\sqrt{\lvert g\rvert}}
\partial_i\left(\sqrt{\lvert g\rvert}\,g^{ij}\partial_j u\right).
$$

Call `laplace_beltrami(u, metric)` with a
`phydrax.metrix.RiemannianMetric`. It does not accept a boundary component or
use ambient normals. See
[API → Metrix → Connections and intrinsic operators](api/metrix/connections.md)
and [API → Operators → Differential](api/operators/differential.md).

## Rough differential equations and log-ODE integration

Phydrax represents a finite-depth geometric driver with
`phydrax.stochastic.AbstractRoughControl`. `GeometricRoughPath` remains the
compact depth-2 representation. For arbitrary static depth, construct a
`LogSignatureControl` from fine piecewise-linear samples:

```python
import jax.numpy as jnp
import phydrax as phx


fine_times = jnp.linspace(0.0, 1.0, 5)
path_values = jnp.asarray(
    [
        [0.0, 0.0],
        [0.2, -0.1],
        [0.1, 0.3],
        [0.5, 0.4],
        [0.4, 0.8],
    ]
)
initial_state = jnp.asarray([1.0])


def vector_fields(time, state, args):
    del time, args
    return jnp.stack((0.2 * state, -0.1 * state), axis=-1)


control = phx.stochastic.LogSignatureControl.from_values(
    fine_times,
    path_values,
    depth=3,
    coarse_indices=(0, 2, 4),
    source_id="deterministic-depth-three",
)
```

Each coarse interval is aggregated exactly from the fine straight segments by
the tensor exponential and Chen multiplication. The truncated tensor logarithm
is then converted to standard-bracketed Lyndon coordinates. `fine_times`
records the source knots, `times` records the integration knots, and
`control_id` is a stable digest of the resolved control and its provenance.
The public `tensor_exponential`, `chen_multiply`, `tensor_logarithm`, and
`PrimitiveBasis` operations expose the same algebra for diagnostics.

These control objects retain interval provenance and solver semantics. For
statistical path features, streaming updates, ragged padding, or path kernels,
use the lighter-weight `path_signature`, `SignatureFeatures`,
`SignatureRecurrentCell`, and `SignaturePDEKernel` APIs instead. They share the
same tensor exponential, Chen product, tensor logarithm, and standard-bracket
Lyndon basis, but they do not manufacture rough-control provenance. See
[Signatures and path kernels](api/stochastic/signatures.md).

Define dynamics with the state-shaped convention
`(time, state, args) -> state.shape + (driver_dimension,)`:

```python
problem = phx.solver.RoughDifferentialProblem(
    vector_fields,
    initial_state,
    driver_dimension=2,
    geometry=phx.metrix.EuclideanStateGeometry(),
)
solution = phx.solver.solve_rough_differential(
    problem,
    control,
    solver=phx.solver.LogODE(),
)
```

Solver selection is object-based. `RoughEuler()` consumes level one,
`Davie()` consumes levels one and two, and `LogODE()` integrates the primitive
logarithmic vector field on every control interval with Phydrax's native
`solve_differential` engine (`Tsit5`, `PIDController` or `ConstantStepSize`, and
`OnlineBinomialAdjoint`). The result retains the solver object, stable
`solver_name` and resolved-configuration `solver_id`, canonical
`state_geometry_id`, interval `statuses`, and native temporal step `statistics`.
These identifiers also propagate into stochastic-trajectory metadata. The
classical Euler and Davie solvers retain their direct fixed-partition updates.

### Native temporal integration and optional Diffrax interop

Outside rough paths, ordinary, additive IMEX, stochastic, controlled, and delay
differential equations execute natively in JAX via `solve_differential`,
`solve_differential_ensemble`, `solve_controlled_differential`, `solve_delay`,
and `solve_delay_segmented` (`backend:native`, provenance
`solver:native:{Name}` and `temporal:native:{Name}`). Built-in native components
cover ERK (`Euler`, `Heun`, `ExplicitMidpoint`, `Ralston`, `Bosh3`, `Tsit5`,
`Dopri5`, `Dopri8`, `ReversibleHeun`), ESDIRK (`ImplicitEuler`,
`Kvaerno3`--`Kvaerno5`), ARK/IMEX (`KenCarp3`--`KenCarp5`, `Sil3`), partitioned
(`SemiImplicitEuler`, `LeapfrogMidpoint`), SSPRK (`SSPRK33`, `SSPRK54`),
geometric (`GeometricEuler`, `StormerVerlet`, `RKMK`, `CommutatorFreeSolver`,
`SRKMK`), and stochastic Runge--Kutta (`Euler`, `EulerHeun`, `ItoMilstein`,
`StratonovichMilstein`, `SRA1`, `ShARK`) solvers paired with
`ImplicitStagePolicy`/`StageJacobianReusePolicy`, native controllers
(`ConstantStepSize`, `StepTo`, `PIDController`, `ClipStepSizeController`),
continuous events (`DifferentialEvent`, `DifferentialEventCondition`,
`SteadyStateCondition`, `TemporalStatus`), adjoints (`OnlineBinomialAdjoint`
including unbounded `max_steps=None` with `checkpoints >= 1`,
`FrozenScheduleReplayAdjoint`, `ForwardModeAdjoint`, `BacksolveAdjoint`,
`ImplicitAdjoint`), local/dense interpolations, and `VirtualBrownianTree`.
`diffrax` (with transitive `lineax` and `optimistix`) is no longer a core
dependency; install `pip install "phydrax[diffrax]"` only when delegating to an
external `diffrax.AbstractSolver` via `solver=phx.solver.DiffraxMethod(...)`. See
[API → Solver → Differential equations](api/solver/differential.md).

The standard primitive bracket uses the Davie word convention:

$$
[V_u,V_v] = D V_v\,V_u - D V_u\,V_v.
$$

`LogODE` obtains these brackets recursively by JVP. Pass `explicit_fields=` to
`LogODE` when all primitive fields are already available. For a declared
linear system, use `LinearLogODE((A_1, ..., A_d))`; it constructs operator
commutators and applies the resulting exponential with
`matrix_exponential_action`. Linearity is never inferred from
`vector_fields`.

Drift and time-dependent fields require `joint_time=True` when constructing
the log-signature control. Time is prepended as channel zero, giving augmented
fields \((1,V_0)\) and \((0,V_i)\). For an autonomous linear joint-time
system, pass the drift operator first to `LinearLogODE`; time-dependent
operators require the general `LogODE`. The general solver integrates in
state-shaped local coordinates: each interval binds
`problem.geometry.local_retraction(state)`, pulls vector fields back through
that retraction, and retracts the terminal local coordinate.
This keeps `SpecialOrthogonalStateGeometry` states orthogonal with positive
determinant and `SymmetricPositiveDefiniteStateGeometry` states symmetric
positive definite at every saved control knot.

For a fractional Gaussian realization with Hurst index \(H\), a depth-\(N\)
log-ODE control requires

$$
H > \frac{1}{N+1}.
$$

Thus \(H=0.3\) requires depth at least three. `Davie()` still requires
\(H>1/3\), and `RoughEuler()` is the Young regime \(H>1/2\).

## Fractional operators

Phydrax includes a small set of fractional derivative operators, primarily for experimentation.

### Fractional Laplacian (integral estimator)

For $0<\alpha<2$, the fractional Laplacian in $\mathbb{R}^d$ can be written (up to a constant
$C_{d,\alpha}$) as a singular integral:

$$
(-\Delta)^{\alpha/2}u(x)
\propto \int_{\mathbb{R}^d}\frac{u(x)-u(y)}{\|x-y\|^{d+\alpha}}\,dy.
$$

`phydrax.operators.fractional_laplacian` implements a **truncated** ball estimator using offsets
$y=x+\xi$ with $\|\xi\|\le R$:

$$
\int_{B_R(0)} \frac{u(x)-u(x+\xi)}{\|\xi\|^{d+\alpha}}\,d\xi.
$$

The implementation excludes a small neighborhood $\|\xi\|\le\varepsilon$ to avoid the
singularity, and can optionally reduce variance for $\alpha>1$ by subtracting a first-order
correction involving $\nabla u$ (`desingularize=True`).

!!! warning
    The returned value is *not* normalized by $C_{d,\alpha}$, and the truncation radius $R$
    introduces a modeling choice. Use this operator with care and validate against known
    solutions.

### Grünwald–Letnikov (Monte Carlo / GMC)

For one-sided fractional derivatives (currently $\alpha\in(1,2)$), Phydrax provides a Monte Carlo
variant of a Grünwald–Letnikov discretization; see `fractional_derivative_gl_mc` and related
helpers on the API page.
