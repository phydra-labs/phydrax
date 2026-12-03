# Architectures

Common end-to-end model families (dense, separable, basis-edge, and complex-valued).

!!! note
    Key notes:

    - `MLP` is a standard feed-forward network with optional residual connection.
      Its keyword-only `dtype` (default `None`) selects the real floating dtype of
      every `Linear` parameter: hidden and final layers, RWF scales, biases and the
      residual projection. `dtype=jnp.float32` builds float32 parameters with x64
      enabled; `None` keeps the default initialization and values.
    - `ModifiedMLP` reuses two persistent input encoders in every hidden-layer
      gate to improve information flow through deep coordinate networks.
    - `KAN` replaces node activations with typed edge functions. It defaults to
      global orthogonal polynomials and supports fixed or trainable B-spline grids.
    - `FeynmaNN` builds complex hidden states with a sum-over-paths block.
    - `MLP`, `ModifiedMLP`, `KAN`, `FeynmaNN`, and `FNO` support `scan=True`
      to use a scan-over-depth execution path when topology is compatible.
    - `scan=True` is primarily a compile-time optimization for deeper repeated blocks.

## Continuum-electron amplitudes

`FermiNet` is a finite, nonperiodic molecular amplitude with a static spin
partition, rotation-invariant one/two-electron distance streams, full generalized
determinants, sparsity-aware scaled log envelopes with higher-order-correct
signed-log products and polynomial singular-term derivatives, a positive
physical decay floor, and stable signed linear determinant combination. It
returns `phydrax.operators.LogAmplitude` for
one configuration or a leading
batch. Same-spin exchanges are antisymmetric.

Finite electron/determinant counts are admitted by
`ElectronicVMCResourcePlan`, which records pair-stream and determinant work
against caller limits. This replaces the former global four-electron ceiling
without claiming unrestricted scaling. `PeriodicFermiNet` is the separately
named finite reciprocal-feature/twist-covariant amplitude.

`PfaffianJastrowAmplitude` represents finite paired-fermion states from a
caller-supplied dense skew pairing matrix and scalar complex Jastrow factor
under explicit particle and spatial dimensions. The native Pfaffian policy
owns skew validation, factorization, singularity, resource admission, and
derivative evidence; exact Pfaffian nodes are invalid sampling amplitudes
rather than silently repaired matrices.

`periodic_ferminet_incremental_target` and
`pfaffian_jastrow_incremental_target` bind these amplitudes to
single-coordinate Markov proposals. They use fixed-capacity native low-rank
solve state and signed-log ratios, retain singular components as explicitly
ineligible lanes, and take an exact full native rebase on any nonzero
structural-locality residual, capacity, conditioning, or status failure.
Numerical tolerance applies only to compact-factor/refresh evidence; it never
licenses an approximate target ratio. Target construction admits aggregate
cache/workspace over a declared maximum chain count. Accepted and rejected
caches follow the Markov acceptance mask; model-parameter changes use VMC
target rebinding.

::: phydrax.nn.quantum.FermiNet
    options:
        members:
            - __init__
            - __call__
            - envelope_decay

::: phydrax.nn.quantum.PeriodicFermiNet

::: phydrax.nn.quantum.PeriodicFermiNetCache

::: phydrax.nn.quantum.periodic_ferminet_incremental_target

::: phydrax.nn.quantum.JastrowSpinAmplitude

::: phydrax.nn.quantum.RestrictedBoltzmannAmplitude

::: phydrax.nn.quantum.AutoregressiveSpinAmplitude

::: phydrax.nn.quantum.SlaterJastrowAmplitude

::: phydrax.nn.quantum.PfaffianJastrowAmplitude

::: phydrax.nn.quantum.PfaffianJastrowCache

::: phydrax.nn.quantum.pfaffian_jastrow_incremental_target

::: phydrax.nn.quantum.CircuitAmplitude

::: phydrax.nn.quantum.TensorNetworkAmplitude

---

::: phydrax.nn.models.MLP
    options:
        members:
            - __init__
            - __call__

---
::: phydrax.nn.models.ModifiedMLP
    options:
        members:
            - __init__
            - __call__

## Residual and sinusoidal coordinate networks

`PirateNet` builds an optional Fourier embedding followed by residual blocks
whose trainable gates start at `alpha=0`. The initialized network therefore
follows its shallow encoder/readout path exactly; deeper branch parameters become
active as the gates move away from zero. This identity-start contract is explicit
and must be considered when inspecting branch gradients at initialization.

::: phydrax.nn.models.PirateNet
    options:
        members:
            - __init__
            - __call__

---

`SIREN` is not an `MLP` with a sine callable substituted for its activation.
Every hidden stage is a `SineLayer` with frequency-aware first/hidden
initialization, followed by a separately initialized affine readout.

::: phydrax.nn.models.SIREN
    options:
        members:
            - __init__
            - __call__

`python -m tools.pinn_model_benchmarks` provides the capacity-controlled
pointwise comparison against `MLP` and `ModifiedMLP`. Its manufactured suite
contains Poisson, Helmholtz, and nonlinear stationary Allen–Cahn equations and
records residual/boundary losses, derivative statistics, relative L2/H1 error,
compile and execution time, parameter counts, and available peak memory.
`--dtype float32` (with `--architectures mlp`) builds the model, training,
boundary and evaluation points in that dtype and records the observed workload
dtype; architectures without explicit-dtype construction are refused rather
than silently run at the default precision.

---

## Holomorphic coordinate models

`HolomorphicMLP` uses complex-affine maps and the entire exponential while keeping
all trainable leaves in real Cartesian coordinates. Each affine stage may remain
dense or declare one explicit low-rank factorization through `linear_ranks`.
Low-rank factors alter parameterization and effective matrix rank without changing
the model's Cauchy--Riemann construction.

Independent potential architectures compose through
`HolomorphicBranchBundle`. Same-coordinate multiplicative structure composes through
`HolomorphicProductPotential`, whose jets use exact Taylor-coefficient convolution.
The generic `Separable` model remains uncertified because arbitrary coordinate
factors, output activations, and real projection do not preserve holomorphicity.

Arbitrary `x`/`y` separation is not a holomorphic architecture. Safe separability
uses complex-linear weight factors, same-`z` holomorphic factors, independent output
branches, or problem-data coefficients multiplying a holomorphic query trunk.

::: phydrax.nn.models.HolomorphicMLP

---

## Convex potentials and port-Hamiltonian dynamics

`InputConvexNetwork` returns one scalar potential whose Hessian with respect to
the input is positive semidefinite by construction. Hidden-to-hidden and final
hidden weights use a positive parameter transform, and the supported activations
are convex and nondecreasing. `PartiallyInputConvexNetwork` accepts
`(context, convex_input)` and preserves convexity only in its second argument for
each fixed context.

With `input_monotonicity="nondecreasing"` every convex-input weight is also
positive-transformed, so the potential is nondecreasing in each convex-input
coordinate. Composed with convex features (for example squared norms of
equivariant channels) it stays convex in the underlying variable; an affine
feature of either sign enters as the pair `(l, -l)`. The certificate records
`input_monotonicity`, and tampered input weights are refused.

Both networks emit an `InputConvexCertificate` (capability `"input-convex"`)
through `input_convex_certificate()`. The certificate records the construction,
convex input and context sizes, activation, depth, and width; its
`certificate_id` is independent of parameter values because convexity holds for
every parameter value. Binding either network with `Domain.Model` attaches the
certificate to the domain function under `"input_convex_certificate"`;
arithmetic and other transforms that do not preserve convexity drop it.

::: phydrax.nn.models.InputConvexNetwork
    options:
        members:
            - __init__
            - __call__
            - gradient
            - hessian
            - input_convex_certificate

---

::: phydrax.nn.models.InputConvexCertificate

---

::: phydrax.nn.models.PartiallyInputConvexNetwork
    options:
        members:
            - __init__
            - __call__
            - convex_gradient
            - convex_hessian
            - input_convex_certificate

---

`FeatureNormPotential` constructs a scalar energy
`H(x) = 0.5 * ||phi(x)||^2 + beta * ||x||^2`. The strictly positive learned
`beta` gives a coercive quadratic tail without forcing `phi` to be injective or
the complete energy to have a unique minimum.

::: phydrax.nn.models.FeatureNormPotential
    options:
        members:
            - __init__
            - quadratic_coefficient
            - __call__

---

`PortHamiltonianVectorField` evaluates
`(J(x) - R(x)) grad(H(x)) + G(x) u + f(x)`; time integration remains
solver-owned. `J` is exactly skew-symmetric from `d * (d - 1) / 2` independent
coordinates. `R = L @ L.T` is positive semidefinite, or positive definite when
requested. Energy, interconnection, dissipation, control, and forcing may each be
separate `AbstractArrayModel` PyTree children. Omitting them preserves the
constant-matrix constructor and its state-only or `(state, control)` call
contract.

At fixed control, `energy_balance_residual` evaluates
`energy_rate + dissipation_rate - input_power`; it is zero up to floating-point
roundoff for the represented vector field. Control-conditioned energy is rejected
because this method differentiates only with respect to state, not along a
time-varying control path.

::: phydrax.nn.models.PortHamiltonianVectorField
    options:
        members:
            - __init__
            - __call__
            - interconnection_matrix
            - dissipation_factor
            - dissipation_matrix
            - control_map
            - energy_gradient
            - energy_rate
            - dissipation_rate
            - input_power
            - energy_balance_residual

The structured decomposition is independently implemented. Design motivation and
comparison points include the
[OnsagerNet-JAX repository](https://github.com/MLDS-NUS/onsagernet-jax), the
[OnsagerNet paper](https://arxiv.org/abs/2009.02327), and
[custom thermodynamics from deep learning](https://www.nature.com/articles/s43588-023-00581-5).

---
## Recurrent sequence models

All finite-dimensional recurrent models consume `phydrax.nn.layers.RecurrentBatch`.
This keeps padding, packed resets, case axes, physical time, and streaming
continuation independent of a particular cell family.

`RecurrentSequenceModel` wraps any `AbstractRecurrentCell`;
`BidirectionalRecurrentSequenceModel` reverses each valid reset-delimited segment
rather than the padded container. `LinearRecurrentModel` exposes serial or
associative execution of stable complex-diagonal `LinearRecurrentUnit` modes.
`SelectiveSequenceModel` stacks input-selective state-space blocks while retaining
the same recurrence and continuation contract.

`ArtificialLIFCell` plugs directly into `RecurrentSequenceModel`, optionally
with an existing learned readout. No spiking-specific runner or trainer is
needed:

```python
import jax.numpy as jnp
import phydrax as phx

cell = phx.nn.layers.ArtificialLIFCell(
    2, 8, time_constant_ms=10.0, dt_ms=1.0,
    reset_mode="subtract", surrogate="fast_sigmoid",
    surrogate_width=0.5, detach_reset=False,
)
model = phx.nn.models.RecurrentSequenceModel(cell)
batch = phx.nn.layers.RecurrentBatch(
    jnp.ones((6, 2)),
    jnp.ones((6,), dtype="bool"),
    time=jnp.arange(6, dtype=jnp.float32),  # milliseconds
)
spikes = model(batch)  # (6, 8), binary; first physical node emits zero
carry = model.evaluate_with_state(batch)
continuation = phx.nn.layers.RecurrentBatch(
    jnp.ones((3, 2)),
    jnp.ones((3,), dtype="bool"),
    time=jnp.arange(6, 9, dtype=jnp.float32),
)
later = model(
    continuation,
    initial_state=carry.final_state,
    initial_context=carry.final_context,
)
```

The state pair contains membrane and the previous recurrent spike. The
physical-time runner supplies zero duration at segment starts, so the initial
node does not charge the membrane; when no times are provided, `dt_ms` advances
every step instead. These are different declared sampling conventions.
`return_mode="final"` selects the last valid emitted spike, not the membrane.
For membrane-dependent objectives, use `evaluate_with_state(...).states[0]`.
Packed resets, padding, native case axes, and chunk continuation keep their
usual meanings, including inside `StackedRecurrentCell`.

Training differentiates a custom-JVP **surrogate estimator** of the hard spike,
not a continuous-time physical event sensitivity. Reset-gradient propagation
versus detachment is explicit and changes only derivatives. Model weights and
optional readout arrays can be selected with `eqx.partition(model,
eqx.is_inexact_array)` and optimized using existing `phydrax.optim` workflows;
LIF timing and threshold/reset configuration remain fixed.
See [artificial recurrent spiking](layers.md#artificial-recurrent-spiking) for
the held-drive equations, surrogate slope formulas, and zero-duration contract.

Run `python -m examples.artificial_lif_temporal_learning` for a deterministic
teacher/student temporal smoke. It learns recurrent/input weights and bias
against cumulative spike-trajectory error using `StochasticAdam`, reports the
actual initial/final loss and optimizer status, and checks full versus streamed
predictions. It is intentionally an example, not a heavy training unit test or
a generalization benchmark. The separate
`python -m tools.artificial_lif_benchmarks --quick` command measures forward and
surrogate-backward sequence scaling without training.

::: phydrax.nn.models.RecurrentSequenceModel
    options:
        members:
            - __init__
            - evaluate_with_state
            - __call__

---

::: phydrax.nn.models.BidirectionalRecurrentSequenceModel
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.models.LinearRecurrentModel
    options:
        members:
            - __init__
            - evaluate_with_state
            - __call__

---

::: phydrax.nn.models.SelectiveSequenceModel
    options:
        members:
            - __init__
            - evaluate_with_state
            - __call__

### Recurrent weight-space functions

`WeightSpaceRecurrentModel` evolves only an explicit real
`ParameterSubspace` of a callable root model. A diagonal stable recurrence acts
on its canonical packed vector; `FunctionalStateDecoder` reconstructs the root
model at each state and evaluates it on coordinates. The frozen complement is
preserved exactly, and no dense parameter-space transition is allocated.

::: phydrax.nn.models.FunctionalStateDecoder
    options:
        members:
            - __init__
            - reconstruct
            - __call__

---

::: phydrax.nn.models.WeightSpaceRecurrentModel
    options:
        members:
            - __init__
            - parameter_trajectory
            - evaluate_final
            - __call__

---

## Polyconvex constitutive potentials

`DeformationGradientMinors` constructs polynomial `F`, `cof(F)`, and `det(F)`
coordinates in two or three dimensions without matrix inversion.
`PolyconvexPotential` composes those minors with an `InputConvexNetwork`; the
stored energy is therefore convex in the lifted minors and polyconvex in `F` by
construction.

Polyconvexity alone does not imply frame indifference, material symmetry,
coercivity, orientation preservation, a stress-free reference, or agreement
with data. Those remain explicit constitutive-model responsibilities.

::: phydrax.nn.models.DeformationGradientMinors
    options:
        members:
            - __init__
            - cofactor
            - determinant
            - __call__

---

::: phydrax.nn.models.PolyconvexPotential
    options:
        members:
            - __init__
            - lifted_energy
            - first_piola_stress
            - material_tangent
            - __call__

---

---


::: phydrax.nn.models.KAN
    options:
        members:
            - __init__
            - __call__

`edge_basis` accepts one shared basis or one basis per layer. By default the
spline basis uses an open-uniform grid on `[-1, 1]`, Greville-abscissa identity
initialization, compact support, and a basis-specific Sobolev regularizer:

```python
import phydrax as phx

basis = phx.nn.models.BSplineEdgeBasis(degree=3, num_intervals=8)
model = phx.nn.models.KAN(
    in_size=2,
    out_size="scalar",
    width_size=32,
    depth=3,
    edge_basis=basis,
    scan=True,
)
```

An explicit nonuniform fixed grid uses the same basis contract:

```python
grid = phx.nn.models.BSplineGrid(
    [-1.0, -1.0, -1.0, -0.6, -0.1, 0.45, 1.0, 1.0, 1.0],
    2,
)
basis = phx.nn.models.BSplineEdgeBasis(grid=grid, regularization_order=1)
```

Knot arrays remain fixed under ordinary optimizer partitioning. A supplied grid
determines the degree and coefficient count; `num_intervals` is only valid for
the open-uniform convenience construction. Sobolev quadrature follows every
positive knot span, including nonuniform and repeated-knot grids.

One independent fixed grid per layer input channel is realized without changing
the dense coefficient-array contract:

```python
basis = phx.nn.models.BSplineEdgeBasis(
    degree=3,
    num_intervals=8,
    per_input=True,
)
```

Every outgoing edge associated with one input channel shares that channel's
grid. `BSplineGridBank` requires a homogeneous degree, knot count, positive-span
count, and active interval, so repeated hidden layers remain scan-compatible.
Use `KANGridAdaptationPlan(per_input=True)` to estimate each input grid from its
own normalized activation marginal. The returned report aligns every transferred
grid with `paths` and `input_indices`; `None` denotes one layer-shared transfer.
Adaptation preserves coefficient count, projects learned edge functions into the
new basis, returns a new model, and never mutates the source model.

Trainable fixed-count knots are an explicit alternative:

```python
grid = phx.nn.models.TrainableBSplineGrid.open_uniform(
    3,
    8,
    minimum_span=1e-3,
)
basis = phx.nn.models.BSplineEdgeBasis(
    grid=grid,
    knot_entropy_weight=1e-4,
    knot_neighbor_weight=1e-4,
)
```

`TrainableBSplineGrid` keeps both endpoints and their open-knot multiplicities
fixed. A softmax allocation of live span logits preserves strict ordering,
fixed coefficient count, and the configured physical minimum span. Span
routing is discrete and receives no tangent; basis arithmetic, knot
denominators, dynamic Sobolev quadrature, JVPs, VJPs, and Hessians retain knot
tangents within the selected span. Entropy and neighboring log-span penalties
discourage collapsed or violently alternating grids.

Trainable grid logits are ordinary optimizer parameters. Coefficients and logits
may be updated jointly, but alternating coefficient and lower-rate knot phases
are safer for stiff PDE losses. `adapt_kan_grids` intentionally rejects
trainable grids: quantile regridding is a pure between-phase structural
operation, whereas trainable knots are same-structure optimizer state.
Trainable per-input grid banks are not supported.

Fixed polynomial-spline edges can also change coefficient count between optimizer
phases. Refinement consumes nonnegative per-positive-span indicators keyed by
`(layer, output, input)` and applies one global knot budget:

```python
import jax.numpy as jnp

refined, refinement = phx.nn.models.refine_kan_edges(
    model,
    {(0, 3, 1): jnp.asarray([0.1, 0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])},
    budget=1,
)
coarsened, coarsening = phx.nn.models.coarsen_kan_edges(
    refined,
    {(0, 3, 1): 1e-6},
    budget=1,
)
```

`refine_kan_edges` ranks indicators globally, inserts the midpoint of each
selected positive span, and transfers the represented function exactly by
Boehm knot insertion. `coarsen_kan_edges` tries each removable interior knot
and accepts the best projection only when its coefficient-specific absolute
L2 error certificate is within the requested tolerance. Both operations are
pure and return aligned `KANCapacityAdaptationReport` diagnostics.

Capacity is allocated only to selected scalar edges. Internally,
`KANEdgeBlock` groups edges with identical grids into homogeneous dense arrays;
this avoids padding every edge to the largest coefficient count. Repeated
hidden layers remain scan-compatible when their resulting block layouts match.
Otherwise `scan=True` safely falls back to the ordinary layer loop. Structural
adaptation invalidates shape-dependent optimizer state, so perform it between
training phases and initialize fresh optimizer state for the returned model.
The structural API intentionally rejects trainable-knot, rational-spline, and
non-spline edges.

Positive-weight rational B-spline edges are available when a quotient is
materially more parameter-efficient than an ordinary spline:

```python
basis = phx.nn.models.RationalBSplineEdgeBasis(
    degree=3,
    num_intervals=5,
    maximum_log_weight=4.0,
)
model = phx.nn.models.KAN(
    in_size=2,
    out_size="scalar",
    width_size=32,
    depth=1,
    edge_basis=basis,
)
```

Each edge owns `RationalBSplineEdgeParameters(control_values,
raw_log_weights)`. Bounded log-weights are centered along the coefficient axis
before exponentiation, removing the otherwise unidentifiable global weight
scale while guaranteeing positive finite denominators. Zero raw log-weights
reduce exactly to an ordinary polynomial B-spline, including identity
initialization.

The basis regularizes the Sobolev energy of the rational output itself, not the
numerator and denominator separately. Optional log-weight magnitude,
neighbor-variation, and denominator-floor terms control identifiability and
conditioning. Value, parameter-gradient, Jacobian, Hessian, and homogeneous
scan paths accept the structured edge-parameter PyTree. Rational edges support
fixed shared grids and fixed per-input grid banks; trainable knots and explicit
quantile regridding remain separate polynomial-spline policies.

With `use_tanh=False`, values are inclusively clamped to the canonical interval:
exact endpoints retain the one-sided edge derivative, while strictly exterior
inputs have zero derivative.

---

::: phydrax.nn.models.AbstractEdgeBasis

---

`OrthogonalPolynomialEdgeBasis` stores coefficients in ascending degree under
the standard Chebyshev-T, Legendre, physicists' Hermite, probabilists' HermiteE,
or Laguerre convention. Identity and default affine initialization are converted
through the selected family's convention, so every supported family represents
the same physical affine map rather than merely assigning its degree-one slot.

::: phydrax.nn.models.OrthogonalPolynomialEdgeBasis
    options:
        members:
            - __init__

---

::: phydrax.nn.models.BSplineGrid
    options:
        members:
            - __init__

---

::: phydrax.nn.models.BSplineGridBank

---

::: phydrax.nn.models.TrainableBSplineGrid

---

::: phydrax.nn.models.KANGridAdaptationPlan

---

::: phydrax.nn.models.KANGridAdaptationReport

---

::: phydrax.nn.models.adapt_kan_grids

---
::: phydrax.nn.models.KANEdgeBlock

---

::: phydrax.nn.models.KANCapacityAdaptationReport

---

::: phydrax.nn.models.refine_kan_edges

---

::: phydrax.nn.models.coarsen_kan_edges

---

::: phydrax.nn.models.RationalBSplineEdgeParameters

---

::: phydrax.nn.models.RationalBSplineEdgeBasis

---

::: phydrax.nn.models.BSplineEdgeBasis
    options:
        members:
            - __init__

---

::: phydrax.nn.models.FeynmaNN
    options:
        members:
            - __init__
            - __call__

---

## Diagonal state-space mixer

`DiagonalStateSpaceMixer` is Phydrax's sole generic state-space sequence mixer.
It is one public class with explicit integration and execution policies, not a
collection of architecture-name aliases or hidden method substitutions. Its
stable `method_id` records the selected exact integration/execution policy.

Each of the `state_size` stored complex modes represents an implicit conjugate
pair, so the equivalent real state-space order is `2 * state_size`. A stored
pole is `-(softplus(raw_decay) + min_decay) + i * frequency`; its real part is
therefore strictly negative by parameterization, without clipping or
post-update repair. Conjugate-paired input and output maps guarantee real
outputs. `continuous_poles()` returns both members of every pair, while
`decay_rates()` exposes the positive rates.

The mixer consumes samples at physical, nondecreasing time nodes. Its state at
the first node is `initial_state`, or zero when none is supplied. Every later
state uses exact continuous-time diagonal discretization for that interval, so
irregular and repeated time steps are represented directly:

- `input_integration="zoh"` holds the left-endpoint input over the interval;
- `input_integration="linear"` exactly integrates the endpoint linear
  interpolant;
- `discretize(delta_time)` returns the exact diagonal transition and its
  left/right input coefficients.

The model records `discretization="exact"` and `approximation="none"`. These
fields describe the continuous-to-discrete step; they do not claim that a
learned finite-dimensional state model exactly represents an unknown physical
system.

!!! example
    ```python
    import jax
    import jax.numpy as jnp
    import phydrax as phx

    times = jnp.asarray([0.0, 0.15, 0.6, 1.0])
    values = jnp.sin(times)
    valid = jnp.asarray([True, True, True, False])

    mixer = phx.nn.operator.architectures.DiagonalStateSpaceMixer(
        in_channels="scalar",
        out_channels="scalar",
        state_size=16,
        input_integration="linear",
        execution="associative",
        key=jax.random.key(0),
    )
    mixed = mixer(values, times, mask=valid)
    recurrent = mixer.recurrent(values, times, mask=valid)
    assert jnp.allclose(mixed, recurrent)
    assert mixed[-1] == 0.0
    ```

Raw calls accept `mixer(values, times, ...)`, `(values, times)`, or
`(values, times, mask)`. Scalar samples have shape
`case_shape + (sequence_length,)`; multichannel samples have shape
`case_shape + (sequence_length, in_channels)`. Shared or case-specific times
and masks retain the same physical case axes. A mask must describe a valid
prefix: invalid suffix nodes neither advance the state nor produce output.
Interior holes and invalid-to-valid transitions are rejected rather than
filled, interpolated, or repaired.

### Execution and dense reference

`execution="recurrent"` applies the exact affine interval transitions with a
`jax.lax.scan` whose work is linear in sequence length. `"associative"` composes the
same transitions with `jax.lax.associative_scan`; it changes the evaluation
schedule, not the discretization or model. Either policy can be selected at
construction or overridden for a call. The two routes have the same
mathematical transition semantics, subject to ordinary floating-point
reassociation.

`direct_convolution(...)` is a dense analytic reference over the same
variable-step transitions, masks, and initial state. It is not a scalable
fallback. It rejects a sequence longer than `max_direct_length` (2048 by
default) and directs the caller to recurrent or associative execution.

### `OperatorBatch` semantics and limitations

The mixer also accepts a typed `OperatorBatch`, preserving its named physical
case axes, time coordinates, source mask, and query mask. It requires exactly
one one-dimensional temporal source selected by `source_key` (or the batch's
only source), exactly one query, and coincident source/query sample shapes and
physical time nodes. Every valid query node must have a valid source node.

This is intentionally a sequence mixer, not a source-to-arbitrary-query
operator: arbitrary source/query resampling, multiple query sets, multidimensional
sample grids, and non-prefix source masks are unsupported. A query mask may select
only valid coincident source nodes. `OperatorBatch` supplies times and masks, so
raw sequence overrides and a custom initial state are rejected on that call path.
The source/query checks do not silently alter
coordinates, masks, or IDs.

::: phydrax.nn.operator.architectures.DiagonalStateSpaceMixer
    options:
        members:
            - __init__
            - __call__
            - method_id
            - decay_rates
            - continuous_poles
            - discretize
            - recurrent
            - associative
            - direct_convolution

---
## Selective state-space mixer

`SelectiveStateSpaceMixer` keeps the latent transition affine in state while
making its positive time scale, input injection gate, and readout gate depend on
the observed input. It therefore reuses the same serial and associative affine
recurrence substrate as the diagonal baseline rather than introducing a second
execution convention.

Physical schedules are mandatory. `input_integration="zoh"` or `"linear"`
selects exact interval integration for the corresponding input interpolant.
Raw sequence calls may provide `reset=True` at a valid node to begin a new packed
segment from the declared initial state. Padding preserves state and emits zero;
a valid node after padding must declare a reset. The `OperatorBatch` path remains
coincident-source/query and does not infer segment resets.

`training_delta_range=(minimum, maximum)` records the physical interval range
used during fitting. `evaluate_with_diagnostics(...)` reports observed physical
and learned effective step ranges, interval and segment counts, and the fraction
of continuation intervals outside that range. These are diagnostics, not
automatic clipping or a guarantee of extrapolation accuracy.

::: phydrax.nn.operator.architectures.SelectiveStateSpaceMixer
    options:
        members:
            - __init__
            - __call__
            - method_id
            - decay_rates
            - recurrent
            - associative
            - evaluate_with_diagnostics

---

::: phydrax.nn.operator.architectures.SelectiveStateSpaceDiagnostics

---
## Recurrent operator adapters

`LinearRecurrentOperator` adapts a stable `LinearRecurrentUnit` to one named
ordered `OperatorBatch` source. It requires coincident source/query samples:
coordinates establish ordering only, not a continuous-time invariance claim.
Serial and associative evaluation implement the same recurrence, while masks
retain the canonical valid-prefix semantics.

`WeightSpaceOperator` consumes an ordered observation history, evolves one
declared `ParameterSubspace` of a callable coordinate model, and decodes the final
parameter state on an independent query set. This separates observation-time
order from query geometry, but the selected finite-dimensional root-model
subspace remains an explicit approximation.

::: phydrax.nn.operator.architectures.LinearRecurrentOperator
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.WeightSpaceOperator
    options:
        members:
            - __init__
            - evaluate_trajectory
            - __call__

---



## Neural operators

PhydraX neural operators consume a canonical `OperatorBatch`, not an unlabeled
tensor convention. A batch separates:

- one or more source functions (`FunctionSamples`);
- source coordinates, quadrature weights, and masks;
- an independent query discretization;
- named physical-case axes.

Tensor grids use `OperatorAxis`; point clouds use explicit coordinates. This keeps
quadrature, periodicity, basis identity, masks, and source/query separation intact
through model dispatch. `Domain.Model(...)` builds this view automatically for
coord-separable domain batches. Models can also be called directly with an
`OperatorBatch`.

For a batch with `case_shape = C` and one source with `sample_shape = S`,
scalar source values have shape `C + S`; vector fields add one final channel
axis, `C + S + (channels,)`. Tensor grids store shared one-dimensional
`OperatorAxis` objects and have `S = (n_1, ..., n_d)`. Point clouds instead
store coordinates with shape `S + (coord_dim,)` when shared, or
`C + S + (coord_dim,)` when geometry varies by case. Quadrature and masks have
shape `S` or `C + S`. Queries normally set `values=None` and follow the same
geometry rules. `case_axes` names every dimension of `C`; it never includes
sample or channel axes. CAD-native operators also accept `NURBSPatchSamples`
inputs in `OperatorBatch.inputs` (narrowed with `OperatorBatch.nurbs_input` or
`OperatorBatch.function_input`), carrying padded rational control nets, knots,
degrees, patch masks, and optional physical patch measures directly.

Masks are mathematical metadata, not merely a padding optimization: a false
source entry contributes zero measure, and a false query entry is restored as
zero in model output. On irregular meshes, supply physical cell/volume/boundary
quadrature rather than relying on the point-cloud fallback of unit weights.
Measure-aware attention and integral operators otherwise approximate a
counting-measure operator whose result changes with sampling density.
`GreenKernelOperator` is stricter and rejects missing physical quadrature on
both its volume and boundary sources.

---

::: phydrax.nn.operator.FunctionSamples

---

::: phydrax.nn.operator.OperatorBatch

### Field and query value ports

`OperatorFieldSpec.value_port()` derives the canonical `ValuePort` of a field's
physical value from its declared name, channels, component names, dimension,
representation, affine normalization, and cochain/tensor/Clifford layout; tensor and
Clifford fields keep their packed channel axis. `OperatorQuerySpec.value_port()`
describes one query coordinate point by its coordinate components and, when
declared, their dimensions.

`OperatorQuerySpec.quadrature` is an explicit measure requirement, not a request
to reinterpret one representation as another:

| Policy | Admission requirement |
|---|---|
| `"unused"` | No quadrature is consumed by the declared contract. |
| `"optional"` | Explicit scalar quadrature may be supplied but is not required. |
| `"physical_required"` | Actual physical scalar quadrature weights must be present. |
| `"native_pairing_required"` | Sampled cells must carry an admitted native `CochainDiscretization` pairing through typed `GraphIR.cochain_bindings`. |

The native policy accepts diagonal and full sparse positive-definite Gram
pairings. A graph carrying only cell dimensions or a positive diagnostic
diagonal is insufficient. `physical_required` is still a scalar-quadrature
requirement: it is not silently satisfied by an unrelated native pairing.
Eager admission checks concrete native validity. During JIT tracing, a validity
predicate is deferred, not certified true merely because it is traced. Current
native SPD evidence is forced by device guards on graph action returns, cochain
residual outputs, and neural predictions, including self-only route models.


::: phydrax.nn.operator.OperatorFieldSpec
    options:
        members:
            - value_port

---

::: phydrax.nn.operator.OperatorQuerySpec
    options:
        members:
            - value_port

### Learned eigenspace predictions

A neural operator should emit trial-space channels rather than mode-indexed
eigenvectors. `operator_trial_subspace` lowers one unbatched
`FunctionSamples.values[..., mode]` prediction into the physical vector-space
coordinates, honoring the support mask. `rayleigh_ritz_from_samples` applies
the physical operator and metric, solves the reduced pencil, and reports
full-space residuals. `warm_started_eigensolve_from_samples` additionally feeds
the certified Ritz vectors to the selected native eigensolver.

The adapter does not reinterpret quadrature weights: the eigenproblem vector
space and metric own that pairing. Per-case predictions must be sliced before
lowering, and the flattened value shape must exactly match the physical space.

::: phydrax.nn.operator.OperatorTrialSubspace

---

::: phydrax.nn.operator.operator_trial_subspace

---

::: phydrax.nn.operator.rayleigh_ritz_from_samples

---

::: phydrax.nn.operator.warm_started_eigensolve_from_samples

### Learned numerical corrections

Learned numerical components propose a correction or trial space; native
linear algebra owns the solve and its original residual. For an
operator-informed coarse space, lower physical basis fields with
`prepare_operator_subspace_correction`. The call requires the model and solver
`DiscreteFieldSpace` values plus an explicit `FieldTransfer`, applies that
transfer to every basis column, rejects rank loss, and returns an ordinary
`SubspaceCorrectionTerm`. Its restriction is the Hilbert adjoint of the final
prolongation, not an assumed coordinate transpose or reverse interpolation.
Compose the term through the existing additive, multiplicative, or multigrid
builders. A finite-rank coarse term alone is not a full positive-definite
preconditioner.

Direct residual correction uses `OperatorCorrectionBinding`. The binding fixes
one task-bound `TrainedOperator`, unbatched template, solver/model field spaces,
residual and correction transfers, named task fields, and condition-domain
identities. Prepared evaluation replaces only the residual source while
reusing all static geometry and applying the trained dimensionalization,
normalization, dtype, and output pipeline exactly once. The first production
contract is deterministic, keyless, unsharded inference.

`TrainedOperatorPreconditionerBuilder` deliberately certifies stationarity but
not linearity, self-adjointness, or positive definiteness. Use it with
right-preconditioned `FGMRES`; the native planner rejects it under methods that
require a fixed linear or SPD action. Individual preconditioner applications
need not decrease the residual. Final convergence is determined only from the
original discretized operator.

Targetless correction training reuses `SpectralPDEResidualLoss`,
`CochainResidualLoss`, or another explicit physical residual term.
`prepare_operator_residual_corpus` collates valid solver residual cases into an
immutable, targetless, stop-gradient dataset whose identity includes the
runtime binding, loss, task, source artifacts, and per-case provenance. Solver
trajectory collection remains outside `fit_operator`; every recollection
produces a new corpus and model artifact.

::: phydrax.nn.operator.OperatorSubspaceCorrection

---

::: phydrax.nn.operator.prepare_operator_subspace_correction

---

::: phydrax.nn.operator.OperatorCorrectionBinding

---

::: phydrax.nn.operator.PreparedOperatorCorrection

---

::: phydrax.nn.operator.OperatorCorrectionCost

---

::: phydrax.nn.operator.TrainedOperatorPreconditioner

---

::: phydrax.nn.operator.TrainedOperatorPreconditionerBuilder

---

::: phydrax.nn.operator.training.OperatorResidualCorpus

---

::: phydrax.nn.operator.training.prepare_operator_residual_corpus



### Engine contract and package ownership

`AbstractOperatorModel` is the public base for native and third-party PhydraX
engines. It implements the canonical `OperatorModel` contract, including named
output specifications, configured capabilities, validated evaluation, and a
prevalidated execution path used by training and compiled inference. Architecture
implementations are grouped by representation—spectral, geometric, attention,
conditioning, dynamics, and probabilistic—behind the stable
`phydrax.nn.operator.architectures` facade.

Portable third-party engines register a root `phydrax.OperatorArchitectureCodec`
with `phydrax.register_operator_architecture_codec` under an explicitly
versioned architecture ID, bound to one exact model type (see
[Identity, revisions, and plugin registration](../phydrax.md#identity-revisions-and-plugin-registration)).
A codec may provide configuration encode/decode functions; artifacts persist
that identity rather than a Python defining-module path.

::: phydrax.nn.operator.OperatorModel

---

::: phydrax.nn.operator.AbstractOperatorModel

### Reusable state, multi-query batches, and physical branches

`AbstractEncodedOperatorModel` separates source encoding from query decoding.
The encoded state can be reused across independent query sets or streamed
chunks, but concrete models own the state's schema.

`OperatorBatch.queries` associates one source mapping with any number of named
query discretizations. Each query retains its own coordinates, quadrature, mask,
and topology. `OperatorPrediction.fields` binds each named output to its query by
`OperatorFieldBatch.query_name`; no positional multi-query adapter or implicit
model dispatch is involved.

Context strategies make fixed-capacity state construction reusable:

- `LearnedTokenContext` creates an abstract trainable token bank;
- `PooledGeometryContext` performs deterministic measure-weighted pooling;
- `SampledAnchorContext` retains selected physical locations, masks, and
  measures.

`OperatorBranchGraph`, `OperatorBranchSpec`, and `BranchInteractionSpec` define
typed conditioning/prediction branches and a static directed interaction
schedule. `apply_branch_interactions` applies each stage synchronously, so
opposite directed edges read the same pre-stage state.

`DifferentialFieldDecoder` wraps a pointwise coordinate model and derives
gradients, curl, rotated gradients, or symmetric gradients.
`DifferentialNormalization` converts normalized Jacobians back to physical
units; `LinearDifferentialTransform` exposes an explicit validated coefficient
map. This decoder is pointwise and is not an `OperatorBatch` query decoder.

::: phydrax.nn.operator.AbstractEncodedOperatorModel

---

::: phydrax.nn.operator.LearnedTokenContext

---

::: phydrax.nn.operator.PooledGeometryContext

---

::: phydrax.nn.operator.SampledAnchorContext

---

::: phydrax.nn.operator.OperatorBranchSpec

---

::: phydrax.nn.operator.BranchInteractionSpec

---

::: phydrax.nn.operator.OperatorBranchGraph

---

::: phydrax.nn.operator.apply_branch_interactions

---

::: phydrax.nn.models.DifferentialNormalization

---

::: phydrax.nn.models.LinearDifferentialTransform

---

::: phydrax.nn.models.DifferentialFieldDecoder

### Production sampling and streamed inference

Large operator datasets need not be materialized as one `OperatorBatch`.
`CallbackOperatorCaseSource` separates lightweight geometry metadata from
selective case reads. `AnchorQuerySamplingPolicy` chooses fixed, random, or
weighted source anchors and query points, while `read_operator_case_batch`
preserves case-axis names, masks, coordinates, and the selected physical
measure.

Every `OperatorCaseSource` also exposes a stable `content_fingerprint`.
In-memory sources derive and cache it from input and target values, coordinates,
quadrature, masks, axes, topology, output specifications, case IDs, and ordered
provenance. Callback sources require the adapter to supply an immutable,
versioned digest; a recommended digest covers adapter version, immutable
dataset revision, and file or object checksums. Fingerprint lookup must not call
either reader. `background_read_safe=True` is a separate, explicit declaration
that one producer thread may invoke the readers; it is not part of logical
dataset identity.

For inference on query sets larger than device memory,
`ArrayOperatorQuerySource` and the callback query-source interface expose
fixed-capacity chunks. `decode_query_chunks` encodes an
`AbstractEncodedOperatorModel` once, pads only the final query chunk, compiles a
shape-stable decoder, and writes through an `OperatorPredictionSink`.
`ArrayPredictionSink` collects an in-memory result; `NpyPredictionSink` writes
the same ordered chunks incrementally. These APIs and protocols are owned by
`phydrax.nn.operator.training`.

::: phydrax.nn.operator.AnchorQuerySamplingPolicy

---

::: phydrax.nn.operator.CallbackOperatorCaseSource

---

::: phydrax.nn.operator.read_operator_case_batch

---

::: phydrax.nn.operator.training.ArrayOperatorQuerySource

---

::: phydrax.nn.operator.training.ArrayPredictionSink

---

::: phydrax.nn.operator.training.decode_query_chunks

### Fourier and basis operators

`FNO` is the canonical N-dimensional implementation. Its required `n_modes`
sequence selects the spatial dimensionality and retained modes per axis. It includes:

- learned positive and negative mode blocks in every full-FFT dimension;
- native leading case axes;
- coordinate embeddings, residual blocks, channel normalization, and optional
  nonperiodic padding;
- dense, CP, and Tucker spectral weights;
- active-mode curricula and multiscale spectral branches;
- loop/scan execution parity.

`HOFNO` is an experimental-tier periodic-grid variant for nonlinear maps with
explicit polynomial Fourier-mode interactions. Each block projects the hidden
field into `interaction_order` factors, multiplies them pointwise, applies a
depthwise or dense Fourier multiplier, and then applies a pre-RMSNorm
feed-forward residual update. The default `aliasing="dealiased"` path
Fourier-oversamples every factor before multiplication and handles even-grid
Nyquist coefficients explicitly; `"collocation"` is an intentional
paper-style aliasing ablation. `factor_bias=False` makes the interaction
homogeneous of exactly the configured degree, while `factor_bias=True` permits
lower-degree terms.

HOFNO deliberately has a narrower contract than FNO: one all-valid source,
coincident source/query discretizations, uniformly spaced periodic tensor axes,
and one to three spatial dimensions. Nonperiodic domain padding is rejected
rather than conflated with nonlinear de-aliasing. Coordinate embeddings remain
an explicit opt-in. `interaction_order=1` is the controlled backbone for
order-ablation studies, not an alias for the stable `FNO` architecture.

`BasisSpectralConvND` provides quadrature-projected Fourier, sine, cosine, and
Legendre policies for nonperiodic or nonuniform tensor axes.

`SpectralConvND(..., dtype=...)` builds its dense or factorized spectral weights
in the complex companion of one real floating dtype (`complex64` for
`float32`), and its `maximum_parameter_bytes` check counts that storage; `None`
keeps the default weights and the default 16-byte complex accounting. `FNO`
and other spectral architectures do not forward a construction dtype.

Periodic grid reconstruction is shared across spectral architectures and public
array-level evaluation. `phydrax.signal.fourier_resample` transfers explicit
spatial axes to aligned or period-shifted uniform grids.
`sample_fourier_grid` evaluates paired arbitrary coordinates with exact direct
or bounded chunked nonuniform Fourier execution. Both preserve channel-last
fields and leading case axes; the point sampler also accepts physical uniform
axis nodes and periods.

::: phydrax.signal.fourier_resample

---

::: phydrax.nn.layers.sample_fourier_grid

---

::: phydrax.nn.operator.architectures.FNO
    options:
        members:
            - __init__
            - __call__
            - with_active_modes

---
::: phydrax.nn.operator.architectures.HOFNO
    options:
        members:
            - __init__
            - __call__
            - with_active_modes

---



::: phydrax.nn.operator.architectures.SpectralConvND
    options:
        members:
            - __init__
            - __call__
            - with_active_modes

---

::: phydrax.nn.operator.layers.BasisSpectralConvND
    options:
        members:
            - __init__
            - __call__


#### Implicit, axial, wavelet, and manifold variants

`IFNO` reuses one learned Fourier update for a statically bounded number of
fixed-point iterations. `evaluate_with_diagnostics` returns an
`IFNOConvergence` record for the final update; the tolerance reports convergence
but does not terminate compiled execution early. `AxialFactorizedFNO` instead
applies learned one-axis spectral transforms sequentially. Both retain FNO's
tensor-grid and coincident source/query requirements. Axial factorization lowers
the multidimensional transform cost but omits simultaneous cross-axis spectral
mixing within one transform.

`WaveletNeuralOperator` (WNO) owns a shape-independent
`DiscreteWaveletTransform`. Its constructor fixes the number of transformed
axes, wavelet families, decomposition depth, boundary rules, and learned
subband topology—not the current sample counts. The same WNO object can execute
on multiple compatible uniform coincident grids; JAX may compile once for each
new array shape. `MultiwaveletOperator` (MWT) applies the same principle to a
strictly one-dimensional Alpert polynomial transform. It pads the current point
count to the required dyadic cell multiple and crops exactly during synthesis.
Neither architecture is an arbitrary-point decoder: source and query axes must
remain identical, uniform, and coincident.

Both transforms return `MultiresolutionCoefficients`: one coarsest scaling array,
then detail levels ordered coarsest to finest. Tensor-wavelet detail bands use
lexicographic low/high labels with the all-low band omitted. Reconstruction
metadata travels with the coefficient PyTree, and synthesis rejects coefficients
from a different plan. Boundary names are exact: `"periodization"` is critically
sampled circular extension, `"symmetric"` is symmetric reflection, and `"zero"`
is zero extension.

`ManifoldSpectralOperator` projects through a supplied
`phydrax.discretization.SpectralDecomposition`. Source and optional target plans
must share an aligned `ModalTransform` and compatible operator groups. A target plan permits
cross-discretization, not arbitrary query coordinates or independently remeshed
manifolds with unresolved eigenbasis alignment.

`SpectralDecomposition.from_stiffness(K, M, ...)` uses the finite-element
convention \(K\succeq0\), \(M\succ0\) and solves \(K v=\lambda M v\).
`phx.graph.spectral_discretization_from_triangle_mesh(mesh, ...)` assembles
cotangent stiffness and lumped mass directly from a `TriangleMesh`; no provider
wrapper is required. Large sparse problems compute only the requested low modes,
while small or nearly full spectra use a dense solve. Repeated eigenvalues are
grouped as one eigenspace for basis-gauge-safe spectral mixing.

::: phydrax.nn.operator.architectures.IFNO
    options:
        members:
            - __init__
            - __call__
            - evaluate_with_diagnostics

---

::: phydrax.nn.operator.architectures.IFNOConvergence

---

::: phydrax.nn.operator.architectures.AxialFactorizedFNO
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.WaveletNeuralOperator
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.MultiwaveletOperator
    options:
        members:
            - __init__
            - __call__


---

::: phydrax.signal.DiscreteWaveletTransform
    options:
        members:
            - __init__
            - analysis
            - synthesis
            - detail_labels

---

::: phydrax.signal.AlpertMultiwaveletTransform
    options:
        members:
            - __init__
            - analysis
            - synthesis

---

::: phydrax.signal.MultiresolutionCoefficients
    options:
        members:
            - levels
            - with_bands
---

::: phydrax.discretization.SpectralDecomposition

---

::: phydrax.nn.operator.architectures.ManifoldSpectralOperator
    options:
        members:
            - __init__
            - __call__

### Branch–trunk operators

`DeepONet` supports fixed-vector branches, quadrature-aware variable-sensor
branches, independent point/grid queries, query chunking, trainable output bias,
POD bases, and multiple functional inputs. A branch mapping plus
`fusion="product"` is the MIONet configuration; `sum` and learned `concat` reuse
the same substrate.

::: phydrax.nn.operator.architectures.DeepONet
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.IntegralBranchEncoder
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.PODBasis
    options:
        members:
            - __init__
            - evaluate
            - decode
            - values

#### Fixed-query physical POD fitting

`fit_operator_pod(dataset, field_name, n_components, ...)` and `fit_pod_basis`
fit the same affine physical output basis. Query quadrature and masks weight
each output channel; snapshot weights are normalized by total mass. Centering
retains a spatial mean, separate from DeepONet's trainable output-channel bias.
Channels and tensor-product query axes keep their original ordering. The fitted
query nodes, quadrature, masks, and canonical geometry identity must match at
decoder evaluation; equal dimensions alone do not admit a changed geometry.
POD-DeepONet remains confined to its fixed output span.

The fit accepts the native `phydrax.linalg.svd` options `method`, `tolerance`,
`resources`, and `failure`, plus an explicit `key` for `RandomizedSVD`. Dense SVD
is the default and accepts no random key. Randomized fitting requires certified
leading ordering; a usable approximate factor is not by itself a certified POD
subspace. Resource refusal never falls back to dense fitting. Inspect `valid`,
`status`, and `diagnostics.leading_certified`; `diagnostics.native_status`,
`derivative_status`, `admission_status`, and `rank_evidence` preserve distinct
native failure, original input admission, and global-rank evidence.
`range_evidence` and `leading_evidence` retain the full approximation bounds
and ordering certificate, not only their acceptance flags.
Status mode is the default; an explicit error failure
policy raises. Invalid snapshot weights or physical support remain infeasible
at this wrapper boundary, even when the underlying numerical cause is nonfinite.

`OperatorPODFit.transform` computes metric-weighted coefficients and
`inverse_transform` decodes them. `project(values)` applies the affine physical
projection; `projector()` explicitly returns its flattened physical linear
matrix without the mean. Its row-vector convention is
`project(x) == (x - spatial_mean) @ projector() + spatial_mean`.
Zero physical support is zero-extended. The action does not store or allocate a
full projector, and retained energy uses original-data right-projection energy,
not compressed randomized singular values as a substitute.

Fit differentiation is operation-specific:

| Fit mode | Coefficients / raw POD decoder | Physical `project` / `projector` |
| --- | --- | --- |
| `none` | Fit-derived basis and mean stopped | Fit response stopped |
| `projector` (default) | Raw basis stopped; only the centered mean retains its own response | Invariant first-order response across a separated retained/discarded boundary; repetitions inside the retained cluster are allowed |
| `basis` | Canonical isolated retained basis response, with unique nonzero phase pivots | Derived consistently from the same admitted basis |

Request fit admission with
`fit.derivative_admission(request, operation="project")` or
`fit.require_derivative(request, operation="project")`; default admission refers
to `transform`. The supported operation identifiers are `transform`,
`inverse_transform`, `decoder`, `project`, and `projector`. Projector mode does
not claim full fit-feature or fit-weight gradients for the raw decoder simply
because invariant projection is differentiable. Numerical admission exposes
runtime validity separately from static declaration eligibility. Randomized
responses differentiate the fixed-key finite QR/power/compressed-SVD algorithm,
not the exact original leading subspace; QR rank margins remain required.

`PODBasis.weighted_values` is the sole current numerical basis leaf.
`PODBasis.values`, `OperatorPODFit.components`, and `spatial_mean` are derived
views, not independently mutable caches. Projection uses compact, fixed-role,
zero-primal response corrections, and its primal remains equal to
`inverse_transform(transform(x))` after an independent weighted-basis update.
Decoder actions contract the weighted basis before scaling physical outputs.
No prediction method applies a blanket stop: independently supplied current
basis, branch, coefficient, and input derivatives remain ordinary prediction
derivatives in every fit mode. Such parameter updates do not renew the original
fit certificate. Direct fit-through-optimizer updates, changing support/query
geometry, and higher-order fit derivatives are not promised.

::: phydrax.nn.operator.training.fit_operator_pod

::: phydrax.nn.operator.training.OperatorPODFit
    options:
        members:
            - transform
            - inverse_transform
            - project
            - projector
            - derivative_admission
            - require_derivative

#### Query-holomorphic branch–trunk operators

`HolomorphicBasisTrunk` evaluates a certified continuous holomorphic frame rather
than an unconstrained learned coordinate MLP. Fixed-target mode decodes only
nullspace coordinates and supplies the prepared affine lift. Variable-target mode
decodes deterministic source targets followed by learned nullspace coordinates.
`ConditionalHolomorphicDeepONet` certifies analyticity in the query coordinate only;
source encoders remain unrestricted. Its `ConditionalHolomorphicMapCertificate` is
a `phydrax.AbstractConstructionCertificate` with capability ID
`conditional-holomorphic-map`.

::: phydrax.nn.operator.architectures.HolomorphicBasisTrunk

---

::: phydrax.nn.operator.architectures.TargetAugmentedBranchEncoder

---

::: phydrax.nn.operator.architectures.ConditionalHolomorphicDeepONet

---

::: phydrax.nn.operator.architectures.ConditionalHarmonicOperator2D


#### Learned function frames and projected branches

`LearnedFunctionFrame` represents a scalar- or channel-valued function with
coordinate-evaluated trainable basis functions and an optional explicit offset.
Given sampled values, `project` solves one masked, quadrature-weighted
least-squares problem for a coefficient vector shared by all output channels.
`FunctionProjectionPolicy` owns ridge damping, rank cutoff, minimum support,
column scaling, physical-quadrature requirements, and an optional positive
definite channel metric.

Projection never hides numerical evidence. `FunctionProjectionReport` retains
the coefficients, rank, singular values, condition estimate, residual energies,
sample and equation counts, and per-case status. Invalid measure, nonfinite data,
insufficient support, and unregularized rank deficiency remain distinct.
`rank_policy="regularized"` requires positive ridge damping and permits a finite
regularized result without falsely marking it as identified.

`ProjectionBranchEncoder` turns the projection into a DeepONet branch and may
apply an ordinary array model in coefficient space. Each `FunctionFrameSource`
owns its explicit name, frame, policy, and coefficient map.
`FunctionFrameReconstructor.encode_inputs` projects every ordered source once,
retains each projection report/frame identity, and applies the declared sum,
product, or learned-concatenation fusion. `decode_query` evaluates the target
frame on any compatible query geometry without another solve.
Topology evaluators consume canonical `OperatorTopology` entity ordering and
orientation; prepared-manifold evaluators require caller-owned atlas/tangent/
measure evidence. `frozen()` freezes all frames and coefficient maps.

The architecture is research-tier. Its supported contract is sampled scalar or
channel-valued functions on tensor grids and point clouds; broad scientific
promotion still requires benchmark evidence.

::: phydrax.nn.operator.architectures.FunctionProjectionPolicy
    options:
        members:
            - __init__

---

::: phydrax.nn.operator.architectures.FunctionProjectionReport
    options:
        members:
            - require_coefficients

---

::: phydrax.nn.operator.architectures.LearnedFunctionFrame
    options:
        members:
            - __init__
            - evaluate
            - evaluate_offset
            - project
            - decode
            - frozen

---

::: phydrax.nn.operator.architectures.ProjectionBranchEncoder
    options:
        members:
            - __init__
            - project
            - map_coefficients
            - __call__

---

::: phydrax.nn.operator.architectures.FunctionFrameEncoding

---

::: phydrax.nn.operator.architectures.FunctionFrameReconstructor
    options:
        members:
            - __init__
            - encode_inputs
            - decode_query
            - __call__
            - frozen

### Local, temporal, and attention operators

- `LocalIntegralOperator` evaluates a quadrature-weighted coordinate kernel over
  physical-radius neighborhoods.
- `LocalDifferentialOperator` uses constant-preserving source differences and a
  physical-radius scale.
- `LocalGlobalOperator` composes local and global paths.
- `LaplaceTemporalOperator` implements stable causal pole–residue dynamics with
  constrained negative-real-part poles and explicit conjugate reconstruction.
- `ChemicalConditionalAffineOperator` predicts auxiliary midpoint chemistry
  drivers, applies an optional reaction-shared positive correction, and advances
  the authoritative state through a certified physical affine reconstruction.
- `OperatorAttention`, `SliceAttention`, `CodomainAttention`, and
  `AxialOperatorAttention` cover continuum self/cross attention, Transolver-style
  slices, variable physical fields, and tensor-axis factorization.

::: phydrax.nn.operator.architectures.ChemicalConditionalAffineScaling

---

::: phydrax.nn.operator.architectures.StoichiometricRateCorrection
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.ChemicalConditionalAffineOperator
    options:
        members:
            - __init__
            - predict_drivers
            - transition_with_drivers
            - evaluate_transition
            - __call__

---

::: phydrax.nn.operator.training.ChemicalConditionalAffineDriverLoss

---

::: phydrax.nn.operator.training.ChemicalConditionalAffineTeacherForcedLoss

---

::: phydrax.nn.operator.adapters.TrainedChemicalConditionalAffineTransition
    options:
        members:
            - __init__
            - evaluate_with_evidence
            - discrete_system

---

::: phydrax.nn.operator.architectures.LocalIntegralOperator
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.LocalDifferentialOperator
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.LaplaceTemporalOperator
    options:
        members:
            - __init__
            - __call__
            - poles

---

::: phydrax.nn.operator.layers.OperatorAttention
    options:
        members:
            - __init__
            - __call__
            - cross

### Grid and manifold operators

`CNO` uses oversampled nonlinearities and band-limited resampling to prevent
ordinary CNN aliasing. `UNO` adds a U-shaped multiresolution topology over the
same representation-aware blocks. Both operate on coincident uniform tensor axes
whose boundary semantics are declared by `ConvolutionSupportPlan`. The default
plan is periodic Fourier on every axis: each source and query axis must then be
periodic, have finite distinct uniform nodes, and declare a `"uniform"` or
`"fourier"` basis, and tuple calls construct the same periodic axes. A bounded
plan (`"dirichlet_sine"`, `"neumann_cosine"`, or `"polynomial"` per axis)
requires nonperiodic, positively and uniformly spaced axes; the model's operator
contract admits exactly the axes its plan declares, so bounded models train
through `fit_operator` without being passed through a periodic FFT. Mixed or
mismatched periodicity is rejected.

`activation=None` removes the nonlinear activation and its oversampling round
trip. `use_bias=False` removes biases from every affine sublayer: convolutions,
lift and projection layers, residual skips, and UNO mergers. With
`activation=None`, `use_bias=False`, and `coordinate_embedding=False`, CNO and
UNO are linear in input values for fixed masks and quadrature. Defaults are
unchanged.

Periodic coordinate embedding uses `sin(2πi/N)` and `cos(2πi/N)` per axis, so
the first and last sites remain circular neighbors without the seam introduced
by a linear coordinate ramp. Local periodic CNO convolutions circularly extend
measured values and observed measure before a valid convolution; masks,
quadrature, and values therefore wrap together. Bounded plans extend values
oddly (`"dirichlet_sine"`) or evenly (`"neumann_cosine"`) while the physical
measure and masks always reflect evenly. This latent extension is not physical
Dirichlet, Neumann, or Robin enforcement. Physical boundary values belong to
boundary lifts, prepared boundary runtimes, and output constraints.

Every CNO convolution consumes source observation masks and non-negative
physical quadrature through `MeasureNormalizedConvND`. The learned signed
kernel appears only in the numerator; a separate all-ones stencil measures
observed support. Uniform full support is exactly periodic ordinary
convolution, while missing sensors are renormalized without treating a learned
signed denominator as physical measure. Invalid query nodes are restored to
zero after every block.
`OperatorBatch` CNO calls require explicit physical source quadrature. Tuple
calls have no mask or quadrature channel and therefore mean all-valid equal
measure; the constant physical cell scale cancels from normalized convolution.
UNO transports the masked numerator and observed physical mass independently
through every multiresolution resize, renormalizes only supported targets, and
zeros source or query sites outside the declared masks.


`operator_dependency_support(model, axes)` reports instance-authoritative
pointwise, finite, global, or unknown support. A CNO with oversampling disabled
has finite directional convolution reach until it saturates the periodic axis;
oversampled CNO, UNO, and FNO are global because Fourier resampling or spectral
mixing couples the complete axis. Support composition is explicit and does not
claim a graph-level causality proof.

`SFNO` consumes a prepared
`phydrax.discretization.SphericalSpectralDiscretization`, shares one channel map
across every order of a spherical-harmonic degree, and is not a planar FFT over
an equirectangular image. The discretization fixes bandlimit, exact sampling
theorem (`"mw"`, `"mwss"`, `"dh"`, or `"gl"`), coefficient layout, quadrature,
and execution provenance. Current SFNO models require real spin-zero fields,
exact plan nodes and quadrature, and all-valid samples; they do not claim
arbitrary spherical grids or resolution transfer.

::: phydrax.nn.operator.AxisDependencyReach

::: phydrax.nn.operator.OperatorDependencySupport

::: phydrax.nn.operator.operator_dependency_support

::: phydrax.nn.operator.architectures.CNO
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.UNO
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.SFNO
    options:
        members:
            - __init__
            - __call__


The reusable transform, mode-layout, area-measure, and Laplace--Beltrami APIs live
under `phydrax.discretization`; the NN architecture namespace does not own a second
spherical transform plan.

#### Finite-group Cartesian tensor fields

`TensorType` declares rank, covariant/contravariant indices, spatial dimension,
and ordinary or pseudo parity. `TensorFieldLayout` packs named repeated tensor
blocks into one channel axis and rejects affine normalizations that would break
the declared action. `FiniteOrthogonalGroup` validates identity, inverses,
closure, and multiplication at construction; lattice field actions additionally
require signed-permutation spatial transforms.

`InvariantFilterBasis` Reynolds-projects centered odd lattice stencils into the
exact intertwiner subspace between two layouts. `LatticeEquivariantConvND`,
`TensorPointwiseLinear`, `TensorRMSNorm`, and `TensorNormActivation` preserve that
typed action. `LatticeEquivariantCNO` composes these layers on periodic,
coincident, equal-sized lattice axes. It is an exact finite-group lattice model,
not a claim of continuous rotational equivariance or arbitrary-grid decoding.

`GroupAveragedOperator` is the simple reference equivariantization for an
existing lattice callable and costs one model evaluation per group element.
`InvariantBasisTransferPlan` supports only declared scalar or pseudoscalar
cross-dimensional embeddings and rejects a projected kernel whose discarded
relative residual exceeds the configured tolerance.

#### O(3) irreps and tensor products

Two native layout kinds share one coupling plan. They are distinct
representations, not aliases of each other.

- `O3Representation` (with its `O3Features` view) is the physical Cartesian
  field layout used by NequIP, EqGINO, and meshfree constitutive laws. It
  packs ordinary and pseudo scalars, vectors as `(x, y, z)`, and
  symmetric-traceless rank-two tensors. Its existing block order, basis,
  multiplicity indexing, and learned parameter shapes are unchanged.
  `irrep_blocks` describes its blocks as O(3) irreps, and the static
  `O3Representation.real_harmonic_basis(degree)` is the explicit orthogonal
  map from its Cartesian components to the real harmonic basis. Equal
  dimensions alone are not a basis map.
- `O3IrrepLayout` packs named `O3IrrepBlock(name, degree, parity,
  multiplicity=...)` blocks of arbitrary degree in declaration order. Blocks
  that share degree and parity remain distinct, and nothing is sorted or merged.
  Each block is stored multiplicity-major as `(multiplicity, 2 l + 1)` in the
  real harmonic basis of `phydrax.special.RealCartesianHarmonics`. That basis
  has orders `m = -l..l` and no Condon--Shortley phase, so degree one is
  `(y, z, x)`. Parity (`O3Parity`, `+1` or `-1`) is the sign under inversion.
  `split`/`join` convert between packed values and per-block arrays.
  `transform` and `representation_matrix` apply a full O(3) frame change,
  reflections included, through `o3_irrep_action`.

`o3_real_coupling(l1, l2, l3)` returns the exact sparse, component-normalized
real coupling `O3RealCoupling` for one degree triangle. It is derived from exact
SU(2) Clebsch--Gordan coefficients through the exact complex-to-real map.
Omitted entries are mathematical zeros, with no numerical pruning. Coupling
ignores parity; a tensor-product path is legal only when
`|l1 - l2| <= l3 <= l1 + l2` and `p3 = p1 * p2`.

`O3TensorProductPlan(left, right, output, paths=..., connection_mode=...)`
accepts three layouts of the same kind: all Cartesian `O3Representation`
(degrees zero to two, with the independently derived analytic Cartesian
couplings) or all general `O3IrrepLayout` (couplings from
`o3_real_coupling`). Mixing kinds is refused. Without `paths`, every legal
degree/parity block triple is enumerated left-major with one
`connection_mode`, which defaults to `"uvw"`. Explicit `O3TensorProductPath`
values select blocks by name and declare per path:

- `connection_mode="uvw"`: one weight per `(output w, left u, right v)`
  multiplicity triple, stored `(w, u, v)`;
- `connection_mode="uvu"`: `out[u] = sum_v weight[u, v] C(left[u], right[v])`,
  stored `(u, v)`. Left and output multiplicities must be equal. Only `"uvu"`
  admits `weighted=False`, which sums over `v`;
- `path_scale`: a nonzero factor applied to the component-normalized coupling,
  for example an imported source path normalization or basis sign.

Component normalization gives every coupling output component unit coefficient
norm. Path count, parameters, staged multiply-adds, dense coefficient storage,
and the per-element working set are resolved before any allocation and checked
against `maximum_paths`, `maximum_parameters`, `maximum_multiply_adds`,
`maximum_coefficients`, and `maximum_working_set`. They are reported by
`resource_evidence`, and `path_weight_layout` gives each path's offset and
shape in the flat weight axis.

`O3TensorProduct` prepares the dense output-major coupling tables. It accepts
either internal trainable weights or externally supplied per-element path
weights, such as radial-network outputs. `coefficients=` binds imported source
tables only within an explicit `coefficient_tolerance` of the native coupling
times `path_scale`. `coefficient_id` identifies the executed tables, their
origin, and the tolerance. `O3IrrepLinear` mixes multiplicities between
general layouts, combining every input block of identical degree and parity.
An output block without a matching input block is refused.

```python
import jax
import jax.numpy as jnp
import phydrax as phx

representations = phx.nn.operator.representations
layers = phx.nn.operator.layers
O3IrrepBlock = representations.O3IrrepBlock
O3IrrepLayout = representations.O3IrrepLayout

hidden = O3IrrepLayout(
    (
        O3IrrepBlock("h0e", 0, 1, multiplicity=4),
        O3IrrepBlock("h1o", 1, -1, multiplicity=4),
        O3IrrepBlock("h3o", 3, -1, multiplicity=4),
    )
)
# Edge harmonics through degree three, packed exactly like RealCartesianHarmonics(3).
harmonics = phx.special.RealCartesianHarmonics(3)
edge_layout = O3IrrepLayout(
    tuple(O3IrrepBlock(f"y{degree}", degree, (-1) ** degree) for degree in range(4))
)
messages = O3IrrepLayout(
    (
        O3IrrepBlock("m1o", 1, -1, multiplicity=4),
        O3IrrepBlock("m2e", 2, 1, multiplicity=4),
    )
)
plan = layers.O3TensorProductPlan(
    hidden,
    edge_layout,
    messages,
    paths=(
        layers.O3TensorProductPath("h0e", "y1", "m1o", connection_mode="uvu"),
        layers.O3TensorProductPath("h1o", "y0", "m1o", connection_mode="uvu"),
        layers.O3TensorProductPath("h1o", "y1", "m2e", connection_mode="uvu"),
        layers.O3TensorProductPath(
            "h3o", "y1", "m2e", connection_mode="uvu", path_scale=0.5
        ),
        layers.O3TensorProductPath("h1o", "y2", "m1o", connection_mode="uvw"),
    ),
    maximum_paths=16,
)
product = layers.O3TensorProduct(plan, internal_weights=False)

key_v, key_h, key_w = jax.random.split(jax.random.key(0), 3)
vectors = jax.random.normal(key_v, (8, 3))
features = jax.random.normal(key_h, (8, hidden.packed_size))
weights = jax.random.normal(key_w, (8, plan.parameter_count))  # e.g. radial outputs
output = product(features, harmonics(vectors), weights)  # (8, messages.packed_size)

# Equivariance under an improper orthogonal transform, through the layouts' actions.
rotation, _ = jnp.linalg.qr(jax.random.normal(jax.random.key(1), (3, 3)))
reflection = rotation * jnp.sign(-jnp.linalg.det(rotation))
transformed = product(
    hidden.transform(features, reflection), harmonics(vectors @ reflection.T), weights
)
error = jnp.max(jnp.abs(transformed - messages.transform(output, reflection)))
```

For this plan `resource_evidence` reports 5 paths and 32 parameters, and
`error` was observed at float64 rounding level (about `2e-15`). Gradients with
respect to `vectors` and `weights` are ordinary JAX derivatives.

`phydrax.nn.atomistic.NequIPPotential` keeps the Cartesian `O3Representation`
route with external radial weights for every planned instruction. Native MACE
uses the general `O3IrrepLayout` route (see
[Atomistic simulation](../../guides_atomistic.md)). Both are continuous O(3)
equivariance in three dimensions, not the finite lattice-group contract above.

::: phydrax.nn.operator.representations.O3IrrepBlock

---

::: phydrax.nn.operator.representations.O3IrrepLayout

---

::: phydrax.nn.operator.representations.O3Parity

---

::: phydrax.nn.operator.representations.O3RealCoupling

---

::: phydrax.nn.operator.representations.o3_real_coupling

---

::: phydrax.nn.operator.representations.o3_irrep_action

---

::: phydrax.nn.operator.layers.O3TensorProductPath

---

::: phydrax.nn.operator.layers.O3TensorProductPlan

---

::: phydrax.nn.operator.layers.O3TensorProduct

---

::: phydrax.nn.operator.layers.O3IrrepLinear

#### Clifford grade fields

`CliffordGradeRepresentation` packs complete exterior grades under one explicit
`CliffordAlgebraSpec`. `CliffordGradeLinear` applies scalar multiplicity maps within
each grade. `CliffordGeometricProductLayer` couples grades through exact prepared
geometric products and explicit output-grade projections. These are algebra and
field-frame contracts; they do not by themselves impose spatial lattice symmetry or
PDE exactness.

Initial nonlinear gating is restricted to positive-definite Euclidean signatures.
Finite Euclidean groups, finite metric-isometry groups, and standalone sampled
isometries retain different closure/evidence semantics. In particular, sampled
Lorentz boosts never acquire a finite-group multiplication table.

`OperatorFieldSpec(representation=\"clifford_multivector\", ...)` requires a matching
Clifford layout. Affine scales must be constant across the blades of each channel and
non-scalar grade offsets must be zero.

::: phydrax.nn.operator.representations.TensorType

---

::: phydrax.nn.operator.representations.TensorFieldBlock

---

::: phydrax.nn.operator.representations.TensorFieldLayout

---

::: phydrax.nn.operator.representations.FiniteOrthogonalGroup

---

::: phydrax.nn.operator.layers.InvariantFilterBasis

---

::: phydrax.nn.operator.layers.LatticeEquivariantConvND

---

::: phydrax.nn.operator.layers.TensorPointwiseLinear

---

::: phydrax.nn.operator.layers.TensorRMSNorm

---

::: phydrax.nn.operator.layers.TensorNormActivation

---

::: phydrax.nn.operator.architectures.LatticeEquivariantCNO
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.adapters.GroupAveragedOperator

---

::: phydrax.nn.operator.layers.InvariantBasisTransferPlan
    options:
        members:
            - __init__
            - embed_kernel
            - transfer


### Geometry operators

`GINO`, `GeometryInformedFlower`, `RIGNO`, and `GAOT` share one
encode–process–decode contract:

1. each named source `FunctionSamples` is transferred to a case-local latent
   geometry;
2. a processor acts only on that latent representation;
3. a second transfer evaluates the result at the independent query coordinates.

The transfer graph is rebuilt inside JAX for every physical case. Source values,
coordinates, masks, and quadrature stay coupled; no edge or message crosses a
case boundary. Query masks are restored exactly at the output. Multiple source
functions may have unrelated point clouds: pass a mapping to `in_channels`, and
the model gives every source its own encoder before learned latent fusion.

`GraphKernelTransfer` implements a learned graph integral. With
`reduction="integral"`, every message is multiplied by the source quadrature
measure. `GraphAttentionTransfer` instead adds log measure to its neighborhood
softmax. `MultiscaleGraphTransfer` evaluates distinct physical radii, augments
them with geometry moments, and fuses the scales by concatenation or learned
gates. A radius is a dimensional coordinate quantity; `coordinate_scale` only
normalizes features presented to learned kernels.

`GraphKernelTransfer`, `GraphAttentionTransfer`, and `RegionalGraphProcessor`
default to `target_chunk_size=None` and `query_workspace_bytes=4 * 1024 * 1024`
(4 MiB). Exact neighborhood construction derives static source and target
tiles from this byte budget, accounting for case count, dtype, and retained
neighbors. When the full pair table fits, the query uses a direct dense stable
sort; otherwise it uses exact blocked selection. This is a planning budget for
query workspace, not a bound on whole-model memory or compiler scratch.
The enclosing `GINO`, `GeometryInformedFlower`, `RIGNO`, and `GAOT` architectures
default to `query_chunk_size=None` and the same `query_workspace_bytes`.
They forward both controls to encoder/decoder transfers, RIGNO's regional
processor, and GAOT's multiscale geometry-moment queries. Latent occupancy/SDF
support queries also use the graph query's default automatic budget.

An explicit positive, non-boolean integer `target_chunk_size` (or architecture
`query_chunk_size`) overrides automatic target tiling and preserves the
explicit tile policy. `query_workspace_bytes` always requires a positive,
non-boolean integer. Tiling controls the memory/parallelism tradeoff without
approximating neighborhoods or changing deterministic tie ordering.

Chunk selections and query budgets are immutable static module fields, not
numerical PyTree leaves. They affect compilation structure, while array-only
fingerprints exclude them. Identities that include static metadata distinguish
configurations. Changing layer defaults from 64 and architecture defaults from
256 to `None`, and adding the static budget field, intentionally changes default
structural identity. Equinox leaf serialization and operator training
checkpoints use caller-supplied templates for these static values. Restore with
the original chunk and budget configuration: the training checkpoint's
parameter/role binding does not independently verify this metadata.

- `GINO` transfers irregular data to a tensor latent grid, applies an
  N-dimensional `FNO`, and decodes at arbitrary query points. Use
  `bounds_policy="global"` with fixed training-domain bounds for strict
  cross-case comparability; use `"case_bbox"` only when a case-relative latent
  coordinate system is intended.
- `GeometryInformedFlower` uses the same irregular-to-tensor and
  tensor-to-query transfers around a multiscale `Flower` processor. A named
  occupancy or signed-distance source can define hard latent support; named
  case conditions and Flower diagnostics propagate through the wrapper.
  Optional end-to-end conservation uses the physical source and query
  quadrature. The model treats samples as weighted ambient point sets and does
  not consume mesh connectivity.
- `RIGNO` selects a fixed-size regional point set independently for every case,
  rebuilds its regional graph dynamically, and applies measure-normalized
  residual message passing. Farthest-point sampling is deterministic and masks
  padded physical points.
- `GAOT` uses MAGNO-style multiscale graph attention on both transfers and a
  measure-aware patch transformer on a 2D or 3D tensor latent grid. Every latent
  dimension must be divisible by its corresponding patch size.

All four classes require an `OperatorBatch`; they deliberately reject an
unlabeled array whose geometry, source identity, mask, and measure would be
ambiguous. Uniform measure is never inferred unless
`assume_uniform_measure=True` is requested explicitly.

The operator benchmark registry exposes controlled
`GeometryInformedFlower` configurations rather than separate public model
classes:

- `geometry_informed_flower`: resolution-consistent transitions;
- `geometry_informed_flower_learned`: learned stride-two transitions;
- `geometry_informed_flower_support`: resolution-consistent transitions plus
  explicit hard latent support;
- `geometry_informed_flower_support_conservative`: the supported configuration
  plus physical source-to-query integral projection.

They share transfer operators, latent bounds, channel widths, query decoding,
and optimization policy. The learned-transition configuration necessarily has
additional trainable parameters; capacity-matched studies report that
difference explicitly. Sourcewise benchmark normalization leaves occupancy/SDF
support values in physical units. For a conserved scalar, centering is adjusted
by the source and query measures so inverse normalization cannot break the
conservation projection.

Five-seed, capacity-matched decision runs on conservative ring transport and
deformed elliptic geometry support the resolution-consistent transition as the
default. Learned transitions improve one resolution-transfer regime but lose
overall robustness, especially under missing sensors. Hard support improves
mask/dropout behavior at a small nominal-accuracy and runtime cost. Conservation
projection is exact when the observed source mass is trustworthy, but is not a
generic remedy for corrupted or missing source mass. These are opt-in modeling
choices; neither `GINO` nor `GeometryInformedFlower` is promoted beyond research
tier by the current evidence.

::: phydrax.nn.operator.architectures.GINO
    options:
        members:
            - __init__
            - __call__

---
::: phydrax.nn.operator.architectures.GeometryInformedFlower
    options:
        members:
            - __init__
            - __call__
            - evaluate_with_diagnostics

---


::: phydrax.nn.operator.architectures.RIGNO
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.GAOT
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.layers.GraphKernelTransfer

---

::: phydrax.nn.operator.layers.GraphAttentionTransfer

---

::: phydrax.nn.operator.layers.MultiscaleGraphTransfer

---

::: phydrax.nn.operator.TensorGridLatentGeometry

---

::: phydrax.nn.operator.RegionalPointLatentGeometry

---

::: phydrax.nn.operator.architectures.GeometryOperatorDiagnostics

---

::: phydrax.nn.operator.layers.RegionalGraphProcessor

---

::: phydrax.nn.operator.layers.OperatorTransformerProcessor

Transolver-style `SliceAttention` remains a separate layer-level configuration:
physical points are assigned to a fixed number of learned slices, global
attention acts between slices, and the result is desliced. It is not an alias
for any of the geometry architectures above.

### Metric cochain operators

`CochainNeuralOperator` acts on typed discrete differential forms over a native
`CochainDiscretization`, lowered through `CochainComplexIR`. Each
`OperatorFieldSpec` declares canonical `FormType` metadata and a separate
representation. `function_samples_from_cochain` binds values, boundary masks,
coordinates and topology into `FunctionSamples`. Diagonal Hodges also supply
exact scalar quadrature weights. A coupled `SparseHodge` stays with the native
pairing; the producer does not approximate it with per-sample quadrature.
The architecture and cochain task queries use `"native_pairing_required"`.
Persistence uses `{"form_type": ..., "representation": ...}`; old field/task
payloads are refused, not read through a compatibility schema.

`TopologicalCochainBlock` communicates only through native differential,
codifferential, lower/upper Hodge-Laplacian, and optional harmonic routes, together
with its self route. Its required `dimension=` admits degree bounds through
`FormType`. Incoming exterior-derivative and lower-Laplacian routes are absent
at degree zero; incoming codifferential and upper-Laplacian routes are absent
at the top degree. Middle degrees admit both Laplacian parts. Unknown route,
part, and boundary selectors are refused rather than replaced by zeros.

Trainable maps act only on channels at cells. Native sparse incidence, full
Gram/Riesz maps, boundary policy, and harmonic evidence remain prepared runtime
data in typed graph bindings. Batching, broadcasting, and padding preserve the
native realization identity and numerical revision; no graph-side metric or
Laplacian is reconstructed at each neural step. Signed cochains transform under
cell reorientation, while zero-form point values are orientation-invariant.
All source and target fields must share one complex relation.

`CochainResidualLoss(reduction="metric_sum")` evaluates the native quadratic
form $r^\ast M r$. `"metric_mean"` normalizes that same energy by
$\operatorname{tr}(M)$ over active coordinates; `"graph_mean"` remains a
coordinate arithmetic mean. Trace normalization is not a scalar-quadrature
approximation of the coupled pairing. Native failed metric solves and invalid
harmonic evidence remain failures; no exception-to-zero fallback is used.

The default route set excludes harmonic projection. Enable
`TopologicalRouteConfig(harmonic=True)` only after attaching an admitted native
`phydrax.linalg.harmonic_subspace(...)` result to the lowering. Absolute and
relative boundaries select different active subcomplexes; relative inverse
Riesz actions solve the restricted Gram, not a masked full inverse. Use the
same boundary for sample construction, execution and physics residuals.

::: phydrax.exterior.FormType

---

::: phydrax.nn.operator.function_samples_from_cochain

---

::: phydrax.nn.operator.architectures.TopologicalRouteConfig

---

::: phydrax.nn.operator.architectures.TopologicalCochainBlock

---

::: phydrax.nn.operator.architectures.CochainNeuralOperator

---

### Latent-token, heterogeneous, and equivariant operators

`MeasureAwareAttention` is the common continuum-attention primitive. Source
quadrature enters attention normalization, source masks remove padded samples,
and query masks remove padded outputs. Physical measures are required for
sampling-density invariance; an omitted point-cloud measure becomes unit
counting weights and changes the represented operator.

For softmax attention, `execution="auto"` with the default `block_size=None`
selects fused XLA when the resolved accumulation dtype is float32. For other
floating dtypes, `attention_workspace_bytes=8 * 1024 * 1024` admits the direct
dense softmax when its logical score array fits; otherwise attention streams
source tiles. With `accumulation_dtype="input"` (the default), the accumulation
dtype is the common query/key/value dtype; explicit `"float32"` or `"float64"`
overrides it.

The budget counts batch × heads × queries × sources × accumulation-dtype bytes,
not total compiler temporary memory, projected inputs, or required outputs.
The automatic source tile is the budget divided by the bytes for one source
column, rounded down, with a one-column floor. Thus a budget smaller than one
column still permits that minimum tile. A full-fit tile calls the same dense
kernel directly, without a loop wrapper. The 8 MiB default admits the measured
float64 workload with one batch, two heads, 256 queries, and up to 2048 sources;
larger workloads retain bounded score tiles. This crossover selection does not
claim a new timing result.

A positive explicit `block_size` overrides automatic budget selection and
forces source-blockwise `"auto"` execution, including for float32.
`execution="blockwise"` selects this tiled route regardless of dtype, deriving
the tile from the budget when `block_size=None`; a full-fit tile is still direct
dense. `execution="dense"` ignores the budget and tile selection. Explicit
`"xla"` and `"cudnn"` retain their fused-provider primal contracts and also ignore
tile selection for the primal. Non-softmax kernels accept only `"auto"` or
`"dense"`. Budgets must be positive integers, even when the selected route does
not consult the budget.

Blockwise execution preserves physical measure normalization and zero outputs
for fully masked sources, with fixed block order and finite derivatives of every
order, including rows without physical support. The dense softmax differentiates
through its max shift instead of a softmax custom JVP, so saturated attention
keeps accurate higher derivatives in float32. Fused XLA execution (`"xla"`, and
`"auto"` when it selects XLA) keeps the fused primal and takes its derivatives of
every order from this blockwise reference route, tiled by `block_size` or the
workspace budget (direct dense when one tile covers every source). The upstream
XLA attention derivative lost `4e-3` to `5e-2` relative accuracy in measured
saturated float32 second derivatives. `"cudnn"` keeps its provider derivatives. The
stored workspace budget and optional tile are module execution policy: they
intentionally change model identity and persistence structure.
Operator-attention layers and latent-token architecture attention tile defaults
also use `None`, so they inherit the budget-derived behavior.

`MeasureAwareAttention`, the operator-attention layers (`OperatorAttention`,
`SliceAttention`, `CodomainAttention`, `AxialOperatorAttention`, `AdaLNZero`,
`PerceiverPool`, `AnchoredFieldDecoder`), `LatentTokenBlock`,
`LatentTokenProcessor`, `NURBSPatchTokenizer`, `UPT`, `ABUPT`, `CANTO`,
`Transolver`, `GNOT`, `InContextOperator`, `CoDABlock`, `CoDANO` and
`SpectralConvND` accept a keyword-only construction `dtype` (default `None`),
following `Linear` and `MLP`. It selects the real floating dtype of every
learned parameter: projections, learned tokens and embeddings, normalization
weights, feed-forward and MLP layers, and the complex companion (`complex64`
for `float32`) of spectral weights. Invalid dtypes are refused before any key
use; `None` keeps the default initialization and values. It is a construction
choice, not an input cast, and stays separate from `accumulation_dtype`.
`CoDANO` also builds its model-owned latent grid geometry in the selected
dtype.

Sample geometry has its own explicit precision. `OperatorAxis(..., dtype=...)`,
`FunctionSamples(..., dtype=...)`, `NURBSPatchSamples(..., dtype=...)`, and
`TensorGridLatentGeometry(..., dtype=...)` (default `None`) store nodes,
coordinates, NURBS control nets and knots, quadrature weights, bounds and every
derived quadrature, coordinate grid and latent axis in one real floating dtype.
`None` keeps canonical float64 geometry; tensor-grid `FunctionSamples` instead
inherit their axes' precision and refuse mixed or mismatched axes. An explicit
`FunctionSamples` dtype requires axes or coordinates, and sample values (or
`NURBSPatchSamples.patch_features`) are always stored as given.
`FunctionSamples.geometry_dtype` and `NURBSPatchSamples.geometry_dtype` report
the selected precision, and padding, slicing, stacking, value replacement,
normalization, sharding, sampling and coreset selection preserve it. Case
bounding boxes promote a float32 latent grid with float64 source coordinates
rather than downcasting them. With x64 enabled, a `dtype=jnp.float32` model
evaluated on float32 values and `dtype=jnp.float32` samples traces forward
passes, derivatives, gradients and Adam updates with no float64 value.

`UPT` compresses one source function to a fixed learned token set and decodes an
independent query set. `ABUPT` extends that pattern to an `OperatorBranchGraph`
whose typed conditioning/prediction branches have fixed anchor capacities and
declared cross-branch interactions. Branches declaring the same
`OperatorBranchSpec.processor_group` share one `LatentTokenBlock` per stage,
optional `pre_processor_depths` insert per-branch latent pre-processing stacks,
and coordinate-only branches declare `input_channels[name] == 0` (refusing
unexpected source values). `ABUPT` supports optional continuous ND
`RotaryPositionEmbedding` (`use_rotary=True`) across self-processors,
cross-branch interactions, and decoders, optional `AdaLNZero` global
conditioning (`condition_dim`, `global_condition_key`), and multi-layer
KV-cached `AnchoredFieldDecoder` heads with bounded-memory `query_chunk_size`
tiling (`decoder_depth`, `query_chunk_size`, `query_workspace_bytes`). Both
`UPT` and `ABUPT` support arbitrary query coordinates, while the finite
token/anchor set remains an information bottleneck.

### CAD-native transformer operators (`CANTO`) and shared pooling/decoding layers

`NURBSPatchSamples` represents padded multi-patch rational NURBS CAD geometry
directly in `OperatorBatch` without meshing or voxelization. Each patch stores
control points `(case..., P, C, D)`, positive rational weights `(case..., P, C)`,
Greville parametric coordinates `(case..., P, C, d_p)`, per-axis knot vectors
and masks, integer degrees `(case..., P, d_p)`, a patch validity mask, and
optional physical patch measure (arc length, surface area, or volume),
centroids, and per-patch features. Padding and stacking (`pad_nurbs_patch_samples`,
`stack_operator_batches`) preserve mask semantics and precision cleanly, and
construction inside `jax.jit`/`jax.grad` stays tracer-safe without host
synchronization.

`NURBSPatchTokenizer` encodes padded `NURBSPatchSamples` into patch tokens
while enforcing exact NURBS gauge invariances: projective rational weights are
normalized per active patch (`w / mean_active(w)`), and knot vectors are mapped
to affine- and padding-invariant coordinates before pooling. `mode="perceiver"`
uses variable-cardinality, control-point-permutation-invariant `PerceiverPool`
encoders for control nets and knot vectors; `mode="fixed_grid"` uses a
fixed-layout MLP when control and knot capacities are static; optional
`patch_chunk_size` bounds tokenizer workspace over large patch assemblies.

Three reusable operator layers in `phydrax.nn.operator.layers` power both
`CANTO` and upgraded `ABUPT`:

- `AdaLNZero` maps global conditioning tensors through `SiLU` and a
  zero-initialized linear projection into six modulation tensors
  `(shift_attn, scale_attn, gate_attn, shift_ffn, scale_ffn, gate_ffn)`, so
  every modulated transformer or decoder block initializes as an exact identity
  on active tokens while keeping nonzero first-step gate gradients.
- `PerceiverPool` alternates measure-aware cross-attention from learned query
  latents into a variable-length masked sequence with `LatentTokenBlock`
  self-attention. Rows with empty valid source support evaluate to exact zeros
  with finite zero first- and higher-order derivatives.
- `AnchoredFieldDecoder` evaluates multi-layer pre-RMSNorm cross-attention plus
  SwiGLU decoding with optional ND-RoPE and `AdaLNZero` conditioning.
  `project_context` hoists per-layer anchor `(K, V)` projections (and anchor
  rotations) once for repeated query evaluations, and `query_chunk_size` tiles
  arbitrary query clouds with `jax.lax.map` using clamped tail indices and
  explicit validity masks to keep decoder workspace bounded in `query_count`.

`CANTO` composes `NURBSPatchTokenizer`, optional patch-level
`MeasureAwareAttention` geometry processing (`measure_mode="area"` or
`"uniform"`) with ND-RoPE on patch centroids, optional `PerceiverPool`
compression (`num_geometry_latents`), shared-weight branched physics processing
stages with bidirectional cross-branch interactions, optional `AdaLNZero`
global conditioning, and KV-cached chunked `AnchoredFieldDecoder` heads. Default
constructors build surface-only, volume-only, or coupled surface–volume graphs,
and `graph=` accepts custom `OperatorBranchGraph` topologies (including
prediction-only branches decoding from shared CAD geometry via `decoder_group`).
Run `python -m benchmarks.canto_operator_scaling --quick` to measure
phase-separated lowering, compilation, cold/warm execution, compiler memory,
and logical retained bytes across patch counts and decoder query chunk sizes.

`Transolver` turns weighted physical points into learned slice tokens and then
decodes arbitrary queries. `slice_top_k=1` is the hard, non-overlapping
Transolver configuration. Values greater than one use normalized overlapping
memberships and are registered as the `TransolverPlusPlus` configuration;
`slice_top_k=num_slices` is fully soft overlap. This configuration distinction
does not imply checkpoint or benchmark parity with an external Transolver++
implementation.

`GNOT` requires a named `in_channels` mapping and gives each heterogeneous
source its own value/coordinate encoder, measure-aware query cross-attention,
and learned fusion gate. The query may carry channel-last covariates. Source and
query masks and physical measures must describe the actual discretizations.

`CoDANO` declares multiphysics roles with `OperatorFieldSpec`, transfers fields
to a common tensor latent grid, alternates spatial spectral mixing with codomain
attention, and decodes each declared target independently. `EqGINO` is the
three-dimensional O(3)-equivariant geometry configuration: inputs and outputs
must use explicit `O3Representation` contracts and source quadrature. Equivariance
does not remove its finite-radius or representation-content assumptions.

::: phydrax.nn.layers.MeasureAwareAttention
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.UPT
    options:
        members:
            - __init__
            - __call__
            - encode_inputs
            - decode_query

---

::: phydrax.nn.operator.architectures.ABUPT
    options:
        members:
            - __init__
            - __call__
            - encode_inputs
            - decode_branch
            - decode_queries
            - decode_query

---

::: phydrax.nn.operator.NURBSPatchSamples
    options:
        members:
            - __init__
            - geometry_dtype
            - mask_array
            - quadrature
            - weights
            - centroids
            - geometry_fingerprint

---

The five CAD-to-operator NURBS packing bridges from `phydrax.geometry.operator`
are re-exported on `phydrax.nn.operator` for direct use alongside `CANTO` and
`NURBSPatchSamples`:

::: phydrax.nn.operator.nurbs_patch_samples_from_patches

---

::: phydrax.nn.operator.nurbs_patch_samples_from_untrimmed_atlas

---

::: phydrax.nn.operator.nurbs_patch_samples_from_brep

---

::: phydrax.nn.operator.nurbs_patch_samples_from_realization

---

::: phydrax.nn.operator.nurbs_patch_samples_from_split

---

::: phydrax.nn.operator.layers.AdaLNZero
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.layers.PerceiverPool
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.layers.AnchoredFieldDecoder
    options:
        members:
            - __init__
            - project_context
            - __call__

---

::: phydrax.nn.operator.architectures.NURBSPatchTokenizer
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.CANTO
    options:
        members:
            - __init__
            - __call__
            - encode_inputs
            - project_decoder_context
            - decode_branch
            - decode_queries
            - decode_query

---

::: phydrax.nn.operator.architectures.Transolver
    options:
        members:
            - __init__
            - __call__
            - encode_inputs
            - decode_query

---

::: phydrax.nn.operator.architectures.GNOT
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.CoDANO
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.EqGINO

### Nonlinear, prompt, probabilistic, and PDE-IR conditioning

`CoordinateConditionedOperator` is the NOMAD-style path. Branch encoders produce
one function-level latent code; a genuinely nonlinear
`FiLMCoordinateDecoder` combines that code with every independent query
coordinate. It supports arbitrary query sets, but the global latent remains a
finite-dimensional bottleneck.

`InContextOperator` consumes a `PromptedOperatorBatch`: every
`OperatorSupervisedExample` pairs an `OperatorBatch` with its sampled target,
and `OperatorPrompt` supplies a fixed-capacity demonstration axis plus a mask.
Prompt padding and demonstration permutation are represented explicitly. This
is supervised in-context conditioning, not bundled task-distribution
pretraining.

`GaussianFunctionOperator` wraps a base operator whose channel-last output
contains a mean, an optional unconstrained scale, and optional low-rank factors. Its
`GaussianOperatorDistribution` reuses latent factor draws across the complete
query field, rather than treating query points as independent calls. Geometry,
masks, and query constraints are inherited from the wrapped base model; research
status is not a calibration claim.

All distributional operators implement `AbstractProbabilisticOperatorModel` and
return an `AbstractOperatorDistribution` over the complete valid output field.
`GaussianFunctionOperator(scale_mode="fixed")` keeps a declared diagonal noise
floor and learns only the location and optional low-rank factors. The wrapper's
`uncertainty_source` must describe what is sampled: use `process` for stochastic
dynamics and `observation` for a sensor model.

`ConditionalFlowFunctionOperator` uses a native affine coupling flow for a
non-Gaussian residual around any deterministic Phydrax operator.
`OperatorBatchConditioner` concatenates named `FixedBranchEncoder` or
`IntegralBranchEncoder` outputs. Its finite output event, shared query geometry,
quadrature, and mask are constructor-fixed; this is a fixed-discretization
transition density, not an arbitrary-query neural operator. Retain it only when
held-out distributional metrics improve over the Gaussian baseline.

`LatentFlowCoefficientProcess` is the finite-dimensional process counterpart.
It wraps a conditional native residual law over a latent coefficient state.
`conditional_coupling_flow_process` supplies the standard current-state and
time conditioner with an identity residual location. The class implements
`AbstractMarginalTransitionLaw` only: it does not invent a pathwise driver or
cocycle from independent transition samples. Use `semigroup_objective` to train
or diagnose Chapman--Kolmogorov consistency.

`OperatorTransitionSpec`, `OperatorMarginalTransition`, and
`OperatorPathwiseTransition` connect these complete-field models to the common
stochastic-process contracts without adding stochastic semantics to the
architecture itself. Marginal rollouts are Markov chains; only a pathwise
adapter driven by one explicit `WienerRealization` carries common-path and
cocycle provenance. See
[Neural-operator uncertainty](../uq/operator.md#process-consistent-operator-transitions).

`PDEConditionEncoder` embeds canonical `PDETokenBatch` trees. The encoder and
token batch declare the same ordered `dimension_basis`; this identity is checked,
not inferred from dense width. PDE IR retains sparse exact
`DimensionSignature` values independently of the dense floating token
projection; only the exact signature defines PDE identity. Token stacking
rejects different basis orders. `attach_pde_condition` adds the encoded
result as a named, one-anchor `FunctionSamples` branch. The downstream model
must be configured to consume that branch. This preserves PDE-IR structure as
conditioning metadata; it does not enforce the PDE or provide
equation-to-solution pretraining.

The token tree is generated from the canonical expression traversal: addition
and multiplication are recursively flattened and sorted, while argument slots
remain explicit for noncommutative operators. Declaration and attribute tokens
cover coordinate kind, size, bounds, periodicity, field representation and
scales, parameter values and scales, region and condition kinds, derivative
order and axis, component selection, and nondimensionalization. Symbol
conditioning uses declaration/reference equality rather than lexical names, so
a consistent alpha-renaming leaves the encoding unchanged while `u + u` remains
distinct from `u + v`. Arbitrary `PDEProblemIR.metadata` is provenance, not a
neural semantic channel.

::: phydrax.nn.operator.architectures.FiLMCoordinateDecoder
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.CoordinateConditionedOperator
    options:
        members:
            - __init__
            - __call__
            - encode_inputs
            - decode_query

---

::: phydrax.nn.operator.OperatorSupervisedExample

---

::: phydrax.nn.operator.OperatorPrompt

---

::: phydrax.nn.operator.PromptedOperatorBatch

---

::: phydrax.nn.operator.architectures.InContextOperator
    options:
        members:
            - __init__
            - __call__
            - encode_prompt

---

::: phydrax.nn.operator.AbstractOperatorDistribution

---

::: phydrax.nn.operator.AbstractProbabilisticOperatorModel

---

::: phydrax.nn.operator.architectures.GaussianFunctionOperator
    options:
        members:
            - __init__
            - __call__
            - distribution
            - sample

---

::: phydrax.nn.operator.GaussianOperatorDistribution

---


::: phydrax.nn.operator.architectures.OperatorBatchConditioner
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.ConditionalFlowFunctionOperator
    options:
        members:
            - __init__
            - distribution
            - sample

---

::: phydrax.nn.operator.architectures.ConditionalFlowOperatorDistribution

---

::: phydrax.nn.operator.architectures.conditional_coupling_flow_operator

---

::: phydrax.nn.models.StateTimeProcessConditioner

---

::: phydrax.nn.models.IdentityCoefficientTransition

---

::: phydrax.nn.models.LatentFlowCoefficientProcess
    options:
        members:
            - __init__
            - marginal_transition

---

::: phydrax.nn.models.FlowProcessDistribution

---

::: phydrax.nn.models.conditional_coupling_flow_process

---

::: phydrax.nn.operator.architectures.PDEConditionEncoder
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.attach_pde_condition

### Pretraining-shaped grid architectures

`Poseidon` implements the native scOT-style two-dimensional patch hierarchy,
shifted-window transformer stages, ConvNeXt skip processing, and optional
continuous-time conditioning. Its `image_shape` is static, source and query
grids coincide, and the shape must be divisible by the patch and multiscale
merges. PhydraX bundles neither pretrained Poseidon weights nor the data and
training recipe needed to claim foundation-model behavior.

`DPOT` consumes a 2D tensor grid plus an explicit history-time axis and emits the
same spatial grid plus a fixed forecast-time axis. The constructor fixes
`history_steps`, `forecast_steps`, image shape, patch shape, and AFNO capacity.
`dpot_corrupt_history` implements scale-relative Gaussian corruption over the
three sample axes while respecting a supplied mask; `DPOT.corrupt_batch`
preserves the remaining `OperatorBatch` metadata. Neither large-scale denoising
pretraining nor pretrained DPOT checkpoints are bundled.

::: phydrax.nn.operator.architectures.Poseidon
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.DPOT
    options:
        members:
            - __init__
            - __call__
            - corrupt_batch

---

::: phydrax.nn.operator.architectures.dpot_corrupt_history

### Stable temporal evolution and learned Green kernels

`KoopmanTemporalOperator` quadrature-pools a state at elapsed time zero, evolves
global nonlinear observables with a contractive continuous or discrete latent
operator, and decodes an explicit nonnegative time axis. Stability is guaranteed
for the latent transition parameterization, not for prediction error or exact
conservation. Source and query must be tensor-product grids with matching
spatial axis names and order; a different regular query grid is allowed, an
arbitrary point cloud is not.

`GreenKernelOperator` is a learned volume/boundary prototype with distinct
forcing and boundary integral paths and arbitrary query coordinates. Both
sources must provide unnormalized physical quadrature and masks for padding.
Boundary normals or condition descriptors belong in boundary value channels.
The learned kernels do not impose a particular Green function, PDE, or boundary
condition exactly.

::: phydrax.nn.operator.architectures.KoopmanTemporalOperator
    options:
        members:
            - __init__
            - __call__
            - decay_rates
            - evolution_matrix

---

::: phydrax.nn.operator.architectures.GreenKernelOperator
    options:
        members:
            - __init__
            - __call__

### Flower and geometry-aware warp layers

`Flower` keeps the paper-faithful architecture as its default: learned
stride-two/transposed-convolution transitions, coincident tensor grids,
source-hole rejection, deterministic routes, and no conservation projection.
Every broader behavior is explicit:

| Option | Contract |
| --- | --- |
| `transition_mode="resolution_consistent"` | Measure-aware pair restriction and physical-coordinate prolongation; required for nonuniform multilevel grids and masked multilevel execution |
| `query_mode="interpolate"` | Decode the aligned dense field to a different tensor grid or explicit point coordinates |
| `source_mask_mode="renormalize"` | Normalize interpolation over valid stencil corners |
| `source_mask_mode="strict"` | Reject every stencil that crosses an invalid source point |
| `probabilistic_routing=True` | Diagonal Gaussian displacement fields; an evaluation key samples a route and no key uses its mean |
| `conserve_mass=True` | Channelwise minimum-constant correction matching source and query integrals; equal input/output channel counts and physical query measure are required |

Periodic axes use a half-open node interval. Nonuniform periodic axes require
positive quadrature weights whose sum is the physical period. Conservative
arbitrary-point queries require explicit quadrature weights. Call
`evaluate_with_diagnostics` to obtain the exact evaluated displacement,
coordinates, Jacobian, determinant, interpolation support, and probabilistic
route scale without changing the ordinary model return type.

`MultiheadWarp` is the regular-grid routing layer. `warp_field` and
`conservative_remap` expose scalar, density, vector, covector, and mixed-tensor
pullbacks through `phydrax.metrix.TensorType`. `ManifoldMultiheadWarp` instead
requires a caller-supplied ambient tangent projector and retraction; ambient
Euclidean displacement is not treated as intrinsically valid manifold transport.

---

::: phydrax.nn.operator.architectures.Flower
    options:
        members:
            - __init__
            - __call__
            - evaluate_with_diagnostics

---

::: phydrax.nn.layers.MultiheadWarp
    options:
        members:
            - __init__
            - __call__
            - diagnostics
            - diagnostics_from_displacement
            - displacement
            - transport

---

::: phydrax.nn.layers.ProbabilisticMultiheadWarp
    options:
        members:
            - __init__
            - __call__
            - diagnostics
            - distribution

---

::: phydrax.nn.layers.ManifoldMultiheadWarp
    options:
        members:
            - __init__
            - __call__
            - diagnostics
            - displacement

---

::: phydrax.metrix.TensorType

---

::: phydrax.nn.layers.warp_field

---

::: phydrax.nn.layers.conservative_remap

### Public maturity tiers

`operator_architecture_status(name)` is the canonical maturity registry. Tiers
describe the public implementation contract, not a claim that one family wins
every PDE:

| Tier | Exact registry entries | API stability | Recommendation eligibility |
| --- | --- | --- | --- |
| Stable | `FNO`, `TFNO`, `DeepONet`, `MIONet`, `PODDeepONet` | Stable | Requires a current promoted scenario |
| Experimental | `HOFNO`, `CNO`, `GraphNeuralOperator`, `SFNO`, `LocalDifferentialOperator`, `LocalGlobalOperator`, `LocalIntegralOperator`, `OperatorAttention`, `SliceAttention`, `AxialOperatorAttention`, `CodomainAttention`, `IFNO`, `AxialFactorizedFNO`, `ConditionalFlowFunctionOperator`, `LinearRecurrentOperator` | Experimental | Requires a current promoted scenario |
| Research | `Flower`, `UNO`, `DiagonalStateSpaceMixer`, `SelectiveStateSpaceMixer`, `WeightSpaceOperator`, `LatticeEquivariantCNO`, `OrthogonalEquivariantPointCNO`, `LaplaceTemporalOperator`, `GINO`, `FunctionFrameReconstructor`, `GeometryInformedFlower`, `RIGNO`, `GAOT`, `WaveletNeuralOperator`, `MultiwaveletOperator`, `ManifoldSpectralOperator`, `CoordinateConditionedOperator`, `ChemicalConditionalAffineOperator`, `ConditionalFunctionFrameFlowOperator`, `UPT`, `CochainNeuralOperator`, `ABUPT`, `CANTO`, `CoDANO`, `EqGINO`, `InContextOperator`, `GaussianFunctionOperator`, `Poseidon`, `DPOT`, `Transolver`, `TransolverPlusPlus`, `GNOT`, `KoopmanTemporalOperator`, `GreenKernelOperator`, `HilbertBundleOperator` | Research | Requires a current promoted scenario |

TFNO is `FNO(factorization="tucker")`. MIONet is a product-fusion `DeepONet`
with a mapping of branch encoders. POD-DeepONet is a `DeepONet` with a fixed
`PODBasis` trunk. The registry normalizes those names and aliases while keeping
their underlying architecture and configuration visible. Unknown names fail
closed rather than inheriting a tier.

No maturity tier is recommendation-eligible by itself. Recommendation eligibility
is derived only from a current `OperatorScenarioPromotion` with retained
scenario-specific evidence. Experimental and research entries remain public so
users can select them explicitly; public availability, focused regression
coverage, a stable API, pretrained weights, or a research label is not a
recommendation or a claim of benchmark superiority.

The current catalog deliberately separates its five API-stable entries from
scientific promotion. `TFNO` is a Tucker-factorized configuration of the
canonical FNO core; `MIONet` and `PODDeepONet` are explicit DeepONet
configurations rather than parallel implementations. Attention entries are
reusable layers, not standalone roadmap recommendations. The checked decision
artifacts below are historical diagnostics and currently promote no scenario.

Non-stable families remain explicit opt-ins only while their distinct execution
contract justifies their maintenance burden. A family may be removed when
matched evidence does not establish enough practical value over a simpler
architecture. No family should enter the stable portfolio without scenario
integrity, matched multi-seed evidence, and the relevant family-parity checks.

---

::: phydrax.nn.operator.operator_architecture_status

---

::: phydrax.nn.operator.OperatorArchitectureStatus

### Architecture applicability

Choose from the geometry and operator contract, not from a single leaderboard.
The benchmark harness enforces the same source/query protocol across families.

| Family | Native geometry | Independent query set | Honest applicability and principal limitation |
| --- | --- | --- | --- |
| `FNO`, `TFNO` | Uniform tensor grid | No; source/query coincide | Periodic or padded translation-dominated fields and zero-shot regular-grid resolution transfer; FFT geometry and retained-mode bias remain |
| `HOFNO` | Uniform periodic tensor grid | No; source/query coincide | Explicit degree-controlled projected products with optional spectral de-aliasing; all-valid scalar/generic-channel fields only, and the experimental tier is not recommendation-eligible |
| `IFNO` / `AxialFactorizedFNO` | Uniform tensor grid | No | Shared-weight fixed-point iteration or sequential axis transforms; diagnostics do not early-stop IFNO, and axial transforms omit simultaneous cross-axis mixing |
| `WaveletNeuralOperator` / `MultiwaveletOperator` | Uniform coincident tensor grids; MWT is 1D | No | One model can process multiple compatible sample counts; transformed-axis count, levels, filters, boundary rules, and learned subband topology remain fixed |
| `ManifoldSpectralOperator` | Fixed/aligned manifold eigenbasis | Target plan only | Intrinsic spectral processing across pre-aligned discretizations; reuse the numerical plan directly, not through a provider, and do not infer alignment across remeshed manifolds |
| `BasisSpectralConvND` | Separable nonuniform tensor grid | No | Boundary-adapted sine/cosine/Legendre expansions; dense transforms and separable grids only |
| `CNO` / `UNO` | Uniform tensor grid | No | Alias-controlled or multiscale grid fields; convolutional geometry, hierarchy, and divisibility constraints |
| `LatticeEquivariantCNO` | Periodic coincident tensor grid with a declared finite signed-permutation group | No | Exact finite-group tensor equivariance on equal lattice extents; centered odd kernels, typed channels, and no continuous-group or arbitrary-grid claim |
| `DeepONet`, `MIONet`, `PODDeepONet` | Fixed/variable sensors or point clouds | Yes; POD uses its fixed output basis | Function-to-point and multiple-input maps; finite branch–trunk rank, while POD cannot leave its fitted span |
| `GraphNeuralOperator` | Graph or point geometry | Yes | GraphIR message passing and source-to-query transfer; graph construction and receptive field are part of the model |
| `CochainNeuralOperator` | Typed cochains on one native metric cell complex | Resolution transfer on a compatible complex relation | Degree-valid native Hilbert-complex routes and optional harmonic projection; requires oriented incidence, an admitted full Gram/Riesz pairing, and declared field semantics |
| `HilbertBundleOperator` | Graph, simplicial, point cloud, or manifold (optional topology and quadrature; masks supported) | Coincident or shared-topology queries only | Matrix-free sheaf and Hilbert-bundle spectral convolutions with optional fiber codecs; resolution transfer across discretizations is conditional on an inductive transport (`ContinuousConnectionTransport` or `IdentityEdgeTransport`), while transductive per-edge transports remain bound to their training graph |
| `LocalDifferentialOperator`, `LocalIntegralOperator`, `LocalGlobalOperator` | Coordinates on grids or point clouds | Yes | Local closures and kernels with dimensional radii; finite neighborhoods and sampling quality limit them |
| `OperatorAttention`, `SliceAttention`, `AxialOperatorAttention`, `CodomainAttention` | Weighted point sets or tensor axes | Cross-attention can use separate queries | Layer primitives rather than complete roadmap models; quadratic, slice, axial, or field-factorization bottlenecks remain |
| `LaplaceTemporalOperator` | Monotone nonperiodic time samples | Yes in time | Stable causal transients within a pole–residue model class |
| `DiagonalStateSpaceMixer` / `SelectiveStateSpaceMixer` | Coincident monotone time samples | No | Exact irregular-time affine recurrence; the selective variant adds input-dependent step/injection/readout maps, packed resets, and extrapolation diagnostics without arbitrary-query decoding |
| `LinearRecurrentOperator` | Coincident ordered samples | No | Stable complex-diagonal sample-index recurrence with packed masks; coordinates establish order but do not parameterize continuous-time dynamics |
| `WeightSpaceOperator` | Ordered observations plus coordinate queries | Yes | Stable diagonal evolution in an explicit real root-model parameter subspace; root evaluation cost and the selected finite-dimensional subspace remain bottlenecks |
| `SFNO` | One exact native spherical colatitude–longitude sampling theorem | No | Degree-shared rotation-equivariant filtering for real spin-zero fields; fixed bandlimit and plan, all-valid masks, and no arbitrary-grid or resolution-transfer claim |
| `GINO`, `RIGNO`, `GAOT` | Meshes and point clouds | Yes | Geometry-dependent PDEs; graph/latent construction, physical measure, and transfer discretization remain |
| `GeometryInformedFlower` | Weighted point clouds or rasterized irregular domains | Yes | Geometry transfer around a masked multiscale Flower processor; ambient point neighborhoods do not encode mesh connectivity or intrinsic geodesics |
| `EqGINO` | 3D point geometry with O(3) representations | Yes | Equivariant scalar/vector/tensor fields; finite radius and declared representation content constrain the map |
| `UPT` | Weighted source set | Yes | Fixed latent-token compression and arbitrary-query decoding; token count is an information bottleneck |
| `ABUPT` | Typed weighted branches and anchors (including coordinate-only branches) | Yes, by declared prediction branch | Heterogeneous interacting physics branches with optional shared `processor_group` weights, ND-RoPE, `AdaLNZero` conditioning, and chunked multi-layer decoding; graph roles, anchor capacities, and interactions must be specified |
| `CANTO` | Rational multi-patch NURBS CAD (`NURBSPatchSamples`) plus optional point/grid volume branches | Yes, surface, volume, or custom prediction branches | Gauge-invariant NURBS tokenization, area-weighted patch attention or `PerceiverPool` compression, ND-RoPE, `AdaLNZero`, and KV-cached chunked field decoding; research tier requires CAD-PDE validation before promotion |
| `CoDANO` | Heterogeneous named fields on a common tensor latent grid | Yes | Multiphysics field fusion with declared roles; common-grid transfer and latent spectral discretization remain |
| `CoordinateConditionedOperator` | Any branch-encoder source geometry | Yes | NOMAD-style nonlinear coordinate decoding; one global function latent can bottleneck complex fields |
| `InContextOperator` | Weighted demonstrations plus current source/query | Yes | Supervised function demonstrations; static prompt capacity and no bundled task-distribution pretraining |
| `GaussianFunctionOperator` | Inherited from its base operator | Inherited | Coherent diagonal-plus-low-rank function distributions; calibration and geometry validity are not added by the wrapper |
| `ConditionalFlowFunctionOperator` | Constructor-fixed tensor grid or point cloud with one shared mask | No | Conditional non-Gaussian complete-field density; finite native flow event size forbids changed query geometry or resolution transfer |
| `PDEConditionEncoder` | Canonical PDE-IR token tree | Conditioning branch only | Structure-aware global equation conditioning; the downstream operator must consume it and no PDE is enforced automatically |
| `Poseidon` | Constructor-fixed 2D tensor grid | No | Native scOT-style multiscale architecture; divisibility constraints and no bundled pretraining/checkpoint |
| `DPOT` | Fixed 2D grid with history/forecast axes | No in space; fixed forecast axis | AFNO autoregression and denoising corruption; static horizon/shape and no bundled large-scale pretraining/checkpoint |
| `Transolver` / `TransolverPlusPlus` | Weighted physical points | Yes | Hard slices at `slice_top_k=1`, normalized overlap above one; slice count/top-k are information bottlenecks |
| `GNOT` | Named heterogeneous point/grid sources | Yes | Per-source encoders and learned query-local gates; all source/query measures and masks must remain physically meaningful |
| `KoopmanTemporalOperator` | Tensor-product spatial grid plus explicit time | A different regular spatial grid and times only | Contractive latent evolution; stability does not ensure forecast accuracy and point clouds are rejected |
| `GreenKernelOperator` | Volume and boundary point/grid samples | Yes | Separate learned volume/boundary integrals; physical quadrature is mandatory and exact PDE/BC satisfaction is not imposed |

Fixed-grid operators deliberately reject or semantically exclude an unrelated
query cloud. Use branch–trunk, local/graph transfer, UPT/ABUPT, Transolver,
GNOT/CoDANO, NOMAD-style decoding, EqGINO, or Green kernels when sensors and
queries differ. Preserve masks whenever cardinality varies and use physical
quadrature for every continuum integral or measure-aware attention path;
padding without a mask and irregular sampling without a measure change the
mathematical operator.

#### Reliability benchmark

The Operator Benchmark protocol writes canonical validation artifacts. It is a
validation and promotion protocol, not a single leaderboard. Its twenty
ladders cover smooth periodic dynamics, controlled degree-one/degree-two
polynomial Poisson maps, shocks, elliptic coefficient contrast, irregular
geometry, independent source/query sets, multiple functional inputs, long
rollouts, causal transients, spherical fields, geometry/parameter extrapolation,
exact or deliberately broken square-group symmetry, mixed-degree Darcy
cochains, and annular harmonic one-form projection.

The command profiles are deliberately distinct:

| Profile | Cases per generated level | Role | Promotion eligible |
| --- | ---: | --- | --- |
| `smoke` | 8 | API, shape, and artifact smoke test | No |
| `shortlist` | 24 | Eliminate unsuitable families cheaply | No |
| `decision` | 128 | Final five-seed, resumable comparison | Yes |

##### Intended Flower portfolio

Flower coverage is planned as three named, separately reported
configurations: paper-faithful one-level (`levels=1`), paper-faithful
multilevel (`levels>1` with learned stride-two transitions), and multilevel
resolution-consistent Flower
(`transition_mode="resolution_consistent"`). For this portfolio, all use
`boundary="periodic"`, `query_mode="coincident"`, and
`probabilistic_routing=False`. The default `transition_mode="learned"` defines
the paper-faithful behavior; resolution-consistent transitions are explicit
opt-in behavior, not a new default.

The architecture-neutral ladders cover smooth constant-speed and
variable-speed periodic advection, viscous periodic Burgers shock formation
and long rollout, and periodic acoustic waves. Their scenario records expose
grid resolution, time step and horizon; advection speed or speed range;
Burgers viscosity or Reynolds-like range; and acoustic wave speed and
wavenumber content. This makes translation/phase, finite outputs, periodic
mass conservation, shock steepening and viscous smoothing, long-rollout
behavior, and acoustic phase/energy behavior directly checkable.

Each deterministic case keeps its seed and physical-realization ID in the
existing scenario dataclass and checksum pathway. Provenance identifies the
equation, periodic boundary convention, initial-condition population,
physical/discretization ranges, and reference construction. Analytic
translation or phase is the reference where available; numerical references
instead require residual and grid-refinement evidence. A resolution shift
reuses the physical realization rather than generating a different case.
These checks feed the existing runner and the same integrity, hardness,
accuracy, robustness, efficiency, matching, parity, and provenance promotion
gates; there is no Flower-specific exception. Existing quick/smoke profiles
remain small and promotion-ineligible.

Comparator coverage remains honest. FNO and IFNO are eligible only on aligned
uniform coincident grids and are not independent-query decoders. CNO and UNO
also require compatible hierarchy and divisibility. WNO and MWT may reuse one
model across compatible resolution levels, but their transformed-axis count,
uniform coincident geometry, level depth, filter or polynomial order, and
boundary semantics remain fixed. Therefore no FNO/IFNO/CNO/UNO/Wavelet
comparator is implied for a level whose grid semantics violate its contract.

Every generated population uses a deterministic seed and independent multimode
coefficients. Resolution and geometry shifts reuse the same physical
realizations rather than silently changing both the PDE instance and the
discretization. The registry now admits 34 easy/hard levels to the shortlist
hardness contract, including six transport/acoustic levels and four
square-symmetry/control levels. The checked-in core decision evidence predates
those additions and covers 22 levels; for that historical core only, the
recorded minima are source effective rank 7.22, target effective rank 3.33,
99%-energy target rank 6, and train-to-test realization distance 0.061. Fresh
34-level decision artifacts are required before quoting updated continuous-rank
minima. The live shortlist contract requires every level to pass its rank,
realization-separation, and 0.05 persistence gates.

Scenario checks happen before promotion:

- physical-realization IDs must be disjoint across train, validation, and test;
- provenance, dimensional ranges, and reference-solver evidence must be
  complete;
- identity and persistence baselines must not solve the training map;
- the nearest held-out realization must remain separated from training;
- concatenated source inputs and targets must pass effective-rank,
  99%-energy-rank, and rank-fraction thresholds.

Raw sensor corruption and missing sensors are different evaluations.
`sensor_corruption` zeroes values without changing the observation mask;
`sensor_dropout` zeroes the same kind of values and marks them missing.
`--train-sensor-dropout` creates a separate deterministic mask-augmented
training run while leaving validation and test data untouched.

The standard full benchmark expands missing-sensor evaluation into a nested
10%, 30%, and 50% dropout ladder generated from one random ordering; quick mode
keeps one 30% smoke point. `irregular_causal_relaxation_scenario` provides
case-specific nonuniform time schedules, a longer and more irregular step-range
shift, and a ragged prefix probe. The `selective_state_space` configuration
records its fitted physical step range and uses associative execution. Neither
configuration is promotion evidence by itself.

Three comparison modes are available:

- **capacity matched** selects the closest architecture-specific size only when
  the target lies in the common feasible parameter range;
- **compute matched** compiles a normalized loss-and-gradient step and matches
  compiler-reported JAX/XLA FLOPs while recording compiler-reported accessed bytes;
- **Pareto** sweeps every requested size scale and reports validation error,
  worst shifted error, training FLOPs, synchronized steady inference latency,
  compiler-estimated executable memory, and parameter count.

Every evaluation records lowering, compilation, first execution, and every steady
inference sample separately. Compiler memory is the explicit argument + output +
temporary estimate for that executable; it is not the process allocator high-water mark.
An unavailable compiler objective remains `None`, making the Pareto point incomplete
with no dominance label.

Every learning-rate/seed/size trial persists its full training curve, periodic
validation curve, best checkpoint, optimizer state, PRNG key, elapsed time, and
resume point. Plateau detection accepts absolute and relative improvement
thresholds. The selected best-validation state is restored before shifted test
sets are evaluated exactly once. Test metrics therefore cannot influence
hyperparameter or early-stopping decisions.

Each run writes one JSON document and eight Parquet tables: aggregates, complete
trials, sample-efficiency curves, paired symmetry defects, scenario-difficulty
audits, Pareto fronts, per-scenario promotions, and portfolio promotions. The
schema records source/target rank, realization novelty, convergence rate, size
scale, comparison measurements, statistical confidence intervals, and every
gate reason.

Promotion is conjunctive. A candidate must pass integrity, baseline hardness,
five-seed convergence and variance, nominal accuracy, shift robustness,
runtime/parameter/memory limits, a capacity or measured-FLOP ratio within 10% of
the common target, and pinned family parity. Reference baselines are never
promotable. Quick and shortlist
profiles are explicitly ineligible. Missing evidence means no promotion, not an
inferred recommendation.

The checked-in parity evidence is
`tools/operator_benchmarks/reference/family_parity.json`. Its immutable revisions
pin the official DeepONet specification, NeuralOperator, Laplace-operator,
torch-harmonics, RIGNO, and GAOT sources. Those family checks exercise
branch-trunk contraction, dense versus factorized spectral weights, direct
versus recurrent causal quadrature, spherical longitude equivariance, the GINO
weighted integral transform, RIGNO regional permutation equivariance, and GAOT
measure-aware scaled dot-product attention.

External checkpoint procurement is recorded separately in
`tools/operator_benchmarks/reference/external_candidates.json`.
`ExternalOperatorAdapter` loads a candidate only after code and weight licenses,
input/output schemas, preprocessing, normalization, dataset provenance,
checkpoint URI, immutable revision, and SHA-256 checks all pass. It must then
beat the best native model on every matched nominal, robustness, latency, and
parameter-count regime.

#### Evidence status

Checked-in artifacts under `tools/operator_benchmarks/reference/converged/`
are bounded diagnostics for the current geometry families, not promotion
evidence. Superseded historical reference generations are not part of the
runtime or repository contract.

Current reports retain named per-field metrics and target schemas, post-split symmetry augmentation, per-seed paired
group-action defects, base-realization sample-efficiency curves, selected
architecture size scales, parameter counts, and measured training FLOPs. The
square-symmetry ladder compares ordinary FNO with a rotationally augmented FNO
as a diagnostic; augmentation does not imply exact architecture-level
equivariance or a specialized promotion claim.

The first decision run evaluated the hard independent-query Green
operator with 128 physical cases, seeds 0–4, 300 maximum steps, one pinned
learning rate, and a single size scale. The scenario audit passes with source
effective rank 15.33, target effective rank 10.18, 99%-energy target rank 19,
and nearest held-out realization distance 0.677.

| Candidate | Parameters | Convergence rate | Nominal | Query geometry | Input noise | Raw corruption | Masked dropout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant reference | 0 | 1.0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Nearest-neighbor reference | 0 | 1.0 | 30.5300 | 31.1174 | 30.5017 | 25.2342 | 25.6279 |
| `DeepONet` | 7,297 | 0.6 | 1.0013 | 1.0020 | 1.0013 | 1.0013 | 1.0010 |
| `LocalIntegralOperator` | 2,641 | 0.2 | 0.9955 | 0.9960 | 0.9955 | 0.9973 | 0.9974 |

Neither learned model beats the constant reference materially, and neither
converges for all five seeds. No candidate is promoted. These historical artifacts
predate explicit lowering/compilation/first-execution separation and recorded the
process-level peak-memory field as unavailable on CPU. They remain historical
diagnostics rather than inputs to the current promotion contract. POD-ROM is
structurally inapplicable because the evaluation changes query geometry; requested
architectures that are absent from every selected scenario now fail before training
instead of disappearing from the report.


A separate five-seed `DeepONet` run applies 20% mask-aware sensor dropout to
training only. Nominal relative L2 changes from 1.00133 ± 0.00151 to
1.00133 ± 0.00153; masked-dropout relative L2 changes from
1.00100 ± 0.00096 to 1.00092 ± 0.00100. The difference is smaller than the
seed dispersion. This augmentation therefore provides no measured benefit on
the hard independent-query case and is not used to justify promotion.


The hard causal-transient decision run also passes the data audit: source
effective rank 18.78, target effective rank 19.54, 99%-energy target rank 30,
and nearest-realization distance 0.772.

| Candidate | Parameters | Convergence rate | Nominal | Resolution transfer | Input noise | Raw corruption | Masked dropout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant reference | 0 | 1.0 | 0.9986 | 0.9986 | 0.9986 | 0.9986 | 0.9986 |
| Nearest-neighbor reference | 0 | 1.0 | 6.9951 | 7.0007 | 7.0010 | 5.8298 | 5.8305 |
| `DeepONet` | 7,297 | 0.0 | 1.0012 | 1.0012 | 1.0014 | 1.0057 | 1.0141 |
| `LaplaceTemporalOperator` | 74 | 0.2 | 1.0664 | 1.0191 | 1.0679 | 1.0547 | 1.1450 |

Neither learned candidate beats the constant reference or converges reliably.
The Laplace model also has large seed dispersion: its nominal relative-L2
standard deviation is 0.409. It remains research-tier pending a diagnosed
optimization or expressivity improvement; pole-count efficiency alone is not a
promotion argument.


The hard smooth-periodic decision run passes with source effective rank 29.76,
target effective rank 22.56, 99%-energy target rank 58, and nearest-realization
distance 0.880.

| Candidate | Parameters | Convergence rate | Nominal | Input noise | Raw corruption | Masked dropout |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant reference | 0 | 1.0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| `FNO` | 1,185,538 | 0.2 | 0.3656 | 0.3698 | 0.6597 | 0.6587 |
| TFNO configuration | 48,898 | 0.0 | 0.5458 | 0.5508 | 0.8321 | 0.8271 |

`FNO` is materially more accurate than the constant reference, but it does not
meet the accuracy, variance, efficiency, or five-seed convergence gates. TFNO
reduces the parameter count by 24.2× at lower accuracy and without converged
seeds. Neither is promoted by this run.

CNO was intentionally omitted from the final artifact after the original
five-seed command exceeded one hour with only seed 0 at step 125 of 300 and
four CNO seeds unstarted. That interrupted run exposed process-dependent
scenario checksums caused by last-bit FFT roundoff. Reference generation is now
bitwise stable across fresh processes, checksum identity records the reference
verdict instead of incidental residual roundoff, and a fresh-process `--resume`
restored every FNO/TFNO trial at step 250 or 300 without retraining. The
incomplete CNO run supplies no promotion evidence.


### Architecture-aware uncertainty

Start with independently trained ensembles for every family. Add a posterior
subspace only when its parameterization matches the architecture and its cost is
justified. The generic `ParameterSubspace.last_layer()` follows global PyTree order;
it is not an architecture-aware selector.

| Family | Practical first method | Targeted posterior subspace | Architecture-specific caution |
| --- | --- | --- | --- |
| `FNO` / TFNO | Deep ensemble; coherent channel-shared MC dropout | Final projection, then explicitly named spectral blocks | Full spectral-weight posteriors are large; preserve signed-frequency structure |
| `DeepONet` | Deep ensemble | Final branch head plus trunk head, bias, and fusion parameters as intended | Selecting only the globally final branch under-represents uncertainty |
| MIONet configuration | Deep ensemble | Every coefficient-producing branch head, trunk head, fusion mixer, and bias | Product fusion makes the joint head posterior nonlinear |
| POD-DeepONet | Deep ensemble or branch-head posterior | Coefficient-producing branch head and bias | No uncertainty method recovers output modes absent from the fixed POD span |
| `CNO` / `UNO` | Deep ensemble; configured dropout | Final decoder/readout | Grid and multiresolution assumptions still govern shifted predictions |
| `LatticeEquivariantCNO` | Deep ensemble | Invariant-basis coefficients or final equivariant projection | Arbitrary channel-wise posteriors can leave the finite-group intertwiner subspace |
| Local operators | Deep ensemble | Final local/global decoder or selected kernel parameters | Neighborhood radius and sampling-density shift are model-form risks |
| Operator attention / Transolver | Deep ensemble | Final value/readout projections first | Full attention posteriors are expensive; slice bottlenecks remain |
| `LaplaceTemporalOperator` | Deep ensemble | Stable pole/residue parameter subset with constraints preserved | Do not break conjugate pairing or negative-real-part stability |
| Recurrent and selective sequence operators | Deep ensemble | Stable mode, injection, or readout parameters selected explicitly | Preserve radius/decay parameterizations and packed reset semantics |
| `WeightSpaceOperator` | Deep ensemble first | Recurrence parameters or a separately justified root-model subspace | Do not conflate recurrent parameter state with epistemic posterior samples |
| `SFNO` | Deep ensemble | Selected harmonic-degree gains or final projection | Parameterization must preserve rotation equivariance |
| Graph geometry pipelines | Heterogeneous or homogeneous ensemble | Final graph decoder/readout | Query graph and source measures remain part of the predictive contract |
| External adapters | Ensemble only after manifest validation | Framework-specific, explicitly mapped leaves | Schema, normalization, provenance, and checkpoint identity must match |

`OperatorPredictiveField` preserves query masks, quadrature, case axes, and output
channels through these methods. `FixedOperatorObservationLikelihood` is the bridge
to MAP, NUTS/HMC, Pathfinder, SMC, and Laplace inference. It represents finite noisy
observations, not an operator training norm. `OperatorFunctionalConformal` provides
whole-field calibration after a disjoint physical-case split. See the
[operator-UQ guide](../../guides_uncertainty.md#neural-operator-uncertainty) and
[cookbook](../../cookbook/operator_uncertainty.md).

### Losses, training, and external models

Operator metrics reduce over sample coordinates before averaging physical cases:
`operator_l2_loss`, `operator_h1_loss`, `operator_sobolev_loss`,
`operator_spectral_loss`, and `operator_conservation_error`.

`OperatorDatasetConstraint` and `PhysicsInformedOperatorConstraint` attach array
data and residual terms at the same or different resolutions.
`DifferentialPhysicsInformedOperatorConstraint` instead binds a source context as
a coordinate-aware `DomainFunction`, so residual builders can compose ordinary
PhydraX `grad`, `laplacian`, divergence, and integral operators without manual
finite differences. PINO remains a training composition, not a separate model
class.

`OperatorContextModel` and `bind_operator_context` expose independent,
differentiable point queries while keeping all source functions fixed. A
`TrainedOperator` context selects its query and field through `port_mapping`
against the caller's `owner_ports` and records the audited `port_binding`; raw
operators select by `query_name` and `field_name`.

The `operator.training` package supplies deterministic dataset splits,
mask-preserving collation, persisted training-only normalization, exact
model/optimizer/RNG checkpoints, explicit parameter/compute/reduction dtypes,
scheduled autoregressive rollouts, and prefetching sharded loaders.
`OperatorDataset` carries `case_log_weights` and `case_mask` as part of the
canonical finite-case measure. Eager and callback-backed `OperatorCase` sources
propagate the same relative log mass and active flag. Exhaustive epoch batches
have unit inclusion factors; a correction is applied only when a genuinely
non-exhaustive sampler supplies its proposal probability. Losses normalize this
measure in the log domain, so weighted and masked objectives remain invariant to
arbitrary microbatch partitions and extreme finite log-weight ranges.


`OperatorDTypePolicy` makes placement executable. Trainable parameters remain in
`parameter_dtype`; each forward pass builds a transient `compute_dtype` view;
losses, metrics, and gradient numerator accumulation use `reduction_dtype`.
Normalized gradients are cast back to the corresponding persistent parameter
dtype before the optimizer transition. Coordinate, quadrature, mask, and
topology arrays are never quantized as model values.
`matmul_precision` is scoped with JAX around model execution. FNO spectral
convolutions promote float16/bfloat16 values to float32 FFTs (and float64 values
to float64 FFTs), then cast the inverse transform back to compute dtype.

Float16 training requires an explicit `OperatorLossScalePolicy`. A nonfinite
microstep discards the complete accumulation window and backs off one replicated
scale; only a finite optimizer candidate commits parameters and optimizer state.
The scale, growth counter, and nonfinite count are checkpointed for bitwise
resume. Artifact format 4 and training-checkpoint format 3 persist the dtype
policy and resolved real/complex precision evidence and reject older or
inconsistent manifests.

`OperatorEpochPlan` is the operator-facing view of PhydraX's shared finite-index
data-plane engine. It maps each logical position directly to one case index with
a versioned, stateless permutation, never allocates a dataset-sized shuffle
array, and jumps directly to an exact `start_batch` resume suffix. The same
ordering engine drives array-backed UQ minibatches; operator collation and UQ
factor padding remain domain-owned. Loader prefetch is one bounded, ordered host
producer followed by device placement and is enabled only for sources that
declare background reads safe. Otherwise the same iterator runs synchronously.
Short final operator batches remain logical tails. Case-sharded loaders pad only
their physical capacity to the mesh divisor and mark every padding lane inactive,
so losses, metrics, gradients, and reported case support remain unchanged.

`ExternalOperatorAdapter` requires an `OperatorCheckpointManifest` with
immutable source and checkpoint revisions, separate code and weight licenses,
field schemas, preprocessing, normalization, dataset provenance, and a mandatory
SHA-256 digest, plus the runner's declared `ExecutionCapabilities`. The artifact
`binding` is always derived from `OperatorCheckpointManifest.binding_identity()`;
the manifest is its single authority and no other binding can be attached.
Loading verifies the checkpoint before framework-specific
tokenization or execution, and every call is admitted against the capabilities
before the runner runs: a host-only runner is refused under `jit`, `vmap`,
`grad`, `jvp`, and `vjp`, has no JAX derivative route, and cannot use the
compiled `OperatorExecutionPlan` strategy. `OperatorContextModel` carries the
operator's capabilities and applies the same admission.

---

::: phydrax.nn.operator.adapters.OperatorContextModel
    options:
        members:
            - __init__
            - __call__
            - domain_function

---

::: phydrax.nn.operator.training.OperatorNormalizationPolicy
    options:
        members:
            - normalize_batch
            - denormalize_batch
            - normalize_targets
            - denormalize_prediction

---

::: phydrax.nn.operator.training.OperatorBatchLoader
    options:
        members:
            - __init__
            - epoch
            - epoch_plan
            - fingerprint
            - effective_prefetch

### Canonical operator data and task contracts

`OperatorBatch` is the only execution batch. It stores named source functions and
named query geometries; `OperatorTargetBatch` stores named supervised fields.
`OperatorTask` is the immutable scientific contract used by validation,
training, artifacts, and deployed inference. Operator field and query-coordinate
dimensions are exact `DimensionSignature` values. The task's
`dimension_basis` is only their deterministic dense token encoding order; it
does not participate in PDE canonical identity. The task records source/query
structure separately from fixed-query discretization. Fitting requires both
semantics to be explicit. Fixed queries must share geometry across cases and
batches, and their physical geometry fingerprints are enforced by
`TrainedOperator`. A trained operator combines the task with an execution model,
normalization, dtype policy, training evidence, provenance, physical output
pipeline, and an explicit port binding: `output_ports` declares the `ValuePort`
of each named model output and `port_mapping` binds those port IDs to task target
field ports (`OperatorFieldSpec.value_port()`); the audited `port_binding` routes
outputs to targets. The trained operator itself declares its task ports
(`model_ports()`).

---

::: phydrax.nn.operator.OperatorTask

---

::: phydrax.nn.operator.OperatorTrainingEvidence

---

::: phydrax.nn.operator.training.TrainedOperator
    options:
        members:
            - prepare
            - predict
            - predict_prepared

### Production fitting

`fit_operator` accepts an in-memory dataset, a selective `OperatorCaseSource`, or
an `OperatorBatchLoader`. It owns optimizer state, random keys, best-model
selection, validation scheduling, callbacks, exact checkpoint/resume,
microbatching, mixed precision, distributed case sharding, and the physical
output pipeline. `OperatorFitResult.execution_model` and
`last_execution_model` make the execution-space result explicit. Loss callables
and all callable schedules require stable identities for exact-resume
compatibility.

`gradient_accumulation=K` evaluates `K` independently keyed microbatches while
holding parameters, optimizer state, target parameters, and the logical schedule
step fixed. Each loss supplies a scaled numerator and non-negative support;
PhydraX merges them without exponentiating absolute log weights and normalizes
the accumulated numerator gradient exactly once. The final short window of each
epoch uses its actual support. A zero-support window consumes its microsteps but
does not advance the optimizer, target, validation, callback, selection, history,
or checkpoint lifecycle.

Accumulation greater than one requires loss terms with an explicit case-additive
mean contract. Case-axis sums, nonlinear mechanics risks, and ambiguous scalar
custom losses fail before the first training batch is consumed. They remain
available with `gradient_accumulation=1`; custom accumulated losses should return
one value per case through `OperatorLossTerm(case_reduction="per_case")`.
Optimizer-side delayed-update wrappers are not equivalent because they do not
control the surrounding training lifecycle.

`parameter_subspace=` restricts differentiation, gradient accumulation, and
optimizer state to exact selected model leaves. The subspace is validated
against the caller model, then rebased after parameter-dtype casting and model
replication. Its effective paths, shapes, dtypes, and total dimension are part
of the exact-resume fit contract. Low-rank adapted models require
`low_rank_parameter_subspace(model)`; omitting it or selecting anything other
than every adapter factor fails before optimizer initialization.

Operator fit checkpoints use a versioned semantic fit schema rather than the
concrete shape of the batch used to construct the fit. On resume, PhydraX
validates manifest fields, format version, state checksum, loader content and
ordering identity, and the saved logical cursor before reading a case. The
single setup probe is the next unconsumed batch and is retained for training;
prefix batches are neither reconstructed nor discarded. Changing prefetch
depth remains resume-compatible because it cannot change logical batches.

Optimizers with distinct training and evaluation iterates can supply
`evaluation_parameters(optimizer_state, training_parameters)`. Validation,
best-model selection, `execution_model`, and `last_execution_model` then use that
evaluation view; gradients and updates continue to use raw training parameters.
Checkpointed runs must also supply a stable `evaluation_parameters_id`. The
identifier is part of the exact-resume contract, so changing or omitting it rejects
resume before training continues. With the default `None` lifecycle, existing
checkpoint fingerprints are unchanged.

Every `TrainedOperator` owns one immutable `OperatorExecutionPlan`. The plan binds
task validation, training-only normalization, dtype placement, case sharding,
output physicalization, explicit-mask padding, and the eager or compiled execution
strategy. `prepare`, `predict_prepared`, and `predict` therefore share the same
validated field semantics. Compilation changes only the lowering strategy, and
that choice is recorded in the plan fingerprint guarding prepared inputs.

---

::: phydrax.nn.operator.training.OperatorExecutionPlan

---

::: phydrax.nn.operator.training.fit_operator

---

::: phydrax.nn.operator.training.OperatorFitResult

---

::: phydrax.nn.operator.training.OperatorValidationPolicy

---

::: phydrax.nn.operator.training.OperatorDTypePolicy

---

::: phydrax.nn.operator.training.OperatorPrecisionEvidence

---

::: phydrax.nn.operator.training.OperatorLossScalePolicy

---

::: phydrax.nn.operator.OperatorShardingPolicy

### Losses and physical-space output maps

`SupervisedOperatorLoss` supplies a named, measure-aware L2 objective and
performs the canonical case-weighted reduction. `OperatorLossTerm` adapts a
stable custom objective: custom terms must declare
`case_reduction="per_case"` and return shape `(case,)` when canonical case
weights are present; scalar custom terms fail closed rather than discarding
those weights. `WeakOperatorLoss` evaluates residual moments against one or
more test functions. `CochainResidualLoss` scatters typed prediction/source
samples onto their canonical cell complex, evaluates a
`CochainResidualProgram`, and applies a segmented Hodge-aware reduction.
`SpectralPDEResidualLoss` projects physical predictions onto one fixed tensor
spectral trial space and evaluates an all-coordinate
`CompiledSpectralResidual`; unlike `operator_spectral_loss`, it does not
require solution targets. Every generic term declares `space="physical"` or
`"execution"`; physical is the default.
`OperatorLossContext` carries paired predictions, batches, and targets for both
spaces. `OperatorOutputPipeline` applies exact hard-constraint and conservation
transforms only after dimensionalization, inside both fitting and
`TrainedOperator` inference. Targetless fitting requires explicit physics terms
and explicit or previously fitted output scaling.

---

::: phydrax.nn.operator.training.SupervisedOperatorLoss

---

::: phydrax.nn.operator.training.OperatorLossTerm

---

::: phydrax.nn.operator.training.WeakOperatorLoss


---

::: phydrax.nn.operator.training.OperatorLossContext

---

::: phydrax.nn.operator.training.CochainResidualInput

---

::: phydrax.nn.operator.training.CochainResidualLoss

---

::: phydrax.nn.operator.training.SpectralPDEResidualLoss
---

::: phydrax.nn.operator.training.HardConstraintTransform

---

::: phydrax.nn.operator.training.ConservationProjection

---

::: phydrax.nn.operator.training.OperatorOutputPipeline

### Measured metrics and matrix-free derivatives

The Hilbert helpers use the query's physical quadrature and mask and accept an
optional channel metric. `linearize_operator` fixes every source except the named
one and returns a matrix-free derivative. Its Hilbert adjoint uses independent
source/output measures and therefore is distinct from the raw Euclidean
pullback.
`OperatorFlowMatchingMetric` applies the same measure to one fixed-query velocity
event. It rejects per-case query geometry and changed event shape; using it does not
claim arbitrary-query density or resolution transfer.


---

::: phydrax.nn.operator.training.operator_hilbert_inner_product

---

::: phydrax.nn.operator.training.operator_hilbert_norm

---

::: phydrax.nn.operator.training.operator_hilbert_relative_error

---

::: phydrax.nn.operator.training.OperatorFlowMatchingMetric

---

::: phydrax.nn.operator.training.operator_weak_form_loss

---

::: phydrax.nn.operator.training.project_operator_conservation

---

::: phydrax.nn.operator.training.linearize_operator

---

::: phydrax.nn.operator.training.OperatorLinearization
    options:
        members:
            - pushforward
            - pullback
            - adjoint
            - adjoint_identity_error

### Lazy data, streaming inference, and artifacts

`OperatorCaseSource` separates lightweight case metadata from selective source
and target reads. Query sampling is applied before collation, so values,
coordinates, masks, and quadrature remain aligned. Encoded operators can decode
an `OperatorQuerySource` into an `OperatorPredictionSink` without retaining the
full query or prediction on device. The canonical artifact verifies execution-model
and training-state digests, fixed-query geometry fingerprints, physical
output-pipeline identity, normalization, dtype, provenance, and architecture
contracts before constructing a deployed operator. Portable recipes encode model
types and callables with versioned registry identities, never defining-module
paths, so package reorganization does not invalidate an artifact. Artifacts remain
development snapshots when the canonical representation itself changes.

---

::: phydrax.nn.operator.OperatorCaseSource

---

::: phydrax.nn.operator.CallbackOperatorCaseSource

---

::: phydrax.nn.operator.AnchorQuerySamplingPolicy

---

::: phydrax.nn.operator.training.decode_query_chunks

---

::: phydrax.nn.operator.training.save_operator_training_checkpoint

---

::: phydrax.nn.operator.training.load_operator_training_checkpoint

---

::: phydrax.nn.operator.training.save_operator_artifact

---

::: phydrax.nn.operator.training.load_trained_operator


### Capability-closure neural operators and structured dynamics

Wavelet operators now separate the finite source reconstruction from its query
continuation. `WaveletDecodePolicy` declares linear interpolation and fail-closed
support behavior; WNO and MWT accept independent tensor or point queries without
claiming a unique continuum DWT. `DirectionalSphericalWaveletPlan` fixes the
bandlimit, scales, orientations, scattering order, Wigner materialization cap,
and the existing spectral-modal transfer identity.

`OrthogonalEquivariantPointCNO` applies radial kernels blockwise through
`TensorFieldLayout`, giving exact finite-dimensional O(2)/O(3) covariance for
scalar, vector, and rank-two Cartesian blocks. Dense execution and
`OrthogonalPointTopology` both retain physical weights, masks, and a positive
cutoff margin. It does not broaden the finite-lattice claim of
`LatticeEquivariantCNO`.

`FunctionFrameSource` makes each source name, frame, projection policy, and
coefficient map explicit. `FunctionFrameReconstructor` projects every ordered
source independently, retains every report and frame identity in
`FunctionFrameEncoding`, and fuses only by declared sum, product, or learned
concatenation. `ConditionalFunctionFrameFlowOperator` normalizes only its fixed
coefficient event; arbitrary-query decoded fields are pushforwards and have no
sampled-field Lebesgue density without separate injective-map evidence.

`ConvolutionSupportPlan` declares periodic Fourier, bounded sine/Dirichlet,
cosine/Neumann, or prepared polynomial axes. CNO and UNO no longer infer
periodicity. Masked UNO transports numerator and observed mass independently at
every level and zeros only targets below the declared support threshold.

The structured-dynamics additions include declared associative recurrence
algebras, complex weight-space retention inside the stable disk,
`DiscreteStepContext`, multiple atomic rollout routes and step-aware controls,
structured port-Hamiltonian residual closure, fixed weighted subspaces,
autoencoded latent Onsager dynamics, and prepared causal-coordinate schedules.
Guarantees under nonlinear decoding remain latent unless a validated pullback
metric is supplied.

`ConstrainedPolyconvexPotential` is the restricted structurally guaranteed
constitutive family. Its report distinguishes polyconvexity, objectivity,
isotropy, coercivity, orientation margin, positive reference determinant, and
the numerical reference stress/tangent audit. Generic `PolyconvexPotential`
continues to make only its original lifted-convexity claim.

`load_pretrained_operator` verifies the catalog checksum before returning a pure
JAX predictor. The bundled FNO and DeepONet weights are seeded, first-party
demo arrays, not fitted models. Their `LicenseRef-PHYDRA` identifier refers
to the Phydra Non-Production License in the distribution's `LICENSE` file.
Bundling does not change architecture tier or recommendation eligibility.

## Trainable and adaptive KAN spline topology

`TrainableBSplineGridBank` is a trainable PyTree leaf bank with one independent
ordered span allocation per input and one homogeneous coefficient capacity.
Minimum spans preserve strict knot order without clipping. Polynomial and
positive-weight rational edge bases accept fixed/trainable single grids and
banks.

`refine_kan_edges` and `coarsen_kan_edges` are explicit between-epoch
transitions. Rational refinement transfers homogeneous numerator and
denominator coefficients, recenters the bounded log-weight gauge, and rejects
unrepresentable or nonpositive denominators. Coarsening reports conservative
numerator/denominator projection bounds. The returned model is a new immutable
PyTree with source/target topology IDs; optimizer state must be recreated, and
no ordinary derivative is claimed through the transition.

---

## Hilbert bundle operators

`HilbertBundleOperator` operates on sections over nodes of a discrete Hilbert
bundle or cellular sheaf, accepting either native node-entity `OperatorTopology`
or point-cloud coordinates discretized on the fly via
`manifold_heat_kernel_graph` (`point_cloud_bandwidth`, `point_cloud_k`,
`point_cloud_alpha`). Source and query topologies must reference the same
canonical graph (or coincident point-cloud sample shapes); node and query masks
are enforced throughout.

Each `HilbertBundleConvLayer` evaluates a matrix-free spectral filter declared by
`BundleFilterSpec` (`"chebyshev"`, `"monomial"`, `"heat"`, or `"rational"`,
selected by `BundleFilterKind`) with `"near_identity"` or `"glorot"` weight
initialization (`BundleInitKind`). When the active edge transport is unitary and
declares `supports_modal_fast_path=True` (such as `CirculantOrthogonalTransport`,
`DelayEdgeTransport`, `IdentityEdgeTransport`, or `ContinuousConnectionTransport`
with `head="circulant"` or `"delay"`), real Chebyshev and monomial layers with
Euclidean fiber metrics execute through a single `rfft`/`irfft` round-trip.

Transports may be shared across depth or supplied per layer. Resolution transfer
in the operator contract (`inductive_transport`) is advertised only when every
layer transport is inductive; transductive per-edge transports reject graphs
with a different canonical edge count. Optional fiber codecs subclassing
`AbstractFiberCodec` (`IdentityFiberCodec`, `FourierFiberCodec`,
`BasisTransformFiberCodec`, and `FunctionFrameFiberCodec`) project sampled fiber
functions into finite basis coordinates and decode back to fiber samples unless
`flatten_fiber_readout=True`.

`SheafAlignmentLoss` composes with `fit_operator` to align learned transports
and sections using either sheaf Dirichlet energy (`mode="dirichlet"`) or
normalized positive-definite kernel discrepancy (`mode="kernel"`, requiring an
`AbstractPositiveDefiniteKernel`, selected via `SheafAlignmentMode`).
`HilbertBundleOperator` is research tier: focused checks cover matrix-free
spectral convolutions, orthogonal and inductive edge transports, fiber codecs,
and alignment losses, while broad scientific benchmark qualification remains
pending. See [Hilbert bundles and cellular sheaves](../../guides_hilbert_bundles.md).

::: phydrax.nn.operator.architectures.HilbertBundleOperator
    options:
        members:
            - __init__
            - __call__
            - transport
            - transport_operator

---

::: phydrax.nn.operator.architectures.HilbertBundleConvLayer
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.operator.architectures.BundleFilterSpec

---

::: phydrax.nn.operator.architectures.BundleFilterKind

---

::: phydrax.nn.operator.architectures.BundleInitKind

---

::: phydrax.nn.operator.architectures.AbstractFiberCodec

---

::: phydrax.nn.operator.architectures.IdentityFiberCodec

---

::: phydrax.nn.operator.architectures.FourierFiberCodec

---

::: phydrax.nn.operator.architectures.BasisTransformFiberCodec

---

::: phydrax.nn.operator.architectures.FunctionFrameFiberCodec

---

::: phydrax.nn.operator.training.SheafAlignmentLoss

---

::: phydrax.nn.operator.training.SheafAlignmentMode
