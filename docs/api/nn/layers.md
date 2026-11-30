# Layers

Low-level model building blocks.

!!! note
    Key notes:

    - `Linear` supports Random Weight Factorization (RWF) or one explicit
      shape-preserving physical weight transform.
    - `Linear(..., dtype=...)` builds the weight, RWF log-scales and bias in one
      real floating dtype (for example `float32` with x64 enabled); invalid
      dtypes are refused before any key use. `None` keeps the default
      initialization and values. The dtype is a construction choice: inputs are
      not cast and no dtype field is stored.
    - `ComplexLinear` and `LowRankComplexLinear` keep trainable leaves real while
      evaluating exact complex-affine maps. The low-rank layer records spectral
      initializer truncation evidence and materializes its dense weight only on request.
    - `SpectralNeuron` evaluates one explicit zero-based ordered eigenvalue of a
      trainable affine real-symmetric matrix pencil. Increasing and decreasing
      coordinates use exact positive- and negative-semidefinite coefficients.
    - `Dropout(mode="feature")` shares one feature/channel mask over leading field axes.
    - Named LeCun, He/Kaiming, and Glorot/Xavier initializers follow JAX's
      post-truncation target-variance definitions; orthogonal initialization
      factors only the smaller rectangular orientation.
    - `inference_mode` switches every inference-aware leaf in mixed
      Phydrax/Equinox trees.
    - `AdaptiveResidual` starts exactly at the identity when `alpha=0`.
    - Recurrent cells consume a canonical `RecurrentBatch`; serial and associative
      execution share one reset and padding contract.
    - `MeasureNormalizedConvND` separates learned signed kernels from non-negative
      physical quadrature and observation masks.
    - `RotaryPositionEmbedding` applies orthogonal multi-axis rotary encodings
      over discrete indices or continuous N-dimensional coordinates without
      allocating trainable parameters; `attend_with_rotary` pairs it with
      `MeasureAwareAttention` and optional hoisted KV caches.

`MeasureNormalizedConvND` keeps zero extension as its ordinary default and
offers an explicit circular mode for periodic same-size fields. Circular
extension requires an odd effective kernel, modularly wraps sanitized measured
values and masked measure—even when the halo exceeds the grid—and performs a
valid convolution with the full periodic stencil denominator. The target mask
is applied on the original unpadded grid. Circular latent extension must not be
used as a substitute for physical boundary-value enforcement.

::: phydrax.nn.layers.Linear
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.layers.ComplexLinear
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.layers.LowRankComplexLinear
    options:
        members:
            - __init__
            - __call__
            - materialize_weight

::: phydrax.nn.layers.LowRankComplexLinearInitializationReport

---

## Spectral neuron

`SpectralNeuron` evaluates the ascending eigenvalue selected by `eigen_index`
from `A(x) = A₀ + Σᵢ xᵢAᵢ`. The index is mandatory and zero-based. The layer
preserves leading axes, returns a scalar per input case, and exposes the full
ordered spectrum, evaluated pencil, and effective coefficient matrices without
exposing raw factor coordinates.

`monotonicity` is declared in flattened layer-input coordinates. An
`"increasing"` feature has `Aᵢ ⪰ 0`; a `"decreasing"` feature has `Aᵢ ⪯ 0`;
`"free"` imposes only real symmetry. The smallest selected eigenvalue is
globally concave, the largest is globally convex, and a one-dimensional matrix
is both. These guarantees apply to the layer coordinates, so bounds and
monotonicity must be rescaled explicitly when an upstream preprocessor changes
physical units.

Fresh initialization records a conservative selected-eigengap certificate over
the declared box `‖x‖∞ ≤ initialization_radius`. The report is initialization
evidence, not a persistent invariant after parameter updates. Dense evaluation
costs `O(nd² + d³)` per input case. At an eigenvalue crossing the forward value
remains defined, but a unique derivative does not.

All coefficient matrices are jointly invariant under a common orthogonal basis
change. Raw entries therefore are not basis-independent explanations; use the
cluster-projector inspection API instead. The construction follows
[arXiv:2608.08003](https://arxiv.org/abs/2608.08003).

::: phydrax.nn.layers.SpectralNeuron
    options:
        members:
            - __init__
            - __call__
            - matrix_pencil
            - eigenvalues
            - materialize_coefficients

::: phydrax.nn.layers.SpectralNeuronInitializationReport

---
::: phydrax.nn.layers.SineLayer
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.layers.AdaptiveResidual
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.layers.MeasureNormalizedConvND
    options:
        members:
            - __init__
            - __call__

---

## Rotary position embeddings

`RotaryPositionEmbedding` implements continuous or discrete multi-axis rotary
position embeddings (ND-RoPE). Each attention head of width `head_dim` is
partitioned into `coord_dim` axial groups of
`pairs_per_axis = head_dim // (2 * coord_dim)` orthogonal 2D rotation planes,
leaving any trailing `head_dim - 2 * coord_dim * pairs_per_axis` channels
unrotated. Because each 2D rotation is orthogonal and linear in phase,
query–key dot products depend only on relative coordinate displacements and
preserve head norms.

`apply` accepts rank-4 `(batch, tokens, heads, head_dim)` tensors paired with
rank-1 discrete 1D indices or rank-2/rank-3 continuous coordinate arrays.
Non-finite coordinates on masked slots are zeroed before trigonometric
evaluation so padded tokens cannot contaminate forward outputs or higher-order
derivatives. The inverse frequency table inherits `NonTrainableState` so
ordinary optimizer partitions keep it fixed; keyword-only `dtype` selects its
real floating precision (`None` preserves JAX's default floating dtype).

`attend_with_rotary` wraps `MeasureAwareAttention` with optional rotary
embeddings and pre-projected, pre-rotated `(projected_key, projected_value)`
cache tensors so repeated query evaluations reuse source projections without
recomputing keys or values.

::: phydrax.nn.layers.RotaryPositionEmbedding
    options:
        members:
            - __init__
            - rotated_dim
            - apply

---

::: phydrax.nn.layers.attend_with_rotary

---

::: phydrax.nn.layers.RecurrentBatch

---

::: phydrax.nn.layers.RecurrentResult

---

::: phydrax.nn.layers.AbstractRecurrentCell

---

::: phydrax.nn.layers.AffineRecurrence

---

::: phydrax.nn.layers.run_recurrent

---

::: phydrax.nn.layers.run_affine_recurrence

## Interface feature lift

`InterfaceFeatureLift` keeps an evolving interface out of downstream network
weights. It can append locally normalized signed distance, its absolute-value
cusp, and a compact side indicator to the original coordinates. Declare
`distance_semantics="signed_distance"` only when the supplied callable already
has that numerical contract.

::: phydrax.nn.layers.InterfaceFeatureLift

---

## Recurrent substrate

`RecurrentBatch` is the single packed-sequence contract. `valid` marks usable
samples, `reset` starts independent segments, and optional `time` stores physical
sample coordinates. Invalid samples preserve state and emit zero. Within one
packed batch, a later valid sample must declare a reset, and resets on invalid
samples are rejected; the runtime never guesses a segment boundary.
Low-level runners distinguish the streaming
`initial_state` entering a chunk from the canonical state used by resets; an
explicit `reset_state` overrides the latter when required.

`run_recurrent` executes every cell serially. Affine cells can instead use
`run_affine_recurrence`, whose serial and associative routes compose the same
transition monoid. Nonlinear cells may opt into `run_causal_recurrent`, which
uses the certified causal nonlinear solver while preserving the identical
padding, reset, explicit-key, initial-state, output, and continuation semantics.
`CfCCell`, `RNNCell`, `GRUCell`, `LSTMCell`, and `StackedRecurrentCell`
support the adapter.

Causal execution is never selected automatically. It can require more work and
memory than `lax.scan`, especially for short sequences or wide states.
`CausalRecurrentConfig` makes nonconvergence either an error or an explicit
recorded serial fallback. A converged result uses the exact implicit recurrence
adjoint even when its forward direction used a quasi-Newton approximation.
Select derivative execution with
`CausalRecurrentConfig(adjoint=phx.nonlinear.CausalAdjointPolicy("action-scan"))`
or `"checkpointed-action-scan"`. The default remains byte-admitted
`"dense-associative"` and refuses above its transition-stack budget rather than
switching routes. `result.diagnostics.adjoint` records the exact selected route,
budget, checkpoint block size, and policy identity.


`CfCCell` implements the full-gated closed-form continuous-time (CfC) event
recurrence of [Hasani et al. (2022)](https://doi.org/10.1038/s42256-022-00556-7):

```text
z = Bθ([u,h])
[c₁,c₂] = tanh(Wc z + bc)
[a,b] = Wt z + bt
γ = sigmoid(a Δt + b)
h⁺ = (1 − γ) ⊙ c₁ + γ ⊙ c₂
```

`step` uses unit sample-index spacing, while `step_with_context` consumes the
elapsed interval supplied by `RecurrentBatch`. Absolute time does not enter this
formulation. A segment start has zero elapsed interval but still performs an
event update, so duplicate timestamps represent distinct co-timestamp events.
CfC is a direct elapsed-time-conditioned recurrence, not an ODE flow: it does
not promise zero-duration identity, semigroup composition, LTC boundedness,
passivity, or closed-loop stability. Its parameters remain fixed during
inference; only the hidden state evolves.

Stacks forward the same physical context to every child; ordinary recurrent
cells ignore it. Timed cells use `run_recurrent`: `run_causal_recurrent`
rejects a physical-time batch containing any time-aware child rather than
silently applying untimed transitions. Untimed CfC recurrence remains eligible
for explicit causal execution with its declared unit-interval semantics.

| Need | Prefer |
| --- | --- |
| Ordinary learned recurrence | `GRUCell` or `LSTMCell` |
| Nonlinear event recurrence with explicit elapsed gaps | `CfCCell` |
| Input-selective affine physical-time dynamics and associative execution | `SelectiveStateSpaceBlock` |
| Continuous dynamics driven by a differentiable input path | `NeuralCDE` |

`python -m tools.cfc_benchmarks` runs a capacity-controlled irregular-event
qualification against interval-augmented GRU/LSTM and `SelectiveSequenceModel`.
It supports only that declared event-relaxation scenario and makes no universal
superiority claim.

`LinearRecurrentUnit` parameterizes stable complex-conjugate modes with real
input/output maps. `SelectiveStateSpaceBlock` combines reset-aware causal
convolution with input-dependent affine state transitions.
`WeightSpaceRecurrence` applies a diagonal stable recurrence to one explicit
parameter vector; it never materializes a dense parameter-by-parameter matrix.

### Artificial recurrent spiking

`ArtificialLIFCell` is a finite-dimensional artificial spiking cell for the
existing serial `run_recurrent` executor. Its state is the tuple
`(membrane, previous_spike)`, both shaped `case_shape + (hidden_size,)`, and its
output is a floating binary spike array. Its recurrent affine map uses the
**previous** spike, never an instantaneous self-consistent spike solve.
`StackedRecurrentCell` forwards the same physical-time context to time-aware
members while evaluating ordinary recurrent members with their usual step API.

For elapsed time `h`, membrane time constant `tau`, and affine drive
`d = weight_ih @ x + weight_hh @ previous_spike + bias`, the subthreshold update is

```text
fraction = -expm1(-h / tau)
charged = membrane + fraction * (resting - membrane + d)
spike = 1 if charged >= threshold else 0
```

The input at the **arriving** node and previous spike define a held drive over
that interval, not impulse currents. Membrane, threshold, reset, and drive use
normalized membrane units; `time_constant_ms`, `dt_ms`, and supplied batch times
are in milliseconds. `reset_mode="subtract"` subtracts
`spike * (threshold - reset)` and preserves excess charge; `"hard"` sets a
spiking membrane to `reset`. There is at most one spike per positive-duration
step even if the charged membrane crosses several threshold increments.

- With no `RecurrentBatch.time`, every valid step advances `dt_ms`, including
  the first sample and a reset sample.
- With times, the native runner supplies the nonnegative directed difference
  from the previous valid node. A segment's first node has **zero** duration:
  it establishes the time origin, leaves the canonical state unchanged, and
  emits no spike. Repeated-time nodes also preserve both state leaves and emit
  zero; a remembered previous spike is not erased by a duplicate coordinate.
- Padding preserves both state leaves and emits zero. Packed resets restart
  from `(resting, 0)`, not a chunk's incoming state.
- Carry both `result.final_state` and `result.final_context` into the next
  physical-time chunk. Carrying only membrane/spikes loses the boundary interval.
  Reverse-time sequence traversal uses positive elapsed durations in traversal
  order; it does not invert the physical leak/reset dynamics.

#### Declared surrogate estimator

The primal threshold remains exactly binary, including a spike at equality.
A custom JVP supplies an explicitly chosen tangent for margin `m = charged -
threshold` and positive width `w = surrogate_width`:

| Family | Surrogate slope with respect to `m` |
| --- | --- |
| `"fast_sigmoid"` | `1 / (2*w*(1 + abs(m/w))**2)` |
| `"triangular"` | `max(1 - abs(m/w), 0) / w` |

Reverse-mode differentiation transposes this same local tangent. This is a
**training estimator**, not a derivative of a continuous-time spike time, a
saltation matrix, or the almost-everywhere-zero derivative of a hard binary
map. Finite-differencing the binary forward spike is therefore not a valid
reference for the surrogate. Forward-over-reverse derivatives differentiate
the declared estimator, not an underlying smooth physical model.

By default (`detach_reset=False`), the spike surrogate also propagates through
the reset equation. `detach_reset=True` stops **only** the spike tangent used
by reset; observable spikes and the next-step recurrent spike connection keep
their surrogate gradients. Thus detached subtractive reset keeps the direct
membrane path, while detached hard reset cuts that path at a spiking step.
These policies have identical forward trajectories.

Only `weight_ih`, `weight_hh`, and optional `bias` are trainable array leaves.
The time constant, step size, resting/threshold/reset levels, surrogate width and
family, and reset policy are fixed configuration, not accidentally optimized
physical parameters. This artificial model intentionally has no refractory
period, event localization, conductance units, or biological parameter-fitting
claim; use the electrophysiology application for those physical contracts.
Use serial execution for this discontinuous cell; smooth causal-solver
convergence and physical event sensitivities are not implied.

::: phydrax.nn.layers.ArtificialLIFCell
    options:
        members:
            - __init__
            - initial_state
            - step
            - step_with_context
            - output_from_state

The runnable `examples/artificial_lif_temporal_learning.py` fits artificial
recurrent weights with the native stochastic-optimization workflow.
`python -m tools.artificial_lif_benchmarks --quick` measures synchronized
forward and surrogate-backward scaling at two sequence lengths; omit `--quick`
for independent length/width sweeps. Reports separate lowering, compilation,
first execution, warm timing distributions, and compiler memory estimates.
Compiler memory is not measured peak device memory.

::: phydrax.nn.layers.CausalRecurrentConfig

---

::: phydrax.nn.layers.CausalRecurrentResult

---

::: phydrax.nn.layers.run_causal_recurrent


::: phydrax.nn.layers.CfCCell

---

::: phydrax.nn.layers.RNNCell

---

::: phydrax.nn.layers.GRUCell

---

::: phydrax.nn.layers.LSTMCell

---

::: phydrax.nn.layers.StackedRecurrentCell

---

::: phydrax.nn.layers.LinearRecurrentUnit
    options:
        members:
            - __init__
            - eigenvalues
            - initial_state
            - evaluate_with_state

---

::: phydrax.nn.layers.ResetAwareCausalConv1D
    options:
        members:
            - __init__
            - initial_state
            - evaluate_with_state
            - __call__

---

::: phydrax.nn.layers.SelectiveStateSpaceBlock
    options:
        members:
            - __init__
            - initial_state
            - evaluate_with_state
            - __call__

---

::: phydrax.nn.layers.SelectiveStateSpaceState

---

::: phydrax.nn.layers.WeightSpaceRecurrence
    options:
        members:
            - __init__
            - retention
            - initial_state
            - evaluate_with_state

---

::: phydrax.nn.layers.WeightSpaceState

---

---


::: phydrax.nn.layers.Dropout
    options:
        members:
            - __init__
            - __call__

---

::: phydrax.nn.layers.inference_mode

