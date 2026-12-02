# Einstein operations

`phydrax.ein` provides one stable import boundary for tensor contractions and a
small named-axis language for unary JAX transformations.

## Contractions

`ein.contract` evaluates Einstein contractions with JAX or NumPy and chooses
optimized paths natively. Both compact equations and interleaved forms support
broadcasting across operands, ellipses, and diagonals. Repeated axes of a
diagonal must have equal lengths within that operand. An empty summed axis
contributes the additive identity, even when other operands contain nonfinite
values.

```python
import jax.numpy as jnp
import phydrax as phx

values = jnp.arange(6.0).reshape(2, 3)
weight = jnp.arange(12.0).reshape(3, 4)
result = phx.ein.contract("...i,ij->...j", values, weight, backend="jax")
```

For semantic labels that do not fit the compact single-character notation, use
the unambiguous interleaved form:

```python
result = phx.ein.contract(
    values,
    ("batch", "feature"),
    weight,
    ("feature", "output"),
    ("batch", "output"),
    backend="jax",
)
```

Backend selection defaults to JAX when any operand is a JAX array or tracer,
and to NumPy otherwise. Explicit paths index the evolving live operand list.
Greedy and optimal planning use a shape-based FLOP model; its counts are
estimates, not measurements of backend kernels. `use_blas=False` disables
NumPy's BLAS lowering without changing an explicit or planned path; JAX
controls its own kernel lowering.

`memory_limit` optionally caps each nonfinal path result in elements.
`"max_input"` uses the largest input size; `None` and `-1` leave the path
uncapped. An oversized path is rejected rather than replanned. The limit
does not bound resident inputs, the final result, or backend workspace.
Use `contract_path_shapes(equation, shapes)` to inspect a plan without arrays.

Package code imports contractions through `phydrax.ein` rather than calling
`jax.numpy.einsum` directly.

Use `phydrax.tensor_network` when a contraction requires admitted resource
policies, immutable schedules, execution evidence, reverse replay, or
caller-owned plan caching.

### Explicit prepared execution, not an ein backend switch

Optional cuTENSOR and cuTensorNet execution belongs to
`phydrax.tensor_network.prepare_contraction`, through
`ContractionExecutionPolicy("cutensor")` or
`ContractionExecutionPolicy("cutensornet")`. Native execution is the default
even when these libraries are installed. This does not register a new
`ein.contract` backend or intercept existing einsum calls. A missing optional
provider or non-CUDA operand is an error, not an implicit transfer or fallback.

Keep path selection separate from execution:

- `plan_contraction(..., path=...)` imports an explicit evolving-live-list path.
- `plan_contraction(..., path_planner=ContractionPathPlanner(...))` requests
  bounded, shape-only cuTensorNet FLOP-objective planning.
- `optimizer`, `path`, and `path_planner` are mutually exclusive when explicitly
  supplied. No explicit choice means native greedy planning.
- Preparing one plan with different execution policies compares the same path.
  Replanning with the vendor planner compares a different algorithmic path,
  whether that new plan executes natively or through cuTensorNet.

The [tensor platform guide](guides_tensor_platform.md#explicit-local-executors-and-path-planning)
lists the exact policy/planner fields and provides a complete runnable native
example with optional explicit CUDA execution and sliced binding:
`binding = prepare_sliced_contraction(prepared, sliced_plan)`, then
`execute_sliced_contraction(binding)`. Neither planning choice nor executor
selection implies a speedup or hardware qualification.

Prepared ordinary dense contractions intend fp32/fp64/c64/c128 admission;
optional executors require equal resolved multiply/accumulation precision.
Their native-owned JVP/VJP rules admit derivatives through order two and bounded
serial batching. Host preparation, checkpointing, and distribution are not AD
boundaries. This does not redirect charge/symmetry algorithms or TRG/HOTRG and
never implicitly densifies their representations. External device
workspace/cache bounds are explicit; opaque vendor host descriptor bytes are
unknown, not zero. See the guide for memory evidence and native ownership.

These boundaries follow the source owners:
[`ein` imports](https://github.com/phydra-labs/phydrax/blob/main/phydrax/ein/__init__.py),
[prepared contraction planning/execution](https://github.com/phydra-labs/phydrax/blob/main/phydrax/tensor_network/_contraction.py),
[execution policies](https://github.com/phydra-labs/phydrax/blob/main/phydrax/tensor_network/_contraction_provider.py), and
[optional-provider admission](https://github.com/phydra-labs/phydrax/blob/main/phydrax/tensor_network/_cutensor.py).

## Unary pattern grammar

The unary operations use multi-character logical axis names:

```text
input expression -> output expression
```

| Construct | Meaning |
|---|---|
| `batch channel` | Two physical and logical axes |
| `(height patch)` | One physical axis factored into two logical axes |
| `...` | Zero or more physical axes resolved from input rank |
| `(...)` | Collapse all resolved ellipsis axes into one output axis |
| `1` | Anonymous singleton physical factor |
| empty side | Rank-zero input or output |

Names are case-sensitive ASCII identifiers beginning with a letter. Parentheses
may be nested only one level, and `1` is the only anonymous numeric literal.
Input grouping and output regrouping use C-order semantics: the rightmost
logical factor varies fastest.

Pattern strings and explicit axis sizes are Python-static. Explicit sizes must
be positive integers. A grouped input physical axis may have at most one
unknown logical factor; Phydrax infers it only when the physical size is exactly
divisible by every known factor.

## Rearrangement

`rearrange` preserves the named-axis set while changing physical grouping and
order:

```python
patches = phx.ein.rearrange(
    image,
    "batch channel (height patch_h) (width patch_w) "
    "-> batch height width (patch_h patch_w channel)",
    patch_h=2,
    patch_w=2,
)
```

Singleton insertion and removal are also rearrangements:

```python
expanded = phx.ein.rearrange(values, "batch channel -> 1 channel batch 1")
```

A direct `reshape`, `transpose`, or `swapaxes` remains preferable when it is
already clearer than a named pattern.

## Reduction

`reduce` removes named or ellipsis axes. The initial reduction vocabulary is
`sum`, `mean`, `prod`, `min`, `max`, `all`, and `any`:

```python
channel_mean = phx.ein.reduce(
    values,
    "batch time channel -> batch channel",
    "mean",
)
scalar = phx.ein.reduce(values, "batch time channel ->", "sum")
```

Reduction dtype promotion, empty-axis identities, NaN behavior, and no-identity
errors follow the corresponding JAX primitive. A reduction must remove at least
one actual axis after ellipsis expansion.

## Repetition

`repeat` adds explicitly sized named axes using JAX broadcast semantics:

```python
replicated = phx.ein.repeat(
    values,
    "batch channel -> batch replica channel",
    replica=4,
)
```

The operation emits `lax.broadcast_in_dim`, not an eager tile. Device
materialization remains a compiler decision. A repetition must add at least one
named axis; use `rearrange` for singleton-only shape changes.

## Ellipsis and scalars

Input ellipsis must be standalone. Output ellipsis may be moved, preserved, or
collapsed inside one group:

```python
channels_first = phx.ein.rearrange(values, "... channel -> channel ...")
flattened_batch = phx.ein.rearrange(values, "... channel -> channel (...)")
```

A zero-width ellipsis expands to no axes. When it appears inside an output
group, its product is `1`. Empty expressions represent scalars:

```python
identity = phx.ein.rearrange(scalar, "->")
vector = phx.ein.repeat(scalar, "-> replica", replica=3)
```

## JAX transformations

Pattern parsing and shape specialization happen in Python during tracing. Only
array values enter compiled execution. Close over patterns and sizes or mark
them static when using `jax.jit`.

The native transforms compose with `jax.jit`, `jax.grad`, forward- and
reverse-mode differentiation, and `jax.vmap`; they do not install custom
transformation rules. Dynamic rank and traced factor sizes are rejected.

## Axis arrays

Ein pattern names describe positional payload axes for one array operation.
They do not match or mutate persistent `phydrax.axes.AxisArray` dimension names.
Apply an ein operation inside `phydrax.axes.cmap` when named sampling axes should be
vectorized, or explicitly untag a named dimension before contracting it. Equal
strings in the two systems never imply automatic contraction or retagging.

## Current non-goals

The native unary language intentionally excludes:

- automatic operation inference,
- named contraction strings,
- nested groups and general symbolic algebra,
- callable reductions,
- packing and concatenation syntax,
- runtime backend registration,
- sharding or mesh annotations,
- generic contraction plan objects.
