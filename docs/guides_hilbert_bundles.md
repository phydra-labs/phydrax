# Hilbert bundles and cellular sheaves

Phydrax models vector- and function-valued fields over curved manifolds, point
clouds, and graphs as a unified pipeline from continuous differential geometry
to matrix-free discrete sheaves and spectral neural operators:

1. **Continuous vector and statistical bundles** (`phydrax.metrix`): trivialized
   bundle connections, curvature, metric compatibility, positive-semidefinite
   connection Laplacians, curve parallel transport, and the Bures–Wasserstein
   geometry on symmetric positive-definite (SPD) covariances.
2. **Manifold and sheaf discretization** (`phydrax.graph`, `phydrax.exterior`):
   Coifman–Lafon heat-kernel graphs, weighted local-PCA tangent frames,
   Singer–Wu Procrustes transports, matrix-free `SheafLaplacianOperator`, and
   exact conversion to `phydrax.exterior.CoefficientSystem`.
3. **Matrix-free structured edge transports** (`phydrax.graph`): orthogonal,
   circulant, delay, low-rank Woodbury Cayley, general rectangular restriction,
   and inductive continuous-connection transports.
4. **Bounded spectral filters and non-neural sheaf workflows**
   (`phydrax.linalg`, `phydrax.graph`, `phydrax.ml.manifold`): Chebyshev,
   multiscale heat semigroup, and rational resolvent filters, sheaf heat flow,
   Dirichlet harmonic extension, cycle holonomy evidence, diffusion maps, and
   connection spectral embeddings.
5. **Neural Hilbert-bundle operators** (`phydrax.nn.operator.architectures`,
   `phydrax.nn.operator.training`): `HilbertBundleOperator`,
   `HilbertBundleConvLayer`, stage-2 fiber codecs, and `SheafAlignmentLoss`.

See the owning API pages for full signatures:
[vector bundles](api/metrix/bundles.md),
[Riemannian manifolds](api/metrix/manifolds.md),
[graph operators](api/operators/graph.md),
[linear algebra runtime](api/linalg.md),
[exterior complexes](api/exterior/complexes.md),
[unsupervised and manifold ML](api/ml/unsupervised.md),
[parameter transforms](api/nn/parameters.md), and
[neural-operator architectures](api/nn/architectures.md#hilbert-bundle-operators).

## Continuous bundle geometry and Bures–Wasserstein statistical bundles

`VectorBundleConnection` represents local connection coefficients
$A^a{}_{bi}(x)$ of shape `(fiber_dim, fiber_dim, base_dim)` over a
`CoordinateChart`. Alongside `bundle_covariant_derivative`, `bundle_curvature`,
and `gauge_transform_connection` (with `A' = G^{-1} A G + G^{-1} dG`), Phydrax
provides metric-compatibility verification (`bundle_metric_compatibility_residual`),
the connection Laplacian (`bundle_connection_laplacian`), and curve parallel
transport (`bundle_parallel_transport_rhs`,
`integrate_bundle_parallel_transport`).

### Sign convention for `bundle_connection_laplacian`

`bundle_connection_laplacian` uses the **positive-semidefinite geometric
convention**:

$$\Delta_\nabla s = \nabla^\ast \nabla s = -g^{ij}\bigl(\nabla_i \nabla_j s - \Gamma^k_{ij} \nabla_k s\bigr).$$

This is the **opposite sign** to negative-semidefinite
`phydrax.metrix.laplace_beltrami` ($+g^{ij}\nabla_i\nabla_j$). On a trivial
rank-1 bundle with zero connection, `bundle_connection_laplacian` equals
`-laplace_beltrami` and agrees with `phydrax.metrix.hodge_laplacian` on 0-forms,
matching the contractive bundle heat semigroup $\exp(-t \Delta_\nabla)$ and
discrete sheaf Laplacians.

### Curve parallel transport

`integrate_bundle_parallel_transport` integrates
$\mathrm{d}s/\mathrm{d}t = -A(x(t)) v(t) s(t)$ along sampled curve points and
velocities using either `"midpoint_magnus"` (default, applying a midpoint
matrix exponential on every step to preserve orthogonality for skew-symmetric
connections) or `"rk4"`. The returned `BundleParallelTransportResult` records
`transported`, optional `trajectory`, and `orthogonality_residual`.

### Bures–Wasserstein statistical bundles and Cholesky metric whitening

`BuresWassersteinSPDManifold` equips real $p \times p$ SPD covariance matrices
with the Otto–Wasserstein Riemannian metric

$$g_P(U, V) = \tfrac{1}{2} \operatorname{tr}\!\bigl(L_P[U] V\bigr), \qquad L_P[U]\,P + P\,L_P[U] = \operatorname{sym}(U).$$

The Lyapunov map $L_P[U]$ is solved smoothly (including at repeated eigenvalues)
via `bures_wasserstein_lyapunov`. The exact exponential map is
$\exp_P(V) = (I + L_P[V]) P (I + L_P[V])$, the optimal Monge map
`bures_wasserstein_transport_map(P, Q)` satisfies $T P T = Q$,
`bures_wasserstein_geodesic_midpoint` computes the exact midpoint, and
`bures_wasserstein_squared_distance` returns `(distance_sq, valid)` including
singular PSD matrices up to `tolerance`.

In the Frobenius-orthonormal symmetric vectorization basis
(`sym_to_isometric_vec` / `isometric_vec_to_sym`, dimension $m = p(p + 1) / 2$),
`bures_wasserstein_fiber_gram(P)` evaluates the $m \times m$ SPD fiber Gram
matrix $G_P$, and `bures_wasserstein_whitening_factor(P)` computes the
upper-triangular Cholesky factor $R_P$ satisfying $R_P^\top R_P = G_P$. Passing
`whitened=True` to `manifold.transport_matrix(P, Q, whitened=True)` forms

$$\widetilde{T}_{P \to Q} = R_Q\, T_{\mathrm{LC}}(P \to Q)\, R_P^{-1} \in O(m)$$

via triangular solves without forming an explicit inverse. Metric-compatible
Levi-Civita transport becomes Euclidean-orthogonal in whitened coordinates and
composes directly with `SheafLaplacianOperator` or
`sheaf_from_bundle_samples(..., fiber_metrics=..., whiten_metrics=True)`.

```python
import jax.numpy as jnp
from jax import Array
from phydrax.metrix import (
    BuresWassersteinSPDManifold,
    CoordinateChart,
    VectorBundleConnection,
    bundle_connection_laplacian,
    bures_wasserstein_fiber_gram,
    bures_wasserstein_whitening_factor,
    euclidean_metric,
    integrate_bundle_parallel_transport,
    laplace_beltrami,
)

chart = CoordinateChart("plane", ("x", "y"))
metric = euclidean_metric(chart)
zero_conn = VectorBundleConnection(
    lambda x: jnp.zeros((1, 1, 2), dtype=x.dtype),
    chart=chart,
    fiber_dimension=1,
)
point = jnp.asarray([0.4, -0.3], dtype=jnp.float64)
scalar_fn = lambda x: jnp.sin(x[0]) * jnp.cos(x[1])
section_fn = lambda x: jnp.asarray([scalar_fn(x)])

conn_lap = bundle_connection_laplacian(section_fn, zero_conn, metric, point)
lb = laplace_beltrami(scalar_fn, metric, point)
assert jnp.allclose(conn_lap[0], -lb)

# Constant SO(2) connection along the unit segment x(t) = (t, 0).
def so2_connection(x: Array) -> Array:
    gen = jnp.asarray([[0.0, -1.0], [1.0, 0.0]], dtype=x.dtype)
    return jnp.stack((0.5 * gen, jnp.zeros((2, 2), dtype=x.dtype)), axis=-1)

conn = VectorBundleConnection(so2_connection, chart=chart, fiber_dimension=2)
t = jnp.linspace(0.0, 1.0, 33, dtype=jnp.float64)
curve = jnp.stack((t, jnp.zeros_like(t)), axis=-1)
vel = jnp.stack((jnp.ones_like(t), jnp.zeros_like(t)), axis=-1)
pt = integrate_bundle_parallel_transport(
    conn, curve, vel, jnp.asarray([1.0, 0.0], dtype=jnp.float64), method="midpoint_magnus"
)
assert float(pt.orthogonality_residual) < 1e-13

# Bures-Wasserstein SPD(2) bundle with Cholesky metric whitening.
bw = BuresWassersteinSPDManifold(2, transport_steps=32)
p = jnp.asarray([[2.0, 0.4], [0.4, 1.2]], dtype=jnp.float64)
q = jnp.asarray([[1.5, -0.3], [-0.3, 2.3]], dtype=jnp.float64)
gram_p = bures_wasserstein_fiber_gram(p)
chol_p = bures_wasserstein_whitening_factor(p)
assert jnp.allclose(chol_p.T @ chol_p, gram_p, atol=1e-12)

t_whitened = bw.transport_matrix(p, q, whitened=True)
assert jnp.allclose(t_whitened.T @ t_whitened, jnp.eye(3, dtype=jnp.float64), atol=1e-6)
```

## Choosing an edge transport

All edge transports subclass `phydrax.graph.AbstractEdgeTransport` and act
matrix-free on edge-aligned fiber payloads of shape `(E, d_s, *payload)` without
forcing materialization of dense `(E, d_t, d_s)` blocks. Use
`transport.orthogonality_evidence(...)` to inspect numerical unitarity and
determinants, and `benchmarks/sheaf_transport_scaling.py` to profile
phase-separated fiber-dimension scaling against dense counterparts.

| Transport | Per-edge action / storage | Unitary (`is_unitary`) | Modal fast path | Inductive transfer $(n, d) \to (n', d')$ |
| --- | --- | --- | --- | --- |
| `IdentityEdgeTransport` | $O(d)$ / $O(1)$ | Yes ($I$) | Yes | Yes: $n \to n'$ and $d \to d'$ (when `num_edges=None, fiber_dim=None`) |
| `DelayEdgeTransport` | $O(d \log d)$ ($O(d)$ modal) / $O(1)$ | Yes ($SO(d)$, pinned DC & Nyquist) | Yes | No: fixed $E = \mathrm{len}(\text{lags})$; $d$ flexible when `fiber_dim=None` |
| `CirculantOrthogonalTransport` | $O(d \log d)$ ($O(d)$ modal) / $O(d)$ or $O(B)$ banded | Yes ($SO(d)$, pinned DC & Nyquist) | Yes | No: transductive, fixed $(E, d)$ |
| `DiagonalEdgeTransport` | $O(d)$ / $O(d)$ | Optional (`unitary=True` $\to U(1)^d$; `False` $\to$ general diagonal) | No | No: transductive, fixed $(E, d)$ |
| `LowRankCayleyTransport` | $O(d r + r^3)$ / $O(d r)$ | Yes ($SO(d)$ via Woodbury Cayley) | No | No: transductive, fixed $(E, d)$ |
| `DenseOrthogonalTransport` | $O(d^3)$ map + $O(d^2)$ apply / $O(d^2)$ | Yes ($SO(d)$, $O(d)$, or $U(d)$) | No | No: transductive, fixed $(E, d)$ |
| `FixedMatrixEdgeTransport` | $O(d_t d_s)$ / $O(d_t d_s)$ (non-trainable) | Optional (`is_unitary=True` verified on square blocks) | No | No: fixed explicit edge blocks |
| `GeneralRestrictionTransport` | $O(d_e d_v)$ / $O(d_e d_v)$ (two maps per edge) | No (general rectangular cellular-sheaf maps) | No | No: transductive, fixed $(E, d_v, d_e)$ |
| `ContinuousConnectionTransport` | Head-dependent: `"delay"`/`"circulant"` $O(d \log d)$ ($O(d)$ modal), `"low_rank_cayley"` $O(d r + r^3)$, `"orthogonal"` $O(d^3)$; storage independent of $E$ | Yes ($SO(d)$ with exact $P(x, x) = I$ and $P(x_v, x_u) = P(x_u, x_v)^H$) | Yes for `"delay"` and `"circulant"`; No for `"low_rank_cayley"` and `"orthogonal"` | Yes: $n \to n'$ for all heads; also $d \to d'$ for `"delay"` and `"circulant"` when `fiber_dim=None` |

Guidelines for selecting a family:

- **Fixed-graph large-fiber problems ($d \gg 16$)**: start with
  `CirculantOrthogonalTransport` (with optional `num_bands` or analytical
  initialization via `project_to_circulant_orthogonal`) when frequency-diagonal
  phase shifts suffice and the modal fast path is beneficial, or
  `LowRankCayleyTransport` when non-commuting cross-frequency rotations are
  needed without $O(d^2)$ storage.
- **Small fibers or known geometric transports**: use
  `DenseOrthogonalTransport` (parameterized through `OrthogonalTransform` or
  unitary $\exp(i H)$), `FixedMatrixEdgeTransport` (for Singer–Wu Procrustes or
  whitened Levi-Civita transports), or `GeneralRestrictionTransport` (when edge
  stalks differ in dimension from vertex stalks).
- **Zero-shot transfer across graphs or resolutions**: use
  `ContinuousConnectionTransport` backed by `EdgeTransportContext` endpoint
  coordinates (and optional symmetric edge features), or `IdentityEdgeTransport`
  for a trivial-connection baseline.

## Bounded spectral filters and non-neural sheaf workflows

### Composable spectral filters in `phydrax.linalg`

`SpectralFilterOperator` wraps any unbatched endomorphism
`AbstractLinearOperator`—including `SheafLaplacianOperator`—into a composable
linear operator $g(A)$ across five `SpectralFilterKind` families:

- `"chebyshev"` (`chebyshev_filter_action`): evaluates
  $\sum_{k=0}^K c_k T_k(\widetilde{A}) v$ via the exact three-term recurrence
  after rescaling `spectral_bounds=(a, b)` onto `[-1, 1]` (default `(0.0, 2.0)`
  matches the spectrum of a symmetric-normalized sheaf Laplacian).
- `"heat"` (`heat_filter_action`): evaluates the multiscale semigroup
  $\sum_j w_j \exp(-t_j A) v$, delegating to `matrix_exponential_action` with
  per-scale `MatrixFunctionResult` evidence (or one transform round-trip when
  a `TransformDiagonalRepresentation` is supplied).
- `"rational"` (`rational_filter_action`): evaluates a
  `PartialFractionRationalFunction` resolvent sum
  $r(A) v = p(A) v + \sum_m r_m (A - z_m I)^{-1} v$ with native
  `RationalFunctionResult` Krylov/solve evidence.
- `"modal"` (`modal_filter_action`) and `"monomial"` (`monomial_filter_action`):
  exact modal multiplier through a `TransformDiagonalRepresentation` and the
  unbounded polynomial baseline for low degrees.

### Non-neural sheaf and manifold workflows

Without any neural layers, `phydrax.graph`, `phydrax.exterior`, and
`phydrax.ml.manifold` support classical geometric and sheaf pipelines:

- **Discretization from samples**: `manifold_heat_kernel_graph`,
  `estimate_local_tangent_frames`, `procrustes_edge_transports`, and the
  all-in-one `sheaf_from_bundle_samples` construct a matrix-free
  `SheafLaplacianOperator` with Coifman–Lafon $\alpha$-normalization,
  optional Belkin–Niyogi scaling, and optional Cholesky metric whitening.
- **Diffusion and harmonic interpolation**: `sheaf_heat_flow` advances
  $\exp(-t \Delta_{\mathcal{F}}) s_0$ with `MatrixFunctionResult` evidence, and
  `sheaf_harmonic_extension` solves the Dirichlet interior problem
  $(\Delta_{\mathcal{F}} s)_I = 0$ with prescribed boundary stalks $s_B$,
  returning a `LinearSolveResult`.
- **Discrete curvature / holonomy**: `sheaf_holonomy_evidence` evaluates ordered
  cycle holonomies $H_C$, Frobenius deviations $\|H_C - I\|_F$, normalized
  traces, and a flatness verdict.
- **Exterior coefficient-system bridge**:
  `phydrax.exterior.graph_to_coefficient_system` (and the bijective
  `SheafLaplacianOperator.to_coefficient_system()` /
  `SheafLaplacianOperator.from_coefficient_system()` methods) connect graph
  sheaves to `CoefficientSystem` and `normalized_sheaf_laplacian` for twisted
  cohomology and discrete Hodge–sheaf analysis.
- **Spectral manifold embeddings**: `DiffusionMapRecipe` fits Coifman–Lafon
  diffusion maps with smooth full-kernel (`n_neighbors=None`) or hard-neighbor
  Nyström extension; `ConnectionSpectralEmbeddingRecipe` fits Singer–Wu
  local-PCA / Procrustes (or identity) connection Laplacians—switching from
  dense `eigh` to matrix-free `LOBPCG` when $n \cdot m > 1024$—and exposes
  both fiber-aligned eigensections (`model.embedding`) and gauge-invariant
  per-node norms (`model.invariant_embedding`).

```python
import jax.numpy as jnp
import jax.random as jr
import phydrax as phx
from phydrax.exterior import graph_to_coefficient_system, normalized_sheaf_laplacian
from phydrax.graph import (
    CirculantOrthogonalTransport,
    GraphIR,
    SheafLaplacianOperator,
    sheaf_harmonic_extension,
    sheaf_heat_flow,
    sheaf_holonomy_evidence,
)
from phydrax.linalg import PartialFractionRationalFunction, SpectralFilterOperator
from phydrax.ml.manifold import (
    ConnectionSpectralEmbeddingModel,
    ConnectionSpectralEmbeddingRecipe,
    DiffusionMapModel,
    DiffusionMapRecipe,
)

# Build a 6-node cycle graph with a nontrivial circulant SO(4) connection.
n_nodes, fiber_dim = 6, 4
u = jnp.arange(n_nodes, dtype=jnp.int32)
v = (u + 1) % n_nodes
graph = GraphIR(
    senders=jnp.concatenate((u, v)),
    receivers=jnp.concatenate((v, u)),
    edges={"weight": jnp.ones((2 * n_nodes,), dtype=jnp.float64)},
    n_node=jnp.asarray([n_nodes], dtype=jnp.int32),
    n_edge=jnp.asarray([2 * n_nodes], dtype=jnp.int32),
)
phases = jnp.full((n_nodes, 1), 0.2, dtype=jnp.float64)
transport = CirculantOrthogonalTransport(phases, fiber_dim=fiber_dim)
lap = SheafLaplacianOperator(
    graph, transport, edge_weight_key="weight", normalization="symmetric"
)

# 1. Composable bounded spectral filters on the matrix-free sheaf Laplacian.
section = jr.normal(jr.key(0), (n_nodes, fiber_dim), dtype=jnp.float64)
cheb_op = SpectralFilterOperator(
    lap,
    "chebyshev",
    coefficients=jnp.asarray([0.5, -0.3, 0.1], dtype=jnp.float64),
    spectral_bounds=(0.0, 2.0),
)
heat_op = SpectralFilterOperator(
    lap,
    "heat",
    scales=jnp.asarray([0.25, 1.0], dtype=jnp.float64),
    coefficients=jnp.asarray([0.6, 0.4], dtype=jnp.float64),
)
rat_fn = PartialFractionRationalFunction(
    jnp.asarray([-1.0], dtype=jnp.float64),
    jnp.asarray([1.0], dtype=jnp.float64),
)
rat_op = SpectralFilterOperator(lap, "rational", rational_function=rat_fn)
y_cheb = cheb_op.mv(section)
y_heat = heat_op.mv(section)
y_rat = rat_op.mv(section)
assert y_cheb.shape == y_heat.shape == y_rat.shape == (n_nodes, fiber_dim)

# 2. Sheaf heat flow, Dirichlet harmonic extension, and cycle holonomy.
heat_res = sheaf_heat_flow(lap, section, 0.5)
assert lap.energy(heat_res.value) <= lap.energy(section) + 1e-12

bmask = jnp.asarray([True, False, False, True, False, False])
harm_res = sheaf_harmonic_extension(lap, bmask, section)
assert jnp.allclose(harm_res.value[bmask], section[bmask])

hol = sheaf_holonomy_evidence(graph, transport, [[0, 1, 2, 3, 4, 5]])
assert not bool(hol.flat)

# 3. Bijective bridge to phydrax.exterior.CoefficientSystem.
coeff_sys = graph_to_coefficient_system(
    graph,
    transport.as_dense_blocks(num_edges=n_nodes, fiber_dim=fiber_dim),
    edge_weight_key="weight",
)
ext_lap = normalized_sheaf_laplacian(coeff_sys, 0, normalization="symmetric")
assert jnp.allclose(ext_lap.mv(section), lap.mv(section), atol=1e-12)

# 4. Diffusion maps and connection spectral embedding on a circle point cloud.
angles = jnp.linspace(0.0, 2.0 * jnp.pi, 24, endpoint=False, dtype=jnp.float64)
circle = jnp.stack((jnp.cos(angles), jnp.sin(angles)), axis=-1)

diff_fit = phx.ml.fit(
    DiffusionMapRecipe(n_components=2, bandwidth=0.25, alpha=1.0),
    circle,
)
conn_fit = phx.ml.fit(
    ConnectionSpectralEmbeddingRecipe(
        n_components=2, intrinsic_dim=1, bandwidth=0.25, n_neighbors=6
    ),
    circle,
)
diff_model = diff_fit.as_trainable(DiffusionMapModel)
conn_model = conn_fit.as_trainable(ConnectionSpectralEmbeddingModel)
assert diff_model.embedding.shape == (24, 2)
assert conn_model.embedding.shape == (24, 2, 1)
assert conn_model.invariant_embedding.shape == (24, 2)
```

## Training `HilbertBundleOperator` with `SheafAlignmentLoss` and fiber codecs

`HilbertBundleOperator` stacks a channel lift, `depth` matrix-free
`HilbertBundleConvLayer` blocks, and a channel (or flattened-fiber) readout over
an `OperatorBatch`. It accepts either explicit node-entity `OperatorTopology`
or point-cloud coordinates (`point_cloud_bandwidth=...`), and integrates
directly with `fit_operator`, checkpoint/resume, and portable operator
artifacts (`save_operator_artifact` / `load_trained_operator`).

### Stage-2 fiber codecs (`AbstractFiberCodec`)

When each node carries a sampled function over a continuous fiber domain rather
than a fixed small vector, attach a fiber codec to encode raw fiber samples of
length $L$ into finite basis coordinates of dimension $d$ before spectral
message passing, and decode back to fiber samples afterward:

- `IdentityFiberCodec`: pass-through for discrete finite-dimensional fibers.
- `FourierFiberCodec(num_modes, signal_length)`: truncated orthonormal
  `rfft`/`irfft` projection mapping periodic 1D fiber signals of length $L \ge 2M$
  to $2M + 1$ real Fourier coordinates, returning the relative $L^2$ projection
  residual.
- `BasisTransformFiberCodec(plan, num_modes=...)`: wraps any 1D
  `phydrax.discretization.BasisTransformPlan` (`"fourier"`, `"sine"`,
  `"cosine"`, or `"legendre"`) using its quadrature-aware analysis and synthesis
  matrices and preserving `plan.fingerprint`.
- `FunctionFrameFiberCodec(frame, fiber_coordinates=..., decode_coordinates=..., quadrature_weights=..., projection_policy=...)`:
  wraps a scalar-channel `LearnedFunctionFrame` or single-source
  `FunctionFrameReconstructor` for irregular fiber sampling and optional
  independent `decode_coordinates`.

### `SheafAlignmentLoss`: Dirichlet vs. kernel alignment

`SheafAlignmentLoss` attaches a transport-alignment term directly to
`fit_operator`'s `loss_terms`:

- **`mode="dirichlet"`** (default): evaluates the sheaf Dirichlet energy
  $\sum_e w_e \|F_{u \le e} x_u - F_{v \le e} x_v\|_2^2$ of the active
  `SheafLaplacianOperator` at `layer_index`, encouraging learned transports to
  align neighboring fiber sections in Euclidean or whitened $L^2$ norm. Set
  `on_prediction=False` (default) to align transports to encoded source
  sections, or `on_prediction=True` to regularize non-flattened predicted
  sections.
- **`mode="kernel"`**: evaluates the normalized positive-definite kernel
  discrepancy $1 - k(u, v) / \sqrt{\max(k(u, u) k(v, v), \epsilon)}$ across
  active edges using an explicit `AbstractPositiveDefiniteKernel` (for example,
  `SquaredExponentialKernel` from `phydrax.kernels`). Kernel alignment requires
  real-valued sections and transports and is invariant to positive kernel
  rescaling.

```python
import jax.numpy as jnp
import jax.random as jr
import phydrax as phx
from phydrax.discretization import BasisTransformPlan
from phydrax.graph import ContinuousConnectionTransport, GraphIR
from phydrax.kernels import SquaredExponentialKernel
from phydrax.nn.operator.architectures import (
    BasisTransformFiberCodec,
    BundleFilterSpec,
    FourierFiberCodec,
    FunctionFrameFiberCodec,
    HilbertBundleOperator,
    LearnedFunctionFrame,
)
from phydrax.nn.operator.training import (
    OperatorDataset,
    SheafAlignmentLoss,
    SupervisedOperatorLoss,
    fit_operator,
)

# Reciprocal cycle graph with 2D coordinates and 12-sample periodic fiber functions.
n_nodes, raw_fiber, n_cases = 8, 12, 4
angles = jnp.linspace(0.0, 2.0 * jnp.pi, n_nodes, endpoint=False, dtype=jnp.float64)
coords = jnp.stack((jnp.cos(angles), jnp.sin(angles)), axis=-1)
u = jnp.arange(n_nodes, dtype=jnp.int32)
v = (u + 1) % n_nodes
graph = GraphIR(
    nodes={"coordinates": coords},
    edges={"weight": jnp.ones((2 * n_nodes,), dtype=jnp.float64)},
    senders=jnp.concatenate((u, v)),
    receivers=jnp.concatenate((v, u)),
    n_node=jnp.asarray([n_nodes], dtype=jnp.int32),
    n_edge=jnp.asarray([2 * n_nodes], dtype=jnp.int32),
)
topology = phx.nn.operator.OperatorTopology.from_graph(graph)
raw_inputs = jr.normal(jr.key(1), (n_cases, n_nodes, raw_fiber), dtype=jnp.float64)
batch = phx.nn.operator.OperatorBatch(
    inputs={
        "u": phx.nn.operator.FunctionSamples(
            values=raw_inputs, coordinates=coords, topology=topology
        )
    },
    queries={
        "query": phx.nn.operator.FunctionSamples(
            values=None, coordinates=coords, topology=topology
        )
    },
    case_axes=("case",),
)
targets = phx.nn.operator.OperatorTargetBatch.from_arrays({"y": 0.5 * raw_inputs}, batch)
dataset = OperatorDataset(batch, targets)

# Inductive circulant connection + Fourier fiber codec (12 samples -> 7 modes).
transport = ContinuousConnectionTransport(
    coord_dim=2, head="circulant", hidden_width=16, depth=1, key=jr.key(2)
)
codec = FourierFiberCodec(3, raw_fiber)
model = HilbertBundleOperator(
    transport,
    in_channels=1,
    out_channels=1,
    width=8,
    depth=2,
    filter_spec=BundleFilterSpec(kind="chebyshev", order=3),
    fiber_codec=codec,
    edge_weight_key="weight",
    key=jr.key(3),
)

# Alternative codecs: 1D BasisTransformPlan (cosine) and LearnedFunctionFrame.
fiber_nodes = jnp.linspace(0.0, 1.0, raw_fiber, dtype=jnp.float64)
cosine_plan = BasisTransformPlan((fiber_nodes,), (None,), (False,), ("cosine",), (6,))
cosine_codec = BasisTransformFiberCodec(cosine_plan, num_modes=6)
frame = LearnedFunctionFrame(
    basis_model=phx.nn.models.MLP(
        in_size=1, out_size=5, width_size=12, depth=2, key=jr.key(4)
    ),
    rank=5,
    coord_dim=1,
    out_size="scalar",
    frame_id="fiber-frame",
)
frame_codec = FunctionFrameFiberCodec(frame, fiber_coordinates=fiber_nodes[:, None])
assert cosine_codec.encoded_fiber_dim == 6 and frame_codec.encoded_fiber_dim == 5

# Fit with supervised L2 loss + Dirichlet and kernel sheaf-alignment terms.
fit = fit_operator(
    model,
    dataset,
    epochs=3,
    batch_size=2,
    learning_rate=1e-2,
    shuffle=False,
    loss_terms=(
        SupervisedOperatorLoss(prediction_field="output", target_field="y"),
        SheafAlignmentLoss(name="dirichlet_align", weight=0.05, mode="dirichlet", on_prediction=True),
        SheafAlignmentLoss(
            name="kernel_align",
            weight=0.05,
            mode="kernel",
            kernel=SquaredExponentialKernel(length_scale=1.0),
            on_prediction=False,
        ),
    ),
)
assert len(fit.history.train_metrics) == 6
assert all(jnp.isfinite(entry["loss"]) for entry in fit.history.train_metrics)
```

## Honest scope and non-claims

- **Finite-sample bandwidth and resolution sensitivity**: Heat-kernel graph
  Laplacians (`manifold_heat_kernel_graph`) and local-PCA / Procrustes
  connection Laplacians (`estimate_local_tangent_frames`,
  `procrustes_edge_transports`, `sheaf_from_bundle_samples`) converge to the
  continuum operator only under joint asymptotic scaling of sample count $n$,
  bandwidth $h$, and neighborhood size. Finite-sample eigenvalues, boundary
  bias, and tangent-frame orientation depend on curvature and sampling density;
  always inspect `LocalTangentFrameResult.valid`, `explained_variance_ratio`,
  and `ProcrustesTransportEvidence.min_singular_value`. `belkin_niyogi_scale`
  provides the asymptotic constant, not an a posteriori error bound.
- **Transductive vs. inductive transport transferability**: Resolution transfer
  across changing node sets $(n \to n')$ holds only for inductive transports
  (`IdentityEdgeTransport` and `ContinuousConnectionTransport`), and transfer
  across changing fiber discretizations $(d \to d')$ holds only for
  `IdentityEdgeTransport` or `ContinuousConnectionTransport` with
  `head="delay"` or `"circulant"` and `fiber_dim=None`. Every transductive
  transport rejects mismatched canonical edge counts rather than silently
  re-indexing. `HilbertBundleOperator.operator_contract` exposes this explicitly
  via `inductive_transport`, and `ConnectionSpectralEmbeddingModel` is strictly
  transductive (calling it on new points raises `ValueError` because query
  tangent frames are undefined without external geometry).
- **Geodesic incompleteness of the Bures–Wasserstein cone**: The interior SPD
  cone $\mathcal{P}_p$ under the Otto–Wasserstein metric is geodesically
  incomplete—geodesics hit the singular PSD boundary in finite time when
  $I + L_P[V]$ loses strict positive definiteness.
  `BuresWassersteinSPDManifold.exp` fails closed via `eqx.error_if` rather than
  clipping or projecting onto the boundary, and `transport` /
  `transport_matrix` integrate the Levi-Civita parallel-transport ODE via
  finite-step RK4 (`transport_steps`), not a closed-form algebraic map.
- **Finite-order filter approximation vs. continuum Borel functional calculus**:
  `SpectralFilterOperator` and `BundleFilterSpec` approximate a target spectral
  response using finite-degree Chebyshev or monomial polynomials, a finite
  multiscale sum of heat semigroups, or a finite-pole partial-fraction
  resolvent on the discrete operator spectrum. Accuracy depends on spectrum
  containment within `spectral_bounds`, polynomial degree or pole placement,
  Krylov solver tolerances, and discrete operator conditioning—not an exact
  realization of continuum Borel functional calculus.
- **Research-tier maturity**: `HilbertBundleOperator` is registered at
  `research` tier in `phydrax.nn.operator.catalog` and is not
  recommendation-eligible until scenario-specific multi-seed scientific
  benchmark qualification is completed.
