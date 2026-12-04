# Global spectral methods

Phydrax separates a spectral basis, its physical evaluation support, modal degrees of
freedom, nonlinear realization, and temporal method. Tensor spectral objects are global
products rather than spectral elements. Spherical spaces instead bind exact native
sampling theorems to a round-sphere support; neither path invents element topology.
Local high-order tensor elements, mapped geometry, CG/DG coupling, and DGSEM
live in the finite-element compiler; see [Spectral elements](guides_spectral_elements.md).

## Spectral exterior complexes

`FourierDeRhamComplex(space, nyquist_policy="zero-self-conjugate")` exposes
compact admissible modal coordinates with Hermitian Parseval pairing. The policy
must be supplied explicitly; forbidden/self-conjugate odd modes are excluded.
`SphericalDeRhamComplex(space)` composes the spherical owner with independent real
harmonics and normalized poloidal/toroidal modes, radius² pairing and Betti
(1, 0, 1). Both expose `hilbert_complex(boundary="absolute")` and refuse relative
boundary on their closed/periodic realization.

Discrete `hodge_star` is a Riesz action to dual cochains; `metric_star` is the
separate smooth complement rotation. Modal component axes remain explicit.
These protocol views do not invent cell topology or replace spectral kernels.
See [exterior complexes](api/exterior/complexes.md).


## Spaces and representations

A basis plan owns mathematical modes. Preparing a tensor plan binds those modes to
explicit axis domains, quadrature, transforms, and exact field-space identities:

```python
import jax.numpy as jnp
import phydrax as phx
import jax.random as jr

key = jr.key(0)

space = phx.discretization.TensorSpectralPlan(
    (phx.discretization.FourierBasisPlan(128),),
    axis_names=("x",),
    field_name="u",
).prepare((phx.discretization.AxisDomain.periodic(0.0, 1.0),))
```

`space.modal_space` has representation `"modal_coefficient"` and is the primary
state space. `space.physical_space` is the point-value evaluation space. Modes,
quadrature points, and DOFs remain separate even when a square transform gives them
the same count.

Use explicit projection and reconstruction:

```python
x = space.axes[0].nodes
values = jnp.sin(2 * jnp.pi * x)
coefficients = space.project(values)
reconstructed = space.reconstruct(coefficients)
```

Fourier fields use full complex modal storage. Real reconstruction is explicit and
`imaginary_leakage` exposes the discarded imaginary roundoff. Sine and cosine plans
encode homogeneous Dirichlet and Neumann endpoint semantics respectively. Chebyshev
and Legendre plans use the internal polynomial preparation substrate and budgeted
dense linear transforms.

## Arbitrary-point evaluation and field views

`space.evaluate(coefficients, coordinates)` synthesizes a tensor field at physical
coordinates of shape `(points, axes)`, and
`space.derivative_at(coefficients, coordinates, derivative)` synthesizes one
coordinate derivative, where `derivative` is a multi-index with one order per
axis. Each axis evaluates its own prepared basis
rows (`PreparedSpectralAxis.evaluate_basis`) with the prepared mode ordering,
normalization, and sign convention, so grid values equal `reconstruct` and
single-axis derivatives equal `derivative_values` to rounding. Fourier rows use
the prepared mode numbers, including the even-count Nyquist mode, and odd sine
or cosine derivatives use the dual-parity rows. Periodic axes wrap coordinates
by the periodic cell. A coordinate outside a bounded axis fails at runtime,
including under `jit`, and is never extrapolated. Constrained and rational axes
have no per-point basis rows and raise `ValueError`.

```python
points = jnp.asarray(((0.1,), (0.73,)))
point_values = space.evaluate(coefficients, points)
point_slopes = space.derivative_at(coefficients, points, (1,))
```

`prepare_spectral_field_reconstruction(space, maximum_derivative_order=2)` returns
a `PreparedFieldReconstruction`. It is smooth and single-valued, and its support
geometry is the tensor box of the axes (the periodic cell on periodic axes).
Unbounded axes are refused. Points outside the box have status
`OUTSIDE_SUPPORT`, and coordinate derivatives above the prepared order raise
`ValueError`. Bind the reconstruction to an explicit geometry domain to get an
exact `DomainFunction`:

```python
reconstruction = phx.discretization.prepare_spectral_field_reconstruction(space)
view = phx.discretization.DiscreteFieldFunctionView(
    reconstruction,
    coefficients,
    phx.domain.GeometryDomain(reconstruction.support_geometry, label="x"),
    variable="x",
)
u = view.as_domain_function()
du = phx.operators.grad(u, var="x")
```

Modal coefficients are always complex. For a real physical dtype the view
returns the real part of the synthesis, as `reconstruct` does. The coefficient
transpose is the exact bilinear transpose of the synthesis, and it satisfies
`<R c, w> = Re(sum(c * R^T w))`, which `reconstruction.duality_evidence`
checks. Both refuse query routes with any invalid point (for example
`OUTSIDE_SUPPORT`) with a `ValueError`. A `value_port` with `event_shape`
declares trailing component axes, so the coefficients have shape
`space.modal_shape + event_shape`.

### Prepared queries and bounded-face traces

`reconstruction.prepare_query(points, derivative=(1, 0))` binds fixed points and
one coordinate derivative to the per-axis basis rows once; `apply` synthesizes
each coefficient refresh without re-evaluating the rows, and `transpose` is the
same bilinear transpose (`coverage="masked"` admits only points inside the box).

A tensor spectral space also publishes the exact trace of its field on bounded
faces as a `PreparedTraceAction`:

```python
space = phx.discretization.TensorSpectralPlan(
    (phx.discretization.ChebyshevBasisPlan(20), phx.discretization.LegendreBasisPlan(16)),
    axis_names=("x", "y"),
    field_name="u",
).prepare(
    (
        phx.discretization.AxisDomain.interval(0.0, 2.0),
        phx.discretization.AxisDomain.interval(-1.0, 1.0),
    )
)
faces = space.boundary_face_selection("x", "lower").union(
    space.boundary_face_selection("x", "upper")
)
trace = space.prepare_side_trace(
    "u", space.integration_domain("exterior_facet", faces)
)
```

The exterior facets are the faces of the bounded axes, one per `(axis,
lower/upper)` with local face `2 * axis + side`. With `rule=None` the sites are
the native tangential nodes and the weights their prepared quadrature
(Clenshaw--Curtis on Chebyshev--Lobatto axes; Gauss, Radau, or Lobatto on
Legendre axes; uniform on periodic axes), so all selected faces must share one
node count; a `FacetTraceRule` instead maps its points onto every face with
weights times the face measure. Normals are the outward axis unit vectors.
`trace_degree` is the largest tangential polynomial degree and
`quadrature_exact_degree` the tangential exactness; both are `None` when a
tangential axis is trigonometric. The route (`SpectralFaceRoute`) is sum
factorized: each face contracts the coefficients with the endpoint basis row of
its normal axis and the tangential rows at its sites, never with a
coefficient-by-site matrix. Real physical fields trace the real part of the
synthesis, so `dual_pullback` and `inject_load` satisfy
`<T c, w> = Re(sum(c * T^T w))`. Vector fields with `component_shape=(d,)` also
publish outward `"normal"` and `"tangential"` traces. Periodic (Fourier) axes
have no boundary face or normal and are refused precisely, as are sine axes
(every sine mode vanishes on their faces), interior facets, one-sided
`side="neighbor"`/`"average"`, and `"conormal-flux"`: a flux belongs to the
physics owner, not to the synthesis.

### Nonuniform Fourier transforms

The internal nonuniform Fourier owner (`phydrax._spectral._nonuniform_fourier`)
serves MRI encoding, scattered Fourier fits, Fourier interpolation and
trajectory radiation. `NonuniformFourierPlan` covers Type 1
(`f_k = sum_j c_j exp(i sign k.x_j)`) and Type 2
(`c_j = sum_k f_k exp(i sign k.x_j)`) in one to three dimensions with integer
modes and `2 pi`-periodic coordinates. Routes are `"direct"` and `"chunked"`
(exact sums), `"gridded"`, and optional `"finufft"`. The `"gridded"` route
requires `tolerance`: it spreads with the
exponential-of-semicircle kernel of Barnett, Magland and af Klinteberg (2019)
onto a twofold oversampled grid, applies an FFT, and divides by the kernel
Fourier transform evaluated by Gauss–Legendre quadrature. Half of the requested
relative error (a margin, because the width rule is approximate) is split
evenly over the axes; each axis uses width
`ceil(log10(1 / axis_tolerance)) + 1` and `beta = 2.30 * width`.
`NonuniformFourierType3Plan` evaluates `f_k = sum_j c_j exp(i sign s_k.x_j)`
for sources and targets in declared boxes with the same kernel and a gridded
Type-2 inner transform (or `route="finufft"`); the spreading and inner stages
each receive half of the tolerance. Its result carries a per-target `supported`
mask that is false outside the declared boxes.

Selecting `route="finufft"` delegates execution to the optional `phydrax[nufft]`
provider (`finufft` on CPU, or `cufinufft` on CUDA when installed; see
`phydrax.backends.nufft_availability()` and `cufinufft_availability()`) with
default tolerances `1e-6` (`float32`) and `1e-12` (`float64`) when `tolerance`
is omitted. Both Type-1/2 and Type-3 `"finufft"` routes define exact first-order
custom JVP and VJP rules: strengths/coefficients differentiate linearly via the
adjoint transform (`jax.custom_derivatives.linear_call`), while nonuniform point
coordinates differentiate via mode-weighted transforms without falling back to
finite differences. Missing `finufft` raises `BackendUnavailableError` rather
than silently substituting `"gridded"` or `"direct"`.

Preparation takes an explicit real `dtype`; a tolerance below about 100 ulps
of that dtype is refused. Gridded plans refuse fine grids above
`maximum_grid_points` with `NonuniformFourierResourceError`, and prepared
transforms report `NonuniformFourierGridEvidence`: requested tolerance, kernel
width and `beta`, fine shape, grid points and bytes, and per-chunk stencil
entries. A gridded Type 1 is the exact adjoint of the opposite-sign gridded
Type 2.

## Axis domains and unbounded intervals

`AxisDomain` distinguishes bounded, periodic, half-line, and real-line support.
Endpoint inclusion belongs to the node rule rather than being inferred from
nonperiodicity: Gauss nodes include neither endpoint, Radau includes one, and
Lobatto includes both. Point-primary tensor measures use each axis's declared
quadrature weights.

Rational Chebyshev bases compactify infinity without storing nonfinite points:

```python
domain = phx.discretization.AxisDomain.real_line()
boundary = phx.discretization.SpectralBoundaryConditionPlan.decay()
basis = phx.discretization.ConstrainedBasisPlan(
    phx.discretization.RationalChebyshevLineBasisPlan(48, 4.0),
    boundary,
)
line = phx.discretization.TensorSpectralPlan(
    (basis,),
    axis_names=("x",),
).prepare((domain,))
```

The full-line map is `y = scale*t/sqrt(1-t**2)` on endpoint-free first-Fejér
nodes. The half-line plan uses `y = endpoint + scale*(1+t)/(1-t)` or its
negative-direction counterpart. Physical quadrature weights contain the map
Jacobian. Value traces at compactified infinity are exact modal functionals;
unsupported derivative traces fail during preparation.

Mapped finite-mode derivatives are projected actions. `axis.derivative_exact`
is false and `axis.derivative_residual` records an independent overresolved
closure check. The scale is a preparation identity. Compare a declared scale
set with `SpectralModalDiagnosticsPlan`; Phydrax does not silently optimize it.

## Modal transfer and resolution evidence

`prepare_spectral_modal_transfer` owns every resolution change used by
dealiasing and eigen verification. Fourier transfers split and recombine even
Nyquist modes. Polynomial transfers preserve degree identity. Constrained
transfers pass through base-modal coordinates and verify target traces rather
than assuming that numerical nullspace columns are nested.

`SpectralModalDiagnosticsPlan` reports physical tail norms, relative tail
norms, head-tail overlap, raw coefficient envelopes, local slopes, and
rounding-floor masks. A tail report is resolution evidence, not a proof that a
function belongs to one asymptotic convergence class.

General eigensolves can be compared with homogeneous chordal matching:

```python
resolution_domain = phx.discretization.AxisDomain.periodic(0.0, 1.0)
coarse = phx.discretization.TensorSpectralPlan(
    (phx.discretization.FourierBasisPlan(8),)
).prepare((resolution_domain,))
fine = phx.discretization.TensorSpectralPlan(
    (phx.discretization.FourierBasisPlan(12),)
).prepare((resolution_domain,))
coarse_result = phx.linalg.eigen.general_eigensolve(
    phx.linalg.eigen.GeneralEigenproblem(
        phx.discretization.spectral_derivative_operator(coarse, 0).operator
    )
)
fine_result = phx.linalg.eigen.general_eigensolve(
    phx.linalg.eigen.GeneralEigenproblem(
        phx.discretization.spectral_derivative_operator(fine, 0).operator
    )
)
transfer = phx.discretization.prepare_spectral_modal_transfer(coarse, fine)
evidence = phx.discretization.compare_spectral_eigen_resolutions(
    coarse_result,
    fine_result,
    coarse,
    fine,
    transfer,
)
```

Matching is one-to-one. Repeated modes are judged through transferred physical
subspaces, not through eigenvector signs, phases, or ordinal positions.

## Exact-sampling spherical spaces

`SphericalSpectralPlan` prepares scalar or integral-spin fields on a round
two-sphere. Analysis, synthesis, and dynamic point evaluation support complex
spin layouts. Scalar Laplace--Beltrami, stochastic, kernel, and SFNO semantics
remain spin-zero capabilities rather than being inferred for nonzero spin.

```python
sphere = phx.discretization.SphericalSpectralPlan(
    32,
    sampling="mw",
    field_name="u",
).prepare(radius=1.0)

values = jnp.cos(sphere.transform.theta)[:, None] * jnp.ones(
    (1, sphere.transform.phi.size)
)
sphere_coefficients = sphere.project(values)
reconstructed = sphere.reconstruct(sphere_coefficients)
laplacian_values = sphere.laplacian(values)
```

The physical point-value field is the primary state. Spherical coefficient storage has
shape `(L, 2*L-1)` and contains invalid `|m| > ell` capacity; `SphericalModeLayout`
owns the valid mask, conjugacy, degree groups, and logical mode identity. Invalid
capacity is masked before arithmetic and is not advertised as a modal field space.
`layout_id`, `transform_id`, and `execution_id` respectively distinguish coefficient
meaning, exact sampling realization, and recursive versus precomputed execution.
Choose `execution="precomputed"` for `abs(spin) > 6`; the recursive transform
is restricted to the numerically stable low-spin range.
Recursive plans archived with the former S2FFT backend contain incompatible
recurrence tables. Re-prepare the plan and export a new artifact before reuse.

`SphericalSpectralDiscretization.evaluate_angles(coefficients, theta, phi, /,
frame_angle=0)` evaluates in the longitude-labeled tangent frame

```text
east = e_phi
north = -e_theta
east × north = radial.
```

The real numerical `theta`, `phi`, and `frame_angle` arrays broadcast. Rotating
that frame by `chi=frame_angle` transforms a spin-$s$ value by
`exp(-1j*s*chi)`. This angle API remains defined at both poles: `phi` labels
the limiting tangent frame there, so a nonzero-spin value can depend on `phi`
even when the radial direction is unchanged.

`evaluate(coefficients, directions, tangent_frame=None)` is the Cartesian
route. Directions end in length three. Spin zero is gauge independent. At
nonpolar directions a nonzero-spin layout uses the canonical frame
`east=normalize(z_axis × radial)`, `north=radial × east`. At an exact north or
south pole, nonzero spin requires an explicit broadcastable `(east, north)`
orthonormal oriented frame satisfying `east × north = radial`; no arbitrary
polar gauge is fabricated.

For either entry point, coefficients begin with `(L, 2*L-1)` and may carry
arbitrary trailing payload shape `P`. If the broadcast evaluation prefix is
`D`, the result shape is `D + P`; padded `|m| > ell` capacity is inert.
Nonzero-spin layouts are complex and retain both order signs. A real spin-zero
layout applies
`c[ell, -m] = (-1)**m * conjugate(c[ell, m])` and returns real values.
Nonfinite angle or direction lanes and zero Cartesian directions return
lane-local complex `NaN`. An unframed nonzero-spin pole and a complex,
malformed, nonorthonormal, or incorrectly oriented supplied tangent frame are
rejected rather than assigned a gauge.

Coefficient AD is linear. Angles and frame angles, finite nonpolar Cartesian
directions, and supplied frame coordinates are numerical differentiable
arguments. Evaluation accumulates basis contributions directly into the
result without building a table of every basis mode at every point. No
public pairwise spin-harmonic or all-mode table API is introduced.

### Prepared solid-harmonic synthesis

`SolidHarmonicPlan(L, kind="regular"|"irregular", reality=...)` binds the
same orthonormal Condon--Shortley `SphericalModeLayout` used by spherical
spectral transforms. Its prepared synthesis accepts coefficients with leading
shape `(L, 2*L-1)` followed by arbitrary payload axes and displacements ending
in length three. It returns the displacement prefix followed by the payload:

```python
solid = phx.discretization.SolidHarmonicPlan(
    sphere.layout.bandlimit,
    kind="regular",
    reality=sphere.layout.reality,
).prepare()
values = solid.evaluate(sphere_coefficients, directions)
```

A real plan reads the nonnegative-order independent half through scalar-field
conjugacy and returns real values. A complex plan retains every valid order and
returns complex values. Invalid padded modes are inert. Evaluation fuses each
mode into the output rather than materializing a point-by-mode basis table;
`resource_counts` reports logical modes, padded coefficient capacity, zero
persistent array bytes, and zero point-mode table entries.

The regular basis is $r^\ell Y_\ell^m$ and has the homogeneous-polynomial
origin limits: the degree-zero mode is $1/\sqrt{4\pi}$ and all positive
degrees vanish there. The irregular basis is
$r^{-\ell-1}Y_\ell^m$; zero or nonfinite displacements return lane-local
`NaN`. Neither plan is a spin basis, a translation operator, or a multipole
tree. Coordinate differentiation is supported for the same synthesized
function away from the irregular origin singularity; plan structure and
coefficient layout remain static.

The physical measure sums to `4*pi*radius**2`. Scalar Laplace--Beltrami uses the
negative-semidefinite multiplier `-ell*(ell+1)/radius**2`; `eigenpairs` reports the
nonnegative spectrum of `-laplacian` and accepts only ranks ending at a complete
`2*ell+1` degree block. Explicit eigenbases and dense Laplacians are resource-bounded.

`SphericalSamplePlan` is the fixed-geometry counterpart: it binds a
fixed-capacity Cartesian sample array, masks, positive weights, rank/condition
budgets, and dense SVD-backed evaluate/fit preparation. Use it when those same
sample rows participate in repeated bounded fitting or evaluation; use
`SphericalSpectralDiscretization.evaluate` for runtime directions without
weights or a fixed sample operator. The `healpix` constructor generates
deterministic ring or standard nested centers and equal-area weights; this is
bounded evaluation/fitting, not a fast HEALPix transform. Inactive rows are
sanitized before geometry and arithmetic.

Spin ladders apply the exact eth/ethbar multipliers in coefficient space. Coordinate
derivatives are explicitly colatitude/longitude-chart valued and return a pole-validity
mask. `SphericalRotationPlan` uses recursive Wigner-D blocks in the active ZYZ
convention, while `SphericalClebschGordanPlan` prepares only triangle- and
order-admissible product couplings. The common `SpectralModalTransferPlan` owns
spherical and lattice-harmonic zero-fill/truncation; no second transfer hierarchy is
created.

Polynomial spherical nonlinearities use `L_eval = p*(L-1)+1` through the existing
padding lifecycle. Nonpolynomial expressions require an explicit approximate modal
filter. `modal_integral` evaluates the scalar spin-zero constant coefficient directly,
and the ordinary spectral PDE compiler evolves spherical coefficients with the modal
Laplace--Beltrami multiplier. Closed S2 rejects boundary conditions and retains the
global-frame gradient/divergence nonclaim.

## Radial-spherical and rotational transforms

`RadialLaguerrePlan` uses the normalized order-two generalized Laguerre basis

`K_p^tau(r) = sqrt(p! / (p+2)!) tau^(-3/2) exp(-r / (2 tau)) L_p^(2)(r / tau)`

with physical pairing `integral_0^infinity r^2 f(r) conjugate(g(r)) dr`.
Its theorem nodes are positive samples on the radial half-line. `tau` is a
length scale: it is not an outer boundary, and the largest theorem node is not
a finite-ball radius. The basis does not impose Cartesian-origin regularity or
an outer boundary condition.

`FourierLaguerrePlan` composes this radial transform with the existing
`SphericalHarmonicPlan` while preserving its orthonormal Condon--Shortley mode
convention. Sample and coefficient axes are respectively `(p, theta, phi)`
and `(p, ell, m)`. The angular coefficient axes retain padded `(L, 2*L-1)`
storage; invalid `|m| > ell` capacity remains inactive.

`WignerTransformPlan` uses active ZYZ Euler angles and unnormalized Haar
measure `sin(beta) d alpha d beta d gamma`, whose total mass is `8*pi**2`.
Samples are stored as `(gamma, beta, alpha)` and coefficients as
`(n, ell, m)`, with `ell >= max(abs(m), abs(n))`. With
$D^\ell_{mn}(\alpha,\beta,\gamma)=e^{-i(m\alpha+n\gamma)}d^\ell_{mn}(\beta)$,
analysis integrates $fD^\ell_{mn}$ against Haar measure. Synthesis sums the
coefficients against $\overline{D^\ell_{mn}}$ with degree factor
$(2\ell+1)/(8\pi^2)$. `WignerLaguerrePlan` prefixes the same radial axis,
producing `(p, n, ell, m)` coefficients. Use precomputed execution for
`directional_bandlimit > 7`.

`DirectionalBallWaveletPlan` uses scales whose index increases with
frequency: `kappa_j(t) = kappa(lambda**(-j) * t)`. Its directional detail
coefficients are reduced-resolution functions on the radial--SO(3) product,
while the scaling coefficients remain full resolution. The scaling filter is
a two-dimensional radial/angular complement; it is not a product of two
one-dimensional low-pass filters.

These are exact finite sampling transforms for their declared bandlimited
spaces. They do not define a bounded-ball PDE discretization, a finite-volume
measure, a diagonal Laplacian, a Cartesian voxel transform, or exact
projection from arbitrary radial shells.

```python
radial = phx.discretization.RadialLaguerrePlan(16, tau=0.8)
angular = phx.discretization.SphericalHarmonicPlan(16, reality=False)
fourier_laguerre = phx.discretization.FourierLaguerrePlan(radial, angular)
wavelets = phx.discretization.DirectionalBallWaveletPlan(
    fourier_laguerre,
    directional_bandlimit=3,
)

coefficients = wavelets.analysis(values)
reconstructed = wavelets.synthesis(coefficients)
```

Directional details are complex even when the source field is real. Their
ragged scale tuple has a canonical radial-major order and carries the producing
transform identity; synthesis rejects missing, extra, reordered, malformed, or
foreign leaves before applying any transform. `max_precompute_bytes`,
`max_runtime_bytes`, and `max_scale_pairs` bound materialization before large
allocations. See `examples/directional_ball_wavelet_denoising.py` for immutable
coefficient replacement in a complete inverse-problem workflow.

## Operators

Modal endomorphisms are exposed through canonical `phydrax.linalg` operators:

```python
laplacian = phx.discretization.spectral_laplacian_operator(space)
modal_rate = laplacian(coefficients)
```

Fourier derivatives are diagonal. Tensor sums retain their separable modal action.
Polynomial derivatives use prepared fixed-capacity coefficient matrices from the
internal orthogonal-polynomial substrate. Physical conveniences such as
`space.partial_derivative`, `space.gradient`, and `space.laplacian` accept and return
point values; modal evolution uses `modal_derivative` and `modal_laplacian`.
Constrained polynomial trial spaces are not generally closed under strong modal
differentiation. Their physical derivative conveniences differentiate the reconstructed
polynomial, while modal operator constructors fail explicitly rather than inventing a
diagonal closure.

The periodic Hilbert transform is an exact Fourier multiplier with
`-1j*sign(k)`. The mean and the even-grid Nyquist mode are explicitly zero:

```python
hilbert = phx.discretization.spectral_hilbert_operator(space, 0)
hilbert_coefficients = hilbert(coefficients)
```

## Implicit modal fields

`ImplicitModalField` represents a complete tensor-spectral state with one shared
coefficient model. For a `d`-axis space, the model receives
`[k_1 / s_1, ..., k_d / s_d, t]` and returns one complex coefficient (or a declared
component shape). `mode_scales` owns the explicit input normalization; spatial
derivatives remain the responsibility of the prepared spectral discretization.

```python
raw = phx.nn.models.ComplexOutputModel(
    phx.nn.models.MLP(
        in_size=2,
        out_size=2,
        width_size=64,
        depth=3,
        key=key,
    )
)
modal = phx.nn.models.ImplicitModalField(
    raw,
    space,
    real_field=True,
)
u_hat = modal.as_domain_function(
    phx.domain.ScalarInterval(0.0, 1.0, label="t")
)
```

`real_field=True` applies the canonical `HermitianSpectralCoordinates` projection,
including real self-conjugate modes. `modal.physical_values(t)` reconstructs through
the prepared transform; it never identifies point values with modal coefficients.

Train the field against the existing coefficient-resident PDE compiler rather than
reimplementing spectral derivatives or nonlinear products:

```text
physics = phx.terms.CompiledModalResidualTerm(
    compiled,
    function_name="u_hat",
    times=times,
)
initial = phx.terms.ModalObservationTerm(
    jnp.asarray([0.0]),
    initial_coefficients[None, ...],
    function_name="u_hat",
)
solver = phx.solver.FunctionalSolver(
    functions={"u_hat": u_hat},
    terms=(physics, initial),
)
```

`ModalObservationTerm` accepts coefficient-wise masks and nonnegative weights, so
known, missing, and merely uncomputed coefficients remain distinct. A masked target
may be non-finite only where its mask is false.

Two optional coefficient priors compose without changing PDE semantics:

- `ExponentialSpectralEnvelope` applies positive per-axis decay rates. `sum` is the
  tensor-product decay law; `mean` is an explicit dimension-normalized heuristic.
- `SpectralBasisModulation` evaluates exact prepared one-dimensional basis functions
  at declared coarse nodes and passes the resulting real feature vector to a model.

These priors are parameterizations, not regularity estimates or missing-mode
guarantees. Full tensor materialization is still exponential in the number of axes.
For nonlinear PDEs, `CompiledModalResidualTerm` materializes the declared state and
uses the compiler's explicit dealiasing policy. `maximum_query_points` and
`maximum_feature_bytes` fail before hidden tensor or feature-table growth exceeds the
declared resource budget.

## Entropy-stable Fourier split forms and Hermitian periodic encoding

`SpectralSplitFormPlan` is a bounded theorem: it accepts only the built-in analytic
entropy-conservative Euler two-point flux, a real all-Fourier periodic space, no source,
and no viscosity. Preparation certifies the diagonal norm, skew `Q=H D`, constants,
pair count, and pair-chunk workspace. Execution evaluates each unordered pair once and
scatters equal-and-opposite contributions; unsupported fluxes or resource excess fail
before execution. The projected-flux route remains distinct and does not inherit this
certificate.

Pairs stream in lexicographic upper-triangle order, including the final ragged chunk.
The prepared split form retains signed-index-difference weights and row offsets,
not dense differentiation matrices or quadratic pair routes: storage per axis is
`O(n)` and live pair workspace is `O(pair_chunk_size)` per transverse line. The
exact dense Fourier interaction still requires `O(n²)` pair work. Changing
`pair_chunk_size` changes workspace admission, not the mathematical residual or
entropy certificate. The report retains the total pair count and the maximum
three-state-buffer workspace over all axes, including every transverse line.

Prepared split-form PyTrees now store `difference_weights` and `pair_row_offsets`;
old dense-field archive templates must be prepared again. Rowwise constant
certification can change defect values at floating-point roundoff and therefore
defect-derived report/prepared IDs; plan IDs, tolerances, and status semantics
are unchanged.

`HermitianSpectralCoordinates` is the independent-real archive/backend chart for a
real periodic spectral field; the live ETDRK, compiled-flow, callback, and public
solution state remains full complex. A `RuntimeCheckpointLeafBinding` may apply the
chart to one indexed PyTree leaf. The checkpoint records coordinate/evidence identity
and reconstructs the exact full-complex shape and dtype; unbound leaves stay native.
Non-Hermitian states are rejected rather than clipped. Nonlinear transforms still use
full-complex work arrays, so coordinate encoding is not a halved peak-work claim.

Constant-viscosity Fourier--Chebyshev--Fourier channel plans default to the
`ultraspherical_banded` route. It is internally pressure eliminated, with fixed-band
Helmholtz/biharmonic/pressure-recovery systems and fixed-rank tau corrections, while
the public solve still returns primitive velocity, pressure, and affine pressure
gradient. The zero horizontal mode handles tangential Helmholtz solves, pressure
recovery, and either prescribed pressure gradient or a two-component bulk-flux Schur
solve; nonzero modes use wall-normal velocity/vorticity elimination before primitive
field recovery.

`dense_reference` remains a caller-explicit oracle. Banded production claims apply
only when the preparation report names `ultraspherical_banded`.
`ChannelStokesPreparationReport` exposes route, bandwidth, horizontal batch,
correction/constraint rank, operator/factor/workspace/persistent/preparation bytes,
pivot margin, and the required unsharded wall-normal axis. An implicit
variable-coefficient Stokes solve, failed pivots or constraints, and distributed
spectral/line execution remain outside that base solver; channel LES adds its
variable SGS stress explicitly.

## Distributed spectral execution

`SpectralMeshTopology` binds a real caller-visible JAX `Mesh`, its shape, axis names,
platform, and process-qualified device keys `(process_index, device_id)`. Construction
and `prepare()` require those exact devices to remain visible to the current JAX
process; neither numeric device IDs alone nor simulated devices establish
availability.

The default `SpectralMeshTopology.one_device()` uses the execution substrate's
single-device `device` mesh axis, so its fields compose with arrays placed on the
default execution group. This changes the topology and dependent plan identities
relative to the former `spectral` axis. Explicit caller-provided meshes retain their
declared axes and must match the coupled operation's prepared placement.

`DistributedSpectralExecutionPlan` is an owner-bound, JAX-native, full-complex C2C
execution plan. It prepares one of three fixed schedules:

- `slab`: a one-dimensional mesh, spatial rank at least two, and all-Fourier
  full-complex transforms;
- `pencil`: a two-dimensional mesh, spatial rank at least three, and divisible
  canonical and padded transform dimensions;
- `channel`: exactly a rank-three Fourier--Chebyshev--Fourier discretization, with
  the Chebyshev axis 1 replicated and the ordered pair of horizontal Fourier axes
  partitioned.

Every plan uses one `SpectralPrecisionPolicy`. Physical storage, coefficient storage,
transform arithmetic, nonlinear arithmetic, reduction, certification, output, and
checkpoint precision retain their distinct policy roles. Local FFTs cast to the
transform dtype and return coefficient-storage dtype. Global diagnostics and inner
products cast operands to reduction precision before magnitude-square or summation.
A requested role that the active JAX dtype policy cannot represent is refused rather
than silently canonicalized to a narrower dtype.

Construction requires an explicit scientific `owner_id`. The optional `precision`
defaults to the float32/complex64 spectral policy; `from_discretization` instead
derives both owner and precision from the prepared discretization. The required
`admitted_payload_shapes` are canonicalized to a sorted unique tuple with
`state_shape` included automatically. A batched transform whose trailing shape is not
admitted fails before placement or FFT execution. There is no arbitrary “up to this
width” payload rule.

The plan exposes three deliberately different identities:

- `numerical_id` binds precision plus transform, normalization, coefficient-storage,
  and reduction semantics, but excludes topology, layouts, resources, and scheduling;
- `execution_id` binds topology, layouts, the ordered executable stage sequence,
  admitted payloads, and FFT resource evidence;
- `plan_id` binds the scientific owner to both the numerical and execution identities.

One private immutable stage sequence drives execution and identity. Its preparation
evidence records the same ordered local-transform and public `SpectralTranspose`
operations that execute; the canonical and padded forward and inverse directions do
not maintain separate handwritten transpose descriptions. Swapping channel horizontal
axes therefore changes execution identity.

`SpectralTranspose(source, target, topology)` derives redistribution from the
declared layouts rather than accepting independently supplied mesh/split/concatenation
axes. Pencil execution uses one packed full-mesh exchange per direction between its
xy-pencil physical layout and z-slab modal layout. Packing uses named topology sizes,
not equal-shape assumptions; local FFT order and payload ordering are preserved.
The schedule has new execution identities, so execution-bound artifacts must be
prepared again and old exact pencil checkpoints are not silently relabeled.

The core resource report owns only logical FFT storage, FFT workspaces and their live
peak, plus algorithmic collective traffic. Traffic is communication evidence, not
resident memory. LES stages and closure work, mixed-cosmology workflow reservations,
and LES/PIC checkpoint bytes are budgeted and refused by those consumers, not charged
to the FFT plan.
Packed pencil exchange reserves an additional transform-precision buffer. This
logical reservation is not a total compiler or device-memory guarantee; composed
workflow liveness, compiler alignment, and native allocations require their own
evidence.

`place`, `execute_transform`, `pad_modal`, `unpad_modal`, `modal_derivative`, and
`diagnostics` preserve the prepared `NamedSharding` and perform no host gather;
`rotational_nonlinear` is restricted to periodic three-dimensional vector plans.
Channel execution calls a supplied modal action through `execute_channel`; it neither
performs a mixed Fourier/Chebyshev transform nor turns `ChannelStokesPlan` into a
distributed line solve.

```python
topology = phx.discretization.SpectralMeshTopology.one_device()
distributed = phx.discretization.DistributedSpectralExecutionPlan.from_discretization(
    topology,
    prepared_spectral_space,
    schedule="slab",
    state_shape=(),
    admitted_payload_shapes=((),),
    maximum_bytes=memory_limit,
).prepare()
modal = distributed.execute_transform(
    physical_state,
    direction="physical_to_modal",
)
```

This is a clean constructor cutover: raw coefficient/accumulation dtype arguments and
caller-supplied FFT `stage_count`, `checkpoint_count`, and
`closure_workspace_bytes` no longer exist. Use a precision policy, exact payload
admission, and the appropriate consumer-owned workflow/checkpoint budget instead.

The one-device topology is the local route. A caller-supplied mesh defines an actual
multi-device route; the plan never invents devices or claims scaling. Exact candidate
support is JAX global arrays, full-complex C2C transforms, regular divisible slab and
pencil shards, and the current horizontal channel action. It does not claim R2C/C2R
packing, rank-local or vendor FFT providers, uneven shards, mixed transforms, dynamic
scheduling, or implicit gather.

Forced-CPU and one-device runs provide functional evidence only. Physical
multi-device evidence requires actual process-qualified devices; multi-host evidence
is a separate gate and cannot be inferred from a same-host mesh. The unreleased
`distributed-spectral-execution` candidate and
`benchmarks/distributed_spectral.py` retain exact owner, numerical, execution, plan,
topology, layout, stage-sequence, precision, payload, resource, host, and process
evidence. Neither a passing candidate nor one-device parity authorizes release or
performance/scaling claims.

The benchmark generates each addressable input shard directly instead of gathering
the campaign grid on the host. Its independent NumPy oracle is capped at 65,536
coefficients; full-size round-trip and adjoint checks use distributed scalar
reductions. Two changed-input buffers are retained regardless of the repeat count.
Shared benchmark synchronization releases completed intermediate outputs without
waiting for cyclic garbage collection; only duration samples and the last repeated
result are retained.
`generate_and_place_seconds` combines host shard synthesis and device placement;
lowering, compilation, first execution, and warmed execution remain separate.
Allocator peaks are process-lifetime observations, not per-phase deltas.

`--maximum-bytes` sets the native plan's explicit resource ceiling (2 GiB by
default). It does not budget the entire benchmark process: reserve additional
space for the two changed-input buffers and validation arrays. Memory snapshots
include the validation phase as well as warmed execution. Keep this ceiling below
the actual allocator budget when increasing the global grid.

For a two-GPU slab measurement, use a physical campaign and an explicit mesh:

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m benchmarks.distributed_spectral \
  --campaign physical-slab --schedule slab --shape 128,128,128 \
  --mesh-shape 2 --precision float64 --repeats 5 \
  --output /tmp/spectral-two-gpu.json
```

Compare the same global shape with `--campaign one-device-functional --mesh-shape 1`
for strong scaling; grow the global shape in proportion to device count for weak
scaling. Use fresh processes and no competing workloads. Multi-process launches
must assign disjoint GPU sets to ranks; output paths acquire `.process-N` suffixes.
A physical pencil campaign requires two nondegenerate mesh axes, so two GPUs are insufficient.
Generate the repository's real dependency lock with `uv lock` before capturing
benchmark source/build identity.

The measured A100-SXM4-80GB NVLink campaign used JAX/JAXlib 0.11.2, CUDA 13,
seven synchronized repeats, fresh processes, disabled persistent compilation
caching, and no competing task workloads. The native plan budget was 16 GiB.
These are warmed forward-transform medians in milliseconds; the two-process
column takes the larger rank median, with one physical GPU assigned to each rank.

| Precision | Global grid | One GPU | Two GPUs, one process | Two GPUs, two processes |
| --- | --- | ---: | ---: | ---: |
| float32 | 128³ | 0.324 | 0.471 | — |
| float32 | 256³ | 1.335 | 1.258 | — |
| float32 | 512³ | 8.964 | 7.261 | — |
| float64 | 128³ | 0.513 | 0.584 | — |
| float64 | 256³ | 2.404 | 2.171 | 2.056 |
| float64 | 512³ | 17.603 | 13.883 | 13.818 |

Small grids do not amortize distribution. With coefficients per GPU fixed,
growing 256³ on one GPU to 512×256×256 on two GPUs increased median latency by
59% for float32 and 63% for float64; this is not ideal weak scaling.
All bounded-reference, full-grid round-trip, and adjoint gates passed, with
maximum relative defects below 1.15e-6 and 2.72e-15, respectively.
The representative `benchmarks/distributed_spectral.json` records the float64
512³ two-GPU, one-process case, including raw samples and every memory phase.
Its XLA-reported temporary and output allocations are each 1 GiB per partition;
the observed allocator peak through validation is 12 GiB per GPU. Compiler
generated-code bytes exclude vendor library binaries.
The two-process runs completed successfully but emitted JAX/PJRT
`WatchTasksAsync` connection-refused warnings during shutdown; these are retained,
not suppressed. These measurements do not qualify multi-host or pencil execution.

The four-H100 80GB HBM3 NV18 campaign used driver 580.126.09, JAX/JAXlib
0.11.2, CUDA 13.4.92, and explicit `NCCL_NVLS_ENABLE=0`. Fresh uncontended
processes used five warmed samples, disabled persistent compilation caching,
and a 16 GiB native plan budget. Single-process slab medians:

| Precision | Global grid | One GPU | Two GPUs | Four GPUs |
| --- | --- | ---: | ---: | ---: |
| float64 | 128³ | 0.508 ms | 1.120 ms | 0.864 ms |
| float64 | 256³ | 2.039 ms | 1.987 ms | 1.727 ms |
| float64 | 512³ | 10.625 ms | 9.384 ms | 5.472 ms |
| float32 | 512³ | 5.767 ms | 5.062 ms | 3.778 ms |

The float64 512³ four-GPU slab measured 5.881 ms with two processes owning
two GPUs each and 5.444 ms with four processes owning one GPU each. These
multi-process medians aggregate corresponding samples by their rank maximum.
A 2×2 pencil measured 6.235 ms for 512³ in one process and 1.850 ms for 256³
in four processes; all layouts passed the bounded independent reference,
full-grid round-trip, and adjoint gates. Across the single-process sweeps,
float64 maximum round-trip/adjoint defects were 1.89e-15/2.72e-15; float32
defects were 1.12e-6/4.54e-7.

For the float64 512³ four-GPU slab, XLA reported 512 MiB each of argument,
output, and temporary storage per partition. The pencil's temporary estimate
was 1 GiB per partition. The global complex input and output each occupy
2 GiB, and the two changed inputs retain 4 GiB. These are distinct compiler
and logical-storage quantities, not a total-device-memory bound.
`benchmarks/h100_qualification.json` retains all capacity sweeps, raw samples,
phase timings, memory observations, and per-process evidence. PJRT shutdown
warnings remain recorded. This qualifies the exercised same-host layouts,
not default NVLS, multi-host communication, or downstream production solvers.

Consumer boundaries remain distinct. Distributed LES admits exactly `()`, `(3,)`,
and `(3, 3)` and owns its live closure/method/checkpoint reservation. PSATD derives
every exact `(1, C)` payload from its configured static features and transform
callsites, including linear-J width 15 and potentially wider multi-J/PML/antenna
compositions; it has no arbitrary width cap. Mixed cosmology admits only `()` and
owns its complete workflow/checkpoint bytes.

LES and PSATD/PIC restarts bind exact execution identity. Mixed cosmology is the
intentional exception: its topology-neutral checkpoint compatibility binds the
scientific owner and numerical schema, excluding topology, layout, stage, and
resource execution identity. Its destination-sharded execution artifacts still
receive new execution IDs; an old execution ID is never accepted as a numerical
compatibility alias.

Static periodic LES first prepares its sharding-preserving scientific action on
`slab` or `pencil`. `compile_distributed_periodic_les` then adds complete rotational
flow; `DistributedPeriodicLESMethodPlan` selects ETDRK2/4 or SSPRK33/54; and
`DistributedPeriodicLESProductionPlan` keeps segments, statistics, checkpoint state,
and returned arrays device-resident. Its exact restart identity includes spectral
execution identity, while resource, topology, parity, and production evidence remain
backend-specific with `qualification_inherited=False`.

## Nonlinear evaluation and dealiasing

Nonlinear pseudospectral compilation requires an explicit policy. Quadratic Fourier
products normally use 3/2 overresolution; cubic products require 2× overresolution.

```text
method = phx.discretization.PseudospectralMethodPlan(
    dealiasing=phx.discretization.PaddingDealiasingPlan(
        maximum_polynomial_degree=2,
    ),
)
compiled = phx.equations.compile_semidiscrete_pde(
    problem,
    space,
    method,
)
```

Padding composes mode-aware embedding, a larger square transform, physical
pointwise evaluation, and mode-aware restriction. Even Fourier Nyquist modes are
split and recombined explicitly. `ModalFilterPlan` is an approximate cutoff for
nonpolynomial expressions. `NoDealiasingPlan` is an explicit acceptance of aliases;
it never reports exact nonlinear projection.

The prepared method also owns direct nonlinear actions for modal solver callbacks:

```text
prepared_method = method.prepare(
    space,
    required_polynomial_degree=2,
    nonlinear=True,
)
quadratic_coefficients = prepared_method.nonlinear_action(
    coefficients,
    lambda physical: physical**2,
)
```

This is the representation-safe path for nonlinear callbacks passed to spectral SPDE
constructors. Their initial state, reaction result, and state-shaped noise amplitudes
are modal; project initial physical data and reconstruct physical observables.

## All-coordinate spectral PDE residuals

`compile_spectral_residual` treats every declared coordinate, including time, as
one axis of a tensor spectral trial space. It evaluates selected
`PDEEquation.residual` expressions through modal derivatives and the prepared
nonlinear realization, without differentiating a neural model with respect to
query coordinates:

```text
method = phx.discretization.PseudospectralMethodPlan(
    dealiasing=phx.discretization.PolynomialClosureDealiasingPlan(2),
)
residual = phx.equations.compile_spectral_residual(
    problem,
    space,
    method,
    scope="full",
)
state = residual.project_state(predicted_values)
loss = residual.residual_energy(state, parameter_values)
```

`PolynomialClosureDealiasingPlan` differs from ordinary padding. Padding
overresolves enough to protect the retained Galerkin projection from aliases.
Polynomial closure represents the complete finite product bandwidth before the
residual is measured. `scope="retained"` deliberately measures only the
trial-space projection; `scope="full"` measures the prepared closure-space
residual. `SpectralResidualCompilationReport` records the two modal shapes,
polynomial degree, exactness, condition policy, and resource size.

The residual norm uses the prepared physical quadrature rather than assuming
that raw coefficient storage is orthonormal. A nonpolynomial field expression
has no finite exact closure: select `ModalFilterPlan` and
`require_exact=False` to request an explicitly approximate objective.
Nonlinear sine and constrained-basis closure, masked grids, per-case geometry,
and fields on different coordinate subsets are rejected.

Boundary and initial conditions are never silently omitted. Problems carrying
conditions compile only after the caller selects
`condition_handling="external"` and supplies a hard physical
`OperatorOutputPipeline`, or after those conditions have already been encoded
by the chosen basis.

For Fourier spaces, `SpatialNoiseBasis.from_spectrum` first constructs real
weighted-orthonormal Laplacian modes and then projects them into full complex
storage. Its complex modal columns preserve conjugate symmetry under real Wiener
coefficients; independent one-sided Fourier modes are never substituted.

Native `solve_differential` and `solve_differential_ensemble` calls integrate this
public complex modal state directly under the default `ComplexStatePolicy("native")`.
Selecting `ComplexStatePolicy("real_coordinates")` instead executes it as one coupled
real system in isometric real coordinates, applying the same real Wiener controls to
both components and reconstructing complex states before every spectral callback,
event, dense query, and saved output; `ComplexStatePolicy("reject")` refuses complex
states.

The compiled state is modal. Use `compiled.project_state` for initial data and
`compiled.reconstruct_state` for observables and output. Constant-coefficient scalar
linear parts lower to `DiagonalLinearOperator`; general linearizations remain explicit
matrix-free operators.

## Periodic conservation and entropy

`ConservationProblemIR(..., boundaries=None)` declares a fully periodic problem.
A spectral conservation method differentiates projected physical fluxes and therefore
preserves the zero Fourier mode up to roundoff:

```text
method = phx.discretization.SpectralConservationMethodPlan(
    phx.discretization.PseudospectralMethodPlan(
        dealiasing=phx.discretization.ModalFilterPlan(2 / 3),
    ),
    entropy_diagnostics=True,
)
compiled = phx.equations.compile_conservation_problem(
    problem,
    space,
    method,
    entropy_pair=entropy_pair,
)
```

Physical-state, residual, and source integrals are first cast through the prepared
spectral `reduction_dtype` and then accumulated with a twofold compensated sum. The
conservation defect reduces residual and negative source contributions together
rather than subtracting two rounded integrals. This improves roundoff evidence without
changing the modal residual or claiming exact arithmetic.

The equation-owned `ConvexEntropyPair` supplies entropy, entropy variables, flux,
and admissibility. Spectral diagnostics report total entropy and its semidiscrete
rate. They do not claim entropy stability; a proven entropy-stable split form is a
separate numerical contract.

## Incompressible periodic and channel flow

Static/dynamic LES equations, filter identity, stress sign, trace policy, route
support, and AD are normative in the
[LES equations API](api/equations/les.md). Complete setup, frozen time integration,
channel, distributed, scalar/ocean, Favre, and candidate status live in the
[LES guide](guides_large_eddy_simulation.md); they are not duplicated here.

`compile_periodic_incompressible_flow` prepares a velocity-only rotational
Navier–Stokes system on a two- or three-axis Fourier tensor space. The prepared
`PeriodicLerayProjector` removes longitudinal modes, assigns the pressure zero-mode
gauge, and zeros self-conjugate Nyquist modes that are incompatible with odd
real-field derivatives:

```python
space = phx.discretization.TensorSpectralPlan(
    (
        phx.discretization.FourierBasisPlan(64),
        phx.discretization.FourierBasisPlan(64),
    ),
    axis_names=("x", "y"),
    field_name="velocity",
).prepare(
    (
        phx.discretization.AxisDomain.periodic(0.0, 1.0),
        phx.discretization.AxisDomain.periodic(0.0, 1.0),
    )
)
problem = phx.equations.IncompressibleFlowProblem(2, 1e-3)
method = phx.discretization.PseudospectralMethodPlan(
    dealiasing=phx.discretization.PaddingDealiasingPlan(2),
)
compiled = phx.equations.compile_periodic_incompressible_flow(
    problem, space, method
)
```

The public and live temporal state remains full complex.
`HermitianSpectralCoordinates` provides an independent real chart for Newton,
continuation, Lyapunov, periodic-orbit analysis, and selected checkpoint leaves
without changing callback arithmetic. Paired Fourier modes use norm-preserving
real/imaginary coordinates; zero and Nyquist fixed points remain real. Coordinate
construction rejects nonintegral component dimensions and preflights its explicit
real-coordinate capacity. `TensorSpectralSymmetry` applies normalized Fourier
translations, supported reflections, and an orthogonal component action directly in
modal space. Translation/reflection composition follows the declared
semidirect-product action, including reflected translations.

Wall-bounded channel flow uses a Fourier x Chebyshev x Fourier tensor plan and a
separate constrained Stokes preparation:

```text
problem = phx.equations.IncompressibleFlowProblem(3, 1e-3)
constraint = phx.discretization.ChannelMeanConstraint(
    "pressure_gradient", (1.0, 0.0)
)
stokes = phx.discretization.ChannelStokesPlan(
    channel_space,
    viscosity=problem.viscosity,
    mean_constraint=constraint,
)
channel = phx.equations.compile_channel_flow(problem, stokes, method)
solution = phx.solver.solve_channel_sbdf2(
    channel,
    initial_velocity_coefficients,
    uniform_time_grid,
)
```

`IncompressibleFlowProblem` is shared by the spectral and MAC compilers and owns
viscosity plus an optional compiler-space forcing with a required stable identity.
The periodic and channel compilers interpret that forcing in modal coordinates.
Channel compilation requires the Stokes-plan viscosity to match the problem exactly.
The default Stokes route is the pressure-eliminated banded preparation described
above. Selecting `dense_reference` is an explicit comparison choice and does not
inherit the banded route's production or qualification evidence.

The public channel solve remains primitive-variable: `ChannelFlowSolution` reports
accepted velocity, pressure, affine pressure gradient, divergence, wall, gauge, bulk,
kinetic-energy, and status histories. Prepared continuation uses the complete
`ChannelSBDF2State`: previous/current velocity, previous/current nonlinear rate,
current pressure, pressure gradient, and history count. Backward Euler initializes
the history; every later accepted step uses SBDF2. The prepared method requires its
step size exactly, forbids retry or output-alignment step reduction, and atomically
retains the complete old history on failure. `ChannelMeanConstraint("bulk_flux",
target)` solves two zero-horizontal-mode pressure-gradient multipliers; it is not a
MAC fixed-flux controller.

`ConstantPowerFourierForcingPlan` selects a Hermitian-closed admissible shell, Leray
projects the input, and uses the full-complex native inner product. `power_input` is
volume-mean power: active forcing is scaled by
`volume * power_input / ||u_forced||²`, and the result reports requested/actual mean
and total power. A nonfinite or non-Hermitian input, or forced energy below
`minimum_forced_energy`, produces zero forcing with `active=False` and
`successful=False`; it is never silently renormalized from a low-energy state.

`SolenoidalOUForcingPlan` stores independent real coordinates in an orthonormal
solenoidal Hermitian Fourier basis. `advance` uses exact OU transitions from the
accepted start time to the half and end times and returns all three forcing values.
The RMS parameter is stationary expected volume RMS, with no instantaneous
normalization. `PreparedOUForcedETDRKMethod` couples those values to ETDRK2 at the
start/end stages or ETDRK4 at the start/half/half/end stages, and commits the
coefficient continuation only with the fluid step. Exact OU transition and restart
do not make the ETDRK quadrature of a time-varying acceleration exact.

`PeriodicModalTurbulenceStatisticsPlan(dynamics, bin_edges, /, *, ...)` consumes the
live full-complex velocity and typed stage from that exact static or dynamic
compilation. Unit weight is used per admissible stored mode. Energy, molecular/SVV
dissipation, advective/SGS/forcing transfer, and resolved flux retain conservative
shell totals. SVV shells and total/volume-normalized mean are zero when absent.
The numerical-dissipation fraction is SVV divided by molecular + SVV − SGS energy
transfer; a nonpositive denominator reports zero and a false validity status.
SVV invalidates Taylor/Kolmogorov-scale evidence even with molecular viscosity.
Streaming production now stores seven shell arrays plus 54 scalars (SVV total,
mean, fraction added after molecular total/mean). The runtime inventory's `program`
identity binds the evaluator and its value shape. A changed layout or payload raises
`StaleRuntimeCheckpointError` with `roles=("program",)` before checkpoint arrays
are decoded. Manifests, topology/geometry digests, stores, and production-plan
identities change at this cutover; missing inventories also receive typed stale-role
refusal. No compatibility shim or old-layout decoder is installed.
Dynamic output additionally binds filter-pair/averaging/
regularization/backscatter identities and reports coefficient extrema and update
counts. `StreamingMomentPlan` owns accepted-step sample/time weighting and
completed-block uncertainty.

`SpectralChannelStatisticsPlan` forms homogeneous-plane means, raw and central
Reynolds moments, and separate lower/upper wall quantities. Wall shear is
`rho * nu * d<streamwise velocity>/dy` in increasing wall-normal coordinate at both
walls; friction velocity uses the magnitude of each signed shear, and each friction
Reynolds number and wall coordinate uses the channel half-height and that wall's own
friction velocity.

Periodic diagnostics separately report nonlinear energy rate, forcing power,
viscous energy rate, positive dissipation, total semidiscrete energy rate, and the
energy-balance defect. Exact quadratic dealiasing supports the stated rotational
nonlinear energy identity; it is not an entropy-stability claim.

`PeriodicSpectralProductionPlan` now has the constructor boundary
`(dynamics, method, statistics, case, /, *, start_time, end_time, step_size,
checkpoint_interval, ...)`. `PeriodicSpectralProductionCase(dynamics,
initial_velocity, /, *, case_id=...)` binds the exact source problem, compilation,
discretization, projector, and initial modal content. The method must carry matching
Hermitian coordinates. Static LES requires `PreparedLESStabilityGuardedETDRKMethod`.
Dynamic LES takes matching ordinary prepared ETDRK and the production plan installs
the transactional dynamic wrapper, including Lagrangian continuation when required.
The two paths are mutually exclusive. Constant-power wiring remains identity-bound;
OU forcing is not composable with dynamic continuation. Checkpoint encoding
compresses only velocity while retaining all continuation.
No-LES production accepts Courant-guarded ETDRK4 without dropping its guard, including
SVV dynamics. OU forcing accepts plain or LES-stability-guarded ETDRK; constant-power
adapter forcing accepts only plain ETDRK. Both explicitly refuse Courant-guarded
methods with `TypeError`, rather than advertising those variants as supported.

`SpectralChannelProductionPlan` instead accepts a prepared channel SBDF2 method,
matching velocity and pressure Hermitian coordinates, channel statistics, and required
`problem_id`, absolute `start_time`/`end_time`, and `checkpoint_interval`. It derives
`step_size` from the method--there is no separate step-size constructor argument--and
requires the end time, every output target, and both statistics-window bounds on the
exact lattice rooted at `start_time`. It installs a zero-retry policy
because the method forbids reduced steps. Both route plans derive a default absolute
`maximum_steps` from the horizon, while an explicit larger capacity remains an
absolute cap rather than a relative extension.

Calling `plan.prepare(checkpoint_root, ...)` constructs the durable store and bounded
compiled runtime; `prepared.initialize(...)` creates the accepted
`ProductionRunState`. The underlying `ProductionRunPlan` carries the complete
accepted PyTree, method/controller/RNG state, moment and trigger states, and output
cursor across segments. Checkpoint IDs include stored content; generations are
immutable and monotonically committed, with restore gated by matching
case/runtime/encoding identities. Scheduled accepted-endpoint snapshots use
deterministic event IDs, publication is byte bounded, checkpoint commit drains
earlier output, and a writer failure fails the run.

`SpectralStateArtifact` remains a modal seed/one-step artifact. Exact production
continuation instead checkpoints the complete runtime state. Periodic velocity and
the four channel velocity/history leaves plus channel pressure use
independent-real Hermitian archive coordinates; live state remains full complex.

The legacy `tools/incompressible_spectral_benchmarks.py` command and
`benchmarks/incompressible_spectral.json` cover small periodic and channel
smoke/performance cases only. They are not production-route qualification and do not
establish a universal DNS claim.

`tools/incompressible_flow_qualification.py` continues to separate the base
incompressible candidate routes. LES evidence is produced separately by
`tools/large_eddy_simulation_qualification.py` through the repository's generic
qualification contracts. Generated LES profiles remain candidate/unreleased and
retain the base incompressible profile as an external release dependency. A tool,
output path, passed matrix, or local parity result is not a signed release,
distributed-scaling claim, or global DNS/LES badge.

The separate `periodic-spectral-vanishing-viscosity` qualification route checks
exact single-mode decay under ETDRK4 in 2D and 3D, analytic integrated energy and
SVV dissipation, and the diagnostics' energy-balance defect. It chooses a retained
mode the prepared operator actually damps and uses a unit polarization perpendicular
to it, so even diagonal modes remain exact steady Euler solutions before damping.
Its low-mode case
holds the integer mode fixed while increasing `N` over at least three declared
resolutions; it records rate agreement, nonincreasing damping, and the vanishing
upper bound from [Rohner–Mishra (2024), Section 2](https://www.sam.math.ethz.ch/sam_reports/reports_final/reports2024/2024-04_rev1.pdf).
It does not infer full-method convergence from those finite-resolution checks.
Every case reports `operator_scaling_admissible`,
`cited_convergence_supported=false`, and the explicit `support_reason`.
The smooth `exponential_highpass` route remains practical high-pass
hyperviscosity, not theorem-admissible SVV.

Scientific inputs must be declared explicitly. This example is a qualification
campaign configuration, not a universal strength or cutoff recommendation:

```bash
.venv/bin/python -m tools.incompressible_flow_qualification \
  periodic-spectral-vanishing-viscosity \
  --strength 0.1 --order 1 --cutoff-scale 0.5 --cutoff-exponent 0.25 \
  --kernel tadmor_step --mode-count 12 --low-mode-counts 12 24 48 \
  --output benchmarks/incompressible_svv_qualification.json
```

To qualify the smooth profile, declare `--kernel exponential_highpass` and
`--highpass-exponent 4` instead. Both artifacts remain unreleased; neither checks
rough-data initialization hypotheses or certifies nonlinear stability.


## Bounded Galerkin spaces

Common homogeneous endpoint constraints are built into polynomial trial bases:

```python
boundary = phx.discretization.SpectralBoundaryConditionPlan.dirichlet()
basis = phx.discretization.ConstrainedBasisPlan(
    phx.discretization.LegendreBasisPlan(64),
    boundary,
)
space = phx.discretization.TensorSpectralPlan(
    (basis,),
    axis_names=("x",),
).prepare((phx.discretization.AxisDomain.interval(-1.0, 1.0),))
galerkin = phx.discretization.SpectralGalerkinMethodPlan().prepare(space)
```

Constraint nullspaces, minimum-norm lifts, and Galerkin solves route through
`phydrax.linalg`. `BoundaryLiftPlan` prepares inhomogeneous endpoint data separately
from the homogeneous unknown. Galerkin mass and stiffness actions remain tensor
products; the dense Poisson path is an explicitly budgeted reference solve.

### Paired periodic seam rows

`periodic_trace_row` gives the exact coefficient row of a paired seam relation
`T[u](upper) - transport * S[u](lower)` on one prepared axis:

```python
axis = phx.discretization.ChebyshevBasisPlan(32).prepare(
    phx.discretization.AxisDomain.interval(0.0, 2.0),
    precision=phx.discretization.SpectralPrecisionPolicy(),
)
antiperiodic_slope = phx.discretization.periodic_trace_row(
    axis,
    source_terms={1: 1.0},
    target_terms={1: 1.0},
    transport=-1.0,
)
```

The row uses the axis' synthesis coefficients and physical-coordinate derivatives.
Tensor-product representations apply `kron(row, I_transverse)` so the relation holds
for every transverse coefficient, and
`phydrax.enforcement.prepare_periodic_projection(..., route="coefficient",
representation=...)` eliminates an independent set of rows exactly. On a Fourier
axis an identity-transport row with equal source and target actions is exactly
zero because the basis is already periodic; transported (antiperiodic or Bloch)
relations generally produce nonzero rows. Coefficient elimination requires full
row rank, so structurally zero or redundant rows must not be supplied as
independent constraints.

Rows are prepared in host `float64` or `complex128`, independently of the axis'
storage precision. Sine value traces, cosine slope traces, and polynomial
derivatives above the retained degree preserve their structural zeros exactly.
Trace or transport arithmetic that cannot be represented in the host dtype is
refused rather than returned as a nonfinite coefficient row.

Native constraint preparation probes matrix-free operators one canonical
coordinate at a time, without a source-square identity allocation. A failed
right-inverse solve is refused with its native status and residual diagnostics;
a finite candidate alone is not a successful preparation.

## Generalized tau systems

`GeneralizedTauPlan` augments an existing square linear operator with explicit lift
columns and constraint rows:

```text
[A  L] [u  ] = [f]
[C  0] [tau]   [g]
```

The supplied tau count must equal the number of constraints. Phydrax does not infer
or select tau terms automatically. The augmented block operator, SVD factorization,
minimum-norm behavior, and diagnostics are all owned by `phydrax.linalg`.

## Exponential time integration

`ETDRKMethod(2)` and `ETDRKMethod(4)` integrate a `SemilinearDrift` whose linear
operator is diagonal. The method uses stable phi-function series at zero and small
arguments. `matrix_phi3_action` extends the shared matrix-function substrate; ETDRK
does not carry a private matrix-function convention.
`ETDRKMethod.prepare(drift, coordinates=...)` binds the complete semilinear drift,
the unbatched diagonal operator, and optional Hermitian acceptance contract once.
`PreparedETDRKMethod` keeps full-complex live state and accepts any finite positive
step, so production end/output clamping is permitted. This differs from prepared
channel SBDF2, whose Stokes factors bind one exact step and therefore require every
production horizon and output target to align with that step.

For static periodic LES, wrap the base `ETDRKMethod` in
`LESStabilityGuardedETDRKMethod` before preparation. The prepared guard reuses the
first equation stage and rejects a step above its safety-scaled current-state
`etdrk_selected` bound; it is not an adaptive controller.

Dynamic periodic LES instead compiles its exact coarser test discretization and uses
`PreparedPeriodicDynamicETDRKMethod`; its current-state restriction and continuation
commit are part of each atomic accepted step.


```text
method = phx.solver.ETDRKMethod(4)
solution = phx.solver.solve_etdrk(
    method,
    compiled.semilinear_drift,
    initial_coefficients,
    save_times,
    discretization_bundle=compiled.discretization_bundle,
)
```

Resolution, basis family, dealiasing shape, and precision are preparation identities.
Changing any of them requires replanning and may trigger a new JAX compilation.
