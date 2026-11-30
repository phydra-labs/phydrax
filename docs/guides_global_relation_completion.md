# Global relation boundary completion

Phydrax implements Fokas Global Relation boundary-trace completion as an exact,
differentiable enforcement, neural-operator, time-evolution, and
domain-decomposition substrate. Instead of penalizing missing boundary data
with hand-tuned soft loss weights, a prepared Global Relation completes the
unknown boundary trace degrees of freedom directly from the prescribed boundary
(and initial) data and the interior nonlinear volume moments, and propagates
exact first- and second-order parameter derivatives through the implicit
function theorem (IFT).

## Mathematical formulation

### Green and Lagrange boundary identities

Consider a linear differential operator $L$ on a bounded domain $\Omega \subset \mathbb{R}^d$
with formal adjoint $L^*$ and a nonlinear/forcing PDE

$$L u + q[u; x] = 0 \quad \text{in } \Omega.$$

Integration by parts against any test function $\phi$ produces the exact
Green/Lagrange identity

$$\int_\Omega \bigl(\phi\, L u - u\, L^* \phi\bigr)\, dx = \int_{\partial\Omega} J[u, \phi] \cdot n\, ds,$$

where $J[u, \phi]\cdot n$ is the outward bilinear boundary concomitant pairing
the Cauchy traces of $u$ with the adjoint traces of $\phi$. Choosing an
**adjoint-homogeneous** finite test basis $\{\phi_j\}_{j=1}^p$ satisfying
$L^* \phi_j = 0$ eliminates the linear volume integral of $u$, yielding the
exact **Global Relation**:

$$\int_{\partial\Omega} J[u, \phi_j] \cdot n\, ds + \int_\Omega \phi_j\, q[u; x]\, dx = 0, \qquad j = 1, \dots, p.$$

For conservative nonlinear fluxes $q[u] = \nabla \cdot F(u)$ (such as 1D KdV
with $F(u) = \tfrac{1}{2} u^2$), an additional integration by parts converts
$\int_\Omega \phi_j \nabla\cdot F(u)\,dx$ into
$\int_{\partial\Omega} \phi_j F(u)\cdot n\,ds - \int_\Omega (\nabla \phi_j)\cdot F(u)\,dx$,
so the Global Relation requires no spatial derivatives of $u$ in the volume
integral.

### Parameterized affine trace lifts

Every completed trial field has the affine decomposition

$$u_\theta(x) = L_0(d)(x) + \ell(x)^\top z + \beta(x)\, v_\theta(x),$$

represented by `phydrax.geometry.AbstractAffineTraceLift`:

- $L_0(d)(x)$ (`particular`) lifts the prescribed boundary/initial data $d$;
- $\ell(x) \in \mathbb{R}^m$ (`basis`) spans the $m$ **unknown encoded**
  boundary trace modes with coordinates $z \in \mathbb{R}^m$;
- $\beta(x)$ (`gate`) vanishes to order `gate_vanishing_order` on the encoded
  boundary patches so the unconstrained interior neural field $v_\theta(x)$
  never contaminates any encoded boundary trace.

Partitioning the Cauchy traces on each boundary patch via
`phydrax.equations.BoundaryPartition` into `prescribed`, `unknown_encoded`
($z \in \mathbb{R}^m$), and `unknown_auxiliary` ($z' \in \mathbb{R}^{m'}$)
discretizes the Global Relation offline into

$$B z + B' z' + \mathcal{M}(z, v_\theta; d) = b(d),$$

where $B \in \mathbb{R}^{p \times m}$ and $B' \in \mathbb{R}^{p \times m'}$ are
host-assembled in `float64` during preparation.

### Auxiliary annihilation via SVD

When unknown auxiliary traces are present ($m' > 0$, such as the unknown
Dirichlet-arc flux $\partial_n u$ in a mixed BVP, $\partial_n \Delta u$ in a
biharmonic problem, or $u_{xx}(\pm 1, t)$ in 1D KdV), `prepare_global_relation`
computes an orthonormal left-nullspace annihilator $T \in \mathbb{R}^{n \times p}$
from the thin SVD of $B'$:

$$T B' = 0, \qquad T T^\top = I_n, \qquad n = p - \operatorname{rank}(B').$$

Multiplying on the left by $T$ eliminates $z'$ identically and produces the
reduced operator

$$K = T B \in \mathbb{R}^{n \times m}, \qquad K^\star = K + T J_{\text{end}} + \frac{1 - \theta}{\Delta t}\, T J_{\text{mass}},$$

where $J_{\text{end}}$ appears for space–time horizons and
$\frac{1 - \theta}{\Delta t} J_{\text{mass}}$ appears for implicit stage
stepping with $\theta < 1$. When $m' = 0$, the preparation takes the
$T = I_p$ identity fast path.

The reduced residual is

$$R(z; v_\theta, d) = K^\star z + M_{\text{red}}(z; v_\theta, d) - b_{\text{eff}}(d) \in \mathbb{R}^n,$$

where $M_{\text{red}} = T \mathcal{M}$ and $b_{\text{eff}} = T b(d)$ (minus the
terminal gate term when space–time horizons are active).

### Completion rules

`CompletionRule` selects one of three canonical optimality conditions
$C(z^\star; \theta) = 0$ determining $z^\star \in \mathbb{R}^m$:

| Rule | Dimensions | Defining equation $C(z; \theta) = 0$ | Solver & defining Jacobian $J_{C^\star}$ |
| --- | --- | --- | --- |
| `"root"` | $n = m$ | $R(z; \theta) = 0$ | Damped Newton with Armijo line search; LU-factored $J_{C^\star} = \partial_z R$ |
| `"least-squares"` | $n \ge m$ | $J_R(z)^\top R(z; \theta) = 0$ (minimizing $\tfrac{1}{2}\|R\|_2^2$) | Damped Gauss–Newton + exact second-order Hessian polish; $J_{C^\star} = \nabla_z^2(\tfrac{1}{2}\|R\|_2^2)$ verified strictly PD via `HermitianSpectrum` and Cholesky-factored |
| `"projected"` | $n \ge m$, $\operatorname{rank}(K^\star) = m$ | $z - (K^\star)^+\bigl(b_{\text{eff}} - M_{\text{red}}(z; \theta)\bigr) = 0$ | Pseudoinverse fixed-point / damped Newton with contraction-rate diagnostic $q = \|(K^\star)^+ \partial_z M_{\text{red}}\|_2$; LU-factored $J_{C^\star}$ |

When `is_linear=True` (and `linear_fast_path="auto"` or `"always"` in
`GlobalRelationSolverConfig`), `solve_global_relation` bypasses nonlinear
iterations completely (`iterations == 0`) and solves directly in one step.
When `num_unknowns == 0`, completion reduces to an exact zero-DOF residual check.

### Exact factored-$J_{C^\star}$ implicit differentiation

Differentiating through `solve_global_relation` never unrolls Newton
iterations. Instead, `solve_global_relation` binds the converged root $z^\star$
with `custom_root` using the single $m \times m$ factorization of the defining
Jacobian $J_{C^\star} = \partial_z C(z^\star; \theta)$:

- **LU factorization** for `"root"` and `"projected"`;
- **Cholesky factorization** (after `HermitianSpectrum` positive-definiteness
  certification) for `"least-squares"`.

First-order JVPs/VJPs solve $J_{C^\star}\, \dot{z}^\star = -(\partial_\theta C)\dot{\theta}$
and $J_{C^\star}^\top \lambda = \bar{z}^\star$, and exact second-order
derivatives (Hessians and HVPs) compose automatically through JAX AD. If
$J_{C^\star}$ is singular, non-finite, or fails the positive-definiteness
check (when `require_pd_for_least_squares=True`), the realization fails closed,
masks non-certified outputs, and records the diagnostic in `GlobalRelationEvidence`.

---

## Stationary elliptic PINNs

### Built-in identities, test bases, and affine lifts

| Domain / PDE family | Green identity (`phydrax.equations`) | Adjoint test basis (`phydrax.equations.trefftz`) | Affine trace lift (`phydrax.geometry`) |
| --- | --- | --- | --- |
| 1D order-$r$ & conservative flux | `OrderR1DGreenIdentity` | `DispersionExponentialTestBasis` | `EndpointHermiteLift` |
| 2D disk Laplace / modified Helmholtz | `EllipticGreenIdentity(2, shift=...)` | `ModifiedHelmholtzRadialBasis`, `HarmonicPolynomialBasis` | `HarmonicDiskLift`, `CauchyTraceLift` |
| 2D box / rectangle oscillatory Poisson | `EllipticGreenIdentity(2, shift=0.0)` | `SeparatedHarmonicTestBasis` | `TransfiniteCoonsLift` |
| 2D convex polygon | `EllipticGreenIdentity(2, shift=...)` | `PolygonExponentialTestBasis` | `TraceExtensionLiftAdapter`, custom `AbstractAffineTraceLift` |
| 3D ball Laplace / modified Helmholtz | `EllipticGreenIdentity(3, shift=...)` | `ModifiedHelmholtzRadialBasis`, `HarmonicPolynomialBasis` | `HarmonicBallLift`, `CauchyTraceLift` |
| 2D/3D biharmonic $\Delta^2 u + \sigma u + q = 0$ | `BiharmonicGreenIdentity` | `PolyharmonicAlmansiBasis` | `CauchyTraceLift` (`gate_vanishing_order == 2`) |
| Anisotropic $-\nabla\cdot(A\nabla u) + \sigma u + q = 0$ | `EllipticGreenIdentity(d, diffusion=A, shift=...)` | Custom / pulled-back Trefftz basis | Any `AbstractAffineTraceLift` |
| Arbitrary non-convex / multi-connected / 3D mesh | Calderón BEM bridge (`prepare_calderon_global_relation`) | Native Galerkin BEM boundary spaces | Custom gate-vanishing lift (`verify_gate=True`, default) or `HarmonicDiskLift` / `HarmonicBallLift` / `TraceExtensionLiftAdapter` (`verify_gate=False` only when $v \equiv 0$) |

### 2D disk pure Neumann and partial-arc mixed BCs

For a pure-Neumann nonlinear elliptic PDE $-\Delta u + \sigma u + q(u, x) = 0$
on the unit disk, prescribe `dn_u` and encode the unknown Dirichlet trace `u`
with `HarmonicDiskLift` (`gate_order=1`):

```python
import math
import jax.numpy as jnp
from phydrax.enforcement import (
    BoundaryPatchQuadrature,
    GlobalRelationCompletion,
    GlobalRelationPlan,
    GlobalRelationSolverConfig,
    VolumeQuadrature,
    prepare_global_relation,
)
from phydrax.equations import BoundaryPartition, EllipticGreenIdentity, TraceComponent
from phydrax.equations.trefftz import ModifiedHelmholtzRadialBasis
from phydrax.geometry import HarmonicDiskLift

kappa = math.sqrt(0.5)
lift = HarmonicDiskLift(center=(0.0, 0.0), radius=1.0, max_mode=2, gate_order=1)
identity = EllipticGreenIdentity(2, shift=0.5)
partition = BoundaryPartition(
    prescribed={"boundary": (TraceComponent("neumann", 1, "dn_u"),)},
    unknown_encoded={"boundary": (TraceComponent("dirichlet", 0, "u"),)},
    patch_order=("boundary",),
)
basis = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, kappa, max_order=2)

prepared = prepare_global_relation(
    GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=basis,
        lift=lift,
        volume_quadrature=vol_quad,
        boundary_quadrature={"boundary": bnd_quad},
        rule="root",
        is_linear=False,
    )
)
```

Two modeling details are worth keeping in mind:

- **Shifted vs. unshifted pure Neumann:** With $\sigma = \kappa^2 > 0$, the
  linear operator is coercive (`prepared.linear_kernel_dim == 0`). With
  $\sigma = 0$ (pure Neumann Laplacian), $K$ has an exact 1D constant kernel
  (`prepared.linear_kernel_dim == 1`); a strictly monotone nonlinear reaction
  (such as $u + u^3$) uniquely fixes the constant mode inside the nonlinear
  Global Relation solver.
- **Partial-arc mixed BCs:** When Dirichlet data $u$ is prescribed on one arc
  $\Gamma_D$ and Neumann data $\partial_n u$ on $\Gamma_N$, declare
  `unknown_auxiliary={"dirichlet_arc": (TraceComponent("neumann", 1, "dn_u"),)}`
  and attach a Legendre polynomial basis `aux_bases={"dn_u": leg_d}` to the
  Dirichlet-arc `BoundaryPatchQuadrature`. Choose `test_basis` with
  $p \ge m + m_{\text{aux}}$ and `rule="projected"` or `"least-squares"`; the
  SVD annihilator $T$ eliminates the unknown Dirichlet-arc flux to machine
  precision ($\|T B'\|_F < 10^{-13}$).

Attach the prepared Global Relation to `FunctionalSolver` using
`GlobalRelationCompletion` and `build_global_relation_enforcement` (or
`EnforcementProgram.build` with `EnforcementSpec`):

```python
from phydrax.solver import FunctionalSolver, build_global_relation_enforcement

completion = GlobalRelationCompletion(
    prepared,
    source_field="u",
    nonlinear_term=q_nonlinear,
    boundary_data={"dn_u": dn_values},
    solver_config=GlobalRelationSolverConfig(residual_tolerance=1e-12),
)
cond, program = build_global_relation_enforcement(functions, completion)
solver = FunctionalSolver(functions=functions, terms=(pde_term,), enforcement=program)
```

No boundary penalty term is needed: `FunctionalSolver` optimizes only the
interior PDE residual, and `GlobalRelationCompletion` caches the accepted
warm-start $z^\star$ strictly at accepted-step boundaries so rejected line-search
or trust-region attempts roll back cleanly.

### 2D square oscillatory Poisson with `prepare_interpolatory_moments`

On a rectangle $[a, b] \times [c, d]$, `SeparatedHarmonicTestBasis` generates
overflow-safe boundary-peaked harmonic test modes up to high frequency
$\nu_{\max} \in \{32, 64, \dots\}$. Direct pointwise tensor Gauss quadrature
aliases catastrophically once $\nu_{\max}$ exceeds the collocation resolution.

`phydrax.integration.prepare_interpolatory_moments` solves this by replacing a
smooth interior integrand $q(x, y)$ with its tensor Lagrange interpolant on a
coarse grid ($N \times N$, e.g. $N = 20$) and precomputing exact 1D barycentric
moments in host `float64` over composite fine Gauss–Legendre subintervals:

```python
import numpy as np
import jax.numpy as jnp
from phydrax.equations.trefftz import SeparatedHarmonicTestBasis
from phydrax.geometry import TransfiniteCoonsLift
from phydrax.integration import (
    InterpolatoryAxisSpec,
    InterpolatoryMomentPlan,
    prepare_interpolatory_moments,
)

nu_max = 32
basis = SeparatedHarmonicTestBasis((0.0, 1.0), (0.0, 1.0), max_frequency=nu_max)

n_grid = 20
base_axis = InterpolatoryAxisSpec(
    0.0, 1.0, n_grid, node_rule="gauss-legendre", fine_quadrature_order=32
)
sub = base_axis.auto_fine_subintervals(float(nu_max))
axis_x = InterpolatoryAxisSpec(
    0.0, 1.0, n_grid, node_rule="gauss-legendre",
    fine_subintervals=sub, fine_quadrature_order=32,
)
axis_y = InterpolatoryAxisSpec(
    0.0, 1.0, n_grid, node_rule="gauss-legendre",
    fine_subintervals=sub, fine_quadrature_order=32,
)

factors = basis.separable_factors()
interp_moments = prepare_interpolatory_moments(
    InterpolatoryMomentPlan.from_separable_factors(
        (axis_x, axis_y),
        (
            lambda x: np.stack([np.asarray(fx(jnp.asarray(x))) for fx, _ in factors], axis=0),
            lambda y: np.stack([np.asarray(fy(jnp.asarray(y))) for _, fy in factors], axis=0),
        ),
        num_tests=basis.rank,
    )
)
```

Pass `interp_moments` directly as `volume_quadrature=interp_moments` into
`GlobalRelationPlan`. Online evaluation contracts axis-by-axis without ever
materializing the dense Kronecker weight matrix, achieving `< 1e-12` moment error
at $\nu = 64$ on a $20 \times 20$ grid. Pair this with `TransfiniteCoonsLift`
and verify rectangular edge data with `lift.audit_corner_compatibility(boundary_data)`
before preparation.

### 3D ball, biharmonic, and anisotropic elliptic problems

- **3D ball:** Combine `EllipticGreenIdentity(3, shift=kappa**2)`,
  `HarmonicBallLift(center=(0.0, 0.0, 0.0), radius=1.0, max_degree=L)` (giving
  $(L + 1)^2$ orthonormal solid-harmonic modes), and
  `ModifiedHelmholtzRadialBasis((0.0, 0.0, 0.0), 1.0, kappa, max_order=L)` (or
  `HarmonicPolynomialBasis(3, L)` when $\kappa = 0$).
- **Biharmonic ($\Delta^2 u + \sigma u + q[u] = 0$):** Use
  `BiharmonicGreenIdentity(2, shift=sigma)` (Cauchy traces `u`, `dn_u`, `lap_u`,
  `dn_lap_u`), `PolyharmonicAlmansiBasis(2, 2, max_mode)`, and
  `CauchyTraceLift(2, psi_fn, ...)` whose unit-jet factor $\psi|_{\partial\Omega}=0$,
  $\partial_n \psi|_{\partial\Omega}=1$ provides `gate_vanishing_order == 2` so
  both Dirichlet and Neumann traces are preserved cleanly while auxiliary
  `dn_lap_u` is annihilated by $T$.
- **Anisotropic diffusion ($-\nabla \cdot (A \nabla u) + \sigma u + q[u] = 0$):**
  Pass any constant symmetric positive-definite $d \times d$ matrix `diffusion=A`
  into `EllipticGreenIdentity(d, diffusion=A, shift=sigma)`. The constructor
  certifies symmetry and strict positive definiteness via
  `verify_dense_properties` and switches the flux Cauchy trace automatically to
  `TraceComponent("conormal", 1, "conormal_u")` ($n^\top A \nabla u$).

---

## Implicit stage stepping and space–time evolution

### Implicit time-stepping stages (`prepare_stage_global_relation`)

For an evolution equation $\partial_t u + L_x u + N[u] = F$ discretized by
Backward Euler, Crank–Nicolson, BDF2, or a DIRK method with effective stage
step $\Delta t$, each stage satisfies the shifted spatial problem

$$\left(L_x + \frac{\theta}{\Delta t}\right) u^\ell + \left[N[u^\ell] + \frac{1 - \theta}{\Delta t}\, u^\ell - F_\ell\right] = 0, \qquad \theta \in [0, 1].$$

`prepare_stage_global_relation` constructs this shifted spatial Global Relation
directly from a spatial identity and a shift-parameterized test-basis factory:

```python
from phydrax.enforcement import prepare_stage_global_relation
from phydrax.equations import OrderR1DGreenIdentity
from phydrax.equations.trefftz import DispersionExponentialTestBasis

spatial_id = OrderR1DGreenIdentity(
    (0.0, 0.0, 0.0, 1.0),
    conservative_flux=lambda u: 3.0 * u * u,
    flux_id="kdv_quadratic_flux",
)
prepared_stage = prepare_stage_global_relation(
    spatial_id,
    partition,
    lambda total_shift: DispersionExponentialTestBasis(
        (0.0, 1.0), (0.0, 0.0, 0.0, 1.0), shift=total_shift
    ),
    lift,
    vol_quad,
    bnd_quad,
    dt=0.25,
    theta_shift=1.0,
    rule="root",
    is_linear=False,
)
```

Setting `theta_shift=1.0` puts the full mass shift $1/\Delta t$ into the
adjoint test basis; setting `theta_shift=0.0` retains the unshifted test basis
and adds the exact mass matrix $\frac{1}{\Delta t} T J_{\text{mass}}$ to
$K^\star$ automatically.

### Space–time multi-window evolution

To evolve an initial-boundary-value problem continuously across space–time
windows $[t_0, t_1], [t_1, t_2], \dots$ with **zero soft initial-condition or
boundary-condition penalties**, compose:

1. **`EvolutionGreenIdentity`** wrapping a spatial identity over nested horizons
   $t_0 < \tau_1 < \dots < \tau_L = t_1$;
2. **`SpaceTimeIncrementalLift`** lifting any spatial lift into space–time:

   $$u(x, t) = u_0(x) + \Delta L_0(d)(x, t) + \sum_{j, p} \ell_j(x)\,\psi_p(t)\, z_{j,p} + \beta_x(x)\, s(t)\, v_\theta(x, t),$$

   where $s(t) = (t - t_0)/(t_1 - t_0)$ and $\psi_p(t) = s(t) P_{p-1}(2s - 1)$
   vanish identically at $t = t_0$, guaranteeing machine-precision initial and
   inter-window seam continuity;
3. **Space–time adjoint test bases:** `SpaceTimeHeatRadialBasis` for 2D/3D
   parabolic problems or `SpaceTimeDispersionBasis` for 1D dispersive/advective
   PDEs (heat, Burgers, KdV);
4. **Nested multi-horizon plans:** `build_spacetime_window_plan(..., num_nested_windows=L)`
   + `prepare_spacetime_global_relation(plan)`, which stacks the causal Global
   Relations over all $L$ nested sub-horizons $\tau_\ell$ to sharply reduce
   $\operatorname{cond}(K^\star)$;
5. **Causal multi-window driver:** `GlobalRelationWindowAdapter` +
   `FunctionalTimeWindowPlan` + `train_functional_time_windows`:

```python
from phydrax.sampling.collocation import CausalTimeSlabSchedule
from phydrax.solver import (
    FunctionalTimeWindowPlan,
    FunctionalTrainingPlan,
    GlobalRelationWindowAdapter,
    GlobalRelationWindowProblem,
    build_global_relation_enforcement,
    build_spacetime_window_plan,
    prepare_spacetime_global_relation,
    train_functional_time_windows,
)

schedule = CausalTimeSlabSchedule((0.0, 0.1, 0.2))
adapter = GlobalRelationWindowAdapter(
    field_name="u",
    initial_condition=u0_fn,
    window_builder=build_window,  # returns GlobalRelationWindowProblem
    seam_probe_coords=probe_x,
    transfer_parameters=True,
)
window_plan = FunctionalTimeWindowPlan(
    schedule,
    adapter,
    lambda _: phx.optim.SSBroyden(),
    steps=15,
    training=FunctionalTrainingPlan(),
)
result = train_functional_time_windows(None, window_plan)
```

At every window boundary $t_k$, `GlobalRelationWindowAdapter` extracts the
frozen completed terminal field (`stop_gradient`), injects it as `u0_fn` for
window $k + 1$, and records exact seam and Global Relation metrics in
`result.seam_metrics[k]`: `seam_max_error`, `seam_l2_error`,
`global_relation_residual`, `global_relation_stationarity`, and (for
`rule="projected"`) `global_relation_contraction_rate`.

---

## Neural operator completion (FONet)

`phydrax.nn.operator.BoundaryCompletedOperator` wraps any trainable neural
operator (`DeepONet`, `FNO`, or custom `AbstractOperatorModel`) so that every
forward pass—during training and inference on unseen boundary data—outputs a
completed field satisfying the Global Relation to solver tolerance:

$$u_\theta(x; d) = L_0(d)(x) + \ell(x)^\top z^\star(\theta, d) + \beta(x)\, v_\theta(x; d).$$

Key architectural guarantees:

- **Query modes:** `query_mode="point"` for continuous-query operators such as
  `DeepONet`, and `query_mode="grid"` for grid-native operators such as `FNO`
  (mapping grid sites to volume quadrature nodes directly, via
  `grid_quadrature_indices`, or via a linear interpolation matrix
  `grid_to_volume_weights`).
- **Boundary data extraction:** Bind `OperatorBatch.inputs` to `boundary_data`
  with `MappingBoundaryDataExtractor({"dn_u": "dn_u", ...})` or
  `CallableBoundaryDataExtractor(fn, required_inputs=(...), shared_keys=(...), identity="...")`
  (listing case-invariant entries in `shared_keys` so batched completion
  broadcasts them rather than slicing along the leading batch axis).
- **Fixed-field isolation:** `prepared_relation` and grid-mapping arrays are
  stored in `fixed_field()` inside an `ExplicitFreeze` holder, keeping them on
  device while strictly excluding them from the trainable `PARAMETER` lane.
- **Batched execution:** Choose `batch_execution="vmap"` (default) or
  `batch_execution="pooled"` (fixed-lane `pooled_small_root` with exact
  per-case IFT via `complete_global_relation_batch(..., batched_boundary_keys=...)`,
  where `batched_boundary_keys` explicitly distinguishes per-case batched
  `boundary_data` entries from shared entries).
- **Case-conditioned nonlinearities:** Pass a 3-argument `nonlinear_term(u, coords, boundary_data)`
  with `case_conditioned_nonlinear=True` when forcing or previous-step states
  vary per case.
- **Single-solve point context caching:** Inside
  `DifferentialPhysicsInformedOperatorTerm` or manual multi-query evaluation,
  `phydrax.nn.operator.adapters.prepare_operator_context(operator, batch)`
  (delegating to `prepare_point_context`) encodes the branch and solves the
  Global Relation once per batch, reusing the cached $z^\star$ across all
  interior collocation points and spatial derivatives (`grad`, `laplacian`).

### Supervised training, persistence, and rollouts (`fit_operator`)

```python
from phydrax.nn.operator import (
    BoundaryCompletedOperator,
    MappingBoundaryDataExtractor,
)
from phydrax.nn.operator.training import (
    fit_operator,
    load_trained_operator,
    save_operator_artifact,
)

extractor = MappingBoundaryDataExtractor({"dn_u": "dn_u", "forcing": "forcing"})
model = BoundaryCompletedOperator(
    deeponet,
    prepared,
    extractor,
    nonlinear_term=lambda u, coords, bd: 0.25 * u**3 - bd["forcing"],
    case_conditioned_nonlinear=True,
    query_mode="point",
)
fit_result = fit_operator(model, dataset, task=task, ...)
trained = fit_result.trained_operator  # TrainedOperator

# Inspect per-case GlobalRelationEvidence on unseen data
sol_batch = trained.execution_model.complete_batch(test_batch)

# Save & reload artifact cleanly
save_operator_artifact(artifact_dir, trained, portable=False, execution_model_factory_id="...")
restored = load_trained_operator(artifact_dir, execution_model_like=template)
```

For implicit time-stepping operators (e.g. `FNO` wrapped with
`prepare_stage_global_relation`), `TrainedOperator` composes directly with
`OperatorRolloutRoute` and `autoregressive_operator_rollout`, preserving exact
boundary traces and certified stage Global Relations at every rollout step.

### Physics-informed operator training (`DifferentialPhysicsInformedOperatorTerm`)

`BoundaryCompletedOperator` also trains directly inside `FunctionalSolver`
with `phx.terms.DifferentialPhysicsInformedOperatorTerm` and native
second-order least-squares optimizers (`GaussNewton` / `LevenbergMarquardt`):

```python
term = phx.terms.DifferentialPhysicsInformedOperatorTerm(
    "u",
    train_batch,
    domain,
    "x",
    lambda u: -phx.operators.laplacian(u, var="x") + u + 0.2 * (u * u * u),
    loss="l2",
    squared=True,
)
solver = phx.solver.FunctionalSolver(
    functions={"u": domain.Model("x")(model)},
    terms=(term,),
)
trained = solver.solve(
    num_iter=6,
    optim=phx.optim.LevenbergMarquardt(initial_damping=1e-2),
    jit=True,
)
```

`OperatorDatasetTerm`, `PhysicsInformedOperatorTerm`, and
`DifferentialPhysicsInformedOperatorTerm` support `squared=True` (default,
returning the squared norm for smooth and least-squares optimization) and
`squared=False` (unsquared norm) consistently across `"l2"`, `"h1"`, and
`"spectral"` operator losses.

---

## Arbitrary geometries via the Calderón BEM bridge

When $\Omega$ is non-convex, multiply-connected, or bounded by a 3D surface
triangulation where analytic Trefftz test bases do not cover the domain cleanly,
`phydrax.operators.integral.layer_potential` bridges Phydrax's native Galerkin
boundary element operators directly into `PreparedGlobalRelation`:

$$\left(\tfrac{1}{2} M + K\right) \gamma_0 u - V \gamma_1 u + W_{\text{newton}}\, q[u; d] = 0,$$

and optionally (in 3D, `include_adjoint_double_layer=True`) appends the
conforming hypersingular / adjoint double-layer row

$$W \gamma_0 u + \left(K' - \tfrac{1}{2} M^\top\right) \gamma_1 u + W_{\text{newton}}^{(1)}\, q[u; d] = 0.$$

Three geometry modes are supported through `CalderonGlobalRelationPlan`:

1. **`geometry_kind="polygon-2d"`:** Simple closed 2D polygons (including
   non-convex domains such as L-shapes) backed by `ClosedPolygonalCurve2D` and
   `ScalarLaplaceGalerkin2D` with exact straight-panel Newton potential
   assembly.
2. **`geometry_kind="multi-polygon-2d"`:** Multiply-connected 2D polygonal
   domains specified by a counter-clockwise `outer_vertices_2d` and one or more
   clockwise `hole_vertices_2d`. Orientation, strict containment, and component
   disjointness are certified by exact winding numbers before assembly, and
   lifts can include singular harmonic modes such as $\log r$ centered inside
   holes.
3. **`geometry_kind="surface-mesh-3d"`:** Watertight 3D triangular
   `MeshRegion` surfaces backed by `ClosedScalarCalderon3D`, supporting both
   Laplace (`ScalarKernelFamily3D.laplace()`) and modified Helmholtz
   (`ScalarKernelFamily3D.modified_helmholtz(kappa)`).

```python
from phydrax.operators.integral.layer_potential import (
    CalderonBoundaryPartition,
    CalderonGlobalRelationPlan,
    ClosedPolygonalCurve2D,
    audit_calderon_bridge,
    prepare_calderon_global_relation,
    prepare_scalar_laplace_galerkin_2d,
)

galerkin = prepare_scalar_laplace_galerkin_2d(
    ClosedPolygonalCurve2D(l_shape_verts, source_id="l-shape")
)
partition = CalderonBoundaryPartition(
    n_verts,
    n_panels,
    prescribed_dirichlet=pre_verts,
    unknown_encoded_dirichlet=enc_verts,
    prescribed_neumann=neu_panels,
    unknown_auxiliary_neumann=dir_panels,
)
plan = CalderonGlobalRelationPlan(
    geometry_kind="polygon-2d",
    galerkin_2d=galerkin,
    partition=partition,
    lift=lift,
    volume_coords=vol_coords,
    volume_weights=vol_weights,
    rule="least-squares",
    is_linear=False,
    verify_gate=True,  # default; set verify_gate=False only when v == 0
)
bridge_evidence = audit_calderon_bridge(plan, tolerance=1e-10)
prepared = prepare_calderon_global_relation(plan)  # standard PreparedGlobalRelation
```

By default `CalderonGlobalRelationPlan(..., verify_gate=True)` verifies that the
lift gate $\beta$ vanishes (and $\partial_n \beta = 0$ whenever Neumann traces
are prescribed or encoded) on all boundary patches so an unconstrained interior
field $v_\theta$ never contaminates the Calderón boundary traces. Set
`verify_gate=False` **only** for pure-lift / Trefftz-like workflows with
$v \equiv 0$ (e.g., when reusing a circular `HarmonicDiskLift` on a polygonal
boundary without an interior neural bubble).

Because `prepare_calderon_global_relation` returns a standard
`PreparedGlobalRelation`, the resulting operator composes seamlessly with
`GlobalRelationCompletion`, `complete_global_relation_batch`,
`BoundaryCompletedOperator`, and jet-factored second-order training.

---

## Second-order training and Fokas–Schwarz coupling

### Coupled ELM → Jet-Factored Gauss–Newton → Quasi-Newton polish

For a collocation residual $r(\theta) = R(z^\star(\theta), \theta) \in \mathbb{R}^{N_c}$
coupled to $m$ Global Relation unknowns $z^\star(\theta) \in \mathbb{R}^m$, the
exact residual Jacobian decomposes into a direct term plus a rank-$\le m$
implicit correction:

$$J = \frac{dr}{d\theta} = J_{\text{dir}} + \frac{\partial R}{\partial z}\, D_\theta z^\star, \qquad D_\theta z^\star = -(J_{C^\star})^{-1}\, \frac{\partial C}{\partial \theta}.$$

`JetFactoredLinearizationPolicy` exploits this structure by computing $z^\star$
and factoring $J_{C^\star}$ once, evaluating $D_\theta z^\star$ in
$\min(m, P)$ sweeps plus one multi-RHS solve, and evaluating $\partial R/\partial z$
in $m$ forward sweeps. Both `storage="dense"` (materialized Jacobian) and
`storage="factored"` (matrix-free pushforward/pullback without forming an
$N_c \times P$ matrix) agree with exact `jacrev` to machine precision.

The recommended high-accuracy training workflow for stationary elliptic PINNs
has three stages:

1. **Stage 1 — Coupled ELM warm-start:** Freeze hidden layers with
   `ParameterSubspace.from_leaf_paths` and optimize only the linear output
   layer using `GaussNewton` with truncated SVD (`DenseSVD` + `RankPolicy`) and
   `JetFactoredLinearizationPolicy(storage="dense")`.
2. **Stage 2 — Full-parameter jet-factored second-order solve:** Unfreeze all
   weights and run any supported least-squares optimizer (`GaussNewton`,
   `LevenbergMarquardt`, `BoundedGaussNewton`, or `BoundedLevenbergMarquardt`)
   with `residual_linearization_policy=JetFactoredLinearizationPolicy(...)`.
3. **Stage 3 — Quasi-Newton polish:** Refine to tight tolerance with
   `phx.optim.SSBroyden()` or `phx.optim.BFGS()`.

```python
from phydrax.linalg import DenseSVD, LinearSolvePolicy, RankPolicy
from phydrax.nn.parameters import ParameterSubspace
from phydrax.optim import BFGS, GaussNewton, SSBroyden
from phydrax.solver import FunctionalTrainingPlan, JetFactoredLinearizationPolicy

dense_policy = JetFactoredLinearizationPolicy(storage="dense", sweep_mode="auto")

# Stage 1: Coupled ELM on output layer
elm_subspace = ParameterSubspace.from_leaf_paths(solver.functions, output_paths)
gn_elm = GaussNewton(
    linear_policy=LinearSolvePolicy(
        DenseSVD(), rank=RankPolicy(relative_cutoff=1e-4, require_full_rank=False)
    )
)
stage1 = solver.solve(
    num_iter=5,
    optim=gn_elm,
    parameter_subspace=elm_subspace,
    residual_linearization_policy=dense_policy,
    jit=True,
    keep_best=True,
)

# Stage 2: Full-parameter Jet-Factored Gauss-Newton
stage2 = stage1.solve(
    num_iter=6,
    optim=GaussNewton(),
    residual_linearization_policy=dense_policy,
    training=FunctionalTrainingPlan(),
    jit=True,
    keep_best=True,
)

# Stage 3: Quasi-Newton polish (SSBroyden or BFGS)
stage3 = stage2.solve(
    num_iter=50,
    optim=SSBroyden(),  # or BFGS()
    training=FunctionalTrainingPlan(),
    jit=True,
    keep_best=True,
)
```

For standalone least-squares workflows outside `FunctionalSolver`, call
`build_jet_factored_residual_linearization` directly or pass
`functional_jet_factored_linearization_builder` to custom update rules.

### Fokas–Schwarz subdomain coupling

`phydrax.solver.functional_decomposition` extends Global Relation completion to
non-overlapping domain decomposition without interface penalty tuning. Each
`FokasSchwarzSubdomain` owns a local `PreparedGlobalRelation` whose interface
patches receive Dirichlet, Neumann, or Robin traces from neighboring subdomains
through `L_0(d)`, while its local Global Relation completes the complementary
interface trace exactly:

```python
from phydrax.linalg import DenseQR, LinearSolvePolicy
from phydrax.optim import LevenbergMarquardt
from phydrax.solver import JetFactoredLinearizationPolicy
from phydrax.solver.functional_decomposition import (
    FokasSchwarzInterface,
    FokasSchwarzSubdomain,
    GlobalRelationSchwarzAdapter,
    solve_fokas_schwarz,
)

iface = FokasSchwarzInterface(
    interface_id="x_half",
    left_index=0,
    right_index=1,
    left_coords=[[0.5]],
    left_normals=[[1.0]],
    left_transmission="dirichlet",
    right_transmission="neumann",
    left_data_keys=("right_0",),
    right_data_keys=("left_1",),
    right_data_adapter=lambda dn: -dn[0],  # outward normal sign conversion
)
adapter = GlobalRelationSchwarzAdapter((sub0, sub1), (iface,))
result = solve_fokas_schwarz(
    adapter,
    max_cycles=12,
    relaxation=0.5,
    optimizer_factory=lambda: LevenbergMarquardt(
        linear_policy=LinearSolvePolicy(DenseQR()), initial_damping=1e-4
    ),
    steps_per_cycle=25,
    tolerance=1e-8,
    sweep="gauss-seidel",  # or "jacobi"
    residual_linearization_policy=JetFactoredLinearizationPolicy(storage="dense"),
)
```

`FokasSchwarzResult` reports `converged`, `status`, `cycles_completed`,
`max_value_jump`, `max_flux_jump`, per-cycle `FokasSchwarzCycleRecord` history,
and the realized `completed_fields`.

---

## Diagnostics, audits, and troubleshooting

Phydrax exposes typed, inspectable evidence at every lifecycle stage: offline
preparation, exact-solution auditing, online completion, and second-order
linearization.

### Evidence containers and key fields

| Container | Owner / producer | Key diagnostic fields |
| --- | --- | --- |
| `PreparedGlobalRelation` | `prepare_global_relation`, `prepare_stage_global_relation`, `prepare_spacetime_global_relation`, `prepare_calderon_global_relation` | `num_tests`, `num_unknowns`, `num_aux`, `num_reduced`, `rank_B_prime`, `sigma_min_B_prime`, `rank_K`, `sigma_min_K`, `cond_K`, `rank_K_star`, `sigma_min_K_star`, `cond_K_star`, `linear_kernel_dim` |
| `GlobalRelationEvidence` | `solve_global_relation`, `complete_global_relation_batch`, `GlobalRelationCompletion.realize`, `BoundaryCompletedOperator.complete_batch` | `residual_norm`, `stationarity_norm`, `condition_number`, `min_hessian_eigenvalue`, `contraction_rate`, `pd_certified`, `converged`, `finite`, `iterations`, `status` (`RealizationStatus`), `sensitivity_status` (`SensitivityStatus`), `sensitivity_status_code` |
| `GlobalRelationAuditReport` | `PreparedGlobalRelation.audit_exact_solution(...)` | `certified`, `residual_norm`, `relative_residual`, `linear_term_norm`, `nonlinear_moment_norm`, `z_error`, `tolerance`, `solution` |
| `CornerCompatibilityReport` | `TransfiniteCoonsLift.audit_corner_compatibility(...)` | `sw_jump`, `se_jump`, `nw_jump`, `ne_jump`, `corner_jump_defect`, `compatible`, `tolerance` |
| `InterpolatoryAliasingAudit` | `PreparedInterpolatoryMoments.audit` | `interpolation_grid_shape`, `fine_points_per_axis`, `polynomial_exactness_degrees`, `max_lebesgue_estimate`, `max_factor_variation`, `fine_convergence_defect` |
| `CalderonBridgeEvidence` | `audit_calderon_bridge(plan)` | `constant_harmonic_defect`, `linear_harmonic_defect`, `identity_certified`, `gate_defect`, `gate_certified`, `boundary_dofs`, `dirichlet_dofs`, `neumann_dofs`, `panel_count`, `equation_count`, `geometry_kind`, `kernel_family` |
| `JetFactoredLinearizationEvidence` | `build_jet_factored_residual_linearization(...)` | `num_residuals`, `num_parameters`, `num_unknowns`, `storage`, `rank_update_bound`, `defining_condition_number`, `certified` |

### Interpreting failures and conditioning

- **Offline preparation failure (`num_reduced < num_unknowns`):** After
  annihilating `rank_B_prime` auxiliary modes, fewer than $m$ test equations
  remain. Increase the test-basis rank $p$ or reduce the auxiliary basis count
  $m'$.
- **Large `cond_K` or `cond_K_star`:** For stationary problems, verify that the
  test basis aligns with the unknown boundary patches and that `max_mode` is
  matched to boundary quadrature resolution. For space–time windows, increase
  `num_nested_windows` ($L = 2$ or $3$) or shorten the window duration
  $t_1 - t_0$.
- **`linear_kernel_dim > 0`:** Expected for unshifted pure Neumann Laplace
  ($\sigma = 0$, 1D constant kernel). For a purely linear problem (`is_linear=True`),
  shift the operator or pin one boundary gauge mode; for nonlinear problems,
  verify that the reaction term fixes the kernel mode so `evidence.condition_number`
  remains bounded at the converged root.
- **`pd_certified == False` under `rule="least-squares"`:** The full Hessian
  $\nabla_z^2(\tfrac{1}{2}\|R\|_2^2)$ at the stationary point has
  `min_hessian_eigenvalue <= pd_tolerance` (a saddle or indefinite stationary
  point). With `require_pd_for_least_squares=True` (the default), completion
  fails closed so IFT does not differentiate through a non-minimizing branch.
  Check residual scaling, improve the initial guess, or increase test equations.
- **`contraction_rate >= 1.0` under `rule="projected"`:** The nonlinear volume
  moment dominates $K^\star$ (common on overly long space–time windows). Reduce
  the window length $t_1 - t_0$ or increase `num_nested_windows`.
- **`CornerCompatibilityReport.compatible == False`:** Adjacent rectangular
  Dirichlet edge specifications disagree at one or more corners (`sw_jump`,
  `se_jump`, `nw_jump`, `ne_jump`). Reconcile edge data before solving.
- **`InterpolatoryAliasingAudit.fine_convergence_defect` not near machine
  precision:** Increase `fine_subintervals` (via `axis.auto_fine_subintervals(max_freq)`)
  or `fine_quadrature_order`.
- **`CalderonBridgeEvidence.identity_certified == False`:** Refine boundary
  panels or increase `ScalarLaplaceGalerkinPolicy2D` /
  `LaplaceSingleLayerDP0GalerkinPolicy3D` quadrature orders before running
  nonlinear solves.
- **`CalderonBridgeEvidence.gate_certified == False` (large `gate_defect`):**
  The lift gate $\beta$ (or its outward normal derivative $\partial_n \beta$ on
  Neumann patches) does not vanish on the polygonal/surface boundary. Supply a
  geometry-conforming gate (for example squaring a boundary-vanishing polynomial
  so both $\beta = 0$ and $\partial_n \beta = 0$, with
  `gate_vanishing_order >= 2`), or explicitly opt into `verify_gate=False` only
  when $v \equiv 0$.

---

## Executable examples

Three self-contained scripts in `examples/` demonstrate end-to-end workflows:

- `examples/global_relation_elliptic_pinn.py` — 2D unit-disk pure-Neumann
  nonlinear Poisson ($-\Delta u + 0.5 u + 0.25 u^3 = F$) with offline audit,
  Stage 1 coupled ELM (`ParameterSubspace` + `GaussNewton`), and Stage 2
  `SSBroyden` polish.
- `examples/global_relation_fonet.py` — 2D unit-disk pure-Neumann nonlinear
  FONet (`BoundaryCompletedOperator` wrapping `DeepONet`) trained with
  `fit_operator` and certified on unseen boundary data.
- `examples/global_relation_spacetime_kdv.py` — 1D KdV 1-soliton
  ($\partial_t u + \partial_x^3 u + u\partial_x u = 0$, conservative flux IBP
  $F(u) = \tfrac{1}{2} u^2$) across two causal windows with
  `GlobalRelationWindowAdapter` and `train_functional_time_windows`.
