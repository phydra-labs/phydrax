# Finite elements

Phydrax finite elements compile immutable meshes, reference elements, field spaces,
and weak terms into native linear, nonlinear, and differential-algebraic problems.
The discretization never owns a Newton method or time integrator.

## Finite-strain material adapter

`phydrax.applications.solid_mechanics.FiniteStrainConstitutiveModel(material,
reference_density, model_id=None)` adapts an implicit-capable three-dimensional
MPM material to the existing finite-element `AbstractConstitutiveModel` contract.
Kinematics are the `3 x 3` deformation gradient; response is first Piola stress,
state is the material's committed MPM history, and the algorithmic tangent comes
from `evaluate_linearized`. MPM material slot IDs are unchanged.

J2 and Drucker–Prager carry seven history entries: the packed plastic metric
`(11, 22, 33, 23, 13, 12)` plus equivalent plastic strain. Initialize through the
material, never a zero history buffer. For initial stress at `F = I`, use the
material's `initialize_state_from_stress`; its `PrestressedMaterialState` exposes
the initialized `state`, `admissible`, and `yield_value`.

The adapter preserves material failure and tangent-validity evidence, and uses
the existing `MaterialTransaction` candidate/commit lifecycle. Rejected updates
must not replace committed history. The same material update is used in FEM
and MPM; a nonassociated law does not imply a symmetric tangent or an
incremental-potential formulation.


## Computational mesh

`CellMesh` is the shared computational realization used by finite elements and
unstructured finite volume. `CellBlock` retains ordered local vertices and a cell
kind; `CellComplexTopology` remains the incidence authority. Connectivity and
entity identities are static, while coordinate arrays are numeric geometry.

`CellMesh.from_simplices(..., dimension=...)` admits intervals and canonical
full-dimensional n-D affine simplices with explicit dimension.
`ReferenceCellTopology` uses `simplex:N`/`tensor:N` identities and a generic
nominal facet descriptor. Generic tensor meshes remain dimension1–3; standalone
tensor form bases may be n-D. Polygonal meshes order triangle blocks before
quadrilateral blocks so global cell/facet routes remain canonical.
Field resolution accepts named and dimension-qualified reference cells when the
reference topology owner identifies the same canonical family. It preserves
the declared element and mesh-block identities.

Arbitrary straight-sided polygons have two separate substrates. The
[explicit polygon H1 method](guides_explicit_polygon_h1.md) constructs a
degree-one interior basis by discrete-harmonic fan condensation. The
[virtual-element substrate](guides_virtual_elements.md) retains functional
degrees of freedom, polynomial projections, and projector-kernel stabilization.
Neither path fabricates a reference-polygon polynomial element.

Affine simplex reconstruction uses exact membership and exterior-distance queries,
not a fabricated bounding box or an integration-measure claim. Quadrilateral and
planar-face hexahedral queries use their exact native regions; a warped hexahedron
requires an explicit curved-geometry witness.


## Reference elements and fields

`lagrange_element(cell_kind, degree)` constructs nodal interval, triangle,
quadrilateral, tetrahedron, hexahedron, and prism elements. Arbitrary-order
conforming entity numbering is executable for polygonal and hexahedral H1
fields; canonical P1/P2 prism and mixed prism-tetrahedron H1 fields share
entity-based trace numbering. Discontinuous fields remain cell-local.
`FiniteElementSpec.value_spec` declares canonical form
degree, twist and proxy; conformity/mapping are derived, with continuity declared
separately. `form_element` supplies trimmed/full simplex, tensor-trimmed and
`prism-trimmed` families. Prism forms are the triangle-times-interval trimmed
complex; their exact entity trace matrices convert product moments into canonical
simplex or tensor entity moments. Physical flux/density requires explicit twist,
and ambiguous degree1 2-D maps require circulation or flux explicitly.

`FiniteElementFieldSpec` supports replicated component shapes and multiple named
fields. One `CompiledFiniteElementProblem` owns the ordered product space and
scatters every coupled term directly to its output residual block.

`phydrax.discretization.CellGeometrySpec` assigns an independent coordinate element and
geometry DOF map to every block. This permits curved P2 geometry with a lower-
or higher-order field element.

`FiniteElementDeRhamComplex` provides exact sparse degree maps, metric-only Gram
Hodges, reconstruction/traces and commuting `ComplexMap` transfers. Full-family
complex order is its top polynomial order, so degree k uses P_(order+n−k)Λk;
trimmed/tensor-trimmed complexes keep the same order in each degree. Material
weights are separate coordinate forms, not part of an SPD metric Hodge.
`hodge_solve` accepts a native `LinearSolvePolicy`, never a string selector.
`hodge_admission` separately accepts a native `SparseFactorizationPolicy` for
the SPD proof. Use complete `"cholesky"` with a declared ordering, symbolic-work
limit, and factor limits. Its `max_factor_bytes` also bounds the complete
numeric admission working set, including multifrontal workspace—not just the
stored factor. Incomplete factors, dropping, diagonal shifts, and pivot
replacement cannot certify the original metric and are refused.

`hodge_resources` controls bounded assembly and the default Riesz solves; it no
longer implicitly sets the SPD admission budget. A custom `hodge_solve` and
`hodge_resources` remain mutually exclusive, but either can be combined with
`hodge_admission`. The lower-level `SparseHodge` accepts the same policy as
`admission_policy`, replacing the former byte-only `admission_bytes` argument.
The complete admission policy participates in Hodge layout and native planning
identity and is preserved by restriction and numeric refresh. The geometric FE
realization identity remains independent of resource declarations. Cycle archives
bind their exact declaration and reject a cold reader with a different policy.

```python
admission = phx.linalg.SparseFactorizationPolicy(
    "cholesky",
    ordering="nested-dissection",
    max_factor_nnz=1 << 27,
    max_factor_bytes=2 << 30,
    max_symbolic_work=1 << 33,
)
complex_ = phx.discretization.FiniteElementDeRhamComplex(
    mesh, family="trimmed", order=2, hodge_admission=admission
)
```

These are finite declarations, not predictions that a problem fits. Native
symbolic and numeric-working-set refusal evidence remains authoritative.

Hiptmair–Xu uses native vector/potential corrections; high-order preparation
composes the low-order auxiliary plan instead of another private solver.


## Geometry

Physical points, metric determinants, normals, physical gradients, and Piola-
mapped compatible bases are computed in pure JAX. `prepare_runtime` creates a
fixed-topology numeric realization:

```text
runtime = discretization.prepare_runtime(new_coordinates, numeric_version="moved")
context = phx.equations.FiniteElementExecutionContext(runtime)
residual = compiled.residual(state, context)
```

Coordinates flow through residuals, sparse refresh, functionals, DAE mass
operators, and shape derivatives. Connectivity changes require a new plan.

`CoordinateMeasurePlan` binds Cartesian, cylindrical-radial, axisymmetric-RZ,
or spherical-radial integration to an explicit radial coordinate component and
reference/current frame. `FiniteElementPlan(..., coordinate_measure=...)`
applies the rotational factor once to physical quadrature weights; determinant
and Nanson transformations must not multiply it again. Dynamic invalid radial
geometry carries numerical refusal rather than host synchronization.

Axis displacement is constrained with `axis_dof_mask`. Consistent P1 capacity
has positive row sums at the axis; a nodal rule that would create a zero axis
capacity is refused. This P1 statement is not an arbitrary high-order
mass-lumping guarantee.


## Domains, coefficients, and weak forms

`EntitySelection` composes union, intersection, difference, and complement over
one exact entity set. A selected cell, exterior-facet, or interior-facet
`IntegrationDomain` owns resolved owner/neighbor and local-facet routes. Terms
bind existing `phydrax.integration` reference rules by cell block.

`FiniteElementForm` supports diffusion, mass, source, boundary load, general
cell residual/energy/bilinear actions, exterior and interior numerical fluxes,
SIPG facet actions, and prepared global operator actions. The compiled
`WorksetProgram` is the authoritative residual execution schedule.

Coefficients may be physical point functions or arrays explicitly bound to
cell entities, facet entities and sides, quadrature rules, or field DOFs.
Non-point coefficients retain exact support, entity-set, field-space, rule,
side, shape, and axis-layout identities; array rank is not used as scientific
metadata. A staged point coefficient receives the execution context:

```python
import phydrax as phx

forcing = phx.equations.coefficient(
    lambda points, context: context.user_args["amplitude"] * points[..., 0],
    coefficient_id="x-forcing",
)
```

The assembled weak residual belongs to `DualSpace(test_space)`. This preserves
the distinction between a test functional, a primal field vector, the field
Riesz map, and the physical mass operator.

`finite_element_form_from_functional` and
`compile_finite_element_functional` bind `phydrax.variational.Functional`
terms to the same worksets used for scalar value, dual first variation, and
matrix-free Hessian actions. Cell terms support value and gradient jets;
two-dimensional polygonal exterior terms support value jets and outward normals.

Prepared-local implementations, including IGA, consume the same portable term
through their interpolation, gradient, geometry, and transpose actions.
`CellEnergyAction` and `FiniteElementFunctional` remain lower-level adapters for
representation-specific callbacks.
Cell-local scalar functional evaluation also admits identity-mapped,
untwisted discontinuous nodal fields, using their cell-local coefficient
routes. This volume evaluation does not by itself supply DG facet coupling.

## Essential constraints

`dirichlet_constraint` constructs the affine map

```text
u = P z + g
```

with explicit full and reduced spaces. Raw weak residuals use the algebraic
dual pullback. Pairing adjoints and physical mass projections are separate
operators and coincide with a raw transpose only under the corresponding
identity pairings. Every connected mesh component must be anchored. Natural
boundary data remains a weak-form term.

## Solvers and execution

A compiled affine form provides `linear_system()` and explicit nullspace policy.
General residuals expose `as_nonlinear_problem()`, matrix-free linearization,
lagged/Picard operator factories, and a scalable adjoint solve.

Outside an enclosing trace, `residual`, `full_residual`, `right_hand_side` and
the linearization actions (`linearization_operator`,
`block_linearization_operator` and their transposes) each run as one compiled
program owned by the compiled problem. The program is traced on the first call,
reused for later states, lifts and runtimes of the same shapes, and released
with the problem. Op-by-op execution would keep every unfused quadrature
intermediate resident and compile a new executable per call for each
control-flow primitive. Inside `jit`, `grad` or `vmap` the methods run inline.

Hexahedral facet quadrature permutations and hybrid reference-family data are
prepared on the host before these programs are traced. Hexahedral, prism and
pyramid worksets do not switch the entire problem to eager execution.
Exact restricted/composed coordinate charts are tabulated per distinct chart
before cell/facet execution; runtime coordinate values remain differentiable.
Per-cell Jacobian evaluation and inversion use the same scanned geometry
arithmetic as shared charts.

`linear_system(storage="sparse")` hands exact sparse coordinates to
`phydrax.linalg` instead of a matrix-free action. Strong Dirichlet constraints
are eliminated exactly: `ConstraintMap.reduce_sparse_operator` keeps the
free-by-free block `P^T A P` sparse, and the constrained columns enter the
right-hand side through the lift. Solve it with a sparse direct method, the
native complete factor (`SparseFactorizationPreconditionerBuilder` under `PCG`
for declared SPD forms, `GMRES` with an LU factor otherwise), or preconditioned
Krylov such as `IncompleteCholeskyPreconditionerBuilder`. `linalg.prepare`
factors once; `right_hand_side(context)` assembles the right-hand side for
another lift (`FiniteElementExecutionContext(runtime, lift=...)`) and
`solve_many` reuses the factor for all of them. Solve status, residuals, and
iterations are in the result diagnostics; factor status and minimum pivot are
on the prepared preconditioner; `estimate_condition_number(system.operator)`
gives conditioning bounds. Forms without structurally sparse actions,
matrix-free realization, and constraints without a structurally sparse
prolongation refuse this route.

Structural sparse actions are constant scalar `DiffusionAction` and
`MassAction`, `TensorDiffusionAction`, and `linear_elasticity_form`. The
elasticity residual kernel defines the isotropic stress once; the structural
lowering assembles its stiffness tensor (the stress of unit displacement
gradients) as coupled `(cells, d·n, d·n)` vector blocks in node-major
`(node, component)` order (`FiniteElementDiscretization.assemble_cell_operator(
..., coupled_components=True)`), so the sparse operator is the residual's exact
Jacobian. A clamped elastic problem is self-adjoint but declares only
semidefiniteness, so factor its eliminated block directly with
`factorize_sparse(system.operator, SparseFactorizationPolicy("cholesky", ...))`;
a successful factor with no rejected pivots is the SPD evidence.

Independent cell contractions and local orientation transforms are evaluated in
bounded deterministic blocks. This bounds temporary assembly tensors without
changing cell ordering or sparse duplicate-accumulation ordering.
Default sparse assembly limits follow 32-bit index and host-address
representability, rather than a fixed one-million-nonzero quota. Explicit
caller-selected `SparseAssemblyPolicy` limits still apply; index and allocation
overflow checks apply independently of those limits.

```python
system, rhs = problem.linear_system(storage="sparse")
policy = phx.linalg.LinearSolvePolicy(
    phx.linalg.PCG(),
    preconditioning=phx.linalg.PreconditioningPolicy(
        phx.linalg.SparseFactorizationPreconditionerBuilder(
            phx.linalg.SparseFactorizationPolicy(
                "cholesky", ordering="nested-dissection"
            )
        )
    ),
)
prepared = phx.linalg.prepare(system, policy)
u = problem.expand(phx.linalg.solve(prepared, rhs).value)
```

`as_dae_system()` includes dynamic geometry, time, lift, and lift-rate terms.
`as_second_order_system()` adds configuration, velocity, acceleration, and
lift-acceleration semantics. `as_generalized_eigenproblem()` returns native
constrained stiffness/mass operators.

`FiniteElementExecutionPolicy` independently selects matrix-free versus sparse
realization, dense/partial/sum-factorized/collocated local kernels, and
fast/deterministic/compensated residual accumulation. Sparse execution uses the
existing `SparseAssemblyPlan` prepare/refresh lifecycle.
A collocated tensor kernel requires the quadrature nodes to be exactly the reference interpolation nodes in the same axis order before conversion to geometry precision. Equal counts or nearly identical interpolation matrices do not establish collocation.

## Nonlinear CSR tangent assembly and general sparse constraints

General nonlinear and coupled finite-element forms assemble exact sparse CSR
Jacobians $K(u) = \partial R / \partial u$ directly from per-element and
per-facet local Jacobians without forming dense global matrices.
`CompiledFiniteElementProblem.assemble_tangent(state, args)` and
`assemble_finite_element_tangent(problem, state, args)` handle linear cell
actions (`DiffusionAction`, `TensorDiffusionAction`, `MassAction`,
`CellBilinearAction`), nonlinear `CellResidualAction`, `CellEnergyAction`,
`LocalFunctionalAction` (on cell domains), `ExteriorNitscheAction`, and
`GhostPenaltyFacetAction`, including embedded quadrature rules and multi-field
coupled forms.

Inside Newton loops on fixed mesh and constraint topology, separate symbolic
planning from numeric updates:

- `plan_finite_element_tangent(problem, state, args, policy=...)` computes the
  symbolic `SparseAssemblyPlan` (and `PreparedConstraintReduction` when
  constrained) once and returns a `PreparedFiniteElementTangent` holding the
  assembled sparse operator.
- `refresh_finite_element_tangent(prepared, problem, state, args)` recomputes
  local element/facet Jacobians and refreshes only the numeric CSR entries in
  $O(\mathrm{nnz})$ without symbolic re-planning.
- `problem.to_scipy_csr(args, state=state)` exports the assembled reduced
  sparse tangent directly as a CSR array for external sparse tooling.

Both strong Dirichlet coordinate selections and general structurally sparse
multipoint constraints $u = P z + g$ (such as hanging-node hp trace constraints,
periodic couplings, and linear MPCs) reduce sparsely to $P^T K(u) P$ through
`ConstraintMap.prepare_sparse_reduction` and `refresh_sparse_reduction`.
Coordinate selections take an $O(\mathrm{nnz})$ renumbering fast path, while
general structurally sparse prolongations form $P^T K(u) P$ through exact
symbolic sparse Galerkin products without densifying $K$ or $P$.

```python
prepared = phx.equations.plan_finite_element_tangent(problem, u0, context)
for _ in range(max_newton_steps):
    res = problem.residual(u, context)
    prepared = phx.equations.refresh_finite_element_tangent(
        prepared, problem, u, context
    )
    # Solve prepared.operator @ du = -res through phx.linalg.
```

## Materials, compatible methods, and hierarchy

Integration-site laws implement `AbstractConstitutiveModel` (`MODEL` authority).
Pure `ConstitutiveModel` updates return response, candidate quadrature state, and
diagnostics; `LearnedConstitutiveModel` evaluates a learned model bound to the slot
with unit-carrying strain/stress/history ports, a support box, and an
`AdmissibilityHeader` per site. Its consistent tangent is the exact forward-mode
derivative of the learned response, and out-of-support sites are invalid with NaN
derivatives, so native Newton solves own acceptance and implicit parameter
gradients never silently use an invalid tangent. `LearnedLocalImplicitMaterial` is
the learned counterpart of `LocalImplicitMaterial` for local constitutive roots.
`FiniteElementMaterialTransaction` commits or rolls back all
material regions atomically; FE checkpoints bind field/material state to exact
prepared and compilation IDs.

The substrate exposes local elimination, HDG trace condensation, explicit
transfer roles, refinement lineage, residual/jump and DWR estimators, embedded
quadrature, enrichment/multiscale bases, partitioned DOF maps, and halo
sum/average/update semantics.

## Local-action IR and high order

`FiniteElementForm` lowers to `LocalActionIR`, `KernelTable`, and a typed
`WorksetProgram`. Cell and facet worksets own the static gathers, orientations,
domains, and rule identities used by residual execution. Matrix-free JVPs
differentiate this same program.

`SimplexNodalFamily` and `ReferenceNodalFamily` provide arbitrary-order
simplex and anisotropic tensor nodal references. `TensorProductTabulation`,
`SumFactorizationPlan`, and `PreparedFiniteElementReference` bind explicit
volume/facet rules, dense actions, trace data, and reusable two- or three-axis
tensor contractions. The authoritative compiler selects dense, partial,
sum-factorized, or collocated kernels through the same workset program.

See [Spectral elements](guides_spectral_elements.md) for mapped tensor
geometry, high-order CG/DG, GLL mass, DGSEM, multigrid, mortars, hp
transactions, and distributed ownership.

## SIPG Poisson

`sipg_poisson_form` implements cell diffusion, weighted consistency and
symmetry terms, harmonic coefficient weighting, explicit `p²/h` penalty
scaling, Nitsche Dirichlet data, natural Neumann data, Robin data, and a
verified constant nullspace for pure Neumann problems. Plus is the owner side;
the stored normal points outward from plus; both normal derivatives use that
same normal. Current executable SIPG support is scalar DG on one homogeneous
triangle or quadrilateral block.

## Unfitted CutFEM and diffuse-domain Nitsche

Phydrax separates sharp cut-cell finite elements from regularized diffuse-domain
methods as two explicit `UnfittedFormulationKind` routes (`"sharp_cut"` and
`"diffuse_domain"`) with non-negotiable `SharpMeasureFidelity` provenance:

| Route | Owner | Measure fidelity | Stabilization & differentiation |
| --- | --- | --- | --- |
| Sharp CutFEM (`"sharp_cut"`) | `prepare_cut_finite_element_plan` -> `CutFiniteElementPlan` | `SharpMeasureFidelity.EXACT` for nodal P1/Q1 level sets; `CERTIFIED_BOUNDED_ERROR` for callables with `enclosure_bound`; `UNQUALIFIED` for unenclosed callables | `GhostPenaltyFacetAction` on `plan.ghost_facet_domain`; host-side clipping (fixed cut topology epoch) |
| Diffuse domain (`"diffuse_domain"`) | `DiffuseDomainPlan` + `evaluate_diffuse_fields` | Always `SharpMeasureFidelity.UNQUALIFIED` (sharper fidelity claims are refused at construction) | Pure-JAX smooth Heaviside/Dirac + renormalized normals, differentiable in the nodal SDF |

### Sharp CutFEM with ghost-penalty stabilization

`prepare_cut_finite_element_plan(discretization, level_set, sign_convention=..., quadrature_order=..., subdivision=...)`
clips 2D/3D linear P1/Q1 cells (`triangle`, `quadrilateral`, `tetrahedron`,
`hexahedron`) onto the active region (`"negative_inside"` or `"positive_inside"`)
via exact piecewise-linear Kuhn/Freudenthal simplex clipping. It returns:

- `cell_status` (`CutCellStatus.EXTERIOR`, `CUT`, `INTERIOR`), `active_cells`,
  `cut_cells`, and `volume_fractions`;
- static-capacity-bucketed `volume_quadrature` (`EmbeddedQuadrature`) and
  `surface_quadrature` (`EmbeddedSurfaceQuadrature`, carrying physical weights,
  unit outward normals, validity masks, and `SharpMeasureFidelity`) packed
  deterministically via `EmbeddedQuadratureBucket`;
- `ghost_facet_domain`, the interior-facet `IntegrationDomain` selecting every
  facet adjacent to at least one cut cell.

Pass `plan.volume_quadrature` in a bulk action's `rules` map, impose weak
embedded-interface conditions with `ExteriorNitscheAction(..., surface_quadrature=plan.surface_quadrature)`,
and stabilize small cut-cell slivers with
`GhostPenaltyFacetAction(field_name, penalty, plan.ghost_facet_domain, action_id=...)`,
which penalizes interior-facet normal-gradient jumps
$\int_F \gamma h_F [\![\partial_n u]\!] [\![\partial_n v]\!]\,ds$ (`order=1`)
with an exact symmetric positive semidefinite sparse tangent. Exterior
background cells can be removed cleanly with `trim_inactive_cells`
(`TrimmedMeshPlan`), and inactive exterior DOFs in adaptive tensor-hp trace
plans can be removed with `prune_phantom_hp_slaves` (failing closed if any
surviving slave still depends on an inactive master).

### Diffuse-domain Nitsche and unified `ExteriorNitscheAction`

`DiffuseDomainPlan(bandwidth, minimum_density=..., normal_epsilon=..., sign_convention=..., profile="tanh" | "cosine")`
evaluates regularized Heaviside/Dirac indicators and renormalized unit outward
normals (`DiffuseQuadratureFields`) in pure JAX without clipping cells.
Because a finite-bandwidth smeared indicator does not integrate a sharp
submanifold measure, `DiffuseDomainPlan` enforces
`SharpMeasureFidelity.UNQUALIFIED`.

`ExteriorNitscheAction` applies consistent weak Dirichlet, sliding, or
oblique-roller boundary conditions to scalar or rank-1 vector H1 fields across
three mutually exclusive `NitscheGeometryMode` routes:

1. `"exterior_facet"` — body-fitted exterior facets on 2D/3D meshes;
2. `"embedded_surface"` — sharp CutFEM interfaces via `surface_quadrature`;
3. `"diffuse_domain"` — regularized level-set bands via `diffuse_plan` and
   nodal `diffuse_sdf`.

`variant` selects `"symmetric"` ($\theta = 1$), `"incomplete"` ($\theta = 0$),
or `"nonsymmetric"` ($\theta = -1$); `symmetry_tangent` selects `"exact"` or
`"stop_gradient"`; `projector` accepts `normal_projector("full" | "normal" | "tangential")`
or a tensor `VariationalCoefficient`; and `support_weight` masks partial
boundary patches. Built-in flux evaluators `diffusion_nitsche_flux` and
`linear_elasticity_nitsche_flux` follow the `(..., coord, comp)` gradient
convention of `CellResidualAction`.

```python
cut_plan = phx.discretization.prepare_cut_finite_element_plan(
    discretization,
    nodal_sdf,
    sign_convention="negative_inside",
    quadrature_order=2,
)
assert cut_plan.fidelity is phx.geometry.SharpMeasureFidelity.EXACT

nitsche_sharp = phx.equations.ExteriorNitscheAction(
    "u",
    target_displacement,
    phx.equations.linear_elasticity_nitsche_flux(lam, mu),
    penalty,
    flux_id="hooke-traction",
    projector=phx.equations.normal_projector("full"),
    variant="symmetric",
    surface_quadrature=cut_plan.surface_quadrature,
    action_id="cut-dirichlet",
)
ghost = phx.equations.GhostPenaltyFacetAction(
    "u",
    0.05 * mu,
    cut_plan.ghost_facet_domain,
    action_id="cut-ghost",
)

# Diffuse-domain alternative (pure-JAX differentiable in nodal_sdf, UNQUALIFIED fidelity):
diffuse_plan = phx.discretization.DiffuseDomainPlan(2.0 * h, minimum_density=1e-6)
nitsche_diffuse = phx.equations.ExteriorNitscheAction(
    "u",
    target_displacement,
    phx.equations.linear_elasticity_nitsche_flux(lam, mu),
    penalty,
    flux_id="hooke-traction",
    diffuse_plan=diffuse_plan,
    diffuse_sdf=nodal_sdf,
    action_id="diffuse-dirichlet",
)
```

## Volumetric locking mitigation and spatial moduli

Standard low-order Q1 quadrilateral and hexahedral displacement elements suffer
severe volumetric locking in bending as the bulk-to-shear ratio $\kappa / \mu$
grows ($\nu \to 0.5$). `FiniteElementVolumetricStabilizationPlan` mitigates
locking without introducing an auxiliary pressure field via
`FiniteElementVolumetricStabilizationKind`:

- `"b_bar"` (small-strain elasticity, Hughes 1980): replaces only the local
  volumetric dilatation $\operatorname{tr}(\varepsilon_q)$ with its
  cell-volume-weighted average
  $\overline{\operatorname{tr}(\varepsilon)} = (\sum_q w_q \operatorname{tr}(\varepsilon_q)) / \sum_q w_q$
  while keeping the local deviatoric strain $\operatorname{dev}(\varepsilon_q)$
  unchanged. Constant-strain patch tests pass identically, and local element
  stiffness matrices remain symmetric positive semidefinite. `"b_bar"` is
  refused for finite-strain Neo-Hookean hyperelasticity.
- `"f_bar"` (finite-strain hyperelasticity, de Souza Neto et al. 1996): rescales
  admissible deformation gradients $F_q$ in $d \in \{2, 3\}$ by
  $\bar{F}_q = (\bar{J}_q / J_q)^{1/d} F_q$, where
  $J_0 = (\sum_q w_q J_q) / \sum_q w_q$ and
  $\bar{J}_q = \beta J_0 + (1 - \beta) J_q$ with `f_bar_blend`
  $\beta \in [0, 1]$ (preserving exact plane strain $\bar{F}_{33} = 1$ in 2D
  and $\det(\bar{F}_q) = \bar{J}_q$). Admissibility is fail-closed: any
  quadrature point with $J_q \le 0$, $J_0 \le 0$, $\bar{J}_q \le 0$, or
  nonfinite entries maps to `NaN` rather than repairing an inverted cell.
  `FBarHyperelasticKernel` executes `"coupled_log"` and `"decoupled_isochoric"`
  Neo-Hookean residuals with full exact CSR tangent assembly.
- `"none"`: standard local kinematics.

`SpatialNeoHookeanModuli(shear_modulus, second_modulus, second_kind="lame_lambda" | "bulk_modulus")`
binds spatially varying moduli as scalar `VariationalCoefficient` objects
(`"point"`, `"cell"`, or `"quadrature"` locations; `FBarHyperelasticKernel`
requires `"point"`-located coefficients) so heterogeneous, functionally graded,
or density-modulated hyperelastic solids evaluate $\mu(x)$, $\lambda(x)$, and
$\kappa(x) = \lambda(x) + \frac{2}{3}\mu(x)$ directly inside the compiled
residual and CSR tangent.

## Local adaptation and applications

`dorfler_mark`/`maximum_mark`, residual/jump and local DWR indicators select
cells; `phydrax.meshing.prepare_mesh_adaptation` with the `NATIVE_BISECTION`
route refines them conformingly and coarsens complete bisection patches. The
`MeshAdaptationResult` carries the sparse P1 `FiniteElementTopologyTransfer` and
lineage that `FiniteElementTopologyTransaction.execute(accepted, mesh,
adaptation)` consumes as a single-device accepted topology transaction. Failed
material transfer or certification preserves the accepted state.

`FiniteElementAcceptedState` binds each coefficient array to a
`FiniteElementAcceptedFieldLayout`, which records its canonical
`FiniteElementFieldSpec` and storage convention. A form-basis layout must
explicitly declare `periodic_quotient=True` for quotient coefficients or
`False` for lifted coefficients; adaptation never infers that distinction from
array length. Exact topology transitions carry reference-cell maps into the
finite-element transfer. Periodic quotient fields use the quotient transfer
and retain its descent proof; unsupported or failed transfer/certification
leaves the previously accepted state intact. Restart readers receive the same
field layouts and reject a layout-identity mismatch.

`FiniteElementDeRhamComplex.transfer(...)` returns a
`FiniteElementTransferResult`: `.complex_map` supplies the action, while sparse
entry-error and commuting-residual evidence retain the strength of that action.
Nonconstant-denominator rational reference charts require an explicit
`CurvedOverlapIntegrationPolicy`; exact polynomial moments do not. Periodic
transfers retain both their lifted and quotient transfer results, and distributed
transfers retain the underlying result. None of these algebraic actions alone
proves physical coverage or conservation.

`FiniteElementTopologyTransaction(..., integration_policy=...)` passes that
policy to canonical form transfers. Its result retains `field_transfers` on
commit and on later rollback, so rejecting a candidate does not erase completed
transfer evidence. A native transfer refusal retains its reason when no explicit
field-transfer callback is supplied. Accepted-state recipes rebuild the same
canonical field and element identities; they do not infer lifted versus quotient
storage from array dimensions.

`CONSERVATIVE_SURFACE_CONTENT` is an explicit field-transfer semantic for
admitted serial nested scalar P1 surface fields. It is not a relabeling of
nonconservative interpolation or volume material transport. The owner binds
the actual canonical basis, source and target spaces, represented geometry,
and reference partition; its target mass functional composed with the primal
transfer must equal the source mass functional for every source coefficient
vector. Positivity and the supported geometry/route conditions remain separate
checks. A single density vector whose integral happens to agree is not this
certificate. Unsupported nonlinear geometry, hp, and owner-local routes are
refused rather than silently downgraded.

`FiniteElementTopologyTransaction.execute(..., reanalysis_action=...)` can
stage a checked physical reanalysis after field/material transfer and before
certification and commit. `FiniteElementReanalysisResult` binds the actual
target program, field, solution, runtime arguments, and current numerical
check; a detached operator ID or another right-hand side's residual threshold
is not solve evidence. Reanalysis cannot replace conservative content while
leaving a certificate for the pre-refresh values. Other fields, histories,
and material state retain their declared transaction semantics, and failure
preserves the complete source accepted state.

The global prepared and compilation identities belong to the complete
promoted field set, not merely a one-field reanalysis program. The latter's
identities stay with its own evidence. Callback-free transaction structure and
identity are unchanged; topology results additionally carry dynamic
`reanalysis` and `surface_conservative_transfers` evidence, which changes their
canonical PyTree/archive field set.

On an owner group, `adapt_owner_local` and `repartition` run one collective
transaction per accepted state; every owner takes part, including owners with
no resident cells. An empty owner compiles the same actions as its peers, using
kernel identities from the form and space declarations. Keyed field and restart
bank transfers declare one group-wide structure. Each rank's own shard entry is
bound by a separate transport, so rank-local revision and dof-map IDs never have
to agree across ranks. When the topology changes, field and accepted-state
transports are physical remaps: a conservative P0 field reports its source and
target integrals summed over the group, together with the rounding bound. A
restart payload keeps one scientific meaning through every adaptation and
repartition. Its entry's `semantics_id` is
`FiniteElementRestartStateLayout.semantics_id` (name, role, row association),
while `structure_id` is the current `layout_id`, which binds the DOF ownership
and therefore the topology.


`FiniteElementTopologyTransfer` stores the primal coefficient map (target DOFs by
source DOFs) either as one `SparseLinearMap` with O(targets x stencil width)
memory or as a linear operator whose action couples every DOF. `apply` is the
primal transfer, `pullback` is its algebraic transpose for residual and load
duals, and an optional `hilbert_adjoint` carries the inner-product adjoint;
trailing payload axes pass through both. Constant, linear, positivity, and
conservation claims are certified when the transfer is constructed (positivity
only from sparse coefficients); `vertex_interpolation_transfer` builds the
fixed-width row-stencil form used by local refinement.

Tensor hp adaptation uses `FiniteElementHPTopology` as an allocated refinement
forest and `FiniteElementHPEpoch` as the immutable prepared snapshot. Isotropic
quad/hex h-refinement composes with anisotropic p, master-trace H1 constraints,
DG mortar interfaces, curved parent-map inheritance, role-specific transfers,
degree-bucket condensation/multigrid, and atomic solver promotion. Error evidence
and hp decisions remain separate; the marking decision is a discrete derivative
boundary.

Executable application namespaces live under `phydrax.applications`:
phase-field Allen-Cahn/Cahn-Hilliard, finite-strain crystal plasticity,
fixed-capacity barrier contact with conservative continuous step safety,
phase-field fracture, and fixed-crack XFEM classification/enrichment.

### L2 projection between non-matching meshes

Galerkin L2 projection of a scalar Lagrange field (continuous or discontinuous,
any degree, on affine triangles or tetrahedra) onto a second FE space on a
different mesh separates the target from the source:

- `prepare_l2_projection_target(target, field_name=...)` is the sole constructor
  of `PreparedL2ProjectionTarget`: the exact target mass `M_T`, its reverse
  Cuthill-McKee symbolic Cholesky plan and bound numeric factor (status and pivot
  diagnostics), a condition estimate, and the target DOF measures. One target
  artifact serves every source field and refinement onto that target; direct
  construction is refused so a same-shape factor from another geometry cannot
  be substituted.
- `prepare_l2_projection_transfer(source, prepared_target, refinement,
  field_name=...)` assembles only the mixed mass `B` from a successful common
  refinement. For canonical scalar P1 fields on both affine simplex meshes with
  Cartesian measure, `CommonRefinementPolicy(second_moments=True)` supplies the
  exact quadratic moments needed for the basis products without constructing
  overlap simplices. Higher-order fields and non-Cartesian measures require
  `overlap_simplices=True` and integration on those simplices. The
  primal is the `FiniteElementL2Projection` `M_T^{-1} B` and the pullback is
  `B^T M_T^{-1}`; trailing payload axes are solved as one multi-right-hand-side
  block.
- `refresh_l2_projection_target(prepared_target, moved_target)` refactors the
  numeric mass of the same field on moved geometry with an unchanged DOF
  structure (equal `dof_map_id`), reusing the symbolic plan and the compiled
  factorization and projection kernels; `structure_id` is unchanged and
  `target_id` follows the new geometry. A changed DOF structure raises
  `ValueError`.

Constants and linears are preserved when the refinement certifies every target
cell covered; the integral is conserved when every source cell is covered.
Failed or mismatched refinements (including a refinement of the geometry before
a refresh), unsupported elements, failed target factorizations, and direct
construction of prepared targets or projection operators raise `ValueError` or
`TypeError` at their owning boundary.

```python
prepared_target = prepare_l2_projection_target(target, field_name="u")
refinement = prepare_common_refinement(
    source.mesh, target.mesh, policy=CommonRefinementPolicy(overlap_simplices=True)
)
transfer = prepare_l2_projection_transfer(
    source, prepared_target, refinement, field_name="u"
)
target_values = transfer.apply(source_values)

# `moved` is the same FE plan prepared on the target mesh moved with fixed
# topology: refactor numerically, then prepare transfers from its refinements.
refreshed = refresh_l2_projection_target(prepared_target, moved)
```


## Smoothed finite elements

Cell-, edge-, node-, and fully smoothed axisymmetric methods use composite
smoothing patches and boundary moments rather than ordinary cell quadrature.
See [Smoothed finite elements](guides_fem_smoothing.md) for exact method scopes,
stability evidence, source-backed presets, and axisymmetric primitive moments.

## Time laws and accepted-step schedules

`TimeLaw` supplies value and time derivatives. `FiniteElementAcceptedState`,
`FiniteElementAcceptedStepSchedule`, and `FiniteElementTopologyTransaction`
separate immutable accepted data from candidate field/material/topology state.
Rejected attempts do not increment state or material versions.


## CAD meshing and prepared cell maps

`phydrax.meshing.NativeMeshingProvider` provides native source-to-mesh routes
for supported CAD geometry.
Audited results retain `CellMesh`, independent `CellGeometrySpec`, source
associations, compliance, and an execution trace; FEM consumes these artifacts
rather than a solver-specific meshing API. Native preflight rejects unsupported
controls. There is no external mesher or query-tessellation fallback, and host
remeshing is not differentiable. See [Meshing](guides_meshing.md).

`prepare_finite_element_cell_map(discretization, block_index)` freezes the
coordinate element and gathers while keeping coordinates, cell indices and
reference iterates as JAX inputs. Integer indices retain block identity;
`block_index=None` prepares one homogeneous whole-support map through the same
canonical owner. Evaluation returns physical points, Jacobians, left inverses,
determinant/measure and validity margins; curved location reuses this map.

## Field views

`prepare_finite_element_field_reconstruction(discretization, field)` turns one
declared scalar or form field into `PreparedFieldReconstruction`.
Form fields use `FormFieldReconstructionKernel` with canonical physical proxy
and twist; scalar H1/L2 retains its existing value/derivative behavior.
Native tabulation and oriented DOF routes provide cell-sided values and physical
derivatives, with the declared regularity rather than an inferred global C0 claim.
The coefficient adjoint is the exact transpose scatter
(`reconstruction.transpose`, `reconstruction.duality_evidence`). A route with
any invalid query point has no transpose: both raise `ValueError` naming the
invalid points and their `FieldQueryStatus`.

Affine interval and n-D simplex queries use `PreparedSimplicialCellLocator`;
every containing cell is reported, never replaced by a nearest cell.
Concrete float64 affine tetrahedron locators with meshcore available validate
and pack their native traversal once. Host buffers that cannot be proven
immutable are snapshotted before validation. The prepared index belongs to
the live locator, not its PyTree or persistence data. Traced calls still use
the JAX route and return the same location evidence.
Quadrilateral/hexahedral/tensor cells use their native inverse-map locator.
Support geometry still follows exact region admission: warped hex needs an
explicit curved witness. Prepared quadrature/node interpolation also supports
physical derivatives with `derivative_axis=`.
Compiled support geometry is bound by its content, including its kernel,
design state, tolerance, and field certificate; finite-element and
finite-volume reconstruction use the same identity.

A view binds coefficients to an explicit, equivalent `GeometryDomain`:

```python
reconstruction = phx.discretization.fem.prepare_finite_element_field_reconstruction(
    discretization, "u"
)
domain = phx.domain.GeometryDomain(reconstruction.support_geometry, label="x")
view = phx.discretization.DiscreteFieldFunctionView(
    reconstruction, coefficients, domain, variable="x"
)
u = view.as_domain_function()
du = phx.operators.grad(u, var="x")
```

The support geometry of an affine simplicial mesh is derived from the mesh; an
explicit analytic `support_geometry` is accepted when the mesh evidences that
it covers it (vertices inside, equal measure). `C^0` gradients are defined in
cell interiors only: at a point shared by several cells the gradient raises
`ValueError` (`FieldQueryStatus.SIDE_REQUIRED`), and higher orders than the
tabulation provides are refused instead of being differentiated generically.
Facet gradients use a side-bound trace:

```python
owner = view.trace(facet_points, side="owner", cell_ids=owner_cells)
neighbor = view.trace(facet_points, side="neighbor", cell_ids=neighbor_cells)
flux_jump = phx.operators.grad(owner, var="x") - phx.operators.grad(neighbor, var="x")
```

`side="average"` averages every containing cell's limit. Views compose with
other domain fields through ordinary `DomainFunction` algebra; see
[Domains](guides_domain.md#discrete-field-views).

## Side traces, reaction fluxes, and imposition provenance

`discretization.prepare_side_trace(field, domain, rule=FacetTraceRule(...))`
prepares the exact trace of an identity-mapped scalar-basis H1 or L2 field (any
degree: simplex Lagrange, tensor GLL spectral elements, prisms; multi-block
meshes) on selected exterior or interior facets produced by the same
discretization. The sites are the owner cell's local-facet rule points: an
interior facet traced with `side="neighbor"` addresses the same physical points
through the dihedral map of the shared facet vertices, and the agreement is
verified on the host. Weights are the physical facet measure, and unit normals
point out of the traced side cell (`n ds = det(J) J^{-T} N_ref ds_ref`).
`quantity="normal"` and `"tangential"` contract vector fields against that
normal (`u . tau` with `tau = (-n_y, n_x)` in 2-D, `u - (u . n) n` in 3-D). The
route gathers each facet's closure DOFs (H1) or nonzero-trace cell DOFs (L2)
and never forms a coefficient-by-site matrix.

```python
rule = phx.discretization.FacetTraceRule("gauss-legendre", points=4)
trace = discretization.prepare_side_trace("u", boundary_domain, rule=rule)
values = trace.apply(coefficients)             # (facets, sites)
load_rows = trace.inject_load(density)          # sum_q w_q g_q phi_i(x_q)

flux = compiled.prepare_conormal_flux(trace)    # residual reaction
reaction = flux.evaluate(compiled.expand(solution))
impositions = compiled.boundary_impositions()
```

`CompiledFiniteElementProblem.prepare_conormal_flux(trace)` publishes the
residual reaction of the compiled physical operator: the full weak residual on
`trace.support_rows` of an H1 field of the problem (the field block of a mixed
form) on exterior facets. At a solution it equals the outward conormal flux
tested against the facet basis functions over their whole boundary support.
`boundary_impositions()` reports discrete Dirichlet constraints as strong rows,
boundary loads and SIPG Neumann data as natural facets, SIPG Robin data as
Robin facets, and SIPG Dirichlet (Nitsche) terms, exterior-facet residual
actions, and exterior functional terms as weak facets, in form-field, kind, and
source order. Plain `ConstraintMap`, periodic, and hanging-node constraints
restrict the space rather than impose a boundary law and are not reported.

`compiled.prepare_pointwise_flux(trace)` publishes the exact pointwise
conormal flux `q = n . K grad(u)` at the sites of a scalar value trace
(`representation="quadrature-values"`, `approximation="exact"`, outward from
the traced side cell, exterior or interior facets). `K` sums the form's
`DiffusionAction`/`TensorDiffusionAction` diffusivities over the actions whose
cell domain contains the side cell; the gradient is the discrete field's own
gradient on the whole side cell, gathered through a prepared route with an
exact scatter transpose. The flux is linear in the full coefficients. A form
with any other term acting on the field (besides mass, source, and boundary
terms) declares no boundary flux law and is refused, as are quadrature- or
facet-located diffusivities. The descriptor's `trace_degree` is the flux's
polynomial degree along the facets (for example `k - 1` for P_k simplices with
cell-wise constant `K`); callable diffusivities and side cells that are not
affine along a facet publish `None`.

`compiled.certify_flux_stability(flux)` returns a
`phydrax.discretization.TraceInverseEvidence` with, per facet, the sharp
constant `C_F = max ||q(v)||²_F / a_K(v, v)` over the side cell's local space.
`a_K` is the cell energy of the same diffusion terms on the owner's own cell
rules, `||.||_F` uses a Gauss–Legendre facet rule exact for the squared flux,
and each constant is the largest eigenvalue of the local pencil solved by the
native batched dense Hermitian eigensolver (the energy, which sees only the
symmetric part `S` of `K`, is deflated on the constants, which carry no flux).
For P1 it equals `|F| w.S^-1 w / |K|` with `w = K^T n` (`|F| n.K n / |K|` for
symmetric `K`). These are the flux and stability publications a Nitsche
transmission law consumes.

At the lower level, `phydrax.discretization.certify_trace_inverse` supports
general $K$-dimensional energy kernels: `moments=None` (or `(F, 0, L)`) for
strictly SPD energies ($K = 0$), `(F, L)` for scalar diffusion constants
($K = 1$), and `(F, K, L)` for vector problems such as 2D ($K = 3$) or 3D
($K = 6$) linear elasticity using `phydrax.discretization.rigid_body_moment_rows`.
Every premise is certified fail-closed: sliver rank deficiencies
($k_{\mathrm{obs}} > K$), missing kernel modes ($k_{\mathrm{obs}} < K$),
blind moments, and nonzero kernel fluxes raise `ValueError`.

```python
pointwise = compiled.prepare_pointwise_flux(trace)
densities = pointwise.evaluate(compiled.expand(solution))   # (facets, sites)
stability = compiled.certify_flux_stability(pointwise)
stability.constants, stability.cell_multiplicity
```

Piola-mapped H(div)/H(curl) fields have no scalar-basis side trace and are
refused; their normal/tangential traces would be facet-moment maps, which are
not published. `side="average"` is refused: compose the owner and neighbor traces.

`phydrax.solver.coupling.VariationalComponent(name, compiled, field="u")`
publishes one scalar field of a compiled problem, with these traces, reaction
and pointwise fluxes, stability evidence, and impositions, to spatial coupled
assembly, for example a mortar transmission to a virtual-element region or a
Nitsche transmission to another finite-element region; see
[Spatial coupled problems](guides_numerical_interoperability.md#spatial-coupled-problems).

## Current limits

Execution remains single-device unless a caller supplies a JAX named-axis
collective context; no MPI runtime or mesh partitioner is claimed. Compatible
elements are triangle RT0/Nedelec0; HDG is lowest-order triangular primal HDG;
the legacy SIPG convenience remains scalar on one homogeneous 2-D polygon
block. Triangle adaptation remains conforming T3 refinement; tensor h-refinement
is isotropic and 2:1 balanced. DGSEM remains stationary-mesh only.
Search, active-set selection, marking, topology changes, and hp candidate
promotion are discrete derivative boundaries.
