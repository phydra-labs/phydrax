# Finite-element applications

Phydrax enables x64 by default; the launch recipes explicitly select it.

`phydrax.applications` contains executable, single-device workflows built on
the finite-element form, nonlinear, accepted-step, material-state, adaptation,
and native linear-algebra substrates. The planar electrical-machine profile is
an explicit assembly-level exception: it directly assembles its scalar P1
matrix, then uses the native linear-operator factorization rather than adding a
separate solver backend.

Pin-jointed force-density form-finding is a discrete algebraic application, not a
finite-element constitutive workflow. See the
[force-density guide](guides_force_density.md).

## Phase field

`phydrax.applications.phase_field` provides prepared Allen–Cahn,
Cahn–Hilliard, and dense grand-potential finite-element evolution. Registered
discrete-gradient and convex-split bulk laws share one physical energy ledger
with wetting, imposed boundary work and mass flux, periodic constraints,
heterogeneous cell blocks, tensor mobility, stochastic work, active phase
storage, accepted hp/AMR transactions, and distributed ownership. Every failed
physical or structural candidate preserves the complete prior accepted state.
Prepared methods compile once per exact topology epoch and implement the
generic fixed-step production contract. See the
[phase-field production guide](guides_phase_field.md) for equations, support
profiles, qualification campaigns, and explicit nonclaims.

## Crystal plasticity

`phydrax.applications.crystal_plasticity` provides a finite-strain
multiplicative crystal law with explicit crystal-to-sample SO(3) rotations,
volume-preserving slip, a differentiable implicit local root, first-Piola
stress, hardening storage, incremental dissipation evidence, and separate
convergence and admissibility decisions. `CrystalPlasticityRoute` binds one
phase-homogeneous model and one static, support-bound orientation field to every
three-dimensional cell block; its ragged route-local states share one atomic
`MaterialTransaction`. See the
[crystal-plasticity guide](guides_crystal_plasticity.md) for the qualified
envelope and cutback/checkpoint contracts.

## Contact

`phydrax.applications.contact` combines collision surfaces, deterministic
fixed-capacity candidate epochs, an area-weighted physical barrier, conservative
linear-trajectory CCD, optional T3/T4 inversion bounds, static equilibrium, and
transactional implicit Newmark dynamics. Lagged isotropic Coulomb friction and
fixed-route implicit sensitivities remain explicit extensions of the same
stationarity problem. Search, feature selection, CCD, and lag refresh are
discrete derivative boundaries.

## Fracture and XFEM

`phydrax.applications.fracture` keeps sharp and diffuse fracture separate.
`PhaseFieldFractureModel` and `PhaseFieldAcceptedState` own diffuse degradation,
history, bounds, and accepted-step irreversibility. `CrackFrontGeometry`,
`SharpCrackTopology`, crack-side/tip quadrature, shifted enrichment, and
interaction-integral evidence own sharp cracks. Growth and crack-face contact are
accepted topology transactions; derivatives apply only inside one frozen
history/search/topology epoch.

## Static hyperelasticity

`phydrax.applications.solid_mechanics.neo_hookean_functional` declares the
representation-independent logarithmic compressible Neo-Hookean reference
energy; `neo_hookean_form` is its finite-element convenience binding. Plane
strain, three-dimensional, and block-diagonal plane-stress adapters share the
canonical pointwise energy, first-Piola stress, tangent, admissibility, and
Nanson conventions.

The finite-element executor differentiates the realized scalar functional into
the internal residual, so the residual and stored-energy definitions cannot
drift. Conservative dead or certified pressure loads may contribute signed
potential terms. General follower loads use `MechanicalLoadAction`, preserve
their nonsymmetric tangent, and route through virtual work.

Exact or finite-bulk incompressibility uses `MixedHyperelasticModel`,
`mixed_hyperelastic_form`, a certified displacement/pressure space, and a
nonlinear stationarity root; it is not routed through `FunctionalSolver`
minimization. Strong Dirichlet conditions use the finite-element constraint map.

### Decoupled and heterogeneous F-bar hyperelasticity

Both `neo_hookean_functional` and `neo_hookean_form` accept
`formulation: NeoHookeanFormulation` (`"coupled_log"` or
`"decoupled_isochoric"`) and either uniform `NeoHookeanParameters` or spatially
varying `SpatialNeoHookeanModuli`:

- `"coupled_log"` (`NeoHookeanLaw`) uses the coupled logarithmic stored energy
  \(\Psi(F) = \tfrac{\mu}{2}(I_1 - 3) - \mu \ln J + \tfrac{\lambda}{2}(\ln J)^2\).
- `"decoupled_isochoric"` (`DecoupledNeoHookeanLaw`) separates distortional
  shear from volumetric compression:
  \(\Psi(F) = \tfrac{\mu}{2}(J^{-2/3} I_1 - 3) + \tfrac{\kappa}{2}(\ln J)^2\).
- `SpatialNeoHookeanModuli(shear_modulus, second_modulus, second_kind="bulk_modulus" | "lame_lambda")`
  wraps two scalar `VariationalCoefficient`s (`"point"`, `"cell"`, or
  `"quadrature"` locations) for graded, composite, or density-modulated solids.

For near-incompressible low-order Q1 quadrilateral and hexahedral meshes, pass
`stabilization=FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=1.0)`
to `neo_hookean_form`. This lowers to a `CellResidualAction` backed by
`FBarHyperelasticKernel` (requiring `"point"`-located `SpatialNeoHookeanModuli`
when heterogeneous), rescaling admissible deformation gradients to the blended
cell-averaged Jacobian while leaving inverted points (`J_q <= 0`, `J_0 <= 0`,
or `J_bar <= 0`) as `NaN` rather than repairing them. Small-strain `"b_bar"`
is refused for finite-strain hyperelasticity. Exact sparse CSR tangents
assemble directly through `compiled.assemble_tangent(u)` or
`plan_finite_element_tangent` / `refresh_finite_element_tangent`.

```python
import phydrax as phx

sm = phx.applications.solid_mechanics
moduli = sm.SpatialNeoHookeanModuli(
    phx.equations.coefficient(lambda pts, _: 1.0 + 0.5 * pts[..., 0], coefficient_id="mu-x"),
    phx.equations.coefficient(500.0, coefficient_id="kappa"),
    second_kind="bulk_modulus",
)
form = sm.neo_hookean_form(
    "u",
    moduli,
    formulation="decoupled_isochoric",
    stabilization=sm.FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=1.0),
)
compiled = phx.equations.compile_finite_element_problem(form, discretization)
tangent = compiled.assemble_tangent(u0)
```

## Planar electrical-machine design

`phydrax.applications.electrical_machines` is a native, prescribed-angle 2D
magnetostatic application. Its public model surface is `LinearMagneticRegion`,
`PlanarMachine`, and `polar_machine`; solve/evidence types are
`MachineSolvePolicy`, `MachineFieldResult`, `machine_coenergy`, and
`solve_planar_machine`; angle/design types and operations are
`MachineAngleStudy`, `MachineAngleResult`, `MachineDesignResult`,
`polar_machine_study`, `scan_machine_angles`, and `optimize_machine_design`.
`polar_machine` constructs the implemented two-pole disk or salient reluctance
benchmark with two balanced, distributed stationary winding axes.

The field is the scalar out-of-plane vector potential \(A_z\) on H1-P1
triangles. `solve_planar_machine` assembles
\(-\operatorname{div}(\nu\nabla A_z)=J_z\) plus the remanence weak source and
uses a dense native Cholesky solve with constant exterior \(A_z\). Regions have
linear isotropic permeability, an impressed axial winding-turn density, and
optional remanence that rotates with a rigid rotor region. The returned
`MachineFieldResult` contains \(A_z\), \(B\), \(H\), current density, flux
linkage, energy, coenergy, torque, and unrounded residual/gauge/torque evidence.
This dense profile is for modest planar studies, not an industrial-scale sparse
machine solve.

`solve_planar_machine(machine, currents, *, design=None, angle_delta=0,
boundary_potential=0, policy=None)` accepts the design vector
`[rotor_radius_m, remanence_scale, winding_turn_scale]`. The torque is the
virtual-work derivative of coenergy with respect to angle at fixed stationary
nodal \(A_z\). An independently assembled vacuum-air Maxwell-stress domain
integral supplies `stress_torque`; a separate air-gap polygon estimate supplies
`contour_torque` as a spatial-resolution diagnostic. `accepted` requires the
linear solve and equation tolerance, exact prescribed gauge, finite physical
outputs, and agreement between virtual work and the domain stress under
`MachineSolvePolicy`. Contour discrepancy is reported, not promoted to a mesh
convergence certificate.

Design derivatives pass through the native implicit linear solve. Mechanical
angle differentiation holds each sample's impressed current fixed; it does not
differentiate a commutation law, and the outer optimizer iterations are not a
differentiable map. `polar_machine_study` prepares one model per prescribed
angle, while `MachineAngleStudy` enforces one connectivity, material/winding
profile, radius domain, and air-gap kinematic contract across the set.
`scan_machine_angles` reports per-angle fields, weighted mean torque, RMS and
peak-to-peak torque ripple, average energy, and joint field acceptance.

`optimize_machine_design` uses native bounded projected L-BFGS by default, or a
supplied `AbstractMinimizationMethod`, to minimize a scalar function of the full
angle scan; the default maximizes mean torque. Radius bounds must remain inside
the topology-preserving air-gap interval; remanence and winding scales remain
nonnegative and positive respectively. The result
performs a fresh final physical angle scan and accepts only optimizer success,
bounds satisfaction, and field/torque acceptance. This is reanalysis of the
returned design on the declared meshes, not evidence of mesh independence.

`polar_machine` canonicalizes arbitrary angles by cyclic rotor-region indexing,
so separately prepared samples retain identical triangle connectivity.
`angle_delta` is only a certified local air-gap deformation and is rejected
outside `PlanarMachine.angle_window`; rotor-radius changes are rejected outside
`radius_bounds`. The qualification tool is:

```console
JAX_ENABLE_X64=1 python tools/electrical_machine_design_benchmarks.py
```

The tool explicitly refuses to run without JAX x64. It checks fixed topology
across angle scans, equation and virtual-work/air-stress evidence, resolved
coenergy finite differences, current-even reluctance torque, an independent
circular-magnet/current torque reference, and fresh bounded-design improvement.
It does not add physics absent from the application. The qualified envelope is
linear, isotropic, prescribed-angle magnetostatics with impressed windings and
remanence. Nonlinear B-H response, wave propagation, motion-induced voltage,
electrical/eddy/hysteresis losses, thermal feedback, coupled rotor dynamics, and
axial end effects are excluded.

## Unfitted diffuse loads and pre-solve diagnostics

### Local-normal conservative diffuse surface tractions

In unfitted diffuse-domain mechanics, projecting a surface traction onto a
regularized zero-level-set band \(\delta_\varepsilon(\phi)\) using only a
distance cutoff spills load onto opposite-facing walls across thin features.
`phydrax.applications.solid_mechanics.DiffuseSurfaceTraction` (an
`AbstractMechanicalLoad` with certified potential body-load semantics) resolves
this by querying pointwise nearest-patch normals \(n_{\mathrm{local}}(x_q)\)
from a `TriangleBVH` (3D) or `SegmentBVH` (2D) and weighting each quadrature
point by the local-normal alignment guard

\[
g_q = \mathbf{1}_{d(x_q) \le d_{\max}} \cdot \mathbf{1}_{\|\nabla\phi_q\| > \varepsilon_n}
      \cdot \max\!\big(0, \langle n_{\mathrm{sdf}}(x_q), n_{\mathrm{local}}(x_q) \rangle\big).
\]

This rejects opposite-wall spill while remaining exact on curved, cylindrical,
and ring-shaped load patches. `prepare_diffuse_surface_traction` computes the
initial discrete weight \(W_{\mathrm{discrete}} = \sum_q w_q \delta_\varepsilon(\phi_q) g_q\)
and freezes `conservation_scale = patch_area / W_discrete` **once at initial
preparation** so subsequent shape updates never spuriously renormalize the
physical load magnitude. It returns a `DiffuseSurfaceTraction` carrying
`DiffuseLoadEvidence` (`target_area`, `discrete_weight`, `conservation_scale`,
`spill_rejected_fraction`, `minimum_normal_alignment`, `valid`) and raises
`ValueError` if \(W_{\mathrm{discrete}} \le 0\). `diffuse_surface_load_action`
wraps the prepared traction into a variational `SourceAction` whose callable
PyTree keeps the load and SDF arrays as dynamic leaves.

```python
sm = phx.applications.solid_mechanics
diffuse_plan = phx.discretization.DiffuseDomainPlan(2.0 * h, minimum_density=1e-6)
traction = sm.prepare_diffuse_surface_traction(
    traction_vector,
    load_patch_bvh,
    patch_area,
    quad_points,
    quad_weights,
    sdf_values,
    sdf_gradients,
    diffuse_plan,
    maximum_patch_distance=2.5 * h,
)
load_action = sm.diffuse_surface_load_action(
    "u", traction, sdf_values, sdf_gradients, action_id="diffuse-load"
)
```

### Pre-solve rigid-mode and unfitted resolution diagnostics

Before assembling or solving an unfitted elasticity problem, verify that the
background mesh resolves thin geometric features and that the Dirichlet support
eliminates all rigid-body modes:

- `phydrax.discretization.certify_support_rigid_modes(points, weights, projectors=..., dimension=2 | 3, minimum_ratio=1e-6)`
  forms the centered, length-normalized rigid-body Gram matrix
  \(G = \sum_q w_q R(x_q)^T P_D(x_q) R(x_q)\) (\(3 \times 3\) in 2D,
  \(6 \times 6\) in 3D) in pure JAX (zero host synchronization) and solves its
  spectrum with `DenseEigh`. `projectors` may be `None` (full clamping), a
  constant `(d, d)` oblique/roller projector, or pointwise `(Q, d, d)`
  projectors. The returned `SupportRigidModeEvidence` reports `gram_matrix`,
  `eigenvalues`, `condition_ratio = lambda_min / lambda_max`, and boolean
  `constrained`.
- `phydrax.discretization.audit_unfitted_resolution(surface_bvh, mesh_spacing=..., support_selection=..., load_selection=..., ...)`
  performs a deterministic host-side pre-solve audit combining BVH-accelerated
  Möller–Trumbore ray casting (inward \(-n\) wall thickness and outward \(+n\)
  crevice gap), exact BVH inter-patch distance between load and support
  `SurfaceSelection`s, support-area checks, and exact degree-2 3D support
  rigid-mode certification. It returns `UnfittedResolutionEvidence` with
  bitmask `UnfittedResolutionStatus` (`RESOLVED`, `THIN_WALL`,
  `NARROW_CREVICE`, `LOAD_SUPPORT_CLOSE`, `UNDERRESOLVED_SUPPORT`,
  `UNCONSTRAINED_RIGID_MODES`) and `accepted` (`status == RESOLVED`).

```python
resolution = phx.discretization.audit_unfitted_resolution(
    surface_bvh,
    mesh_spacing=h,
    support_selection=support_patch,
    load_selection=load_patch,
)
if not resolution.accepted:
    raise RuntimeError(f"Unfitted mesh failed pre-solve audit: {resolution.status!r}")
```

## Fixed-mesh topology optimization

`TopologyMechanicsProblem` composes one physical `DensityTransform`,
`MaterialInterpolation`, one or more `LoadCase`s, an explicit aggregation, and
an authoritative mechanics state solver. Generic conic and Helmholtz filtering
and tanh projection remain in `phydrax.optim`; application density/material/load
semantics live in solid mechanics.

Every candidate carries independently recomputed state and adjoint defect
evidence. `NeuralVariationalStateSolver` may propose an initial state, but native
FE residual and transpose equations remain authoritative. Multi-load aggregation,
periodic homogenization with Hill–Mandel evidence, nonlinear branch gates, and
fixed-epoch contact/fracture admission are explicit contracts.

`TopologyReanalysisPlan` transfers the accepted design and performs mandatory
independent FE state/adjoint reanalysis. A finite optimizer result without this
evidence does not establish mesh-independent or physically admissible
performance.

Contact-search changes, crack initiation/growth, and undeclared branch changes
invalidate an ordinary reduced gradient. Learned operators remain proposal-only
at every design.

## Dual-field implicit shape and topology optimization

`phydrax.applications.solid_mechanics.ImplicitShapeTopologyDesign` and
`solve_implicit_shape_topology` couple signed-distance boundary evolution with
hidden-field interior void nucleation in a single-adjoint workflow.

### Single-adjoint hidden-phi coupling

Given a master-space signed distance field `master_sdf` (expanded through an
optional `ConstraintMap` and blended with `reference_sdf` when a boundary-patch
blend is active) and a hidden interior density field `phi_interior`, the smooth
negative-inside SDF indicator is
\(H_\varepsilon(\phi) = \operatorname{clip}\!\big(\tfrac{1}{2}(1 - \tanh(\phi / \varepsilon)), \rho_{\min}, 1\big)\).
`ImplicitDesignMode` selects how forward density and sensitivities couple:

- `"boundary_shape"`: \(\rho_{\mathrm{eff}} = H_\varepsilon(\phi)\),
  evolving only the zero-level-set narrow band.
- `"hidden_phi_topology"`: \(\rho_{\mathrm{eff}} = \operatorname{sg}(H_\varepsilon(\phi)) + \tilde{\phi} - \operatorname{sg}(\tilde{\phi})\),
  evaluating forward physics on the crisp SDF indicator while probing interior
  void nucleation through the filtered field \(\tilde{\phi} = F(\phi_{\mathrm{interior}})\).
- `"coupled_shape_topology"`: \(\rho_{\mathrm{eff}} = H_\varepsilon(\phi) + \tilde{\phi} - \operatorname{sg}(\tilde{\phi})\),
  extracting both exact master-space SDF boundary sensitivities (pulled back
  via `ConstraintMap.pullback_dual` when constrained) and isotropically
  filtered interior nucleation sensitivities in **one** adjoint solve via
  `design.split_sensitivities(...)` (`ImplicitSplitSensitivities`, recording
  `adjoint_solves == 1`).

### Helmholtz filtering, C1 BC-patch blending, and atomic rollback

- **Mesh-topological Helmholtz filtering**: pass a prepared
  `phydrax.optim.HelmholtzDensityFilterPlan` as `density_filter` to enforce the
  Lazarov–Sigmund minimum feature radius (\(r = R_{\min} / (2\sqrt{3})\)) via
  the homogeneous-Neumann Helmholtz PDE \((r^2 K + M)\tilde{\phi} = M\phi\).
  Because filtering solves on the finite-element mesh, sensitivities respect
  domain topology and never bleed across exterior gaps or cavities.
- **C1/C2 boundary-patch preservation**: pass
  `phx.geometry.ImplicitBoundaryPatchBlend(patch_bvh, inner_radius, outer_radius, profile="cubic_smoothstep" | "quintic_smoothstep")`
  together with `reference_sdf`. The smoothstep weight
  \((1 - \alpha)\phi_{\mathrm{ref}} + \alpha\phi_{\mathrm{design}}\) locks
  the SDF and suppresses void nucleation and reinitialization drift near
  preserved support and load patches.
- **Void nucleation, reinitialization, and trust/resolution gates**:
  `HiddenPhiNucleationPolicy` configures `heaviside_bandwidth`, `void_floor`,
  `nucleation_threshold`, `allow_interior_nucleation`, `reinitialize_interval`,
  and `subresolution_rollback`. In `solve_implicit_shape_topology`, optional
  `reinitializer` (for example `reinitialize_sdf_pde` or
  `reinitialize_sdf_exact`), `surface_extractor`, `trust_policy`
  (`SurfaceDistanceTrustPolicy` checking symmetric percentile and optional
  certified Hausdorff bounds), `resolution_auditor` (accepting
  `UnfittedResolutionEvidence`, `SupportRigidModeEvidence`, or `bool`), and
  `state_transition` (`ForestFieldTransition` or custom warm-start callback)
  gate every outer iteration. Any failed trust, resolution, or primal/adjoint
  check rolls back atomically, halves the step size, and records the outcome in
  `ImplicitDesignStepEvidence`. Before returning `ImplicitShapeTopologyResult`,
  the final design undergoes fresh fail-closed `certify_state_adjoint`
  verification.

### GCMMA and natural-gradient execution

`design.as_state_design_problem(sdf_bounds=..., phi_bounds=...)` lowers the
dual-field design directly to Phydrax's canonical `StateDesignProblem`, so
globally convergent MMA (`phydrax.optim.ReducedMMA` with
`MMAPolicy(globalization="gcmma", ...)`) can optimize the design through
`solve_state_design` with full primal/adjoint acceptance certification. Split
sensitivities also compose directly with `phydrax.optim.pullback_natural_gradient`
for latent geometric parameterizations.

```python
sm = phx.applications.solid_mechanics
helmholtz = phx.optim.HelmholtzDensityFilterPlan(
    scalar_disc, "rho", 3.0 * h, design_mask
).prepare()
bc_blend = phx.geometry.ImplicitBoundaryPatchBlend(
    preserved_patch_bvh, inner_radius=h, outer_radius=3.0 * h, profile="cubic_smoothstep"
)
design = sm.ImplicitShapeTopologyDesign(
    state_residual,
    load_cases,
    helmholtz,
    sm.MaterialInterpolation(youngs_modulus, minimum=1e-4, penalty=3.0),
    volume_fraction=0.5,
    state_solver=state_solver,
    reference_coordinates=node_coords,
    reference_sdf=initial_sdf,
    bc_patch_blend=bc_blend,
    nucleation_policy=sm.HiddenPhiNucleationPolicy(
        heaviside_bandwidth=2.0 * h,
        nucleation_threshold=0.5,
        reinitialize_interval=5,
        subresolution_rollback=True,
    ),
    trust_policy=phx.geometry.SurfaceDistanceTrustPolicy(max_percentile_distance=h),
    mode="coupled_shape_topology",
)

# Route A: dual-field bisection + void nucleation + periodic reinitialization & rollback
result = sm.solve_implicit_shape_topology(
    design,
    initial_sdf,
    initial_state,
    steps=20,
    step_size=0.05,
    reinitializer=reinitializer,
    surface_extractor=surface_extractor,
    resolution_auditor=resolution_auditor,
)

# Route B: globally convergent MMA on the lowered canonical StateDesignProblem
state_problem = design.as_state_design_problem(
    sdf_bounds=phx.optim.Bounds(-1.0, 1.0),
    phi_bounds=phx.optim.Bounds(0.0, 1.0),
)
gcmma_result = phx.optim.solve_state_design(
    state_problem,
    initial_state,
    (initial_sdf, initial_phi),
    method=phx.optim.ReducedMMA(
        policy=phx.optim.MMAPolicy(globalization="gcmma", move_limit=0.15)
    ),
    termination=phx.optim.OptimizationTermination(maximum_steps=20),
)
```

## Periodic cell homogenization

`PeriodicCellProblem(mesh, physics="conductivity" | "elasticity")` solves cell
problems on a periodic tetrahedral quotient mesh (a `CellMesh` with
`PeriodicMeshTopology` over a fully periodic `PeriodicCell`, for example the
certified TPMS quotient fill). The unknown is a P1 fluctuation on the vertex
orbits (`phydrax.discretization.fem.PeriodicSimplexSpace`), so lifted copies
share one coordinate exactly and the fluctuation is periodic by construction.
The unit macroscopic loads are `PeriodicHomogenizationCase`s: three unit
gradients for conductivity, and six unit Voigt strains (engineering shear) for
elasticity. Unmeshed pores carry zero flux.

The stiffness is assembled on the fixed quotient pattern
(`PeriodicSimplexOperatorPattern`), whose supernodal Cholesky plan is computed
once. Each `solve` refreshes the numeric factor once and solves every case as
one multi-column right-hand side. The constant (rigid-translation) null space of
each connected quotient component is removed by pinning that component's lowest
orbit DOF to zero. Effective tensors do not depend on this gauge. Elasticity
refuses a component that winds along fewer than two lattice directions: its
periodic rigid rotations would be further null modes.

`PeriodicHomogenizationResult` carries:

- the averaged-flux effective tensor, `(3, 3)` or Voigt `(6, 6)`;
- the energy-form tensor, with their disagreement (`energy_defect`) and the
  tensor asymmetry (`symmetry_defect`), both relative to the Voigt average of
  the material;
- one `hill_mandel_evidence` audit per case, where the cell-averaged
  microscopic power must equal the macroscopic power and the relative periodic
  equilibrium residual must vanish;
- the solve status.

`cubic_symmetry_defect` measures the distance to the cubic form, and to the
isotropic form for conductivity. It is reported, never imposed.

The oracle tests check:

- a homogeneous cell returns its material;
- two-phase laminates match the series/parallel conductivities and the exact
  layered stiffness, strictly inside the Voigt–Reuss bounds;
- symmetric Schwarz P composites are cubic and lie inside the
  Hashin–Shtrikman bounds.

Permeability is not provided: no periodic Stokes cell-problem owner exists.

`PeriodicCellProblem.solve_realization(material, realization)` consumes a
fixed-topology lattice design realization
(`phydrax.meshing.prepare_periodic_implicit_realization`). Its level, sheet
half-width and per-axis cell scale are `DesignState` parameters, and
`jax.grad`/`jax.jacfwd` of the effective tensor and volume fraction
differentiate through the factored operator.

Each realization returns its `status`, and consumers must check it. A
certified critical-gap exit, a sign-pattern change, an inverted cell, or a
projection failure is an event: it sets `refresh_required` and poisons every
derivative with NaN. On the host, `realization.require_sensitivities()` raises
`PeriodicImplicitRealizationEventError` for such a realization.

## Accepted-step boundary

`FiniteElementAcceptedStepSchedule` promotes fields and material trials exactly
once after acceptance. Rejected attempts preserve the previous fields,
material version, schedule cursor, and topology identity. When the accepted
state has materials, an accepted candidate must retain the same sites, model
layouts, versions, and committed values; only trial values may change before
promotion. Local mesh changes use `FiniteElementTopologyTransaction`; candidate
transfer or certification failure retains the accepted mesh and state.

Cell-based material sites use `MaterialSiteId.for_cell_quadrature` with a
stable domain identity, global cell ID, quadrature-rule identity, and stable
reference-site identity. The reference-site identity is not a local quadrature
ordinal, so reordering a rule does not change site identity.
`MaterialSiteOwnership(entries, part_count=...)` declares the global
site-to-rank table independently for source and target placements. Its
fingerprint binds the required positive partition count as well as every site
and owner. An owner-bound `MaterialIntegrationPlan` and its transactions must
cover exactly the sites assigned to their rank; an in-range rank with no
assigned sites may have an empty plan and transaction, while an out-of-range
rank is invalid. Site identity and placement do not by themselves define
refinement transfer.
Material checkpoint payloads bind and restore both committed and pending trial
values with their state versions; rollback remains an explicit operation.

Owner-local topology transactions require source and target material plans whose
site placements match the owned cells and whose restart layouts use
`OWNED_SITES`. Fixed-topology repartition migrates each site's committed and
trial values and version to its new owner. Refinement requires an explicit
material-transfer policy; the transaction validates the target plan and
publishes fields, banks, and materials together only after certification.
Named `payload_transfers` can supply topology actions for history fibers that
do not obey their associated FE field's default transfer semantics.

The cold owner-local qualification includes independent tetrahedral cone
domains with native Newmark/J2 dynamics. It compares producer-side uninterrupted
evolution with a fresh reader after refinement and changed placement, while
retaining the separate periodic P1/P0 conservation and live-family checks.

## Design-dependent fixed-topology geometry

`FiniteElementMeshMotionPlan` realizes one accepted full-dimensional P1/Q1 mesh
under a fixed boundary-coordinate provider. Every `realize` call requires a nonempty
caller-owned `numeric_version` for the proposed coordinate state; that value
participates in runtime identity and is never inferred from coordinates.
Boundary motion is extended to interior vertices along the policy's
`FiniteElementMeshMotionRoute` (harmonic, stiffened elasticity, Winslow, MMPDE, or
prescribed) and accepted only when provider, route solve, displacement, finiteness,
and signed corner-Jacobian evidence pass. An invalid trial returns the base runtime
but remains inadmissible.

Every route solves for the interior displacement divided by the largest prescribed
boundary displacement; `FiniteElementMotionExtensionResult.displacement_scale` reports
that scale, and `residual_norm` is the route residual in unnormalized units. The
solve's relative tolerance and absolute floor (and the nonlinear step criteria)
therefore act on an O(1) problem: a 1e-9 move converges like a unit move on the
linear routes, and a 1e-5 move on every route, instead of failing against a fixed
absolute floor. At moves of order 1e-10 of the coordinate scale, the Winslow
residual, which is evaluated in absolute coordinates, reaches rounding first and
reports a failed status.

`FiniteElementMotionExtension(..., periodic_vertex_pairs=(kept, twin, translation))`
solves every route on the quotient of a lifted periodic patch, where `twin[i]` is
`kept[i]` at a lattice image. Each twin class has one displacement unknown, the
element tensors keep their lifted cell geometry, and lattice copies of a seam edge
enter the harmonic graph once. Moved twins therefore stay exact lattice copies.
Pairs that are not lattice translates are refused at preparation. Boundary
displacements that disagree within one class make `extend` report failure.

PDE-constrained workflows must recompute the realization from the same design in
the residual, objective, `state_admissibility`, and `state_realization` callables.
Connectivity changes terminate the current topology epoch. See
[Differentiable fixed-topology geometry](guides_differentiable_geometry.md).

## Current scope

These workflows are single-device. Deformable contact currently uses a host
sweep-and-prune/nonlinear loop with JAX-local energies and supports certified
simplex inversion bounds only for nodal T3/T4 fields. Candidate capacity and
topology changes require an accepted host boundary. XFEM currently classifies
fitted T3 cells against one fixed two-dimensional crack segment. Topology
decisions, retry branches, active sets, and crack propagation are not
advertised as smooth operations.
