# Finite elements

## Canonical form elements

`form_element` declares a `FormValueSpec`, not independently chosen mapping and
conformity strings. Scalar, circulation, flux, density and component proxies
retain their declared degree/twist. In 2-D degree1, circulation and flux are
different explicit representations. Physical flux and density boundaries declare
twist; density uses signed determinant for untwisted and absolute determinant for
twisted maps. Ordinary scalar `discontinuous_element` remains a zero-form.
Full-family complexes admit top polynomial order≥0: the minimal order0 sequence
is P_nΛ0 → … → P_0Λn. Trimmed/tensor-trimmed complexes require order≥1.
An individual full `form_element` likewise admits its own polynomial order≥0.


`FiniteElementDeRhamComplex` supplies exact sparse d and metric-only sparse Gram
Hodges. Material/constitutive operators are separate weighted coordinate forms.
Use `hilbert_complex(boundary=...)` for degree vector spaces and linear operators.
`constitutive_operator(k, coefficient, boundary=...)` assembles a separate
weighted coordinate form: admitted real SPD material forms may be certified,
while complex lossy forms remain uncertified. `coefficient_dtype` complexifies
field coordinates/operators without changing real geometry or metric Hodges;
`FiniteElementPlan` propagates the same explicit dtype choice.
`reconstruction(k)` returns native `PreparedFieldReconstruction`, including
homogeneous multiblock support. `trace_complex_map(boundary_mask=...)` binds an
explicit topological facet mask and its outward-oriented entity closure. Trace
map, boundary-complex, degree-space and differential identities include the
parent realization, selected entity/DOF indices in canonical order and induced
orientation. Repeating a selection preserves those identities; equal-dimensional
patches with different selected facets are incompatible, including for prepared
operators and harmonic artifacts. Restricted relative spaces likewise retain
their parent-complex and ordered active-coordinate identity.

Declared `DiscreteFieldSpace.form_type` checks H1 degree0, H(curl) degree1 and
H(div) degree n−1. Generic intermediate-degree forms use `"HLambda"`;
L2/discontinuous/unrestricted/HLambda admit any declared degree. Conformity
therefore does not silently reinterpret every discontinuous field as density.


`transfer(target, /, *, parent_cells=None)` returns a `ComplexMap` for same-mesh
p transfer or nested h transfer with an explicit target-cell→source-cell parent
relation. Nested admission checks designated-parent containment, exact moments
and commutation. A measure sum alone does not certify global nonoverlap/coverage;
the topology transaction owns separate coverage evidence. Nonnested remeshing
is refused, not inferred from equal dimensions.


Mesh admission includes `CellMesh.from_simplices(..., dimension=...)` for
full-dimensional affine `simplex:N`, including intervals. Generic tensor meshes
are dimension1–3 even though standalone `tensor:N` bases admit n-D.
Reconstruction uses exact membership/exterior-distance queries, not an invented
box or an integration-measure guarantee. Warped hexahedral geometry needs an
explicit curved witness; planar-face hex and quadrilateral regions are native.


::: phydrax.discretization.fem.form_element

`FormBasis` retains exact polynomial coefficients, canonical entity moments and
permutation maps. Tensor-trimmed moments are product functionals: scalar interval
endpoints plus interior P_(r−2) moments, and degree1 P_(r−1) interval moments.
Higher-order moments are not silently substituted by segmented nodal integrals.
Tensor basis admission reuses one-dimensional moment-dual factors prepared with
the native rank-checked QR owner. Scalar interior factors retain their endpoint
bubble, and compiled values/derivatives use separable shifted-Legendre products,
not a global monomial Vandermonde. The complete monomial coefficient artifact
remains available for polynomial interchange; it is not the tensor evaluation
representation. Equal-order exterior derivatives use the exact interval Stokes
map in canonical component/entity order. Cube pullbacks apply the same
functional densities to the stable product tabulation.
`functional_weights_at(entity_vertices, entity_points, quadrature_weights)`
evaluates the actual entity polynomial densities on caller-declared cubature.
Lowest-order scalar vertices and circulation incidence remain canonical.

::: phydrax.discretization.fem.FormBasis


::: phydrax.discretization.fem.FormFieldReconstructionKernel


## Mesh, selections, and reference elements

::: phydrax.discretization.CellBlock

---

::: phydrax.discretization.CellMesh

---

::: phydrax.discretization.EntitySelection

---

::: phydrax.discretization.FiniteElementSpec

---

::: phydrax.discretization.lagrange_element

---

::: phydrax.discretization.discontinuous_element


## Fields, geometry, and preparation

::: phydrax.discretization.CellGeometrySpec

For equations posed on a retained source surface rather than its faceted
carrier, construct `SurfaceFiniteElementGeometry.from_result(result, source_query)`
and pass it as `source_surface` to `FiniteElementPlan`. The binding proves the
current source restrictions, cell admissibility, and pointwise agreement of
neighboring cell traces. Physical quadrature points, Jacobians, and metric factors
use this source map in both assembled and local variational actions.

`coordinate_spec` remains the independently retained mesh carrier; it is not
replaced by flattened parameter coordinates. The source-surface route currently
accepts triangular cells and untwisted, identity-mapped H1 P1 fields with scalar
reference bases. Changed carrier coordinates or source-map data invalidate the
binding. Source-surface facet quadrature and geometry differentiation are
explicitly unsupported; state-only differentiation remains available. Source
geometry fidelity and PDE discretization error remain separate scientific claims.

Affine parameter charts retain their exact rational semantics; directed
coefficient-rounding bounds describe their floating-point realization separately.
Pole and cross-patch continuity is not inferred from matching vertex coordinates.
Admitted source-bound sphere and torus maps use radial and normal-fiber charts,
respectively, with independent embedding and degree/coverage proofs. Capped
cylinder maps use proved circle-rim fans and matching native rim parameters.
These routes require their actual source and topology premises; surface names
or approximately equal dimensions do not establish admission.

A circle-fan apex has a physical point value but no unique Jacobian. Use
`evaluate_points` for point values, including apex degrees of freedom; derivative
evaluation at that apex is refused rather than replaced with a fabricated tangent.

::: phydrax.discretization.SurfaceFiniteElementGeometry

---

::: phydrax.discretization.FiniteElementFieldSpec

---

::: phydrax.discretization.FiniteElementDofMap

---

::: phydrax.discretization.FiniteElementRuntimeData

---

::: phydrax.discretization.FiniteElementPlan

---

::: phydrax.discretization.FiniteElementDiscretization

---

::: phydrax.discretization.IntegrationDomain

---

::: phydrax.discretization.FiniteElementPrecisionPolicy

## Masked capacity layouts

`MaskedFiniteElementPlan` is the static P1 Lagrange plan of one `MaskedSimplexMesh`
capacity bucket; its `plan_id` depends on the family, degree, layout signature, and
precision policy only. `assemble_masked_finite_element` is a module-level compiled
entry: every layout of one signature, whatever its active counts or topology, reuses
one executable. Mass and stiffness act on `(vertex_capacity,)` vectors over one edge
relation of cell routes valid on active cells plus identity routes valid on inactive
vertex slots, so padding DOFs are pinned: operators stay square and nonsingular on
padding, and solves and transpose actions keep the capacity shape. Masked layouts
carry vertex DOFs only, so degrees other than 1 are rejected.
`constrain_masked_dofs` pins a traced DOF mask (for example `boundary_dofs`) through
identity rows and columns with a static route capacity, giving the homogeneous
Dirichlet operator.

::: phydrax.discretization.MaskedFiniteElementPlan

---

::: phydrax.discretization.MaskedFiniteElementSystem

---

::: phydrax.discretization.assemble_masked_finite_element

---

::: phydrax.discretization.constrain_masked_dofs

## Field views and point evaluation

Discrete field views are shared by every discretization family; the finite-element
factory prepares one from native tabulation, oriented DOF routes, and an inverse
cell map.

::: phydrax.discretization.fem.prepare_finite_element_field_reconstruction

---

::: phydrax.discretization.fem.FiniteElementFieldReconstructionKernel

---

::: phydrax.discretization.fem.prepare_finite_element_point_interpolation

---

::: phydrax.discretization.fem.PreparedFiniteElementPointInterpolation

---

::: phydrax.discretization.fem.prepare_finite_element_side_trace

---

::: phydrax.discretization.FiniteElementDiscretization.prepare_side_trace

---

::: phydrax.discretization.fem.reference_facet_embedding

---

::: phydrax.discretization.PreparedFieldReconstruction

---

::: phydrax.discretization.DiscreteFieldFunctionView

---

::: phydrax.discretization.DiscreteFieldEvaluator

---

::: phydrax.discretization.AbstractFieldReconstructionKernel

---

::: phydrax.discretization.FieldTracePolicy

---

::: phydrax.discretization.FieldSideBinding

---

::: phydrax.discretization.FieldQueryEvidence

---

::: phydrax.discretization.FieldQueryResult

---

::: phydrax.discretization.FieldQueryStatus

---

::: phydrax.discretization.InterpolationTransposeEvidence

## Fixed-topology mesh motion

`FiniteElementMeshMotionPlan` consumes a fixed-route boundary coordinate provider,
extends the boundary displacement to the interior along the policy's
`FiniteElementMeshMotionRoute`, and returns `FiniteElementMeshRealization`. Routes are
`HARMONIC` (graph-Laplacian extension), `LINEAR_ELASTICITY` (finite-element elasticity
with Jacobian stiffening `E = (J_max / J)**chi`), `WINSLOW` (inverse harmonic map with
an inversion barrier), `MMPDE` (steady state of the Huang–Russell moving-mesh PDE for a
`AbstractMeshMonitor` passed to `realize(..., monitor=...)`, relaxation time `tau`), and
`PRESCRIBED`
(the provider realizes every vertex). Linear routes solve matrix-free element tensors
through one prepared Krylov solve; nonlinear routes solve their stationarity equations
through `phydrax.nonlinear` with implicit root derivatives, so realizations are
differentiable in the boundary design and the monitor parameters.
`FiniteElementMotionExtension` is the reusable route owner consumed by fixed-connectivity
finite-volume ALE and variable-patch ALE.
A monitor is a callable PyTree (`AbstractMeshMonitor` subclass): its array fields are the
dynamic parameters and its class and other fields the static structure. Outside an
enclosing trace `extend` runs as one compiled program owned by the extension, so repeated
solves with new boundary or monitor values reuse it and release it with the extension.

`realize(design, numeric_version=...)` requires a nonempty caller-owned identifier for
the proposed numeric coordinate state. That version participates in runtime identity
without changing prepared topology or coordinate layout. Sampled corner-Jacobian
evidence from the shared `MotionValidityPlan`, displacement, boundary-provider, and
route-solver evidence determine acceptance inside the compiled step; rejected proposals
expose the base runtime and remain explicitly rejected. `certify(coordinates)` is the
host-epoch Bernstein certificate of a moved state.

::: phydrax.discretization.FiniteElementMeshMotionPlan

---

::: phydrax.discretization.FiniteElementMeshMotionPolicy

---

::: phydrax.discretization.FiniteElementMeshMotionRoute

---

::: phydrax.discretization.FiniteElementMotionExtension

---

::: phydrax.discretization.FiniteElementMotionExtensionResult

---

::: phydrax.discretization.AbstractMeshMonitor

---

::: phydrax.discretization.FiniteElementMeshRealization

---

::: phydrax.discretization.MotionValidityPlan

---

::: phydrax.discretization.MotionValidityPolicy

---

::: phydrax.discretization.MotionValidityEvidence

## Constraints

::: phydrax.linalg.ConstraintMap

---

::: phydrax.discretization.FiniteElementDirichletConstraint

---

::: phydrax.discretization.dirichlet_constraint

---

::: phydrax.discretization.affine_dof_constraint

## Weak forms and execution

::: phydrax.equations.coefficient

---

::: phydrax.equations.DiffusionAction

---

::: phydrax.equations.MassAction

---

::: phydrax.equations.SourceAction

---

::: phydrax.equations.BoundaryLoadAction

---

::: phydrax.equations.CellResidualAction

---

::: phydrax.equations.LocalFunctionalAction

---
::: phydrax.equations.CellEnergyAction

---


::: phydrax.equations.CellBilinearAction

---

::: phydrax.equations.InteriorFacetAction

---

::: phydrax.equations.FiniteElementForm

---
::: phydrax.equations.FiniteElementFunctional

---


::: phydrax.equations.compile_finite_element_functional

---

::: phydrax.equations.finite_element_form_from_functional

---

::: phydrax.equations.FiniteElementExecutionContext

---

::: phydrax.equations.FiniteElementExecutionPolicy

---

::: phydrax.equations.CompiledFiniteElementProblem

---

::: phydrax.equations.CompiledFiniteElementProblem.prepare_conormal_flux

---

::: phydrax.equations.CompiledFiniteElementProblem.prepare_pointwise_flux

---

::: phydrax.equations.CompiledFiniteElementProblem.certify_flux_stability

---

::: phydrax.equations.CompiledFiniteElementProblem.prepare_mass

---

::: phydrax.equations.PreparedFiniteElementMass

---

::: phydrax.equations.CompiledFiniteElementProblem.boundary_impositions

---

::: phydrax.equations.compile_finite_element_problem

---

::: phydrax.equations.fem.SIPGPenaltyPolicy

---

::: phydrax.equations.fem.sipg_poisson_form

---

::: phydrax.equations.fem.solve_hdg_poisson

## Trace-inverse stability

`certify_trace_inverse` solves the local generalized Hermitian pencils
`(B_F, A_K)` on the complement of a certified `K`-dimensional cell energy
kernel, returning `TraceInverseEvidence` with the sharp constant
`C_F = max ||q(v)||^2_{L2(F)} / a_K(v, v)`, `cell_multiplicity`,
`relative_residuals`, `kernel_dimension`, and `rank_deficient_facets`.
`moments=None` (or shape `(F, 0, L)`) certifies a strictly positive definite
cell energy (`K = 0`), `(F, L)` certifies scalar constants (`K = 1`), and
`(F, K, L)` certifies general `K`-dimensional kernels such as 2D (`K = 3`) or
3D (`K = 6`) linear-elasticity rigid-body modes constructed by
`rigid_body_moment_rows`. The cell energy kernel is solved first, and
non-PSD energies, sliver rank deficiencies (`k_obs > K`), missing kernel modes
(`k_obs < K`), rank-deficient or kernel-blind moments, and nonzero kernel
fluxes are refused fail-closed.

::: phydrax.discretization.TraceInverseEvidence

---

::: phydrax.discretization.certify_trace_inverse

---

::: phydrax.discretization.rigid_body_moment_rows

## Exterior Nitsche and ghost-penalty actions

`ExteriorNitscheAction` imposes consistent weak Dirichlet, sliding, and
oblique-roller boundary conditions on scalar or rank-1 vector H1 fields across
three mutually exclusive `NitscheGeometryMode` routes: `"exterior_facet"`
(body-fitted 2D/3D facets), `"embedded_surface"` (sharp CutFEM interfaces
backed by `EmbeddedSurfaceQuadrature`), and `"diffuse_domain"` (regularized
boundary bands backed by `DiffuseDomainPlan` and a nodal `diffuse_sdf`).
`ExteriorNitscheVariant` selects `"symmetric"` (`theta = 1`), `"incomplete"`
(`theta = 0`), or `"nonsymmetric"` (`theta = -1`); `NitscheSymmetryTangentMode`
selects `"exact"` or `"stop_gradient"` linearization of the symmetry term; and
`NitscheNormalProjector` (`normal_projector`) builds `"full"`, `"normal"`, or
`"tangential"` projectors from unit outward normals. `diffusion_nitsche_flux`
and `linear_elasticity_nitsche_flux` provide built-in conormal flux evaluators
following the `(..., coord, comp)` vector-gradient convention of
`CellResidualAction`.

`GhostPenaltyFacetAction` adds interior-facet normal-gradient jump
stabilization (`order=1`) on cut-adjacent facets for scalar and vector H1
CutFEM fields, assembling an exact symmetric positive semidefinite sparse
tangent with coupled owner/neighbor facet blocks.

::: phydrax.equations.ExteriorNitscheAction

---

::: phydrax.equations.ExteriorNitscheVariant

---

::: phydrax.equations.NitscheSymmetryTangentMode

---

::: phydrax.equations.NitscheProjectorMode

---

::: phydrax.equations.NitscheGeometryMode

---

::: phydrax.equations.NitscheNormalProjector

---

::: phydrax.equations.normal_projector

---

::: phydrax.equations.diffusion_nitsche_flux

---

::: phydrax.equations.linear_elasticity_nitsche_flux

---

::: phydrax.equations.GhostPenaltyFacetAction

## Nonlinear CSR tangent assembly

`plan_finite_element_tangent`, `refresh_finite_element_tangent`,
`assemble_finite_element_tangent`, and
`CompiledFiniteElementProblem.assemble_tangent` assemble exact sparse CSR
Jacobians `dR/du` directly from element and facet local Jacobians without
forming dense global matrices. Supported actions include linear cell actions
(`DiffusionAction`, `TensorDiffusionAction`, `MassAction`,
`CellBilinearAction`), nonlinear `CellResidualAction`, `CellEnergyAction`,
`LocalFunctionalAction` (on cell domains), `ExteriorNitscheAction`, and
`GhostPenaltyFacetAction`, including embedded quadrature rules and multi-field
coupled forms. `PreparedFiniteElementTangent` caches the symbolic
`SparseAssemblyPlan` and optional `PreparedConstraintReduction` so subsequent
Newton iterations refresh only numeric entries in `O(nnz)` via
`refresh_finite_element_tangent`, reducing both strong Dirichlet selections
and general structurally sparse multipoint constraints (`P^T K(u) P`) sparsely
onto the reduced state space.

::: phydrax.equations.CompiledFiniteElementProblem.assemble_tangent

---

::: phydrax.equations.PreparedFiniteElementTangent

---

::: phydrax.equations.plan_finite_element_tangent

---

::: phydrax.equations.refresh_finite_element_tangent

---

::: phydrax.equations.assemble_finite_element_tangent

## Volumetric stabilization and spatial moduli

`FiniteElementVolumetricStabilizationPlan` selects cell-averaged small-strain
B-bar (`"b_bar"`, Hughes 1980), blended finite-strain F-bar (`"f_bar"`,
de Souza Neto et al. 1996, with `f_bar_blend` in `[0, 1]`), or unstabilized
(`"none"`) kinematics via `FiniteElementVolumetricStabilizationKind`.
`FBarHyperelasticKernel` evaluates F-bar compressible Neo-Hookean residuals
for `"coupled_log"` and `"decoupled_isochoric"` formulations, mapping
inadmissible or inverted quadrature points (`J_q <= 0`, `J_0 <= 0`, or
`J_bar <= 0`) to `NaN` without repairing them and refusing `"b_bar"` for
finite-strain solids. `SpatialNeoHookeanModuli` parameterizes spatially
varying shear modulus and either Lamé lambda or bulk modulus
(`NeoHookeanSecondModulusKind`) through `VariationalCoefficient` instances.

::: phydrax.equations.FiniteElementVolumetricStabilizationKind

---

::: phydrax.equations.FiniteElementVolumetricStabilizationPlan

---

::: phydrax.equations.NeoHookeanSecondModulusKind

---

::: phydrax.equations.SpatialNeoHookeanModuli

---

::: phydrax.equations.FBarHyperelasticKernel

---

::: phydrax.equations.fem.linear_elasticity_form

## Local-action IR and high order

::: phydrax.equations.fem.LocalActionIR

---

::: phydrax.equations.fem.FiniteElementActionIR

---

::: phydrax.equations.fem.WorksetProgram

---

::: phydrax.discretization.fem.ReferenceNodalFamily

---

::: phydrax.discretization.fem.TensorProductTabulation

---

::: phydrax.discretization.fem.SumFactorizationPlan

---

::: phydrax.discretization.fem.QuadratureChunkPolicy

---

::: phydrax.sparse.ElementTensorOperator

---

::: phydrax.equations.fem.PartialAssemblyOperator

---

::: phydrax.equations.fem.TensorProductPartialAssemblyOperator

---

::: phydrax.integration.GaussLobattoLegendreRule

---

::: phydrax.discretization.fem.PreparedFiniteElementReference

---

::: phydrax.equations.VariationalCoefficient

---

::: phydrax.equations.FiniteElementMassPolicy

## Tensor SBP and DGSEM

::: phydrax.discretization.fem.TensorGLLSBPPlan

---

::: phydrax.discretization.fem.ElementLocalSBPReport

---

::: phydrax.discretization.fem.MappedTensorMetricPlan

---

::: phydrax.equations.fem.DGSEMConservationMethodPlan

---

::: phydrax.equations.fem.DGSEMSampledFluxCompatibilityEvidence

---

::: phydrax.equations.fem.sample_dgsem_flux_compatibility

## High-order hierarchy, mortars, and hp

::: phydrax.discretization.fem.FiniteElementPTransfer

---

::: phydrax.discretization.fem.FiniteElementPMultigridPlan

---

::: phydrax.discretization.fem.TensorFastDiagonalizationBuilder

---

::: phydrax.discretization.fem.FiniteElementPatchPreconditionerBuilder

---

::: phydrax.discretization.fem.FiniteElementMortarPlan

---

::: phydrax.discretization.fem.FiniteElementHPTransaction

---

::: phydrax.discretization.fem.FiniteElementHPEpoch

---

::: phydrax.discretization.fem.FiniteElementHPInterfacePlan

---

::: phydrax.discretization.fem.FiniteElementHPDecision

---

::: phydrax.discretization.fem.FiniteElementHPCondensationPlan

---

::: phydrax.discretization.fem.FiniteElementHPMultigridPlan

---

::: phydrax.discretization.fem.FiniteElementHPPartitionPlan

---

::: phydrax.equations.fem.DGSEMMortarCompatibilityCertificate

---

::: phydrax.equations.fem.certify_dgsem_mortar_compatibility

---

::: phydrax.discretization.fem.FiniteElementPartitionWorksetPlan

---

::: phydrax.discretization.fem.DistributedFiniteElementMortarPlan

## High-order conservation

::: phydrax.discretization.fem.FiniteElementBoundarySet

---

::: phydrax.discretization.fem.FiniteElementPeriodicTransform

---

::: phydrax.equations.fem.DGSEMConservationMethodPlan

---

::: phydrax.equations.fem.NodalDGConservationMethodPlan

---

::: phydrax.equations.fem.EntropyStableDGPlan

---

::: phydrax.equations.fem.EntropyFilterPlan

---

::: phydrax.equations.fem.ViscousDGPlan

---

::: phydrax.equations.fem.ConservativeSubcellPlan

---

::: phydrax.equations.fem.ConservationCorrectionLadderPlan

---

::: phydrax.discretization.fem.FiniteElementGeometryQualityEvidence

---

::: phydrax.equations.fem.FiniteElementGeometrySnapshot

---

::: phydrax.equations.fem.ConservativeRemapPlan

---

::: phydrax.discretization.fem.FiniteElementMeshImport

---

::: phydrax.discretization.fem.CostAwareFiniteElementPartition

---

::: phydrax.discretization.fem.FiniteElementDistributedPhasePlan
## Complete spectral hp

::: phydrax.discretization.fem.AnisotropicHPattern

---

::: phydrax.discretization.fem.FiniteElementDeRhamComplex

---


::: phydrax.discretization.fem.HybridReferenceFamily

---


::: phydrax.discretization.fem.PersistentSemanticCache

---




::: phydrax.solver.HPNewtonKrylovBuilder

---

::: phydrax.solver.FrozenHPAdjointSchedule

## Materials and local algebra

Integration-site laws implement the `MODEL`-authority slot
`AbstractConstitutiveModel`; local constitutive roots implement
`AbstractLocalImplicitMaterial`. `ConstitutiveModel` and `LocalImplicitMaterial`
are fixed analytic implementations (FIXED wherever they are held).
`LearnedConstitutiveModel` and `LearnedLocalImplicitMaterial` hold a learned model
as a trainable child bound to the slot; construction admits only models with first
input and parameter derivatives, classical `C^1` value regularity, deterministic
randomness, and a declared precision contract. A learned law's per-site
`AdmissibilityHeader` marks out-of-support or nonfinite sites (and an unresolved
learned local root) invalid; such sites keep their primal response while their
derivatives, including the consistent tangent, are NaN. `MaterialIntegrationPlan`
is neutral, so a learned law trains through it and implicit mechanics
differentiates it by the implicit function theorem.

::: phydrax.equations.AbstractConstitutiveModel

---

::: phydrax.equations.ConstitutiveModel

---

::: phydrax.equations.LearnedConstitutiveModel

---

::: phydrax.equations.ConstitutiveResponse

---

::: phydrax.equations.MaterialState

---

::: phydrax.equations.MaterialTransaction

---

::: phydrax.equations.fem.AbstractLocalImplicitMaterial

---

::: phydrax.equations.fem.LocalImplicitMaterial

---

::: phydrax.equations.fem.LearnedLocalImplicitMaterial

---

::: phydrax.equations.fem.FiniteElementAuxiliaryEvaluation

---

::: phydrax.equations.fem.CoordinateObservation

---

::: phydrax.equations.fem.FiniteElementLeastSquaresObjective

---

::: phydrax.linalg.LocalEliminationPlan

---

::: phydrax.discretization.HDGTraceSpace

---

::: phydrax.discretization.HDGCondensationPlan

## Hierarchy and embedding




::: phydrax.discretization.FiniteElementTopologyTransfer

---

::: phydrax.discretization.FiniteElementL2Projection

---

::: phydrax.discretization.PreparedL2ProjectionTarget

---

::: phydrax.discretization.prepare_l2_projection_target

---

::: phydrax.discretization.refresh_l2_projection_target

---

::: phydrax.discretization.prepare_l2_projection_transfer

---

::: phydrax.solver.FiniteElementAcceptedState

---

::: phydrax.solver.FiniteElementAcceptedFieldLayout

---

::: phydrax.solver.FiniteElementAcceptedStepSchedule

---

::: phydrax.solver.FiniteElementTopologyTransaction

---

::: phydrax.solver.FiniteElementRestartManifest

---

::: phydrax.solver.FiniteElementResult

---

::: phydrax.solver.FiniteElementRunConfiguration

---

::: phydrax.solver.FiniteElementSolveDiagnostics

---

::: phydrax.discretization.FiniteElementErrorEstimate

---

::: phydrax.discretization.EmbeddedQuadrature

---

::: phydrax.discretization.FiniteElementEnrichment

---

::: phydrax.discretization.MultiscaleFiniteElementBasis

---

::: phydrax.discretization.PartitionedFiniteElementDofMap

---

::: phydrax.discretization.FiniteElementHaloPlan

---

::: phydrax.discretization.write_finite_element_field

## Unfitted CutFEM, diffuse domains, and pre-solve diagnostics

Unfitted finite-element preparation exposes two explicit formulations
(`UnfittedFormulationKind`) with truthful `SharpMeasureFidelity` reporting:

- **Sharp CutFEM (`"sharp_cut"`)**: `prepare_cut_finite_element_plan` clips
  2D/3D linear P1/Q1 cells (`triangle`, `quadrilateral`, `tetrahedron`,
  `hexahedron`) onto the active region under `LevelSetSignConvention`
  (`"negative_inside"` or `"positive_inside"`) via exact piecewise-linear
  simplex clipping. It returns `CutFiniteElementPlan` with per-cell
  `CutCellStatus` (`EXTERIOR`, `CUT`, `INTERIOR`), `active_cells`,
  `cut_cells`, `volume_fractions`, static-capacity-bucketed
  `EmbeddedQuadrature` (`volume_quadrature`) and `EmbeddedSurfaceQuadrature`
  (`surface_quadrature`), and a cut-adjacent interior `ghost_facet_domain`.
  Nodal level sets carry `SharpMeasureFidelity.EXACT`; callable level sets
  carry `SharpMeasureFidelity.CERTIFIED_BOUNDED_ERROR` when `enclosure_bound`
  is supplied and `SharpMeasureFidelity.UNQUALIFIED` otherwise.
  `EmbeddedQuadratureBucket`, `bucket_embedded_quadrature`, and
  `bucket_embedded_surface_quadrature` provide deterministic static-shape
  packing for variable per-cell rules.
- **Diffuse domain (`"diffuse_domain"`)**: `DiffuseDomainPlan` configures
  regularized `"tanh"` or `"cosine"` (`DiffuseProfileKind`) Heaviside/Dirac
  profiles, `minimum_density`, and normal renormalization (`normal_epsilon`),
  always carrying `SharpMeasureFidelity.UNQUALIFIED` and refusing sharper
  fidelity claims. `evaluate_diffuse_fields` and
  `evaluate_diffuse_fields_at_points` evaluate `DiffuseQuadratureFields`
  (`sdf_values`, `sdf_gradients`, `heaviside`, `dirac`, `outward_normals`,
  `normal_defined`) in pure JAX.

`trim_inactive_cells` compacts active cells and referenced vertices into a
`TrimmedMeshPlan` preserving source-to-trimmed index lineage.
`prune_phantom_hp_slaves` compacts an `FiniteElementHPTraceConstraintPlan`
onto active DOFs while failing closed if any surviving slave retains a nonzero
dependency on an inactive master DOF.

Pre-solve unfitted diagnostics verify Dirichlet well-posedness and geometric
resolution before assembly: `certify_support_rigid_modes` solves the centered,
length-normalized rigid-body Gram matrix `G = sum_q w_q R(x_q)^T P_D(x_q) R(x_q)`
in pure JAX via `DenseEigh` and returns `SupportRigidModeEvidence`;
`audit_unfitted_resolution` runs deterministic host-side BVH-accelerated
Möller–Trumbore ray casting (wall thickness along `-n`, crevice gap along
`+n`), exact BVH inter-patch load-to-support distance, support-area checks,
and 3D degree-2 rigid-mode certification, returning
`UnfittedResolutionEvidence` with bitmask `UnfittedResolutionStatus`.

::: phydrax.discretization.EmbeddedSurfaceQuadrature

---

::: phydrax.discretization.EmbeddedQuadratureBucket

---

::: phydrax.discretization.bucket_embedded_quadrature

---

::: phydrax.discretization.bucket_embedded_surface_quadrature

---

::: phydrax.discretization.UnfittedFormulationKind

---

::: phydrax.discretization.LevelSetSignConvention

---

::: phydrax.discretization.DiffuseProfileKind

---

::: phydrax.discretization.CutCellStatus

---

::: phydrax.discretization.TrimmedMeshPlan

---

::: phydrax.discretization.trim_inactive_cells

---

::: phydrax.discretization.prune_phantom_hp_slaves

---

::: phydrax.discretization.CutFiniteElementPlan

---

::: phydrax.discretization.prepare_cut_finite_element_plan

---

::: phydrax.discretization.DiffuseDomainPlan

---

::: phydrax.discretization.DiffuseQuadratureFields

---

::: phydrax.discretization.evaluate_diffuse_fields

---

::: phydrax.discretization.evaluate_diffuse_fields_at_points

---

::: phydrax.discretization.SupportRigidModeEvidence

---

::: phydrax.discretization.certify_support_rigid_modes

---

::: phydrax.discretization.UnfittedResolutionStatus

---

::: phydrax.discretization.UnfittedResolutionEvidence

---

::: phydrax.discretization.audit_unfitted_resolution

## Tetrahedral H(curl)

`FiniteElementDeRhamComplex` provides tetrahedral degree-one circulation fields,
covariant mapping and native sparse metric/coordinate operators. The exact
sequence and relative PEC restriction use the same exterior protocol as other
form elements; material weights are separate from the metric pairing.

## Deformable skinning and unified rigid/articulated attachments

Barycentric tetrahedral skinning (`TetrahedralSkinningPlan`) and
triangle-surface normal-offset skinning (`SurfaceSkinningPlan`) map coarse
simulation vertices to finer render or collision meshes while guaranteeing exact
virtual-work transpose force pullback (`pullback_skinned_forces`,
`skinning_duality_evidence`). `UnifiedDeformableAttachmentPlan` binds arbitrary
left/right combinations of world, rigid-body, reduced-articulation link,
vertex, triangle-barycentric, and tetrahedron-barycentric anchors with
mass-splitting XPBD/TGS projection and certified action–reaction duality. See
the [XPBD deformables, skinning, and attachments guide](../../guides_xpbd_deformables.md).

::: phydrax.discretization.fem.TetrahedralSkinningPlan

---

::: phydrax.discretization.fem.PreparedTetrahedralSkinning

---

::: phydrax.discretization.fem.SurfaceSkinningPlan

---

::: phydrax.discretization.fem.PreparedSurfaceSkinning

---

::: phydrax.discretization.fem.evaluate_skinned_positions

---

::: phydrax.discretization.fem.pullback_skinned_forces

---

::: phydrax.discretization.fem.compute_area_weighted_vertex_normals

---

::: phydrax.discretization.fem.skinning_duality_evidence

---

::: phydrax.discretization.fem.SkinningDualityEvidence

---

::: phydrax.discretization.fem.DeformableAttachmentAnchorKind

---

::: phydrax.discretization.fem.DeformableAttachmentAnchorSpec

---

::: phydrax.discretization.fem.UnifiedDeformableAttachmentPlan

---

::: phydrax.discretization.fem.PreparedUnifiedDeformableAttachment

---

::: phydrax.discretization.fem.UnifiedAttachmentSideState

---

::: phydrax.discretization.fem.UnifiedAttachmentSidePullback

---

::: phydrax.discretization.fem.UnifiedAttachmentProjectionResult

---

::: phydrax.discretization.fem.UnifiedAttachmentDualityEvidence
