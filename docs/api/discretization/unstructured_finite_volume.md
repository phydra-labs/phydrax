# Unstructured finite volume

## Cell topology and geometry

::: phydrax.discretization.PolygonalConnectivity

---

::: phydrax.discretization.TetrahedralConnectivity
---

::: phydrax.discretization.PolyhedralConnectivity

---

::: phydrax.discretization.PreparedPolyhedralFiniteVolumeGeometry

---

::: phydrax.discretization.prepare_polyhedral_finite_volume_geometry


---

::: phydrax.discretization.UnstructuredFiniteVolumePlan

---

::: phydrax.discretization.UnstructuredFiniteVolumeDiscretization

---

::: phydrax.discretization.UnstructuredFiniteVolumeQualityReport

---

::: phydrax.discretization.FiniteVolumeFaceBlock

---

::: phydrax.discretization.evaluate_unstructured_fv_geometry

## Masked capacity layouts

Device-resident `MaskedSimplexMesh` layouts (triangles in 2-D, tetrahedra in
3-D) are consumed directly through fixed-capacity half-facet routes. Each
physical face is routed exactly once, inactive cells and routes contribute
exactly zero, and every compiled entry is keyed by the layout's capacity
signature, never by its active counts, so refinement within a bucket does not
recompile. `evaluate_masked_fv_conservation` reports the exact source,
boundary-outward, and net-cell content-rate sums through the shared
`ConservationStageLedger`.

::: phydrax.discretization.MaskedFiniteVolumeGeometry

---

::: phydrax.discretization.evaluate_masked_fv_geometry

---

::: phydrax.discretization.masked_fv_flux_divergence

---

::: phydrax.discretization.MaskedFiniteVolumeConservation

---

::: phydrax.discretization.evaluate_masked_fv_conservation

## Hybrid diffusion and surface traces

::: phydrax.discretization.HybridMimeticDiffusion

::: phydrax.discretization.HybridDiffusionBoundary

::: phydrax.discretization.BoundarySurfaceTrace

::: phydrax.discretization.nested_cell_transfer

## Dynamics and boundaries

::: phydrax.discretization.UnstructuredFiniteVolumeMethodPlan

---

::: phydrax.discretization.UnstructuredFiniteVolumeBoundarySet

---

::: phydrax.discretization.PreparedUnstructuredFiniteVolumeDynamics

---

::: phydrax.discretization.UnstructuredFiniteVolumeDiagnostics

## Polynomial and WENO reconstruction

::: phydrax.discretization.CellPolynomialBasis

---

::: phydrax.discretization.CellPolynomialReconstructionPlan

---

::: phydrax.discretization.PreparedCellPolynomialReconstruction

---

::: phydrax.discretization.UnstructuredWENOZReconstructionPlan

---

::: phydrax.discretization.PreparedUnstructuredWENOZReconstruction

## Field views

`prepare_finite_volume_field_reconstruction` exposes cell averages (piecewise
constant, no derivatives), k-exact cell polynomials (exact derivatives up to
their degree), triangle k-exact and WLSQ MUSCL planes, or WENO-Z
reconstructions (branchwise, nonlinear in the cell averages) as
`PreparedFieldReconstruction`s on structured, unstructured, and triangular
finite-volume meshes.

::: phydrax.discretization.prepare_finite_volume_field_reconstruction

---

::: phydrax.discretization.StructuredFiniteVolumeFieldReconstructionKernel

---

::: phydrax.discretization.UnstructuredFiniteVolumeFieldReconstructionKernel

## Face traces

`integration_domain("exterior_facet" | "interior_facet")` on
`FiniteVolumeDiscretization`, `UnstructuredFiniteVolumeDiscretization`, and
`TriangleFiniteVolumeDiscretization` lists faces in the owner's canonical order
and orientation. `prepare_side_trace` publishes a `PreparedTraceAction` whose
descriptor states the face semantics: `representation="cell-average"` repeats
the side cell average at every site; `"face-state"` evaluates a linear
reconstruction through a per-facet gather route with an exact transpose.
`prepare_nonlinear_face_trace` publishes WENO and limited-MUSCL face states
with a linearization at a supplied state and no transpose.

::: phydrax.discretization.PreparedNonlinearFaceTrace

## Implicit and pressure-correction solvers

::: phydrax.solver.FiniteVolumeBackwardEulerPlan

---

::: phydrax.solver.PreparedFiniteVolumeBackwardEulerStep

---

::: phydrax.discretization.PreparedUnstructuredCollocatedOperators

---

::: phydrax.solver.UnstructuredPressureProjectionPlan

---

::: phydrax.solver.UnstructuredPressureCorrectionPlan

## Collocated schemes, boundaries, and pure-gather CSR assembly

::: phydrax.discretization.FaceNormalGradientKind

---

::: phydrax.discretization.ConvectionSchemeKind

---

::: phydrax.discretization.GradientSchemeKind

---

::: phydrax.discretization.GradientLimiterKind

---

::: phydrax.discretization.TemporalSchemeKind

---

::: phydrax.discretization.compute_collocated_face_metrics

---

::: phydrax.discretization.prepare_cell_face_gather_table

---

::: phydrax.discretization.prepare_reconstruct_gram_factors

---

::: phydrax.discretization.interpolate_cell_to_face

---

::: phydrax.discretization.gauss_green_gradient

---

::: phydrax.discretization.cell_limited_gradient

---

::: phydrax.discretization.evaluate_face_normal_gradient

---

::: phydrax.discretization.evaluate_convection_face_weights

---

::: phydrax.discretization.reconstruct_cell_vector

---

::: phydrax.discretization.ddt_flux_correction

---

::: phydrax.discretization.face_flux_courant_number

---

::: phydrax.discretization.BoundaryFaceDim

---

::: phydrax.discretization.SlipDampingMode

---

::: phydrax.discretization.EvaluatedFVBoundaryData

---

::: phydrax.discretization.FVBoundaryContext

---

::: phydrax.discretization.AbstractCollocatedFVBoundary

---

::: phydrax.discretization.FixedValueFVBoundary

---

::: phydrax.discretization.FixedGradientFVBoundary

---

::: phydrax.discretization.ZeroGradientFVBoundary

---

::: phydrax.discretization.RobinFVBoundary

---

::: phydrax.discretization.InletOutletFVBoundary

---

::: phydrax.discretization.TotalPressureFVBoundary

---

::: phydrax.discretization.FixedFluxPressureFVBoundary

---

::: phydrax.discretization.SlipFVBoundary

---

::: phydrax.discretization.SymmetryFVBoundary

---

::: phydrax.discretization.EmptyFVBoundary

---

::: phydrax.discretization.CollocatedFVBoundarySet

---

::: phydrax.discretization.LinearSourceMode

---

::: phydrax.discretization.PreparedFaceCSRAssemblyPlan

---

::: phydrax.discretization.MomentumCouplingData

---

::: phydrax.discretization.AssembledFVSystem

---

::: phydrax.discretization.FVTemporalTerm

---

::: phydrax.discretization.FVConvectionTerm

---

::: phydrax.discretization.FVDiffusionTerm

---

::: phydrax.discretization.FVLinearSourceTerm

---

::: phydrax.discretization.FVExplicitSourceTerm

---

::: phydrax.discretization.UnstructuredFVTerm

---

::: phydrax.discretization.assemble_fv_system

---

::: phydrax.discretization.to_sparse_operator

---

::: phydrax.discretization.to_component_sparse_operator

---

::: phydrax.discretization.relax_matrix

---

::: phydrax.discretization.relax_field

---

::: phydrax.discretization.pin_reference_cell

---

::: phydrax.discretization.pin_cells

---

::: phydrax.discretization.extract_momentum_coupling

---

::: phydrax.discretization.reconstruct_pressure_face_flux

## Persistence and output

::: phydrax.discretization.write_unstructured_fv_archive

---

::: phydrax.discretization.read_unstructured_fv_archive

---

::: phydrax.solver.FiniteVolumeCaseSpec

---

::: phydrax.solver.FiniteVolumeCheckpointPlan

---

::: phydrax.solver.FiniteVolumeOutputPlan

## Motion, remap, embedded boundary, and VOF

::: phydrax.discretization.FixedConnectivityMotionPlan

---

::: phydrax.discretization.UnstructuredConservativeRemapPlan

---

::: phydrax.discretization.prepare_unstructured_conservative_remap

---

::: phydrax.discretization.PreparedUnstructuredConservativeRemap

---

::: phydrax.geometry.NestedGeometryOverlapEvidence

---

::: phydrax.discretization.UnstructuredSecondOrderRemapPlan

---

::: phydrax.discretization.UnstructuredSecondOrderRemapResult

---

::: phydrax.discretization.UnstructuredRemapLimiter

---

::: phydrax.discretization.FiniteVolumeStageEpochTransition

---

::: phydrax.discretization.FiniteVolumeStageEpochTransfer
---

::: phydrax.solver.PreparedUnstructuredSSPRK3Runtime

---

::: phydrax.solver.UnstructuredSSPRK3EpochResult



---

::: phydrax.discretization.EmbeddedBoundaryPlan

---

::: phydrax.discretization.EmbeddedBoundaryMetrics

---

::: phydrax.discretization.UnstructuredVOFPlan

---

::: phydrax.discretization.PLICReconstruction
---

::: phydrax.discretization.VariableSurfaceTensionPolicy

---

### Conservative low-Mach LES

`UnstructuredLowMachLESPlan` is a single-device fixed-conforming 3-D tetrahedral
constitutive transport action with Favre transport and optional static KSGS.
`UnstructuredLowMachLESFixedStepMethod` adds a gauged pressure projection,
forward-Euler predictor/correction, complete pressure/flux restart state, explicit
stability/positivity bounds, and atomic rollback. It refuses 2-D/polyhedral,
periodic/open, moving/coupled, and dynamic/low-Re KSGS routes. See the normative
[LES equations](../equations/les.md#backend-support-and-refusals) and
[LES guide](../../guides_large_eddy_simulation.md#unstructured-low-mach-favre-les).

::: phydrax.equations.UnstructuredLowMachLESPlan

---

::: phydrax.equations.PreparedUnstructuredLowMachLES

---

::: phydrax.equations.UnstructuredLowMachLESState

---

::: phydrax.equations.UnstructuredLowMachLESRateResult

---

::: phydrax.equations.UnstructuredLowMachLESConservationEvidence

---

::: phydrax.solver.UnstructuredLowMachLESFixedStepMethod

---

::: phydrax.solver.UnstructuredLowMachLESRestartState

---

::: phydrax.solver.UnstructuredLowMachLESStepEvidence

---

::: phydrax.equations.HomogeneousEquilibriumCavitationMaterial

---

::: phydrax.equations.BarotropicEulerSystem

---

::: phydrax.equations.TwoMaterialVOFPhaseChangePlan

---

::: phydrax.discretization.VOFPhaseChangePlan

---
::: phydrax.solver.FiniteVolumePhaseChangeStrangMethod

---


::: phydrax.discretization.UnstructuredThermalBoundaryCondition

---

::: phydrax.discretization.UnstructuredTwoMaterialThermalDiffusionPlan

---

::: phydrax.equations.MerkleCavitationPlan

---

::: phydrax.equations.KunzCavitationPlan

---

::: phydrax.equations.SchnerrSauerCavitationPlan

---

::: phydrax.equations.InterfaceHeatResistancePhaseChangePlan

---

::: phydrax.equations.StefanHeatFluxPhaseChangePlan

---

::: phydrax.discretization.StefanHeatFluxReconstruction

## AMR and interface coupling

::: phydrax.discretization.UnstructuredAMRHierarchyPlan

---

::: phydrax.discretization.UnstructuredAMRFluxRegister

---

::: phydrax.discretization.UnstructuredOversetPlan

---

::: phydrax.discretization.PeriodicSlidingInterfacePlan

## Triangle specialization

::: phydrax.discretization.TriangleFiniteVolumePlan

---

::: phydrax.discretization.PreparedTriangleWLSQ

---

::: phydrax.discretization.TriangleKExactReconstructionPlan

---

::: phydrax.discretization.TriangleViscousFluxPlan
