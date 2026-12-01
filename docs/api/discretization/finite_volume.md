# Structured finite volume

## Active-cell conductance

::: phydrax.discretization.StructuredFaceConductancePlan

The coefficient is conductivity integrated over omitted dimensions (2-D: sheet
conductance). Each canonical active-cell edge has conductance `k_face * A / d`.
Harmonic interpolation uses half-cell resistances on nonuniform grids; scalar,
isotropic-cell, and per-axis diagonal coefficients are supported, not full tensors.

## Geometry and methods

::: phydrax.discretization.FiniteVolumePlan

---

::: phydrax.discretization.FiniteVolumeDiscretization

---

::: phydrax.discretization.MappedFiniteVolumePlan

---

::: phydrax.discretization.MappedFiniteVolumeDiscretization
---

::: phydrax.discretization.MappedPeriodicSeamPlan

---

::: phydrax.discretization.MappedPeriodicSeam


---

::: phydrax.discretization.FiniteVolumeMethodPlan

---

::: phydrax.discretization.PreparedFiniteVolumeDynamics

---

::: phydrax.discretization.FiniteVolumeResidualDiagnostics

---

::: phydrax.discretization.FiniteVolumeEntropyDiagnostics

---

::: phydrax.discretization.integrated_finite_volume_relative_entropy
---

::: phydrax.discretization.FiniteVolumeEntropyProductionDiagnostics

---

::: phydrax.discretization.evaluate_content_form_entropy_diagnostics


## Reconstruction and limiting

`AbstractFaceReconstructionPlan` and `AbstractSlopeLimiter` are neutral
`DISCRETIZATION` component slots: built-in implementations are fixed analytic
leaves, and a learned implementation holds its model as a dynamic child.

::: phydrax.discretization.AbstractFaceReconstructionPlan

---

::: phydrax.discretization.AbstractSlopeLimiter

---

::: phydrax.discretization.PiecewiseConstantReconstruction

---

::: phydrax.discretization.MUSCLReconstruction

---

::: phydrax.discretization.MinmodLimiter

---

::: phydrax.discretization.MCLimiter

---

::: phydrax.discretization.VanLeerLimiter

---

::: phydrax.discretization.SuperbeeLimiter

---

::: phydrax.discretization.WENOReconstructionPlan

---

::: phydrax.discretization.HighResolutionReconstructionPlan

---

::: phydrax.discretization.NonuniformWENOReconstructionPlan

---

::: phydrax.discretization.CharacteristicReconstructionPlan

---

::: phydrax.discretization.ConvexStateLimiterPlan

## Numerical fluxes and waves

`AbstractNumericalFluxPlan` is a neutral `DISCRETIZATION` component slot. Mapped,
triangle, and unstructured owners admit any `AbstractArbitraryNormalNumericalFluxPlan`;
moving and overset unstructured owners require
`AbstractArbitraryNormalALENumericalFluxPlan`.

::: phydrax.discretization.AbstractNumericalFluxPlan

---

::: phydrax.discretization.AbstractArbitraryNormalNumericalFluxPlan

---

::: phydrax.discretization.AbstractArbitraryNormalALENumericalFluxPlan

---

::: phydrax.discretization.RusanovFluxPlan

---

::: phydrax.discretization.HLLFluxPlan

---

::: phydrax.discretization.HLLCFluxPlan

---

::: phydrax.discretization.RoeFluxPlan

---

::: phydrax.discretization.EntropyConservativeEulerFluxPlan

---

::: phydrax.discretization.EntropyStableEulerFluxPlan
---

::: phydrax.discretization.EntropyStableFluxPlan

## Face closures

A face closure corrects the one shared baseline normal flux of each face and receives
a `FaceFluxContext` (unit normal, positive face measure, grid-normal velocity,
Cartesian axis, geometry and frame identity). `SymmetrizedFaceClosure` is the optional
construction that certifies equal-state consistency and orientation antisymmetry.
Face-normal-frame closures require `phydrax.equations.AbstractNormalFrameSystem`.

::: phydrax.discretization.AbstractFaceClosurePlan

---

::: phydrax.discretization.ArbitraryNormalFaceClosurePlan

---

::: phydrax.discretization.FaceFluxContext

---

::: phydrax.discretization.SymmetrizedFaceClosure

---

::: phydrax.discretization.SymmetrizedFaceClosureCertificate


---

::: phydrax.discretization.RoeWavePropagationPlan

---

::: phydrax.discretization.ShallowWaterHydrostaticHLLPlan

---

::: phydrax.discretization.ShallowWaterWetDryPolicy

---

::: phydrax.discretization.PreparedShallowWaterBathymetry
---

::: phydrax.discretization.ShallowWaterBathymetryPlan

---

::: phydrax.discretization.ShallowWaterEquilibriumWENOZPlan

---

::: phydrax.discretization.GeostrophicBalancePlan

---

::: phydrax.discretization.ShallowWaterShorelineEvent
---

::: phydrax.discretization.PreparedBalancedShallowWaterLowering

---

::: phydrax.discretization.lower_triangle_unstructured_shallow_water

---

::: phydrax.discretization.lower_sbp_shallow_water

---

::: phydrax.discretization.lower_global_spectral_shallow_water

---

::: phydrax.discretization.lower_dgsem_shallow_water



---

::: phydrax.discretization.ShallowWaterObservables

---

::: phydrax.discretization.WaveFamilyLimiterPlan

---

::: phydrax.discretization.TransverseWaveSolverPlan

## Boundaries

::: phydrax.discretization.FiniteVolumeBoundarySet

---

::: phydrax.discretization.FiniteVolumeBoundaryPair

---

::: phydrax.discretization.ExtrapolationBoundary

---

::: phydrax.discretization.ConstantStateBoundary

---

::: phydrax.discretization.PrescribedStateBoundary

---

::: phydrax.discretization.PrescribedNormalFluxBoundary
---

::: phydrax.discretization.ShallowWaterNormalDischargeBoundary

---

::: phydrax.discretization.ShallowWaterCharacteristicOpenBoundary

---

::: phydrax.discretization.ReflectiveBoundary
---

::: phydrax.discretization.SlipWallBoundary

---

::: phydrax.discretization.NoSlipAdiabaticWallBoundary

---

::: phydrax.discretization.NoSlipIsothermalWallBoundary

---

::: phydrax.discretization.SupersonicInflowBoundary

---

::: phydrax.discretization.SupersonicOutflowBoundary

---

::: phydrax.discretization.CharacteristicInflowBoundary

---

::: phydrax.discretization.CharacteristicOutflowBoundary

---

::: phydrax.discretization.FarFieldBoundary

## Halo, positivity, and distribution

::: phydrax.discretization.FiniteVolumeHaloPlan

---

::: phydrax.discretization.PreparedFiniteVolumeHaloPlan

---

::: phydrax.discretization.EinfeldtHLLFluxPlan

---

::: phydrax.discretization.FluxPositivityPlan

---

::: phydrax.discretization.FiniteVolumeDecompositionPlan

---

::: phydrax.discretization.PreparedFiniteVolumeDecomposition

## Diffusion, viscosity, and projection

::: phydrax.discretization.FaceCoefficientPlan

---

::: phydrax.discretization.ConservativeDiffusionPlan

---

::: phydrax.discretization.ViscousFluxPlan

---

MAC pressure route eligibility belongs to the prepared solver, not to the grid alone.
`MACPressureOperatorSpec` freezes the positive coefficient and the closure-aware
matrix-free action `A p = -D(beta G_h p)`. Static Robin traces use
`alpha p + beta_r dp/dn = value`. Preparation records coefficient contrast and
structure, affine lift, symmetry, JVP/VJP, resource, and geometry-epoch evidence.

`transform` is an exact uniform constant-coefficient tensor route. `hybrid` is an exact
three-dimensional all-Neumann transform-line route for constant or line-structured
coefficients with one named nonperiodic line. Both require the matching prepared
`direct_solve` callback at execution. General positive coefficients and symmetric
mixed/Robin closures use PCG with a frozen constant preconditioner; stabilized
nonsymmetric traction uses FGMRES. Distributed projection remains a separate
collective PCG plan, and partition-aware line solvers do not silently make the hybrid
route multi-device.

`MACFlowControlTarget` separately declares pressure-gradient, bulk-velocity, or
frozen-density mass-flux control. `MACFlowControlPlan.prepare()` binds SSPRK,
IMEX-Euler, or SBDF2 method-stage response maps. A prepared step solves only the finite
control response system and atomically rejects rank/conditioning, target, response,
boundary, projection, pressure, resource, or underlying-method failures.

::: phydrax.solver.MACPressureRobinSide

---

::: phydrax.solver.MACPressureOperatorSpec

---

::: phydrax.solver.PreparedMACPressureOperator

---

::: phydrax.solver.MACPressureSolveResult

---

::: phydrax.applications.incompressible_flow.MACFlowControlTarget

---

::: phydrax.applications.incompressible_flow.MACFlowControlPlan

---

::: phydrax.applications.incompressible_flow.PreparedMACFlowControl

---

::: phydrax.applications.incompressible_flow.MACFlowControlStepResult

---

::: phydrax.discretization.MACOperatorPlan

---

::: phydrax.discretization.PreparedMACOperators

---

::: phydrax.discretization.MACOperatorReport

---

::: phydrax.discretization.MACDiffuseSDFGeometryPlan

---

::: phydrax.discretization.MACExactSDFMeasurePlan

---

::: phydrax.geometry.QualifiedSharpGeometry

---

::: phydrax.geometry.SharpGeometryEvidence

---

::: phydrax.discretization.MACBoundaryPlan

---

::: phydrax.discretization.MACMomentumPlan

---

::: phydrax.discretization.PreparedMACMomentumOperators

---

::: phydrax.discretization.MACMomentumReport

---

::: phydrax.discretization.MACMomentumDiagnostics

---

### MAC interface geometry and balanced capillarity

These owners serve structured two-phase VOF
(see [Two-phase hydrodynamics](../../guides_two_phase_hydrodynamics.md)):

- `StructuredPLICPlan` reconstructs exact PLIC planes, facet measures, and facet
  centroids in rectangular cells.
- `plane_volume_fraction` is the closed-form plane volume.
- `HeightFunctionCurvaturePlan` returns height-function curvature and
  primary-PLIC-only local quadratic fallbacks. Each cell has a
  `CurvatureStatus` of `VALID`, `FALLBACK`, or `UNDERRESOLVED`; fallback
  support, rank, condition, residual, and bounded-resource exhaustion remain
  in `HeightFunctionCurvatureResult`.
- `MACBalancedCapillaryOperator` applies the balanced force `phi_f (G alpha)_f` with the
  MAC projection gradient `G`. It counts unsupported faces and refused cells.

Sign convention: the normal points out of the alpha phase, `kappa = div(n)`, and
`p_alpha - p_complement = sigma * kappa`.

::: phydrax.discretization.StructuredPLICPlan

---

::: phydrax.discretization.StructuredPLICReconstruction

---

::: phydrax.discretization.plane_volume_fraction

---

::: phydrax.discretization.HeightFunctionCurvaturePlan

---

::: phydrax.discretization.HeightFunctionCurvatureResult

---

::: phydrax.discretization.CurvatureStatus

---

::: phydrax.discretization.CurvatureEvidence

---

::: phydrax.discretization.MACBalancedCapillaryOperator

---

::: phydrax.discretization.MACCapillaryForceResult

---

### MAC LES and named scalar SGS

Static MAC algebraic LES is a 3-D implicit-grid-volume action admitting periodic,
free-slip, and symmetry boundaries; frozen IMEX/SBDF2 is iterative. Dynamic MAC
LES compiles separately on periodic-uniform 3-D grids and uses projected explicit
stepping. KSGS integrates static/buoyant, periodic-uniform dynamic, and true-no-slip
low-Re families with exact filter/wall-distance contracts. Learned stress owns a
periodic-uniform conservative divergence/projection backend. Every LES scalar
declares positive Prandtl, positive Schmidt, or `no_sgs=True`. The stochastic
inflow boundary owner commits one compatible draw/provider per accepted time.
See [LES equations](../equations/les.md#backend-support-and-refusals).

::: phydrax.discretization.MACScalarSGSField

---

::: phydrax.discretization.MACScalarSGSPlan

---

::: phydrax.discretization.PreparedMACScalarSGS

---

::: phydrax.equations.MACDynamicLESPlan

---

::: phydrax.applications.incompressible_flow.PreparedMACDynamicExplicitMethod

---

::: phydrax.equations.MACLearnedStressPlan

---

::: phydrax.applications.incompressible_flow.PreparedStochasticTurbulentInflowMACBoundary

---

### MAC plane/wall statistics and production

`MACPlaneWallStatisticsPlan` supports one nonperiodic wall axis and periodic
homogeneous axes in two or three dimensions. It centers face components to cells for
volume-weighted plane moments, forms face-measure-weighted normal means from native
boundary faces, and reports separate signed shears from a one-sided
zero-wall-velocity derivative. It does not inspect boundary plans or subtract moving
tangential wall velocity. It is
instantaneous; temporal windows and block uncertainty are owned by
`StructuredMACProductionPlan`.
`MACConstantPressureGradientForcing` is fixed compiler-bound acceleration, not
fixed-flux feedback.

::: phydrax.applications.incompressible_flow.MACPlaneWallStatisticsPlan

---

::: phydrax.applications.incompressible_flow.MACPlaneWallStatistics

---

::: phydrax.applications.incompressible_flow.MACConstantPressureGradientForcing

---

::: phydrax.applications.incompressible_flow.StructuredMACProductionPlan

---

::: phydrax.applications.incompressible_flow.PreparedStructuredMACProduction

---

::: phydrax.discretization.MACScalarProblem

---

::: phydrax.discretization.PreparedMACScalarTransport

---
::: phydrax.discretization.MACThermalBoundaryCondition

---

::: phydrax.discretization.MACThermalBoundarySet

---

::: phydrax.discretization.MACEnthalpyTransportPlan

---

::: phydrax.discretization.PreparedMACEnthalpyTransport

---

::: phydrax.equations.SolidLiquidEnthalpyPlan

---

::: phydrax.equations.MACEnthalpyPorosityProblem

---

::: phydrax.equations.CompiledMACEnthalpyPorosityDynamics

---

::: phydrax.equations.BinaryAlloyPhaseDiagramPlan

---

::: phydrax.equations.CompiledMACBinaryAlloyDynamics

---


::: phydrax.discretization.MACPassiveTracerMacCormackPlan

---

::: phydrax.discretization.PreparedMACPassiveTracerMacCormack

---

::: phydrax.discretization.MACPassiveTracerMacCormackResult

---

::: phydrax.discretization.MACVariableDensityPlan

---

::: phydrax.discretization.MACMarkerTransferPlan

---

::: phydrax.discretization.MACMarkerKernelPlan

---

::: phydrax.discretization.MACMarkerRouteState

---

::: phydrax.discretization.MappedMACMarkerTransferPlan

---

::: phydrax.discretization.CompositeMACMarkerTransferPlan

---

::: phydrax.discretization.DistributedMarkerOwnershipPlan

---

::: phydrax.discretization.DistributedMACMarkerTransfer

---

::: phydrax.discretization.MarkerEpochTransferPlan

---

::: phydrax.discretization.ResolvedLubricationCorrectionPlan

---

::: phydrax.discretization.MACDistributedTopologyPlan

---

::: phydrax.discretization.MappedMACGeometryPlan

## Multiblock and AMR

`ConservativeMultiblockInterfacePlan` supports conforming and nested 2:1
upper-to-lower interfaces. It evaluates one fine-mortar flux, returns equal-and-opposite
integrated block fluxes, and reports the compensated conservation defect.
`FiniteVolumeMultiblockRuntimePlan.limit_stage()` applies one secondary positivity
factor to every block candidate and shared mortar integral; if the monotone fallback is
inadmissible, all blocks retain their base states.

::: phydrax.discretization.ConservativeMultiblockInterfacePlan

---

::: phydrax.discretization.ConservativeMultiblockFluxResult

::: phydrax.discretization.FiniteVolumeMultiblockRuntimePlan

---

::: phydrax.discretization.MultiblockPositivityResult


## Equation systems and compilation

::: phydrax.equations.AbstractConservationSystem

---

::: phydrax.equations.ScalarConservationSystem

---

::: phydrax.equations.EulerSystem

---

::: phydrax.equations.AbstractNormalFrameSystem
---

::: phydrax.equations.CompressibleNavierStokesSystem

---

::: phydrax.equations.IdealGasMaterial

---

::: phydrax.equations.StiffenedGasMaterial

---

::: phydrax.equations.ConstantTransport

---

::: phydrax.equations.SutherlandTransport

---

::: phydrax.equations.HomogeneousMixtureEulerSystem

---

::: phydrax.equations.ShallowWaterSystem

---
::: phydrax.equations.ShallowWaterCoriolisSource

---


::: phydrax.equations.IdealMHDSystem

---

::: phydrax.equations.ConservationProblemIR

---

::: phydrax.equations.CompiledConservationProblem

---

::: phydrax.equations.compile_conservation_problem

## Compressible and reacting application facades

`phydrax.applications.compressible_flow` binds smooth DG, high-resolution FV,
all-speed, shock, finite-x boundary, and frozen slow-growth application contracts.
Every profile is route-exact; `dns-candidate` does not make `claims_dns` true.

::: phydrax.applications.compressible_flow.CompressibleFlowCaseSpec

---

::: phydrax.applications.compressible_flow.AllSpeedCompressiblePolicy

---

::: phydrax.applications.compressible_flow.AllSpeedHLLFluxPlan

---
::: phydrax.applications.compressible_flow.ShockAwareAllSpeedFluxPlan

---


::: phydrax.applications.compressible_flow.ShockResolvingPolicy

---

::: phydrax.applications.compressible_flow.SmoothCompressibleProductionPlan

---

::: phydrax.applications.compressible_flow.NodalDGCompressibleProductionPlan

---

::: phydrax.applications.compressible_flow.StructuredFVCompressibleProductionPlan

---

::: phydrax.applications.compressible_flow.PreparedCompressibleProduction

---

::: phydrax.applications.compressible_flow.CompressiblePlaneBaseflowPlan

---

::: phydrax.applications.compressible_flow.TemporalSlowGrowthModelPlan

---

::: phydrax.applications.compressible_flow.SpatialSlowGrowthModelPlan

---

::: phydrax.applications.compressible_flow.PreparedSlowGrowthSource

---

::: phydrax.applications.compressible_flow.SlowGrowthFiniteXEvidence

`phydrax.applications.reacting_flow` consumes the canonical all-species Euler,
Navier--Stokes, or two-temperature system and the exact prepared mechanism.
Transport and thermochemistry execute through the equation-owned diffusive tensor and
the transactional `PreparedBalanceLawRuntime`; the application does not define a
second EOS, state layout, mechanism compiler, or FV runtime.

::: phydrax.equations.HomogeneousMixtureEulerSystem

---

::: phydrax.equations.HomogeneousMixtureCompressibleNavierStokesSystem

---

### Compressible Favre LES transport

The 3-D homogeneous compressible Navier–Stokes system binds canonical-SI
`PreparedFavreLESModel` with exact species and transport identities. It supports
neglected trace or an appended transported `rho*k_sgs` state with hyperbolic
isotropic pressure, diffusive SGS-energy flux, local production/dissipation,
positivity step, and zero total-energy source. Conserved gradients remain required;
shock sensors, Riemann dissipation, limiting, and artificial viscosity are separate.
See [LES equations](../equations/les.md#favre-effective-transport).

::: phydrax.equations.PreparedFavreLESModel

---

::: phydrax.equations.FavreLESResult

---

::: phydrax.equations.FavreLESCoupledRate

---

::: phydrax.solver.ThermochemistryProcessPlan

---

::: phydrax.applications.reacting_flow.ThermochemicalNonequilibriumProcessPlan

---

::: phydrax.applications.reacting_flow.GradientLengthKnudsenPlan

---

::: phydrax.applications.compressible_flow.CompressibleSurfaceObservationPlan

---

::: phydrax.equations.SpalartAllmarasCompressibleSystem

---

::: phydrax.equations.TwoTemperatureMixtureNavierStokesSystem

---

::: phydrax.applications.reacting_flow.LowMachReactingFormulation

---

::: phydrax.applications.reacting_flow.CanteraYAMLAdapter

---

::: phydrax.applications.reacting_flow.CanteraReferenceAdapter

---

::: phydrax.applications.reacting_flow.ReactiveClosureTargetPlan

---

::: phydrax.applications.reacting_flow.ReactiveFlowStatisticsPlan

## Fixed-block AMR

::: phydrax.discretization.BlockAMRFiniteVolumePlan

---

::: phydrax.discretization.PreparedBlockAMRFiniteVolumeDynamics

---

::: phydrax.discretization.BlockAMRFiniteVolumeStageResult

---

::: phydrax.discretization.BlockAMRConservationPlan

---

::: phydrax.discretization.CompositeAMRDiffusionPlan

---

::: phydrax.discretization.PreparedCompositeAMRDiffusion

---

::: phydrax.discretization.composite_amr_multigrid_builder

## Time execution

::: phydrax.solver.UnsplitFiniteVolumeSSPRK3Plan

---

::: phydrax.solver.DirectionalSplitFiniteVolumePlan

---

::: phydrax.solver.FiniteVolumeStepResult

## Runtime and persistence

`FiniteVolumePrecisionPolicy` is owned by the prepared discretization/runtime,
not attached as case metadata after preparation. It independently places stored
cell averages, reconstruction, interface fluxes, conservative reductions and
decisions, returned snapshots, and checkpoints. SSPRK combinations, CFL and
positivity decisions, flux registers, conservation diagnostics, AMR
synchronization, rollout retention, HDF5 output, and checkpoint restore all
consume the same policy and retain content-addressed evidence.

::: phydrax.discretization.FiniteVolumePrecisionPolicy

---

::: phydrax.solver.FiniteVolumeRuntimeState

---

::: phydrax.solver.FiniteVolumeStepPolicy

---

::: phydrax.solver.PreparedFiniteVolumeRuntime

---

::: phydrax.solver.FiniteVolumeStageFlux

---

::: phydrax.solver.FiniteVolumeStageFluxProvider

---

::: phydrax.solver.FiniteVolumeStageFluxTrace

---

::: phydrax.solver.FiniteVolumeCaseSpec

---

::: phydrax.solver.FiniteVolumeCheckpointPlan

---

::: phydrax.solver.FiniteVolumeOutputPlan

---

::: phydrax.solver.AdaptiveFiniteVolumeRolloutPlan

---

::: phydrax.solver.ScheduledFiniteVolumeRolloutPlan

---

::: phydrax.solver.FiniteVolumeReplayPolicy

---

::: phydrax.solver.FiniteVolumeGradientReport

## Rarefied continuum walls

::: phydrax.discretization.MaxwellSmoluchowskiWallCoefficients

::: phydrax.discretization.ContinuumGasWallMaterial

::: phydrax.discretization.WallRegimePolicy

::: phydrax.discretization.MaxwellSmoluchowskiContinuumWallPlan

## High-resolution limiters, diamond viscous gradients, and steady RANS

`MUSCLReconstruction` accepts explicit `spacing_mode` (`MUSCLSpacingMode`: `"physical"`
or `"index"`) and `variable_space` (`ReconstructionVariableSpace`: `"conserved"` or
`"primitive"`), alongside `VanAlbadaLimiter`, `SmoothVanAlbadaLimiter`, and
`KappaReconstruction`. `ViscousFluxPlan` selects `"cell-averaged"`, `"diamond"`, or
`"thin-layer"` face gradients via `ViscousGradientScheme`. `FiniteVolumeFullHalo`
materializes full corner-inclusive halos (wall-first) for compact diamond stencils.
`evaluate_mapped_finite_volume_geometry_from_vertices` recomputes mapped geometry purely
in JAX for shape differentiation, and `FiniteVolumeDecompositionPlan` selects
`DistributedHaloMode` (`"shard-map"` or `"gspmd"`). `SteadyCompressibleFVPlan` composes
`EquationScalingPlan`, `CompressibleUpdateRelaxationPlan`,
`FiniteVolumeLocalCFLMassFactory`, `SteadyLinearizationMode`, and
`AdjointPreconditionerSource`; `AirfoilOGridPlan` selects `AirfoilOGridBlending`.
One-dimensional boundary-layer stretching plans are documented in the
[meshing API](../meshing.md).

::: phydrax.discretization.evaluate_mapped_finite_volume_geometry_from_vertices

::: phydrax.discretization.VanAlbadaLimiter

::: phydrax.discretization.SmoothVanAlbadaLimiter

::: phydrax.discretization.KappaReconstruction

::: phydrax.discretization.FiniteVolumeFullHalo

::: phydrax.applications.compressible_flow.EquationScalingPlan

::: phydrax.applications.compressible_flow.CompressibleUpdateRelaxationPlan

::: phydrax.applications.compressible_flow.FiniteVolumeLocalCFLMassFactory

::: phydrax.applications.compressible_flow.SteadyCompressibleFVPlan

::: phydrax.applications.compressible_flow.SteadyCompressibleFVResult

::: phydrax.applications.compressible_flow.naca4_coordinates

::: phydrax.applications.compressible_flow.kulfan_cst_coordinates

::: phydrax.applications.compressible_flow.closest_distance_to_loop

## Sparse halo-block MAC flow and plume surrogate

Halo-padded 3-D sparse MAC operators execute clamped semi-Lagrangian,
MacCormack, and BFECC advection (`SparseMACAdvectionPlan`), vorticity
confinement (`SparseVorticityConfinementPlan`), and native `phydrax.linalg`
multigrid Poisson projection (`SparseMultigridPoissonPlan`) directly over
active blocks of a `HaloSparseBlockTopologyState`.
`PhenomenologicalPlumeCombustionPlan` provides a reduced-order 4-channel
`(T, fuel, burn, smoke)` visual/plume surrogate explicitly scoped separately
from detailed variable-density chemical kinetics in
`phydrax.applications.reacting_flow.LowMachReactingFlowPlan`. See the
[sparse Eulerian flow and surface meshing guide](../../guides_sparse_eulerian_and_meshing.md).

::: phydrax.discretization.finite_volume.SparseAdvectionScheme

---

::: phydrax.discretization.finite_volume.SparseAdvectionSamplingMode

---

::: phydrax.discretization.finite_volume.SparseVelocityLayout

---

::: phydrax.discretization.finite_volume.SparseMACAdvectionPlan

---

::: phydrax.discretization.finite_volume.PreparedSparseMACAdvection

---

::: phydrax.discretization.finite_volume.SparseMACAdvectionResult

---

::: phydrax.discretization.finite_volume.SparseVorticityConfinementPlan

---

::: phydrax.discretization.finite_volume.VorticityConfinementResult

---

::: phydrax.discretization.finite_volume.SparseMultigridSmoother

---

::: phydrax.discretization.finite_volume.SparseCoarseSolveMethod

---

::: phydrax.discretization.finite_volume.SparsePoissonOuterSolver

---

::: phydrax.discretization.finite_volume.SparseMultigridPoissonPlan

---

::: phydrax.discretization.finite_volume.PreparedSparseMultigridPoisson

---

::: phydrax.discretization.finite_volume.SparsePoissonResult

---

::: phydrax.discretization.finite_volume.compute_velocity_divergence

---

::: phydrax.discretization.finite_volume.compute_pressure_gradient

---

::: phydrax.discretization.finite_volume.PlumeModelFidelity

---

::: phydrax.discretization.finite_volume.PhenomenologicalPlumeCombustionPlan

---

::: phydrax.discretization.finite_volume.PlumeCombustionState

---

::: phydrax.discretization.finite_volume.PlumeCombustionStepResult

---

::: phydrax.discretization.finite_volume.ADVECTION_CLAMP_SWITCH

---

::: phydrax.discretization.finite_volume.VORTICITY_NORM_SWITCH

---

::: phydrax.discretization.finite_volume.VORTICITY_MODULATION_SWITCH

---

::: phydrax.discretization.finite_volume.PLUME_IGNITION_SWITCH
