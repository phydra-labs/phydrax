# Microrobotics applications

`phydrax.applications.microrobotics` composes Phydrax's geometry, material,
magnetostatic, hydrodynamic, stiff SE(3) rigid-body, vessel-confinement,
articulated-arm, and discrete-plant substrates for magnetic microrobotics.
See the [microrobotics guide](../../guides_microrobotics.md) for the
architecture map, fidelity ladder, and scope boundaries, and
[microrobotics sources](../../microrobotics_sources.md) for primary literature
and verification provenance.

## Microrobotics composition, actuation rigs, stepping, and control

::: phydrax.applications.microrobotics
    options:
      members: true
      show_root_heading: true
      members_order: source

## Hydrodynamic resistance and finite-Re coupling

::: phydrax.solver
    options:
      members:
        - AbstractHydrodynamicResistancePlan
        - GrandResistanceResult
        - ResistanceMatrixAnalysis
        - analyze_resistance_matrix
        - AnalyticalStokesResistancePlan
        - ResistiveForceTheoryPlan
        - SlenderBodyTheoryPlan
        - MRSHydrodynamicResistancePlan
        - CDLBEMHydrodynamicResistancePlan
        - LubricatedHydrodynamicResistancePlan
        - ConfinedDefectCorrectionPlan
        - IBLatticeBoltzmannRigidStepPlan
      show_root_heading: false
      members_order: source

## Regularized and confined 3-D Stokes kernels

::: phydrax.operators.integral.layer_potential
    options:
      members:
        - RegularizedStokesKernel3D
        - BodyFrameMRSCache
        - AbstractStokesWallKernel3D
        - FreeSpaceStokesWall3D
        - PlaneWallBlakeKernel3D
        - CircularTubeStokesWall3D
        - TubeWallTableVerificationReport
        - generate_unit_tube_stokes_table
        - StokesCDLOperator3D
      show_root_heading: false
      members_order: source

## Stiff implicit SE(3) dynamics and vessel confinement

::: phydrax.discretization.particle
    options:
      members:
        - RigidImplicitResistanceStepPlan
        - RigidImplicitComplianceOperator
        - RigidImplicitStepResult
        - RigidImplicitReason
      show_root_heading: false
      members_order: source

---

::: phydrax.discretization.contact
    options:
      members:
        - VesselConfinementGeometry
        - ContinuousSupportConfinementWitnessPlan
        - ConfinementWitnessEvaluation
        - ConfinementWitnessReason
      show_root_heading: false
      members_order: source

---

::: phydrax.applications.contact
    options:
      members:
        - ConfinementContactLaw
        - ImplicitConfinementContactPlan
        - ImplicitConfinementStepResult
        - ImplicitConfinementReason
      show_root_heading: false
      members_order: source

## Learned SPD hydrodynamic resistance closures

::: phydrax.closure_data
    options:
      members:
        - LearnedResistanceSurrogatePlan
        - PreparedLearnedResistanceSurrogate
        - TubeBodyResistanceFeatures
        - ResistanceSupportEnvelope
        - ResistanceSupportEvidence
      show_root_heading: false
      members_order: source
