# Copyright © 2026 PHYDRA, Inc. All rights reserved.
"""Stokes hydrodynamics, confined contact, implicit rigid stepping, and surrogates."""

from typing import assert_type

from jax import Array

from phydrax import AbstractArrayModel, NumericRevision
from phydrax.applications.contact import (
    ImplicitConfinementContactPlan,
    ImplicitConfinementStepResult,
)
from phydrax.closure_data import (
    CholeskyResistanceFeatureExtractor,
    LearnedResistanceSurrogatePlan,
    PreparedLearnedResistanceSurrogate,
    ResistanceSupportEnvelope,
    ResistanceSupportEvidence,
    TrainOnlyNormalizer,
)
from phydrax.discretization import (
    LatticeBoltzmannRuntimeParameters,
    PreparedLatticeBoltzmannDynamics,
)
from phydrax.discretization.contact import ContinuousSupportConfinementWitnessPlan
from phydrax.discretization.lattice_boltzmann import ImmersedBoundaryForcingPlan
from phydrax.discretization.particle import (
    PreparedRigidBodySet,
    PreparedRigidMarkerMap,
    RigidBodyKinematics,
    RigidBodyLoad,
    RigidImplicitComplianceOperator,
    RigidImplicitResistanceStepPlan,
    RigidImplicitStepResult,
)
from phydrax.geometry import (
    CompiledGeometry,
    HelicalFilament,
    MeshRegion,
    PreparedSurfaceDiscretization,
)
from phydrax.operators.integral.layer_potential import (
    BodyFrameMRSCache,
    CircularTubeStokesWall3D,
    FreeSpaceStokesWall3D,
    generate_unit_tube_stokes_table,
    PlaneWallBlakeKernel3D,
    prepare_stokes_cdl_dp0_3d,
    RegularizedStokesKernel3D,
    StokesCDLOperator3D,
    StokesCDLPolicy3D,
)
from phydrax.solver import (
    AbstractHydrodynamicResistancePlan,
    AnalyticalStokesResistancePlan,
    CDLBEMHydrodynamicResistancePlan,
    ConfinedDefectCorrectionPlan,
    ConfinedDefectCorrectionResult,
    DefectCorrectionShellSpec,
    extract_pipe_momentum_deficit_drag,
    extract_shell_cauchy_wrench,
    GrandResistanceResult,
    IBLatticeBoltzmannRigidRolloutResult,
    IBLatticeBoltzmannRigidState,
    IBLatticeBoltzmannRigidStepPlan,
    IBLatticeBoltzmannRigidStepResult,
    ImmersedDragExtractionResult,
    LubricatedHydrodynamicResistancePlan,
    LubricationWall,
    MRSHydrodynamicResistancePlan,
    PreparedIBLatticeBoltzmannRigidStepper,
    ResistiveForceTheoryPlan,
    SlenderBodyTheoryPlan,
    WalledVelocitySolver,
)
from phydrax.typing import PRNGKey


def layer_potential_walls_mrs_and_cdl(
    geometry: CompiledGeometry,
    discretization: PreparedSurfaceDiscretization,
    body_region: MeshRegion,
    cavity_region: MeshRegion,
    knots: Array,
    targets: Array,
    sources: Array,
) -> tuple[
    FreeSpaceStokesWall3D,
    PlaneWallBlakeKernel3D,
    CircularTubeStokesWall3D,
    RegularizedStokesKernel3D,
    BodyFrameMRSCache,
    StokesCDLOperator3D,
]:
    free_wall = FreeSpaceStokesWall3D()
    assert_type(free_wall, FreeSpaceStokesWall3D)
    plane_wall = PlaneWallBlakeKernel3D(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), blob_radius=1.0e-4
    )
    assert_type(plane_wall, PlaneWallBlakeKernel3D)
    table, _report = generate_unit_tube_stokes_table(
        rho_knots=knots,
        dphi_knots=knots,
        dz_knots=knots,
        scheme="cubic-natural",
    )
    tube_wall = CircularTubeStokesWall3D(
        (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0e-3, table=table
    )
    assert_type(tube_wall, CircularTubeStokesWall3D)

    kernel = RegularizedStokesKernel3D(1.0e-3, 1.0e-5)
    assert_type(kernel, RegularizedStokesKernel3D)
    _ = kernel.stokeslet(targets, sources)
    _ = kernel.rotlet(targets, sources)
    _ = kernel.potential_dipole(targets, sources)

    cache = BodyFrameMRSCache(
        geometry,
        discretization,
        viscosity=1.0e-3,
        formulation="separated-quadrature",
    )
    assert_type(cache, BodyFrameMRSCache)
    _ = cache.evaluate(geometry)

    policy = StokesCDLPolicy3D(regular_order=4, singular_order=4, max_total_faces=256)
    assert_type(policy, StokesCDLPolicy3D)
    cdl_op = prepare_stokes_cdl_dp0_3d(
        (body_region,),
        viscosity=1.0e-3,
        cavity_region=cavity_region,
        policy=policy,
    )
    assert_type(cdl_op, StokesCDLOperator3D)
    return free_wall, plane_wall, tube_wall, kernel, cache, cdl_op


def stokes_resistance_plans(
    geometry: CompiledGeometry,
    discretization: PreparedSurfaceDiscretization,
    filament: HelicalFilament,
    cdl_op: StokesCDLOperator3D,
    lubrication_wall: LubricationWall,
    shell_spec: DefectCorrectionShellSpec,
    walled_solver: WalledVelocitySolver,
    position: Array,
    orientation: Array,
) -> tuple[GrandResistanceResult, ConfinedDefectCorrectionResult]:
    analytical = AnalyticalStokesResistancePlan("sphere", viscosity=1.0e-3, radius=1.0e-5)
    AnalyticalStokesResistancePlan(
        "cube",  # ty: ignore[invalid-argument-type]
        viscosity=1.0e-3,
        radius=1.0e-5,
    )
    res_analytical = analytical.evaluate(position, orientation)
    assert_type(res_analytical, GrandResistanceResult)

    rft = ResistiveForceTheoryPlan.from_helical_filament(
        filament, 1.0e-3, drag_law="lighthill"
    )
    ResistiveForceTheoryPlan.from_helical_filament(
        filament,
        1.0e-3,
        drag_law="stokes",  # ty: ignore[invalid-argument-type]
    )
    assert_type(rft, ResistiveForceTheoryPlan)
    assert_type(rft.evaluate(position, orientation), GrandResistanceResult)

    sbt = SlenderBodyTheoryPlan.from_helical_filament(filament, 1.0e-3, num_samples=64)
    assert_type(sbt, SlenderBodyTheoryPlan)
    assert_type(sbt.evaluate(position, orientation), GrandResistanceResult)

    mrs = MRSHydrodynamicResistancePlan(
        geometry,
        discretization,
        viscosity=1.0e-3,
        formulation="separated-quadrature",
    )
    MRSHydrodynamicResistancePlan(
        geometry,
        discretization,
        viscosity=1.0e-3,
        formulation="collocation-only",  # ty: ignore[invalid-argument-type]
    )
    MRSHydrodynamicResistancePlan(
        position,  # ty: ignore[invalid-argument-type]
        discretization,
        viscosity=1.0e-3,
    )
    assert_type(mrs.evaluate(position, orientation), GrandResistanceResult)

    cdl = CDLBEMHydrodynamicResistancePlan(cdl_op)
    assert_type(cdl.evaluate(position, orientation), GrandResistanceResult)

    base_plan: AbstractHydrodynamicResistancePlan = mrs
    lubricated = LubricatedHydrodynamicResistancePlan(
        base_plan,
        lubrication_wall,
        effective_radius_m=1.0e-5,
        viscosity=1.0e-3,
        cutoff_gap_m=5.0e-6,
        minimum_gap_m=1.0e-7,
        blend_width_m=1.0e-6,
    )
    LubricatedHydrodynamicResistancePlan(
        position,  # ty: ignore[invalid-argument-type]
        lubrication_wall,
        effective_radius_m=1.0e-5,
        viscosity=1.0e-3,
        cutoff_gap_m=5.0e-6,
        minimum_gap_m=1.0e-7,
        blend_width_m=1.0e-6,
    )
    lub_result = lubricated.evaluate(position, orientation)
    assert_type(lub_result, GrandResistanceResult)

    defect_plan = ConfinedDefectCorrectionPlan(
        mrs,
        shell_spec,
        wall_backend="callable-walled-velocity",
    )
    ConfinedDefectCorrectionPlan(
        mrs,
        shell_spec,
        wall_backend="fem-immersed",  # ty: ignore[invalid-argument-type]
    )
    ConfinedDefectCorrectionPlan(
        position,  # ty: ignore[invalid-argument-type]
        shell_spec,
    )
    defect_result = defect_plan.solve_confined_resistance(
        position, orientation, walled_solver
    )
    assert_type(defect_result, ConfinedDefectCorrectionResult)
    return lub_result, defect_result


def immersed_lbm_and_drag_extraction(
    dynamics: PreparedLatticeBoltzmannDynamics,
    ib_forcing: ImmersedBoundaryForcingPlan,
    rigid_markers: PreparedRigidMarkerMap,
    bodies: PreparedRigidBodySet,
    state: IBLatticeBoltzmannRigidState,
    runtime_parameters: LatticeBoltzmannRuntimeParameters,
    external_load: RigidBodyLoad,
    vec: Array,
    mat: Array,
    scalar: Array,
) -> tuple[
    IBLatticeBoltzmannRigidStepResult,
    IBLatticeBoltzmannRigidRolloutResult,
    ImmersedDragExtractionResult,
]:
    ib_plan = IBLatticeBoltzmannRigidStepPlan(
        dynamics, ib_forcing, rigid_markers, bodies, substep_count=2
    )
    IBLatticeBoltzmannRigidStepPlan(
        vec,  # ty: ignore[invalid-argument-type]
        ib_forcing,
        rigid_markers,
        bodies,
    )
    stepper = ib_plan.prepare()
    assert_type(stepper, PreparedIBLatticeBoltzmannRigidStepper)
    step_res = stepper.step(
        state, runtime_parameters, 1.0e-4, external_body_load=external_load
    )
    assert_type(step_res, IBLatticeBoltzmannRigidStepResult)
    rollout_res = stepper.rollout(state, runtime_parameters, 1.0e-4, 4)
    assert_type(rollout_res, IBLatticeBoltzmannRigidRolloutResult)

    shell_drag = extract_shell_cauchy_wrench(
        vec, mat, scalar, vec, vec, scalar, 1.0e-3, vec
    )
    assert_type(shell_drag, ImmersedDragExtractionResult)
    pipe_drag = extract_pipe_momentum_deficit_drag(
        vec, vec, scalar, scalar, scalar, scalar, 0, 1000.0, vec
    )
    assert_type(pipe_drag, ImmersedDragExtractionResult)
    extract_pipe_momentum_deficit_drag(
        vec,
        vec,
        scalar,
        scalar,
        scalar,
        scalar,
        3,  # ty: ignore[invalid-argument-type]
        1000.0,
        vec,
    )
    return step_res, rollout_res, pipe_drag


def implicit_rigid_confinement_and_surrogate(
    bodies: PreparedRigidBodySet,
    kinematics: RigidBodyKinematics,
    resistance: Array,
    external_load: RigidBodyLoad,
    key: PRNGKey,
    witness_plan: ContinuousSupportConfinementWitnessPlan,
    free_velocity: Array,
    normalizer: TrainOnlyNormalizer,
    feature_extractor: CholeskyResistanceFeatureExtractor,
    model: AbstractArrayModel,
    numeric_revision: NumericRevision,
    bounds: Array,
    position: Array,
    orientation: Array,
) -> tuple[
    RigidImplicitStepResult,
    ImplicitConfinementStepResult,
    tuple[GrandResistanceResult, ResistanceSupportEvidence],
]:
    rigid_plan = RigidImplicitResistanceStepPlan(bodies, regime="inertial-implicit")
    RigidImplicitResistanceStepPlan(
        bodies,
        regime="explicit-euler",  # ty: ignore[invalid-argument-type]
    )
    RigidImplicitResistanceStepPlan(
        resistance,  # ty: ignore[invalid-argument-type]
    )
    compliance = rigid_plan.effective_compliance_operator(kinematics, resistance, 1.0e-3)
    assert_type(compliance, RigidImplicitComplianceOperator)
    rigid_step = rigid_plan.step(
        kinematics,
        resistance,
        1.0e-3,
        external_load=external_load,
        key=key,
    )
    assert_type(rigid_step, RigidImplicitStepResult)

    contact_plan = ImplicitConfinementContactPlan(
        witness_plan, law="coulomb-cone", friction_coefficient=0.2
    )
    ImplicitConfinementContactPlan(
        witness_plan,
        law="penalty-spring",  # ty: ignore[invalid-argument-type]
    )
    ImplicitConfinementContactPlan(
        resistance,  # ty: ignore[invalid-argument-type]
    )
    contact_step = contact_plan.resolve_step(
        kinematics, free_velocity, compliance, 1.0e-3
    )
    assert_type(contact_step, ImplicitConfinementStepResult)

    envelope = ResistanceSupportEnvelope(
        feature_names=("gap", "angle"),
        lower_bounds=bounds,
        upper_bounds=bounds,
        maximum_reynolds=0.1,
        reference_length_m=1.0e-5,
        schema_id="schema-v",
        normalizer_id="norm-v",
        training_preparation_id="prep-v",
    )
    surrogate_plan = LearnedResistanceSurrogatePlan(
        normalizer, envelope, feature_extractor, viscosity_pa_s=1.0e-3
    )
    LearnedResistanceSurrogatePlan(
        resistance,  # ty: ignore[invalid-argument-type]
        envelope,
        feature_extractor,
        viscosity_pa_s=1.0e-3,
    )
    predicted = surrogate_plan.predict_with_evidence(model, position, orientation)
    assert_type(predicted, tuple[GrandResistanceResult, ResistanceSupportEvidence])
    prepared = surrogate_plan.prepare(
        model, numeric_revision, model_artifact_id="surrogate-artifact"
    )
    assert_type(prepared, PreparedLearnedResistanceSurrogate)
    assert_type(prepared.evaluate(position, orientation), GrandResistanceResult)
    evaluated = prepared.evaluate_with_evidence(position, orientation)
    assert_type(evaluated, tuple[GrandResistanceResult, ResistanceSupportEvidence])
    return rigid_step, contact_step, evaluated
