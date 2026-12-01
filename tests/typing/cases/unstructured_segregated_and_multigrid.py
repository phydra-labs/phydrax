"""Static typing contracts for pairwise multigrid, collocated FVM, and segregated CFD."""

from typing import assert_type

from jax import Array

from phydrax.discretization import (
    AbstractCollocatedFVBoundary,
    assemble_fv_system,
    AssembledFVSystem,
    cell_limited_gradient,
    CollocatedFVBoundarySet,
    ConvectionSchemeKind,
    ddt_flux_correction,
    EmptyFVBoundary,
    evaluate_convection_face_weights,
    evaluate_face_normal_gradient,
    EvaluatedFVBoundaryData,
    extract_momentum_coupling,
    face_flux_courant_number,
    FaceNormalGradientKind,
    FixedFluxPressureFVBoundary,
    FixedGradientFVBoundary,
    FixedValueFVBoundary,
    FVBoundaryContext,
    FVConvectionTerm,
    FVDiffusionTerm,
    FVExplicitSourceTerm,
    FVLinearSourceTerm,
    FVTemporalTerm,
    gauss_green_gradient,
    GradientLimiterKind,
    GradientSchemeKind,
    InletOutletFVBoundary,
    LinearSourceMode,
    MomentumCouplingData,
    pin_cells,
    pin_reference_cell,
    PreparedFaceCSRAssemblyPlan,
    PreparedUnstructuredCollocatedOperators,
    reconstruct_cell_vector,
    reconstruct_pressure_face_flux,
    relax_field,
    relax_matrix,
    RobinFVBoundary,
    SlipDampingMode,
    SlipFVBoundary,
    SymmetryFVBoundary,
    TemporalSchemeKind,
    to_component_sparse_operator,
    to_sparse_operator,
    TotalPressureFVBoundary,
    UnstructuredFiniteVolumeDiscretization,
    UnstructuredFVTerm,
    ZeroGradientFVBoundary,
)
from phydrax.interchange import (
    OpenFoamFiniteVolumeBridge,
    OpenFoamImportResult,
    unstructured_fv_plan_from_openfoam,
)
from phydrax.linalg import (
    CoarseCorrectionScalingKind,
    DenseInversePreconditionerBuilder,
    JacobiPreconditionerBuilder,
    LinearSolveControl,
    MultigridCyclePolicy,
    PairwiseAggregationHierarchyBuilder,
    PairwiseAggregationPolicy,
    PairwiseMatchingKind,
    ResidualScalingKind,
    TolerancePolicy,
)
from phydrax.solver import (
    constrain_pressure_normal_gradient,
    SegregatedCheckpointingKind,
    SegregatedTemporalScheme,
    UnstructuredPIMPLEPlan,
    UnstructuredPIMPLEStepResult,
    UnstructuredScalarTransportPlan,
    UnstructuredScalarTransportResult,
    UnstructuredSegregatedStatus,
    UnstructuredSegregatedStepState,
    UnstructuredSIMPLEPlan,
    UnstructuredSIMPLEResult,
)
from phydrax.sparse import SparseCoordinateOperator


def check_track_a_typing(min_steps_arr: Array) -> None:
    scaling: ResidualScalingKind = "l1-mean-shifted"
    tol = TolerancePolicy(
        relative=1e-6,
        absolute=1e-10,
        max_steps=100,
        residual_scaling=scaling,
        min_steps=2,
        check_frequency=4,
    )
    assert_type(tol, TolerancePolicy)
    TolerancePolicy(
        residual_scaling="bogus",  # ty: ignore[invalid-argument-type]
    )

    ctrl = LinearSolveControl(minimum_steps=min_steps_arr)
    assert_type(ctrl, LinearSolveControl)

    coarse_scaling: CoarseCorrectionScalingKind = "rayleigh-jacobi"
    cycle = MultigridCyclePolicy("v", coarse_correction_scaling=coarse_scaling)
    assert_type(cycle, MultigridCyclePolicy)
    MultigridCyclePolicy(
        "v",
        coarse_correction_scaling="bad",  # ty: ignore[invalid-argument-type]
    )

    matching: PairwiseMatchingKind = "notay-double"
    pw_policy = PairwiseAggregationPolicy(
        merge_levels=2,
        matching_strategy=matching,
    )
    assert_type(pw_policy, PairwiseAggregationPolicy)
    PairwiseAggregationPolicy(
        merge_levels="two",  # ty: ignore[invalid-argument-type]
    )
    PairwiseAggregationPolicy(
        matching_strategy="bad",  # ty: ignore[invalid-argument-type]
    )

    builder = PairwiseAggregationHierarchyBuilder(
        pw_policy,
        JacobiPreconditionerBuilder(relaxation=2.0 / 3.0),
        DenseInversePreconditionerBuilder(),
        cycle_policy=cycle,
    )
    assert_type(builder, PairwiseAggregationHierarchyBuilder)


def check_track_b_and_c_typing(
    discretization: UnstructuredFiniteVolumeDiscretization,
    operators: PreparedUnstructuredCollocatedOperators,
    field: Array,
    vel: Array,
    pressure: Array,
    face_flux: Array,
    diffusivity: Array,
    mask: Array,
    openfoam_result: OpenFoamImportResult,
) -> None:
    sn_kind: FaceNormalGradientKind = "limited-corrected"
    conv_kind: ConvectionSchemeKind = "linear-upwind-v"
    grad_kind: GradientSchemeKind = "gauss-green"
    lim_kind: GradientLimiterKind = "venkatakrishnan"
    temp_kind: TemporalSchemeKind = "bdf2"
    slip_mode: SlipDampingMode = "implicit"
    src_mode: LinearSourceMode = "sign-split"

    gg = gauss_green_gradient(operators, field, skewness_corrected=True)
    assert_type(gg, Array)
    lim_g = cell_limited_gradient(
        operators, field, base_scheme=grad_kind, limiter=lim_kind
    )
    assert_type(lim_g, Array)
    sn_full, sn_corr = evaluate_face_normal_gradient(
        operators, field, scheme=sn_kind, gradient_scheme=grad_kind
    )
    assert_type(sn_full, Array)
    assert_type(sn_corr, Array)
    w_imp, c_def = evaluate_convection_face_weights(
        operators, vel, face_flux, scheme=conv_kind, gradient_limiter=lim_kind
    )
    assert_type(w_imp, Array)
    assert_type(c_def, Array)
    rec = reconstruct_cell_vector(operators, face_flux)
    assert_type(rec, Array)
    ddt_c = ddt_flux_correction(operators, vel, face_flux, 0.01, scheme=temp_kind)
    assert_type(ddt_c, Array)
    co_cell, co_max, co_mean = face_flux_courant_number(operators, face_flux, 0.01)
    assert_type(co_cell, Array)
    assert_type(co_max, Array)
    assert_type(co_mean, Array)

    bcs: dict[str, AbstractCollocatedFVBoundary] = {
        "inlet": FixedValueFVBoundary(1.0),
        "outlet": InletOutletFVBoundary(0.0),
        "wall": SlipFVBoundary(mode=slip_mode),
        "sym": SymmetryFVBoundary(mode="deferred"),
        "grad": FixedGradientFVBoundary(0.0),
        "zg": ZeroGradientFVBoundary(),
        "robin": RobinFVBoundary(0.5, 1.0, 0.0),
        "tp": TotalPressureFVBoundary(0.0),
        "ffp": FixedFluxPressureFVBoundary(),
        "empty": EmptyFVBoundary(),
    }
    SlipFVBoundary(mode="invalid")  # ty: ignore[invalid-argument-type]

    bset = CollocatedFVBoundarySet(discretization, bcs)
    assert_type(bset, CollocatedFVBoundarySet)
    CollocatedFVBoundarySet(
        discretization,
        {"inlet": 1.0},  # ty: ignore[invalid-argument-type]
    )
    ctx = FVBoundaryContext(face_flux=face_flux, velocity=vel, pressure=pressure)
    assert_type(ctx, FVBoundaryContext)
    bdata = bset.evaluate(vel, operators, context=ctx)
    assert_type(bdata, EvaluatedFVBoundaryData)

    plan = PreparedFaceCSRAssemblyPlan.from_operators(operators)
    assert_type(plan, PreparedFaceCSRAssemblyPlan)
    terms: tuple[UnstructuredFVTerm, ...] = (
        FVTemporalTerm(scheme=temp_kind, dt=0.01, previous=vel),
        FVConvectionTerm(face_flux=face_flux, scheme=conv_kind, bounded=True),
        FVDiffusionTerm(face_diffusivity=diffusivity, sn_grad=sn_kind),
        FVLinearSourceTerm(coeff=field, mode=src_mode),
        FVExplicitSourceTerm(source=vel),
    )
    system = assemble_fv_system(plan, operators, vel, bset, terms, boundary_context=ctx)
    assert_type(system, AssembledFVSystem)
    assert_type(to_sparse_operator(system), SparseCoordinateOperator)
    assert_type(to_component_sparse_operator(system, 0), SparseCoordinateOperator)
    assert_type(relax_matrix(system, vel, 0.7), AssembledFVSystem)
    assert_type(relax_field(vel, vel, 0.7), Array)
    assert_type(pin_reference_cell(system, 0, 0.0), AssembledFVSystem)
    assert_type(pin_cells(system, mask, vel), AssembledFVSystem)
    assert_type(
        extract_momentum_coupling(system, vel, discretization.cell_volumes),
        MomentumCouplingData,
    )
    assert_type(reconstruct_pressure_face_flux(system, pressure, operators), Array)

    bridge = unstructured_fv_plan_from_openfoam(openfoam_result)
    assert_type(bridge, OpenFoamFiniteVolumeBridge)
    assert_type(bridge.map_openfoam_cell_field(field), Array)
    assert_type(bridge.map_mesh_cell_field_to_openfoam(field), Array)

    assert_type(
        constrain_pressure_normal_gradient(operators, bdata, face_flux, diffusivity),
        Array,
    )

    scalar_plan = UnstructuredScalarTransportPlan(
        operators, plan, bset, convection_scheme=conv_kind
    )
    assert_type(scalar_plan, UnstructuredScalarTransportPlan)
    scalar_res = scalar_plan.solve(field, face_flux, diffusivity)
    assert_type(scalar_res, UnstructuredScalarTransportResult)

    simple_plan = UnstructuredSIMPLEPlan(
        operators, plan, bset, bset, convection_scheme=conv_kind
    )
    assert_type(simple_plan, UnstructuredSIMPLEPlan)
    simple_res = simple_plan.solve(vel, pressure, 0.01)
    assert_type(simple_res, UnstructuredSIMPLEResult)
    diff_res, diff_out = simple_plan.solve_differentiable(vel, pressure, 0.01)
    assert_type(diff_res, UnstructuredSIMPLEResult)
    del diff_out

    seg_scheme: SegregatedTemporalScheme = "bdf2"
    ckpt: SegregatedCheckpointingKind = "step"
    pimple_plan = UnstructuredPIMPLEPlan(
        operators,
        plan,
        bset,
        bset,
        outer_correctors=2,
        temporal_scheme=seg_scheme,
    )
    assert_type(pimple_plan, UnstructuredPIMPLEPlan)
    UnstructuredPIMPLEPlan(
        operators,
        plan,
        bset,
        bset,
        temporal_scheme="rk4",  # ty: ignore[invalid-argument-type]
    )
    step_state = UnstructuredSegregatedStepState.initialize(
        operators, vel, pressure, bset
    )
    assert_type(step_state, UnstructuredSegregatedStepState)
    step_res = pimple_plan.step(step_state, 0.01, 0.01)
    assert_type(step_res, UnstructuredPIMPLEStepResult)
    int_res = pimple_plan.integrate(step_state, 0.01, 3, 0.01, checkpointing=ckpt)
    assert_type(int_res, UnstructuredPIMPLEStepResult)
    assert_type(UnstructuredSegregatedStatus(0), UnstructuredSegregatedStatus)
