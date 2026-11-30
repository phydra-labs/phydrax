"""Consumer-visible static typing fixtures for Wave 1-4 Global Relation APIs."""

from collections.abc import Callable, Mapping
from typing import Any, assert_type

import numpy as np
from jax import Array
from numpy.typing import NDArray

from phydrax.conditions import Condition
from phydrax.domain import DomainFunction
from phydrax.enforcement import (
    BatchExecutionMode,
    BoundaryPatchQuadrature,
    complete_global_relation_batch,
    CompletionRule,
    ConditionEvaluationContext,
    EnforcementProgram,
    FieldRealizationResult,
    GlobalRelationBatchSolution,
    GlobalRelationCompletion,
    GlobalRelationEvidence,
    GlobalRelationPlan,
    GlobalRelationSolution,
    GlobalRelationSolverConfig,
    LinearFastPathPolicy,
    prepare_global_relation,
    prepare_stage_global_relation,
    PreparedGlobalRelation,
    RealizationAdmission,
    RealizationStatus,
    solve_global_relation,
    VolumeQuadrature,
)
from phydrax.equations import (
    audit_evolution_green_identity,
    audit_green_identity,
    BiharmonicGreenIdentity,
    BoundaryPartition,
    BoundaryTraceKind,
    EllipticGreenIdentity,
    EvolutionGreenIdentity,
    EvolutionGreenIdentityCertificate,
    GreenIdentityCertificate,
    OrderR1DGreenIdentity,
    TraceComponent,
)
from phydrax.equations.trefftz import (
    AbstractTrefftzBasis,
    DispersionExponentialTestBasis,
    evaluate_trefftz_traces,
    ModifiedHelmholtzRadialBasis,
    PolygonExponentialTestBasis,
    SeparatedHarmonicTestBasis,
    SpaceTimeDispersionBasis,
    SpaceTimeHeatRadialBasis,
    TrefftzResourceEvidence,
    TrialSpaceCertificate,
)
from phydrax.geometry import (
    CauchyTraceLift,
    CoonsEdgeBasisKind,
    EndpointHermiteLift,
    GateOrder,
    HarmonicBallLift,
    HarmonicDiskLift,
    HermiteOrder,
    PreparedTraceExtension,
    SpaceTimeIncrementalLift,
    TraceExtensionLiftAdapter,
    TransfiniteCoonsLift,
)
from phydrax.integration import (
    InterpolatoryAliasingAudit,
    InterpolatoryAxisSpec,
    InterpolatoryMomentPlan,
    NodeRuleKind,
    prepare_interpolatory_moments,
    PreparedInterpolatoryMoments,
)
from phydrax.linalg import PreparedLinearization
from phydrax.nn.operator import (
    AbstractOperatorModel,
    BoundaryCompletedOperator,
    CallableBoundaryDataExtractor,
    CompletedOperatorQueryMode,
    MappingBoundaryDataExtractor,
    OperatorBatch,
    OperatorPrediction,
)
from phydrax.nonlinear import SensitivityStatus
from phydrax.operators.integral.layer_potential import (
    audit_calderon_bridge,
    CalderonBoundaryPartition,
    CalderonBridgeEvidence,
    CalderonGeometryKind,
    CalderonGlobalRelationPlan,
    ClosedPolygonalCurve2D,
    prepare_calderon_global_relation,
)
from phydrax.optim import (
    BFGS,
    BroydenPhiPolicy,
    DenseQuasiNewtonState,
    IterativeStepMetrics,
    MinimizationProblem,
    MinimizationResult,
    OptimizationCapabilities,
    OptimizationTermination,
    SelfScalingPolicy,
    SSBroyden,
)
from phydrax.solver import (
    build_jet_factored_residual_linearization,
    build_spacetime_window_plan,
    functional_jet_factored_linearization_builder,
    FunctionalSolver,
    GlobalRelationWindowAdapter,
    GlobalRelationWindowProblem,
    JetFactoredCompletion,
    JetFactoredLinearizationEvidence,
    JetFactoredLinearizationPolicy,
    JetLinearizationStorage,
    LinearizationSweepMode,
    PointwiseJetDecomposition,
    prepare_spacetime_global_relation,
    SpaceTimeWindowPlan,
)
from phydrax.solver.functional_decomposition import (
    FokasSchwarzCycleRecord,
    FokasSchwarzInterface,
    FokasSchwarzResult,
    FokasSchwarzSubdomain,
    GlobalRelationSchwarzAdapter,
    SchwarzSweepOrder,
    SchwarzTraceState,
    SchwarzTransmissionKind,
    solve_fokas_schwarz,
)


def optim_dense_quasi_newton_contract(
    objective: Callable[[Array], Array],
    params: Array,
    problem: MinimizationProblem,
    termination: OptimizationTermination,
) -> None:
    ssb = SSBroyden(scaling="al-baali", broyden_phi="al-baali", max_dimension=128)
    assert_type(ssb, SSBroyden)
    assert_type(ssb.scaling, SelfScalingPolicy)
    assert_type(ssb.broyden_phi, BroydenPhiPolicy)
    assert_type(ssb.method_id, str)
    assert_type(ssb.capabilities, OptimizationCapabilities)

    ssb_state = ssb.init(params)
    assert_type(ssb_state, DenseQuasiNewtonState)
    assert_type(ssb_state.value, Array)
    assert_type(ssb_state.inverse_hessian, Array)
    assert_type(ssb_state.scaling_tau, Array)
    assert_type(ssb_state.broyden_phi, Array)
    assert_type(ssb_state.curvature_skips, Array)
    assert_type(ssb_state.hessian_resets, Array)

    prepared_state = ssb.prepare_state(objective, params)
    assert_type(prepared_state, DenseQuasiNewtonState)
    _, next_state, next_value = ssb.step(
        objective, params, prepared_state, termination=termination
    )
    assert_type(next_state, DenseQuasiNewtonState)
    assert_type(next_value, Array)
    assert_type(ssb.step_metrics(next_state), IterativeStepMetrics)
    assert_type(
        ssb.solve(problem, params, termination=termination, args=None),
        MinimizationResult,
    )

    bfgs = BFGS(first_step_scale=True, max_dimension=128)
    assert_type(bfgs, BFGS)
    assert_type(bfgs.method_id, str)
    bfgs_state = bfgs.init(params)
    assert_type(bfgs_state, DenseQuasiNewtonState)
    assert_type(bfgs.step_metrics(bfgs_state), IterativeStepMetrics)
    assert_type(
        bfgs.solve(problem, params, termination=termination, args=None),
        MinimizationResult,
    )

    SSBroyden(scaling="invalid")  # ty: ignore[invalid-argument-type]
    SSBroyden(broyden_phi="invalid")  # ty: ignore[invalid-argument-type]
    ssb.step_metrics("not-a-state")  # ty: ignore[invalid-argument-type]


def green_identities_contract(
    u_fn: Callable[[Array], Array],
    phi_fn: Callable[[Array], Array],
    coords_2d: Array,
    normals_2d: Array,
    weights_1d: Array,
    coords_1d: Array,
    coords_st: Array,
) -> None:
    u_trace = TraceComponent("dirichlet", 0, "u")
    dn_trace = TraceComponent("neumann", 1, "dn_u")
    assert_type(u_trace, TraceComponent)
    assert_type(u_trace.kind, BoundaryTraceKind)
    assert_type(u_trace.order, int)
    assert_type(u_trace.label, str)
    assert_type(u_trace.component_id, str)

    partition = BoundaryPartition(
        prescribed={"outer": (u_trace,)},
        unknown_encoded={"outer": (dn_trace,)},
        patch_order=("outer",),
    )
    assert_type(partition, BoundaryPartition)
    assert_type(partition.patch_order, tuple[str, ...])
    assert_type(partition.partition_id, str)

    elliptic = EllipticGreenIdentity(2, shift=1.0)
    assert_type(elliptic, EllipticGreenIdentity)
    assert_type(elliptic.spatial_dim, int)
    assert_type(elliptic.order, int)
    assert_type(elliptic.diffusion, Array | None)
    assert_type(elliptic.shift, float | complex)
    assert_type(elliptic.cauchy_traces, tuple[TraceComponent, ...])
    assert_type(elliptic.required_test_traces, tuple[str, ...])
    assert_type(elliptic.identity_id, str)
    partition.validate_against_identity(elliptic)

    u_traces = elliptic.extract_cauchy_traces(u_fn, coords_2d, normals_2d)
    phi_traces = elliptic.extract_test_traces(phi_fn, coords_2d, normals_2d)
    weights = elliptic.concomitant_weights(phi_traces, normals_2d, coords_2d)
    assert_type(weights["u"], Array)
    assert_type(
        elliptic.boundary_bilinear(u_traces, phi_traces, normals_2d, coords_2d), Array
    )
    assert_type(elliptic.apply_linear_operator(u_fn, coords_2d), Array)
    assert_type(elliptic.apply_adjoint_operator(phi_fn, coords_2d), Array)
    cert = audit_green_identity(
        elliptic,
        u_fn,
        phi_fn,
        volume_coords=coords_2d,
        volume_weights=weights_1d,
        boundary_coords=coords_2d,
        boundary_normals=normals_2d,
        boundary_weights=weights_1d,
    )
    assert_type(cert, GreenIdentityCertificate)
    assert_type(cert.defect, Array)
    assert_type(cert.relative_defect, Array)
    assert_type(cert.certified, Array)

    biharmonic = BiharmonicGreenIdentity(2, shift=0.5)
    assert_type(biharmonic, BiharmonicGreenIdentity)
    assert_type(biharmonic.order, int)
    assert_type(biharmonic.apply_linear_operator(u_fn, coords_2d), Array)

    order_r = OrderR1DGreenIdentity((0.0, 0.0, -1.0, 1.0), shift=0.0)
    assert_type(order_r, OrderR1DGreenIdentity)
    assert_type(order_r.coefficients, tuple[float, ...])
    assert_type(order_r.apply_linear_operator(u_fn, coords_1d), Array)
    assert_type(order_r.apply_conservative_flux_divergence(u_fn, coords_1d), Array | None)

    evolution = EvolutionGreenIdentity(elliptic, (0.5, 1.0), t_start=0.0)
    assert_type(evolution, EvolutionGreenIdentity)
    assert_type(evolution.t_start, float)
    assert_type(evolution.t_end, float)
    assert_type(evolution.window_ends, tuple[float, ...])
    assert_type(evolution.apply_linear_operator(u_fn, coords_st), Array)
    assert_type(evolution.apply_adjoint_operator(phi_fn, coords_st), Array)
    evo_cert = audit_evolution_green_identity(
        evolution,
        u_fn,
        phi_fn,
        volume_coords=coords_2d,
        volume_weights=weights_1d,
        boundary_coords=coords_2d,
        boundary_normals=normals_2d,
        boundary_weights=weights_1d,
        time_nodes=weights_1d,
        time_weights=weights_1d,
    )
    assert_type(evo_cert, EvolutionGreenIdentityCertificate)
    assert_type(evo_cert.certified, Array)

    TraceComponent("invalid-trace")  # ty: ignore[invalid-argument-type]
    EvolutionGreenIdentity("not-an-identity", (1.0,))  # ty: ignore[invalid-argument-type]


def trefftz_test_bases_contract(
    coords_1d: Array,
    normals_1d: Array,
    coords_2d: Array,
    normals_2d: Array,
    coords_3d: Array,
    vertices: Array,
) -> None:
    sep = SeparatedHarmonicTestBasis((0.0, 1.0), (0.0, 1.0), 4)
    assert_type(sep, SeparatedHarmonicTestBasis)
    assert_type(sep.dimension, int)
    assert_type(sep.rank, int)
    assert_type(sep.basis_id, str)
    assert_type(sep.certificate, TrialSpaceCertificate)
    assert_type(sep.resource_evidence, TrefftzResourceEvidence)
    assert_type(sep.evaluate(coords_2d), Array)
    assert_type(sep.evaluate_traces(coords_2d, normals_2d, ("u", "dn_u"))["u"], Array)

    radial = ModifiedHelmholtzRadialBasis((0.0, 0.0), 1.0, 2.0, 4)
    assert_type(radial, ModifiedHelmholtzRadialBasis)
    assert_type(radial.kappa, float)
    assert_type(radial.evaluate(coords_2d), Array)
    assert_type(
        evaluate_trefftz_traces(radial, coords_2d, normals_2d, ("u",))["u"], Array
    )

    poly = PolygonExponentialTestBasis.from_polygon(
        vertices, shift=0.0, num_frequencies=3
    )
    assert_type(poly, PolygonExponentialTestBasis)
    assert_type(poly.real_output, bool)
    assert_type(poly.evaluate(coords_2d), Array)

    disp = DispersionExponentialTestBasis((0.0, 1.0), (0.0, 0.0, -1.0), shift=1.0)
    assert_type(disp, DispersionExponentialTestBasis)
    assert_type(disp.bounds, tuple[float, float])
    assert_type(disp.evaluate(coords_1d), Array)
    assert_type(disp.evaluate_traces(coords_1d, normals_1d, ("u", "d1_u"))["d1_u"], Array)

    st_heat = SpaceTimeHeatRadialBasis(
        (0.0, 0.0), 1.0, (1.0, 2.0), 3, t_start=0.0, t_end=1.0, diffusivity=0.5
    )
    assert_type(st_heat, SpaceTimeHeatRadialBasis)
    assert_type(st_heat.kappas, tuple[float, ...])
    assert_type(st_heat.evaluate(coords_3d), Array)
    assert_type(
        st_heat.evaluate_traces(coords_3d, normals_2d, ("u", "dt_u"))["dt_u"], Array
    )

    st_disp = SpaceTimeDispersionBasis(
        (0.0, 1.0), (0.0, 0.0, 0.0, 1.0), (1.0, 2.0), t_start=0.0, t_end=1.0
    )
    assert_type(st_disp, SpaceTimeDispersionBasis)
    assert_type(st_disp.evaluate(coords_2d), Array)
    assert_type(
        st_disp.evaluate_traces(coords_2d, normals_1d, ("u", "dt_u"))["dt_u"], Array
    )

    evaluate_trefftz_traces("not-a-basis", coords_2d, normals_2d, ("u",))  # ty: ignore[invalid-argument-type]


def affine_trace_lifts_contract(
    coords_1d: Array,
    coords_2d: Array,
    coords_3d: Array,
    normals_2d: Array,
    z: Array,
    v_vals: Array,
    boundary_data: Mapping[str, Any],
    psi_fn: Callable[[Array], Array],
    basis_fn: Callable[[Array], Array],
    gate_fn: Callable[[Array], Array],
    prepared_extension: PreparedTraceExtension,
    boundary_basis: Array,
) -> None:
    disk = HarmonicDiskLift(center=(0.0, 0.0), radius=1.0, max_mode=3, gate_order=1)
    assert_type(disk, HarmonicDiskLift)
    assert_type(disk.spatial_dim, int)
    assert_type(disk.num_unknowns, int)
    assert_type(disk.gate_order, GateOrder)
    assert_type(disk.lift_id, str)
    assert_type(disk.evaluate(coords_2d, z, boundary_data), Array)
    assert_type(disk.completed_value(coords_2d, z, v_vals, boundary_data), Array)
    assert_type(
        disk.basis_traces(coords_2d, normals_2d, ("dirichlet", "neumann"))["neumann"],
        Array,
    )

    ball = HarmonicBallLift(
        center=(0.0, 0.0, 0.0), radius=1.0, max_degree=2, gate_order=2
    )
    assert_type(ball, HarmonicBallLift)
    assert_type(ball.basis(coords_3d), Array)
    assert_type(ball.gate(coords_3d), Array)

    coons = TransfiniteCoonsLift(
        x_bounds=(0.0, 1.0),
        y_bounds=(0.0, 1.0),
        unknown_edges=("east",),
        edge_modes=3,
        edge_basis="legendre",
        gate_order=1,
    )
    assert_type(coons, TransfiniteCoonsLift)
    assert_type(coons.edge_basis, CoonsEdgeBasisKind)
    assert_type(coons.reference_coords(coords_2d), tuple[Array, Array])

    hermite = EndpointHermiteLift(
        0.0, 1.0, order=3, unknown_jets=(("right", 0), ("right", 1))
    )
    assert_type(hermite, EndpointHermiteLift)
    assert_type(hermite.order, HermiteOrder)
    assert_type(hermite.evaluate(coords_1d, z, boundary_data), Array)

    cauchy = CauchyTraceLift(
        2,
        psi_fn,
        dirichlet_basis_fn=basis_fn,
        num_dirichlet_unknowns=2,
        neumann_basis_fn=basis_fn,
        num_neumann_unknowns=2,
    )
    assert_type(cauchy, CauchyTraceLift)
    assert_type(cauchy.num_unknowns, int)
    assert_type(cauchy.gate(coords_2d), Array)

    ext_lift = TraceExtensionLiftAdapter(
        prepared_extension,
        boundary_basis,
        field_basis_fn=basis_fn,
        gate_fn=gate_fn,
        spatial_dim=2,
    )
    assert_type(ext_lift, TraceExtensionLiftAdapter)
    assert_type(ext_lift.prepared_extension, PreparedTraceExtension)
    assert_type(ext_lift.basis(coords_2d), Array)

    st_lift = SpaceTimeIncrementalLift(disk, t0=0.0, t1=1.0, num_time_modes=3)
    assert_type(st_lift, SpaceTimeIncrementalLift)
    assert_type(st_lift.num_time_modes, int)
    assert_type(st_lift.temporal_basis(coords_1d), Array)
    assert_type(st_lift.evaluate(coords_3d, z, boundary_data), Array)

    HarmonicDiskLift(gate_order=3)  # ty: ignore[invalid-argument-type]
    SpaceTimeIncrementalLift("not-a-lift")  # ty: ignore[invalid-argument-type]
    TraceExtensionLiftAdapter(
        "not-an-extension",  # ty: ignore[invalid-argument-type]
        boundary_basis,
        field_basis_fn=basis_fn,
        gate_fn=gate_fn,
        spatial_dim=2,
    )


def interpolatory_moments_contract(
    factor_x: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    factor_y: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    grid_values: Array,
) -> None:
    axis_x = InterpolatoryAxisSpec(
        0.0, 1.0, 8, node_rule="gauss-legendre", fine_subintervals=2
    )
    axis_y = InterpolatoryAxisSpec(0.0, 1.0, 8, node_rule="chebyshev-lobatto")
    assert_type(axis_x, InterpolatoryAxisSpec)
    assert_type(axis_x.num_nodes, int)
    assert_type(axis_x.node_rule, NodeRuleKind)
    assert_type(axis_x.auto_fine_subintervals(4.0), int)

    plan = InterpolatoryMomentPlan((axis_x, axis_y), ((factor_x, factor_y),), num_tests=6)
    assert_type(plan, InterpolatoryMomentPlan)
    assert_type(plan.ndim, int)
    assert_type(plan.grid_shape, tuple[int, ...])
    assert_type(plan.plan_id, str)

    prepared = prepare_interpolatory_moments(plan)
    assert_type(prepared, PreparedInterpolatoryMoments)
    assert_type(prepared.audit, InterpolatoryAliasingAudit)
    assert_type(prepared.total_nodes, int)
    assert_type(prepared.coordinates(), Array)
    assert_type(prepared.moments(grid_values), Array)
    assert_type(prepared.dense_weight_matrix(), Array)

    InterpolatoryAxisSpec(0.0, 1.0, 8, node_rule="midpoint")  # ty: ignore[invalid-argument-type]
    prepare_interpolatory_moments("not-a-plan")  # ty: ignore[invalid-argument-type]


def global_relation_core_contract(
    identity: EllipticGreenIdentity,
    partition: BoundaryPartition,
    test_basis: SeparatedHarmonicTestBasis,
    lift: HarmonicDiskLift,
    vol_quad: VolumeQuadrature,
    bnd_quad: Mapping[str, BoundaryPatchQuadrature],
    v_at_volume: Array,
    batched_v: Array,
    boundary_data: Mapping[str, Any],
    condition: Condition,
    fields: Mapping[str, DomainFunction],
    context: ConditionEvaluationContext,
    basis_factory: Callable[[float | complex], AbstractTrefftzBasis],
) -> None:
    config = GlobalRelationSolverConfig(
        max_iterations=20,
        linear_fast_path="auto",
        require_pd_for_least_squares=True,
    )
    assert_type(config, GlobalRelationSolverConfig)
    assert_type(config.linear_fast_path, LinearFastPathPolicy)
    assert_type(config.config_id, str)

    plan = GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=test_basis,
        lift=lift,
        volume_quadrature=vol_quad,
        boundary_quadrature=bnd_quad,
        rule="least-squares",
        is_linear=False,
    )
    assert_type(plan, GlobalRelationPlan)
    assert_type(plan.rule, CompletionRule)
    assert_type(plan.plan_id, str)

    prepared = prepare_global_relation(plan)
    assert_type(prepared, PreparedGlobalRelation)
    assert_type(prepared.K_star, Array)
    assert_type(prepared.num_tests, int)
    assert_type(prepared.num_unknowns, int)
    assert_type(prepared.num_reduced, int)
    assert_type(prepared.rule, CompletionRule)
    assert_type(prepared.prepared_id, str)

    stage_prepared = prepare_stage_global_relation(
        identity,
        partition,
        basis_factory,
        lift,
        vol_quad,
        bnd_quad,
        dt=0.1,
        theta_shift=0.5,
        rule="projected",
    )
    assert_type(stage_prepared, PreparedGlobalRelation)

    solution = solve_global_relation(
        prepared,
        v_at_volume,
        None,
        boundary_data,
        config=config,
    )
    assert_type(solution, GlobalRelationSolution)
    assert_type(solution.z, Array)
    assert_type(solution.defining_jacobian, Array)
    assert_type(solution.evidence, GlobalRelationEvidence)
    assert_type(solution.evidence.residual_norm, Array)
    assert_type(solution.evidence.condition_number, Array)
    assert_type(solution.evidence.status, RealizationStatus)
    assert_type(solution.evidence.sensitivity_status, SensitivityStatus)

    batch_solution = complete_global_relation_batch(
        prepared,
        batched_v,
        None,
        boundary_data,
        execution="vmap",
        config=config,
    )
    assert_type(batch_solution, GlobalRelationBatchSolution)
    assert_type(batch_solution.z, Array)
    assert_type(batch_solution.all_certified, Array)
    assert_type(batch_solution.execution, BatchExecutionMode)

    completion = GlobalRelationCompletion(
        prepared,
        source_field="u",
        boundary_data=boundary_data,
        solver_config=config,
    )
    assert_type(completion, GlobalRelationCompletion)
    assert_type(completion.admission(condition), RealizationAdmission)
    assert_type(completion.realize(fields, context=context), FieldRealizationResult)

    GlobalRelationPlan(
        green_identity=identity,
        partition=partition,
        test_basis=test_basis,
        lift=lift,
        volume_quadrature=vol_quad,
        boundary_quadrature=bnd_quad,
        rule="unknown",  # ty: ignore[invalid-argument-type]
    )
    prepare_global_relation("not-a-plan")  # ty: ignore[invalid-argument-type]
    solve_global_relation(
        "not-prepared",  # ty: ignore[invalid-argument-type]
        v_at_volume,
        None,
        boundary_data,
    )


def boundary_completed_operator_contract(
    base_operator: AbstractOperatorModel,
    prepared: PreparedGlobalRelation,
    batch: OperatorBatch,
    extract_fn: Callable[[OperatorBatch], Mapping[str, Any]],
) -> None:
    mapping_extractor = MappingBoundaryDataExtractor({"dirichlet_values": "bc"})
    assert_type(mapping_extractor, MappingBoundaryDataExtractor)
    assert_type(mapping_extractor.required_inputs, tuple[str, ...])
    assert_type(mapping_extractor.extractor_id, str)
    assert_type(mapping_extractor.extract(batch), Mapping[str, Any])

    callable_extractor = CallableBoundaryDataExtractor(
        extract_fn, required_inputs=("bc",), identity="custom-bc"
    )
    assert_type(callable_extractor, CallableBoundaryDataExtractor)
    assert_type(callable_extractor.extract(batch), Mapping[str, Any])

    completed = BoundaryCompletedOperator(
        base_operator,
        prepared,
        mapping_extractor,
        query_mode="point",
        batch_execution="vmap",
    )
    assert_type(completed, BoundaryCompletedOperator)
    assert_type(completed.query_mode, CompletedOperatorQueryMode)
    assert_type(completed.prepared_relation, PreparedGlobalRelation)
    assert_type(completed.operator_id, str)
    assert_type(completed(batch), Array)
    assert_type(completed.complete_batch(batch), GlobalRelationBatchSolution)
    assert_type(completed.predict_prevalidated(batch), OperatorPrediction)

    BoundaryCompletedOperator(
        base_operator,
        prepared,
        callable_extractor,
        query_mode="mesh",  # ty: ignore[invalid-argument-type]
    )
    BoundaryCompletedOperator(
        "not-an-operator",  # ty: ignore[invalid-argument-type]
        prepared,
        mapping_extractor,
    )


def calderon_bridge_contract(
    curve: ClosedPolygonalCurve2D,
    lift: HarmonicDiskLift,
    volume_coords: Array,
    volume_weights: Array,
) -> None:
    partition = CalderonBoundaryPartition(
        4,
        4,
        prescribed_dirichlet=(0, 1, 2, 3),
        unknown_encoded_neumann=(0, 1, 2, 3),
    )
    assert_type(partition, CalderonBoundaryPartition)
    assert_type(partition.partition_id, str)

    plan = CalderonGlobalRelationPlan(
        geometry_kind="polygon-2d",
        partition=partition,
        lift=lift,
        volume_coords=volume_coords,
        volume_weights=volume_weights,
        galerkin_2d=curve,
        rule="least-squares",
    )
    assert_type(plan, CalderonGlobalRelationPlan)
    assert_type(plan.geometry_kind, CalderonGeometryKind)
    assert_type(plan.plan_id, str)

    prepared = prepare_calderon_global_relation(plan)
    assert_type(prepared, PreparedGlobalRelation)

    evidence = audit_calderon_bridge(plan, tolerance=1e-3)
    assert_type(evidence, CalderonBridgeEvidence)
    assert_type(evidence.constant_harmonic_defect, Array)
    assert_type(evidence.linear_harmonic_defect, Array)
    assert_type(evidence.identity_certified, Array)
    assert_type(evidence.geometry_kind, CalderonGeometryKind)
    assert_type(evidence.evidence_id, str)

    CalderonGlobalRelationPlan(
        geometry_kind="tetra-3d",  # ty: ignore[invalid-argument-type]
        partition=partition,
        lift=lift,
        volume_coords=volume_coords,
        volume_weights=volume_weights,
        galerkin_2d=curve,
    )
    prepare_calderon_global_relation("not-a-plan")  # ty: ignore[invalid-argument-type]
    audit_calderon_bridge("not-a-plan")  # ty: ignore[invalid-argument-type]


def spacetime_window_contract(
    spatial_identity: EllipticGreenIdentity,
    partition: BoundaryPartition,
    test_basis: SpaceTimeHeatRadialBasis,
    spatial_lift: HarmonicDiskLift,
    vol_quad: VolumeQuadrature,
    bnd_quad: Mapping[str, BoundaryPatchQuadrature],
    initial_fn: Callable[[Array], Array],
    window_builder: Callable[
        [
            int,
            tuple[Array, Array],
            Callable[[Array], Array],
            Mapping[str, DomainFunction] | None,
        ],
        GlobalRelationWindowProblem,
    ],
    bounds: tuple[Array, Array],
    solver: FunctionalSolver,
    previous_terminal: Mapping[str, DomainFunction],
) -> None:
    window_plan = build_spacetime_window_plan(
        spatial_identity=spatial_identity,
        partition=partition,
        test_basis=test_basis,
        spatial_lift=spatial_lift,
        spatial_volume_quadrature=vol_quad,
        spatial_boundary_quadrature=bnd_quad,
        t_start=0.0,
        t_end=1.0,
        num_nested_windows=2,
        num_time_modes=3,
        rule="projected",
    )
    assert_type(window_plan, SpaceTimeWindowPlan)
    assert_type(window_plan.num_nested_windows, int)
    assert_type(window_plan.as_single_horizon_plan(), GlobalRelationPlan)

    prepared = prepare_spacetime_global_relation(window_plan)
    assert_type(prepared, PreparedGlobalRelation)
    assert_type(window_plan.prepare(), PreparedGlobalRelation)

    adapter = GlobalRelationWindowAdapter(
        field_name="u",
        initial_condition=initial_fn,
        window_builder=window_builder,
    )
    assert_type(adapter, GlobalRelationWindowAdapter)
    assert_type(adapter.adapter_id, str)
    built_solver = adapter.build_solver(None, 0, bounds, None)
    assert_type(built_solver, FunctionalSolver)
    terminal = adapter.terminal_fields(solver, 0, bounds)
    assert_type(terminal["u"], DomainFunction)
    metrics = adapter.seam_metrics(previous_terminal, solver, 1, bounds)
    assert_type(metrics["seam_max_error"], Array)

    prepare_spacetime_global_relation("not-a-plan")  # ty: ignore[invalid-argument-type]


def jet_factored_linearization_contract(
    residual_fn: Callable[[Array, Array], Array],
    completion_fn: Callable[[Array], GlobalRelationSolution | JetFactoredCompletion],
    optimality_fn: Callable[[Array, Array], Array],
    jet_fn: Callable[[Array], Array],
    residual_from_jet: Callable[[Array, Array], Array],
    params: Array,
    enforcement: EnforcementProgram,
) -> None:
    policy = JetFactoredLinearizationPolicy(storage="factored", sweep_mode="auto")
    assert_type(policy, JetFactoredLinearizationPolicy)
    assert_type(policy.storage, JetLinearizationStorage)
    assert_type(policy.sweep_mode, LinearizationSweepMode)
    assert_type(policy.policy_id, str)

    pointwise = PointwiseJetDecomposition(jet_fn, residual_from_jet)
    assert_type(pointwise, PointwiseJetDecomposition)

    linearization, evidence = build_jet_factored_residual_linearization(
        residual_fn,
        completion_fn,
        params,
        policy=policy,
        optimality_fn=optimality_fn,
        rule="least-squares",
    )
    assert_type(linearization, PreparedLinearization)
    assert_type(evidence, JetFactoredLinearizationEvidence)
    assert_type(evidence.storage, JetLinearizationStorage)
    assert_type(evidence.rank_update_bound, int)
    assert_type(evidence.defining_condition_number, Array)
    assert_type(evidence.certified, Array)

    dense_policy = JetFactoredLinearizationPolicy(storage="dense", sweep_mode="auto")
    dense_lin, dense_ev = build_jet_factored_residual_linearization(
        residual_fn,
        completion_fn,
        params,
        policy=dense_policy,
        optimality_fn=optimality_fn,
        rule="least-squares",
        pointwise_jet=pointwise,
    )
    assert_type(dense_lin, PreparedLinearization)
    assert_type(dense_ev, JetFactoredLinearizationEvidence)
    assert_type(dense_ev.certified, Array)

    builder = functional_jet_factored_linearization_builder(enforcement, policy=policy)
    assert_type(
        builder,
        Callable[[Any, Any, Any], Callable[[Any], PreparedLinearization] | None],
    )

    JetFactoredLinearizationPolicy(storage="sparse")  # ty: ignore[invalid-argument-type]
    functional_jet_factored_linearization_builder(
        enforcement,
        policy="not-a-policy",  # ty: ignore[invalid-argument-type]
    )


def fokas_schwarz_contract(
    solver_left: FunctionalSolver,
    solver_right: FunctionalSolver,
    prepared_left: PreparedGlobalRelation,
    prepared_right: PreparedGlobalRelation,
    coords: Array,
    normals: Array,
    policy: JetFactoredLinearizationPolicy,
) -> None:
    sub_left = FokasSchwarzSubdomain(
        subdomain_id="left",
        solver=solver_left,
        prepared_relation=prepared_left,
    )
    sub_right = FokasSchwarzSubdomain(
        subdomain_id="right",
        solver=solver_right,
        prepared_relation=prepared_right,
    )
    assert_type(sub_left, FokasSchwarzSubdomain)

    interface = FokasSchwarzInterface(
        interface_id="seam",
        left_index=0,
        right_index=1,
        left_coords=coords,
        left_normals=normals,
        left_data_keys=("east",),
        right_data_keys=("west",),
        left_transmission="dirichlet",
        right_transmission="neumann",
    )
    assert_type(interface, FokasSchwarzInterface)
    assert_type(interface.left_transmission, SchwarzTransmissionKind)

    adapter = GlobalRelationSchwarzAdapter((sub_left, sub_right), (interface,))
    assert_type(adapter, GlobalRelationSchwarzAdapter)
    trace_state = adapter.initial_trace_state()
    assert_type(trace_state, SchwarzTraceState)
    assert_type(adapter.subdomain_boundary_data(0, trace_state), Mapping[str, Any])

    sweep: SchwarzSweepOrder = "gauss-seidel"
    result = solve_fokas_schwarz(
        adapter,
        max_cycles=4,
        sweep=sweep,
        residual_linearization_policy=policy,
    )
    assert_type(result, FokasSchwarzResult)
    assert_type(result.solvers, tuple[FunctionalSolver, ...])
    assert_type(result.completed_fields, tuple[DomainFunction, ...])
    assert_type(result.trace_state, SchwarzTraceState)
    assert_type(result.max_value_jump, Array)
    assert_type(result.max_flux_jump, Array)
    assert_type(result.history, tuple[FokasSchwarzCycleRecord, ...])
    assert_type(result.converged, bool)

    FokasSchwarzInterface(
        interface_id="bad-seam",
        left_index=0,
        right_index=1,
        left_coords=coords,
        left_normals=normals,
        left_data_keys=("east",),
        right_data_keys=("west",),
        left_transmission="cauchy",  # ty: ignore[invalid-argument-type]
    )
    solve_fokas_schwarz(adapter, sweep="red-black")  # ty: ignore[invalid-argument-type]
