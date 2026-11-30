"""Static typing contracts for unfitted mechanics, multigrid, and implicit topology."""

from collections.abc import Callable
from typing import assert_type

from jax import Array

import phydrax.typing as pt
from phydrax.applications.solid_mechanics import (
    DiffuseLoadEvidence,
    DiffuseSurfaceTraction,
    HiddenPhiNucleationPolicy,
    ImplicitDesignMode,
    ImplicitShapeTopologyDesign,
    ImplicitShapeTopologyResult,
    ImplicitSplitSensitivities,
    LoadCase,
    MaterialInterpolation,
    neo_hookean_form,
    prepare_diffuse_surface_traction,
    solve_implicit_shape_topology,
)
from phydrax.backends import AmgXNoiseGuardMode, AmgXPolicy
from phydrax.discretization import (
    audit_unfitted_resolution,
    CellMesh,
    certify_support_rigid_modes,
    certify_trace_inverse,
    CutFiniteElementPlan,
    DiffuseDomainPlan,
    DiffuseProfileKind,
    DiffuseQuadratureFields,
    EmbeddedSurfaceQuadrature,
    evaluate_diffuse_fields_at_points,
    FiniteElementDiscretization,
    IntegrationDomain,
    LevelSetSignConvention,
    prepare_cut_finite_element_plan,
    rigid_body_moment_rows,
    SupportRigidModeEvidence,
    TraceInverseEvidence,
    trim_inactive_cells,
    TrimmedMeshPlan,
    UnfittedFormulationKind,
    UnfittedResolutionEvidence,
    UnfittedResolutionStatus,
)
from phydrax.discretization.amr import (
    adapt_forest_to_feature_anchors,
    ForestAdaptResult,
    ForestFeatureAnchorPolicy,
    ForestHierarchyTopology,
    ForestTopologyCompiler,
    mark_forest_feature_anchors,
)
from phydrax.equations import (
    CompiledFiniteElementProblem,
    ExteriorNitscheAction,
    ExteriorNitscheVariant,
    FBarHyperelasticKernel,
    FiniteElementForm,
    FiniteElementVolumetricStabilizationKind,
    FiniteElementVolumetricStabilizationPlan,
    GhostPenaltyFacetAction,
    linear_elasticity_nitsche_flux,
    NeoHookeanSecondModulusKind,
    NitscheGeometryMode,
    NitscheNormalProjector,
    normal_projector,
    PreparedFiniteElementTangent,
    SpatialNeoHookeanModuli,
)
from phydrax.geometry import (
    audit_surface_distance_trust,
    BoundaryPatchBlendProfile,
    FieldCertificate,
    ImplicitBoundaryPatchBlend,
    reinitialize_sdf_pde,
    RussoSmerekaPolicy,
    SDFReinitializationEvidence,
    SDFReinitializationMethod,
    SharpMeasureFidelity,
    SurfaceDistanceTrustEvidence,
    SurfaceDistanceTrustPolicy,
    TriangleBVH,
    TriangleMesh,
)
from phydrax.geometry.surface import (
    map_quadrature_to_surface_selection,
    select_surface_facets_by_plane,
    SurfaceQuadratureMapping,
    SurfaceSelection,
)
from phydrax.linalg import (
    AbstractLinearOperator,
    AbstractSparseLinearOperator,
    ConstraintMap,
    EquilibrationMode,
    EquilibrationPolicy,
    PreparedConstraintReduction,
    SmoothedAggregationPolicy,
)
from phydrax.nonlinear import (
    AbstractNonlinearMethod,
    MixedPrecisionRootExecution,
    NonlinearResult,
    NonlinearSystemProblem,
    NonlinearTermination,
)
from phydrax.operators.mechanics import (
    DecoupledNeoHookeanLaw,
    diagnose_small_strain_precision,
    HyperelasticResponse,
    NeoHookeanFormulation,
    NeoHookeanParameters,
    SmallStrainPrecisionEvidence,
)
from phydrax.optim import (
    AbstractStateSolver,
    HelmholtzDensityFilterPlan,
    MMAGlobalization,
    MMAPolicy,
    PreparedHelmholtzDensityFilter,
    pullback_natural_gradient,
    PullbackDampingMode,
    PullbackMetricPolicy,
    PullbackNaturalGradientResult,
)


def track_a_multigrid_amr_and_tangent(
    compiler: ForestTopologyCompiler,
    topology: ForestHierarchyTopology,
    anchor_points: Array,
    constraint_map: ConstraintMap,
    operator: AbstractLinearOperator,
    compiled_fe: CompiledFiniteElementProblem,
    state: Array,
) -> None:
    sa_policy = SmoothedAggregationPolicy(block_size=3)
    assert_type(sa_policy, SmoothedAggregationPolicy)
    assert_type(sa_policy.block_size, int)
    SmoothedAggregationPolicy(block_size="3")  # ty: ignore[invalid-argument-type]

    eq_policy = EquilibrationPolicy("symmetric-jacobi")
    assert_type(eq_policy, EquilibrationPolicy)
    assert_type(eq_policy.mode, EquilibrationMode)
    EquilibrationPolicy("diagonal-jacobi")  # ty: ignore[invalid-argument-type]

    amgx_policy = AmgXPolicy(block_size=3, noise_guard="component-relative")
    assert_type(amgx_policy, AmgXPolicy)
    assert_type(amgx_policy.block_size, int)
    assert_type(amgx_policy.noise_guard, AmgXNoiseGuardMode)
    assert_type(amgx_policy.policy_id, str)
    AmgXPolicy(noise_guard="invalid-guard")  # ty: ignore[invalid-argument-type]
    AmgXPolicy(block_size="3")  # ty: ignore[invalid-argument-type]

    anchor_policy = ForestFeatureAnchorPolicy(
        (0.1, 0.2), (2, 3), coarsen_outside=True, minimum_level=1
    )
    assert_type(anchor_policy, ForestFeatureAnchorPolicy)
    assert_type(anchor_policy.radii, tuple[float, ...])
    assert_type(anchor_policy.target_levels, tuple[int, ...])
    marks = mark_forest_feature_anchors(
        topology,
        anchor_points,
        radii=anchor_policy.radii,
        target_levels=anchor_policy.target_levels,
    )
    assert_type(marks, Array)
    adapted = adapt_forest_to_feature_anchors(
        compiler,
        topology,
        anchor_points,
        radii=anchor_policy.radii,
        target_levels=anchor_policy.target_levels,
    )
    assert_type(adapted, ForestAdaptResult)
    mark_forest_feature_anchors(
        "topology",  # ty: ignore[invalid-argument-type]
        anchor_points,
        radii=0.1,
        target_levels=2,
    )
    adapt_forest_to_feature_anchors(
        "compiler",  # ty: ignore[invalid-argument-type]
        topology,
        anchor_points,
        radii=0.1,
        target_levels=2,
    )

    prepared_reduction = constraint_map.prepare_sparse_reduction(operator)
    assert_type(prepared_reduction, PreparedConstraintReduction)
    assert_type(prepared_reduction.numeric_version, Array)
    refreshed_reduction = constraint_map.refresh_sparse_reduction(
        prepared_reduction, operator
    )
    assert_type(refreshed_reduction, PreparedConstraintReduction)
    constraint_map.refresh_sparse_reduction(
        "prepared",  # ty: ignore[invalid-argument-type]
        operator,
    )

    tangent = compiled_fe.assemble_tangent(state)
    assert_type(tangent, AbstractSparseLinearOperator)
    prepared_tangent = compiled_fe.plan_tangent_assembly(state)
    assert_type(prepared_tangent, PreparedFiniteElementTangent)
    refreshed_tangent = compiled_fe.refresh_tangent_assembly(prepared_tangent, state)
    assert_type(refreshed_tangent, PreparedFiniteElementTangent)
    compiled_fe.assemble_tangent(
        state,
        policy="sparse",  # ty: ignore[invalid-argument-type]
    )


def track_b_trace_and_unfitted_plans(
    fe_disc: FiniteElementDiscretization,
    cell_mesh: CellMesh,
    cell_domain: IntegrationDomain,
    level_set: Array,
    coords: Array,
    values: Array,
    valid: Array,
) -> None:
    moments = rigid_body_moment_rows(coords, valid, dimension=3)
    assert_type(moments, Array)
    trace_ev = certify_trace_inverse(
        values,
        values,
        moments,
        valid,
        owner_id="owner",
        flux_action_id="flux",
        facets=values,
        side_cells=values,
        facet_rule_id="rule",
        facet_exact_degree=2,
    )
    assert_type(trace_ev, TraceInverseEvidence)
    assert_type(trace_ev.kernel_dimension, int)
    assert_type(trace_ev.rank_deficient_facets, Array)
    rigid_body_moment_rows(coords, valid, dimension="3")  # ty: ignore[invalid-argument-type]

    surf_quad = EmbeddedSurfaceQuadrature(
        cell_domain,
        coords,
        values,
        coords,
        valid,
        fidelity=SharpMeasureFidelity.EXACT,
        classification_version="cut-init",
    )
    assert_type(surf_quad, EmbeddedSurfaceQuadrature)
    assert_type(surf_quad.fidelity, SharpMeasureFidelity)
    EmbeddedSurfaceQuadrature(
        "domain",  # ty: ignore[invalid-argument-type]
        coords,
        values,
        coords,
        valid,
        classification_version="cut-init",
    )
    EmbeddedSurfaceQuadrature(
        cell_domain,
        coords,
        values,
        coords,
        valid,
        fidelity="exact",  # ty: ignore[invalid-argument-type]
        classification_version="cut-init",
    )

    cut_plan = prepare_cut_finite_element_plan(
        fe_disc, level_set, sign_convention="negative_inside"
    )
    assert_type(cut_plan, CutFiniteElementPlan)
    assert_type(cut_plan.formulation, UnfittedFormulationKind)
    assert_type(cut_plan.sign_convention, LevelSetSignConvention)
    assert_type(cut_plan.surface_quadrature, EmbeddedSurfaceQuadrature)
    prepare_cut_finite_element_plan(
        "disc",  # ty: ignore[invalid-argument-type]
        level_set,
    )
    prepare_cut_finite_element_plan(
        fe_disc,
        level_set,
        sign_convention="inside_negative",  # ty: ignore[invalid-argument-type]
    )

    diffuse_plan = DiffuseDomainPlan(
        0.05, sign_convention="negative_inside", profile="tanh"
    )
    assert_type(diffuse_plan, DiffuseDomainPlan)
    assert_type(diffuse_plan.formulation, UnfittedFormulationKind)
    assert_type(diffuse_plan.profile, DiffuseProfileKind)
    diffuse_fields = evaluate_diffuse_fields_at_points(diffuse_plan, level_set, coords)
    assert_type(diffuse_fields, DiffuseQuadratureFields)
    DiffuseDomainPlan(0.05, profile="gaussian")  # ty: ignore[invalid-argument-type]
    DiffuseDomainPlan(0.05, sign_convention="zero_inside")  # ty: ignore[invalid-argument-type]
    evaluate_diffuse_fields_at_points(
        "plan",  # ty: ignore[invalid-argument-type]
        level_set,
        coords,
    )

    trimmed = trim_inactive_cells(cell_mesh, valid)
    assert_type(trimmed, TrimmedMeshPlan)
    assert_type(trimmed.trimmed_mesh, CellMesh)
    assert_type(trimmed.pruned_cell_count, int)
    trim_inactive_cells("mesh", valid)  # ty: ignore[invalid-argument-type]


def track_b_nitsche_and_ghost_actions(
    surf_quad: EmbeddedSurfaceQuadrature,
    facet_domain: IntegrationDomain,
    values: Array,
) -> None:
    projector = normal_projector("normal")
    assert_type(projector, NitscheNormalProjector)
    nitsche = ExteriorNitscheAction(
        "u",
        values,
        linear_elasticity_nitsche_flux(1.0, 1.0),
        10.0,
        flux_id="hooke",
        projector=projector,
        variant="symmetric",
        symmetry_tangent="exact",
        surface_quadrature=surf_quad,
        action_id="nitsche-cut",
    )
    assert_type(nitsche, ExteriorNitscheAction)
    assert_type(nitsche.geometry_mode, NitscheGeometryMode)
    assert_type(nitsche.variant, ExteriorNitscheVariant)
    normal_projector("oblique")  # ty: ignore[invalid-argument-type]
    ExteriorNitscheAction(
        "u",
        values,
        linear_elasticity_nitsche_flux(1.0, 1.0),
        10.0,
        flux_id="hooke",
        variant="skew",  # ty: ignore[invalid-argument-type]
        action_id="bad-nitsche",
    )
    ExteriorNitscheAction(
        "u",
        values,
        linear_elasticity_nitsche_flux(1.0, 1.0),
        10.0,
        flux_id="hooke",
        symmetry_tangent="lagged",  # ty: ignore[invalid-argument-type]
        action_id="bad-tangent",
    )

    ghost = GhostPenaltyFacetAction("u", 0.05, facet_domain, order=1, action_id="ghost")
    assert_type(ghost, GhostPenaltyFacetAction)
    GhostPenaltyFacetAction(
        "u",
        0.05,
        "domain",  # ty: ignore[invalid-argument-type]
        action_id="bad-ghost",
    )


def track_b_diffuse_loads_and_diagnostics(
    tri_mesh: TriangleMesh,
    tri_bvh: TriangleBVH,
    diffuse_plan: DiffuseDomainPlan,
    load_vec: Array,
    quad_pts: Array,
    quad_wts: Array,
    sdf_vals: Array,
    sdf_grads: Array,
) -> None:
    traction = prepare_diffuse_surface_traction(
        load_vec,
        tri_bvh,
        1.0,
        quad_pts,
        quad_wts,
        sdf_vals,
        sdf_grads,
        diffuse_plan,
        maximum_patch_distance=0.1,
    )
    assert_type(traction, DiffuseSurfaceTraction)
    assert_type(traction.evidence, DiffuseLoadEvidence)
    assert_type(traction.force_density(quad_pts, sdf_vals, sdf_grads), Array)
    prepare_diffuse_surface_traction(
        load_vec,
        "bvh",  # ty: ignore[invalid-argument-type]
        1.0,
        quad_pts,
        quad_wts,
        sdf_vals,
        sdf_grads,
        diffuse_plan,
        maximum_patch_distance=0.1,
    )
    DiffuseSurfaceTraction(
        load_vec,
        tri_bvh,
        "plan",  # ty: ignore[invalid-argument-type]
        1.0,
        traction.evidence,
        maximum_patch_distance=0.1,
        load_id="bad-traction",
    )

    rigid_ev = certify_support_rigid_modes(quad_pts, quad_wts, dimension=3)
    assert_type(rigid_ev, SupportRigidModeEvidence)
    assert_type(rigid_ev.constrained, Array)

    plane_sel = select_surface_facets_by_plane(
        tri_mesh,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        distance_tolerance=1e-3,
        name="bottom",
        cell_entity_set_id="surface-faces",
    )
    assert_type(plane_sel, SurfaceSelection)
    mapping = map_quadrature_to_surface_selection(
        tri_bvh, plane_sel, quad_pts, maximum_distance=0.05
    )
    assert_type(mapping, SurfaceQuadratureMapping)
    assert_type(mapping.in_selection_mask, Array)
    assert_type(mapping.mapping_id, str)
    map_quadrature_to_surface_selection(
        "bvh",  # ty: ignore[invalid-argument-type]
        plane_sel,
        quad_pts,
        maximum_distance=0.05,
    )

    res_ev = audit_unfitted_resolution(
        tri_bvh,
        mesh_spacing=0.1,
        support_selection=plane_sel,
        load_selection=plane_sel,
    )
    assert_type(res_ev, UnfittedResolutionEvidence)
    assert_type(res_ev.status, UnfittedResolutionStatus)
    assert_type(res_ev.rigid_mode_evidence, SupportRigidModeEvidence | None)
    audit_unfitted_resolution(
        "bvh",  # ty: ignore[invalid-argument-type]
        mesh_spacing=0.1,
    )
    UnfittedResolutionEvidence(
        mesh_spacing=0.1,
        minimum_wall_thickness=1.0,
        minimum_crevice_gap=1.0,
        load_support_gap=1.0,
        support_area=1.0,
        status=UnfittedResolutionStatus.RESOLVED,
        accepted=True,
        rigid_mode_evidence="bad",  # ty: ignore[invalid-argument-type]
    )


def track_c_reinit_and_trust(
    tri_mesh: TriangleMesh,
    tri_bvh: TriangleBVH,
    field_cert: FieldCertificate,
    arr: Array,
) -> None:
    rs_policy = RussoSmerekaPolicy(steps=15, cfl=0.4)
    assert_type(rs_policy, RussoSmerekaPolicy)
    assert_type(rs_policy.policy_id, str)
    phi_reinit, reinit_ev = reinitialize_sdf_pde(arr, 0.1, policy=rs_policy)
    assert_type(phi_reinit, Array)
    assert_type(reinit_ev, SDFReinitializationEvidence)
    assert_type(reinit_ev.method, SDFReinitializationMethod)
    reinitialize_sdf_pde(arr, 0.1, policy="russo")  # ty: ignore[invalid-argument-type]
    SDFReinitializationEvidence(
        method="fast_marching",  # ty: ignore[invalid-argument-type]
        zero_set_drift_max=0.0,
        eikonal_residual_l2=0.0,
        eikonal_residual_max=0.0,
        iterations=0,
        certificate=field_cert,
        accepted=True,
        evidence_id="bad-reinit",
    )

    patch_blend = ImplicitBoundaryPatchBlend(
        tri_bvh, 0.05, 0.15, profile="quintic_smoothstep"
    )
    assert_type(patch_blend, ImplicitBoundaryPatchBlend)
    assert_type(patch_blend.profile, BoundaryPatchBlendProfile)
    assert_type(patch_blend.weights(arr), Array)
    assert_type(patch_blend.blend(arr, arr, arr), Array)
    assert_type(patch_blend.certificate(field_cert, field_cert), FieldCertificate)
    ImplicitBoundaryPatchBlend("bvh", 0.05, 0.15)  # ty: ignore[invalid-argument-type]
    ImplicitBoundaryPatchBlend(
        tri_bvh,
        0.05,
        0.15,
        profile="linear",  # ty: ignore[invalid-argument-type]
    )

    trust_policy = SurfaceDistanceTrustPolicy(
        0.05,
        percentile=0.99,
        max_hausdorff_distance=0.1,
        certify_hausdorff_bounds=True,
    )
    assert_type(trust_policy, SurfaceDistanceTrustPolicy)
    trust_ev = audit_surface_distance_trust(tri_mesh, tri_mesh, policy=trust_policy)
    assert_type(trust_ev, SurfaceDistanceTrustEvidence)
    assert_type(trust_ev.accepted, bool)
    audit_surface_distance_trust(
        "mesh",  # ty: ignore[invalid-argument-type]
        tri_mesh,
        policy=trust_policy,
    )


def track_c_optim_and_implicit_topology(
    fe_disc: FiniteElementDiscretization,
    patch_blend: ImplicitBoundaryPatchBlend,
    trust_policy: SurfaceDistanceTrustPolicy,
    constraint_map: ConstraintMap,
    load_case: LoadCase,
    mat_interp: MaterialInterpolation,
    state_solver: AbstractStateSolver,
    state_residual: Callable[..., Array],
    decode_fn: Callable[[Array], Array],
    arr: Array,
) -> None:
    mma_policy = MMAPolicy(globalization="gcmma", rho_initial=1e-4, max_inner_steps=8)
    assert_type(mma_policy, MMAPolicy)
    assert_type(mma_policy.globalization, MMAGlobalization)
    MMAPolicy(globalization="armijo")  # ty: ignore[invalid-argument-type]

    helmholtz_plan = HelmholtzDensityFilterPlan(fe_disc, "rho", 0.2, arr)
    assert_type(helmholtz_plan, HelmholtzDensityFilterPlan)
    assert_type(helmholtz_plan.helmholtz_length, float)
    helmholtz_prepared = helmholtz_plan.prepare()
    assert_type(helmholtz_prepared, PreparedHelmholtzDensityFilter)
    assert_type(helmholtz_prepared.apply(arr), Array)
    HelmholtzDensityFilterPlan("disc", "rho", 0.2, arr)  # ty: ignore[invalid-argument-type]
    PreparedHelmholtzDensityFilter("plan")  # ty: ignore[invalid-argument-type]

    pb_policy = PullbackMetricPolicy(damping=1e-3, damping_mode="rayleigh_relative")
    assert_type(pb_policy, PullbackMetricPolicy)
    assert_type(pb_policy.damping_mode, PullbackDampingMode)
    pb_result = pullback_natural_gradient(decode_fn, arr, arr, policy=pb_policy)
    assert_type(pb_result, PullbackNaturalGradientResult)
    assert_type(pb_result.effective_damping, Array)
    PullbackMetricPolicy(damping_mode="adaptive")  # ty: ignore[invalid-argument-type]

    nuc_policy = HiddenPhiNucleationPolicy(
        heaviside_bandwidth=0.05, reinitialize_interval=4
    )
    assert_type(nuc_policy, HiddenPhiNucleationPolicy)
    design = ImplicitShapeTopologyDesign(
        state_residual,
        (load_case,),
        helmholtz_prepared,
        mat_interp,
        0.4,
        state_solver,
        arr,
        reference_sdf=arr,
        bc_patch_blend=patch_blend,
        constraint_map=constraint_map,
        nucleation_policy=nuc_policy,
        trust_policy=trust_policy,
        mode="coupled_shape_topology",
    )
    assert_type(design, ImplicitShapeTopologyDesign)
    assert_type(design.mode, ImplicitDesignMode)
    split = design.split_sensitivities(arr, arr, (arr,))
    assert_type(split, ImplicitSplitSensitivities)
    topo_result = solve_implicit_shape_topology(design, arr, (arr,), steps=2)
    assert_type(topo_result, ImplicitShapeTopologyResult)
    ImplicitShapeTopologyDesign(
        state_residual,
        (load_case,),
        helmholtz_prepared,
        mat_interp,
        0.4,
        state_solver,
        arr,
        mode="shape_only",  # ty: ignore[invalid-argument-type]
    )
    ImplicitShapeTopologyDesign(
        state_residual,
        (load_case,),
        "filter",  # ty: ignore[invalid-argument-type]
        mat_interp,
        0.4,
        state_solver,
        arr,
    )
    solve_implicit_shape_topology(
        "design",  # ty: ignore[invalid-argument-type]
        arr,
        (arr,),
    )


def track_d_hyperelastic_volumetric_and_precision(
    deformation: Array,
    disp_grad: Array,
    points: Array,
    nl_problem: NonlinearSystemProblem,
    nl_method: AbstractNonlinearMethod,
    nl_termination: NonlinearTermination,
) -> None:
    params = NeoHookeanParameters(1.0, 2.0)
    law = DecoupledNeoHookeanLaw(params)
    assert_type(law, DecoupledNeoHookeanLaw)
    response = law.evaluate(deformation)
    assert_type(response, HyperelasticResponse)
    formulation = pt.parse("decoupled_isochoric", NeoHookeanFormulation, "formulation")
    assert_type(formulation, NeoHookeanFormulation)
    DecoupledNeoHookeanLaw("params")  # ty: ignore[invalid-argument-type]
    bad_formulation: NeoHookeanFormulation = "mooney_rivlin"  # ty: ignore[invalid-assignment]
    del bad_formulation

    moduli = SpatialNeoHookeanModuli(1.0, 2.0, second_kind="bulk_modulus")
    assert_type(moduli, SpatialNeoHookeanModuli)
    assert_type(moduli.second_kind, NeoHookeanSecondModulusKind)
    assert_type(moduli.evaluate_lame_and_bulk(points), tuple[Array, Array, Array])
    SpatialNeoHookeanModuli(1.0, 2.0, second_kind="youngs_modulus")  # ty: ignore[invalid-argument-type]

    stabilization = FiniteElementVolumetricStabilizationPlan("f_bar", f_bar_blend=0.9)
    assert_type(stabilization, FiniteElementVolumetricStabilizationPlan)
    assert_type(stabilization.kind, FiniteElementVolumetricStabilizationKind)
    FiniteElementVolumetricStabilizationPlan("sri")  # ty: ignore[invalid-argument-type]

    kernel = FBarHyperelasticKernel(
        moduli, formulation=formulation, stabilization=stabilization
    )
    assert_type(kernel, FBarHyperelasticKernel)
    assert_type(kernel.formulation, NeoHookeanFormulation)
    form = neo_hookean_form(
        "u", moduli, formulation=formulation, stabilization=stabilization
    )
    assert_type(form, FiniteElementForm)
    FBarHyperelasticKernel(moduli, formulation="incompressible")  # ty: ignore[invalid-argument-type]
    FBarHyperelasticKernel("moduli")  # ty: ignore[invalid-argument-type]

    precision_ev = diagnose_small_strain_precision(
        disp_grad, condition_estimate=10.0, tolerance=1e-4
    )
    assert_type(precision_ev, SmallStrainPrecisionEvidence)
    assert_type(precision_ev.cancellation_risk, Array)
    assert_type(precision_ev.machine_epsilon, float)

    mp_exec = MixedPrecisionRootExecution(defect_correction_steps=2)
    assert_type(mp_exec, MixedPrecisionRootExecution)
    assert_type(mp_exec.defect_correction_steps, int)
    mp_result = mp_exec.solve(nl_problem, disp_grad, nl_method, nl_termination)
    assert_type(mp_result, NonlinearResult)
    MixedPrecisionRootExecution(defect_correction_steps="2")  # ty: ignore[invalid-argument-type]
    mp_exec.solve(
        "problem",  # ty: ignore[invalid-argument-type]
        disp_grad,
        nl_method,
        nl_termination,
    )
