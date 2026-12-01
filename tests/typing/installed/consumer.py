"""Consumer view of an installed Phydrax wheel.

Checked by `tools/check_installed_typing.py` from outside the repository, so every
`phydrax` import resolves to the installed distribution. Deliberately invalid
lines carry `# ty: ignore[<rule>]`; unused suppressions are errors.
"""

from typing import assert_type, Literal

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

import phydrax as phx
import phydrax.typing as pt
from phydrax import (
    backends as backends,
    discretization as discretization,
    equations as equations,
    geometry as geometry,
    linalg as linalg,
    nonlinear as nonlinear,
    optim as optim,
    rheology as rheology,
    solver as solver,
)
from phydrax.applications import contact as contact, solid_mechanics as solid
from phydrax.applications.incompressible_flow import (
    VOLUME_FRACTION_CFD_DEM_SUPPORT_TUPLE,
)
from phydrax.atomistic.crystal import CrystalPackingPlan, CrystalPackingRecipeReceipt
from phydrax.discretization import (
    amr as amr,
    DistributedSpectralExecutionPlan,
    iga as iga,
    mpm as mpm,
    particle as particle,
    spatial as spatial,
    SpectralExecutionResult,
    SpectralGlobalDiagnostics,
    SpectralMeshTopology,
    SpectralPrecisionPolicy,
)
from phydrax.discretization.flip import FLIPViscousEvidence
from phydrax.equations import ChemicalComponentCatalog
from phydrax.geometry import surface as surface
from phydrax.geometry.brep import TSplineSurfacePatch
from phydrax.linalg.svd import (
    prepare_svd,
    PreparedSVDSolve,
    projector_action,
    RandomizedSVD,
    SingularSubspaceResponse,
    svd,
    SVDProblem,
    SVDRankEvidence,
    SVDSolvePolicy,
    SVDSolveResult,
)
from phydrax.operators import mechanics as mechanics
from phydrax.precision import (
    accumulation_dtype_for,
    format_embeds,
    precision_dtype_name,
    ScalarPrecisionDType,
    strictly_narrower,
)
from phydrax.solver import (
    analyze_projector_monte_carlo,
    initialize_projector_monte_carlo,
    PreparedProjectorMonteCarlo,
    ProjectorEstimatorPolicy,
    ProjectorMonteCarloAnalysis,
    ProjectorMonteCarloResult,
    ProjectorMonteCarloState,
    ProjectorMonteCarloStepResult,
    solve_projector_monte_carlo,
    step_projector_monte_carlo,
)
from phydrax.uq import CorrelatedRatioResult


class ComponentDim(pt.Dim, minimum=1):
    """Number of chemical components."""


def tspline_consumer(
    control_points: jax.Array,
    raw_weights: jax.Array,
    query_points: jax.Array,
) -> None:
    mesh = iga.TMesh2D.tensor_product((0, 1), (0, 1))
    carrier = TSplineSurfacePatch(
        mesh,
        control_points,
        raw_weights,
    )
    trim = iga.UVTrimmedSurface(
        iga.UVTrimLoop(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))
    )
    plan = iga.TSplineIsogeometricPlan(
        carrier,
        trim=trim,
        quadrature_policy=iga.IsogeometricQuadraturePolicy(4),
    )
    prepared = plan.prepare(numeric_version="installed-consumer")
    route = prepared.prepare_query_route(query_points)
    assert_type(route, iga.TSplineQueryRoute)
    assert_type(prepared.evaluate_geometry_route(route), iga.TSplineRationalJet)
    assert_type(
        prepared.evaluate_field_route("u", route, jnp.ones((mesh.coefficient_count,))),
        jax.Array,
    )


def tensor_forms(
    masses: pt.Float64[ComponentDim],
    table: pt.HostFloat64[pt.AnyDim, ComponentDim],
    count: pt.Size[ComponentDim],
    names: pt.Identifiers[ComponentDim],
    key: pt.PRNGKey,
) -> None:
    assert_type(masses, jax.Array)
    assert_type(table, npt.NDArray[np.float64])
    assert_type(count, int)
    assert_type(names, tuple[str, ...])
    assert_type(key, jax.Array)


def boundaries() -> None:
    basis = pt.parse("dense", Literal["dense", "sparse"], "basis")
    assert_type(basis, Literal["dense", "sparse"])
    values = pt.as_array([1.0, 2.0], pt.Float64[ComponentDim], "values")
    assert_type(values, jax.Array)
    host = pt.as_host_array(values, pt.HostFloat64[ComponentDim], "host")
    assert_type(host, npt.NDArray[np.float64])
    assert_type(precision_dtype_name("float32"), ScalarPrecisionDType)


def dtype_specifications(indices: jax.Array) -> None:
    from phydrax.graph import degree

    assert_type(degree(indices, dtype=jnp.float32), jax.Array)
    assert_type(degree(indices, dtype=np.dtype("float64")), jax.Array)


def mlp_precision(key: pt.PRNGKey) -> None:
    layer = phx.nn.layers.Linear(in_size=2, out_size=3, dtype=jnp.float32, key=key)
    assert_type(layer, phx.nn.layers.Linear)
    model = phx.nn.models.MLP(
        in_size=2, out_size="scalar", width_size=4, depth=1, dtype="float32", key=key
    )
    assert_type(model, phx.nn.models.MLP)
    assert_type(model(jnp.ones((2,), dtype=jnp.float32)), jax.Array)
    phx.nn.models.MLP(
        in_size=2,
        out_size=1,
        hidden_sizes=(4,),
        dtype=1.5,  # ty: ignore[invalid-argument-type]
    )


def constructors() -> None:
    catalog = ChemicalComponentCatalog(
        ("H2",), np.asarray((2.016,)), ("H",), np.asarray(((2,),))
    )
    assert_type(catalog, ChemicalComponentCatalog)
    assert_type(catalog.molar_masses, jax.Array)
    ChemicalComponentCatalog(("H2",))  # ty: ignore[missing-argument]
    ChemicalComponentCatalog(
        ("H2",),
        jnp.ones((1,)),
        ("H",),
        np.ones((1, 1), dtype=np.int32),
        weights=1,  # ty: ignore[unknown-argument]
    )
    phx.typing.validate(catalog)


@pt.checked
def scaled_masses(catalog: ChemicalComponentCatalog, scale: float, /) -> jax.Array:
    return scale * catalog.molar_masses


def checked_signatures(catalog: ChemicalComponentCatalog) -> None:
    assert_type(scaled_masses(catalog, 2.0), jax.Array)
    scaled_masses(catalog)  # ty: ignore[missing-argument]
    scaled_masses("catalog", 2.0)  # ty: ignore[invalid-argument-type]


def singular_subspaces(problem: SVDProblem, key: pt.PRNGKey, probe: jax.Array) -> None:
    policy = SVDSolvePolicy(RandomizedSVD(), count=2, differentiation="projector")
    prepared = prepare_svd(problem, policy, key=key)
    assert_type(prepared, PreparedSVDSolve)
    result = svd(prepared)
    assert_type(result, SVDSolveResult)
    assert_type(result.rank_evidence, SVDRankEvidence)
    assert_type(result.right_response, SingularSubspaceResponse)
    assert_type(result.derivative_valid, jax.Array)
    assert_type(
        projector_action(result.right_coordinates, result.right_response, probe),
        jax.Array,
    )


def polar_rotation_consumer(frame: jax.Array) -> None:
    result = linalg.polar_rotation3(frame, plan=linalg.SmallLinearSolvePlan(3))
    assert_type(result, linalg.PolarRotation3Result)
    assert_type(result.value, jax.Array)
    assert_type(result.successful, jax.Array)
    assert_type(result.status, jax.Array)


def projector_consumer(
    prepared: PreparedProjectorMonteCarlo,
    key: pt.PRNGKey,
    result: ProjectorMonteCarloResult,
) -> None:
    state = initialize_projector_monte_carlo(prepared, key)
    assert_type(state, ProjectorMonteCarloState)
    assert_type(state.support_keys, jax.Array)
    assert_type(state.root_key, jax.Array)
    assert_type(
        step_projector_monte_carlo(prepared, state), ProjectorMonteCarloStepResult
    )
    assert_type(
        solve_projector_monte_carlo(prepared, state, steps=1), ProjectorMonteCarloResult
    )
    analysis = analyze_projector_monte_carlo(
        prepared, result, policy=ProjectorEstimatorPolicy()
    )
    assert_type(analysis, ProjectorMonteCarloAnalysis)
    assert_type(analysis.projected, CorrelatedRatioResult)
    assert_type(analysis.projected.mean_covariance, jax.Array)
    initialize_projector_monte_carlo(prepared, 1)  # ty: ignore[invalid-argument-type]


def atomistic_execution(
    potential: phx.nn.atomistic.MACEPotential,
    batch: phx.atomistic.AtomisticBatch,
    execution: phx.atomistic.AtomisticGraphExecutionPlan,
) -> None:
    assert_type(potential.configuration, phx.nn.atomistic.MACEArchitecture)
    payload = phx.atomistic.AtomisticGraphLayout.for_batch(
        batch, execution, cutoff=potential.configuration.cutoff
    ).prepare(batch)
    assert_type(payload, phx.atomistic.AtomisticGraphPayload)
    assert_type(payload.topology, phx.atomistic.AtomisticGraphTopology)
    derivatives = phx.atomistic.atomistic_energy_derivatives(
        potential, payload, batch.positions
    )
    assert_type(derivatives, phx.atomistic.AtomisticEnergyDerivatives)


def crystal_packing_identity_consumer(
    plan: CrystalPackingPlan, receipt: CrystalPackingRecipeReceipt
) -> None:
    assert_type(plan.law_id, str)
    assert_type(plan.plan_id, str)
    assert_type(receipt.law_id, str)
    assert_type(receipt.plan_id, str)


def ordered_sparse_routes(
    relation: phx.sparse.EdgeRelation | phx.sparse.RowRelation,
    coefficients: jax.Array,
    values: jax.Array,
) -> None:
    phx.sparse.gather_routes(relation, values, accumulation="deterministic")
    phx.sparse.route_reduce(
        relation, values, reduction="mean", accumulation="compensated"
    )
    phx.sparse.linear_apply(relation, coefficients, values, accumulation="deterministic")
    phx.sparse.linear_apply(
        relation,
        coefficients,
        values,
        accumulation="unordered",  # ty: ignore[invalid-argument-type]
    )


def distributed_spectral_consumer(
    topology: SpectralMeshTopology,
    state: jax.Array,
    vector_state: jax.Array,
) -> None:
    precision = phx.discretization.SpectralPrecisionPolicy(
        jnp.float32,
        coefficient_dtype=jnp.complex64,
        transform_dtype=jnp.complex64,
        reduction_dtype=jnp.float32,
    )
    assert_type(precision, SpectralPrecisionPolicy)
    plan = phx.discretization.DistributedSpectralExecutionPlan(
        topology,
        (8, 8, 8),
        owner_id="installed-distributed-spectral",
        precision=precision,
        admitted_payload_shapes=((), (3,)),
        state_shape=(),
        padded_shape=(12, 12, 12),
        maximum_bytes=64 * 1024**2,
    ).prepare()
    assert_type(plan, DistributedSpectralExecutionPlan)
    assert_type(plan.owner_id, str)
    assert_type(plan.numerical_id, str)
    assert_type(plan.execution_id, str)
    assert_type(plan.plan_id, str)
    transpose = phx.discretization.SpectralTranspose(
        plan.physical_layout, plan.modal_layout, topology
    )
    assert_type(transpose, phx.discretization.SpectralTranspose)
    phx.discretization.SpectralTranspose(
        plan.physical_layout,
        plan.modal_layout,
        "mesh",  # ty: ignore[invalid-argument-type]
    )
    assert_type(plan.to_modal(state), jax.Array)
    assert_type(plan.to_physical(plan.to_modal(state)), jax.Array)
    assert_type(plan.to_modal_batched(vector_state), jax.Array)
    result = plan.execute_transform(state, direction="physical_to_modal")
    assert_type(result, SpectralExecutionResult)
    assert_type(result.value, jax.Array)
    diagnostics = plan.diagnostics(result.value)
    assert_type(diagnostics, SpectralGlobalDiagnostics)
    assert_type(diagnostics.total, jax.Array)


def spectral_principal_map(
    eigenvalues: jax.Array, coefficient: jax.Array
) -> tuple[jax.Array, jax.Array]:
    return (coefficient * eigenvalues)[None, :], jnp.sum(eigenvalues)


def geomechanics_spectral(matrix: jax.Array, coefficient: jax.Array) -> None:
    result = linalg.hermitian_spectral_map(
        matrix, spectral_principal_map, coefficient, function_id="installed-principal-map"
    )
    assert_type(result, linalg.HermitianSpectralMapResult[jax.Array])
    assert_type(result.derivative_valid, jax.Array)
    assert_type(linalg.hermitian_log(matrix).derivative_valid, jax.Array)


def geomechanics_materials(
    mc: solid.MohrCoulombMPMConstitutivePlan,
    mc_parameters: solid.MohrCoulombParameters,
    mcc: solid.ModifiedCamClayMPMConstitutivePlan,
    mu_parameters: rheology.MuIParameters,
    stress: jax.Array,
    deformation: jax.Array,
) -> None:
    mc_history = mc.initialize_state((1,), jnp.float64)
    assert_type(mc_history, jax.Array)  # Packed metric plus hardening: width 7.
    assert_type(
        mc.initialize_state_from_stress(stress, mc_parameters),
        solid.PrestressedMaterialState,
    )
    assert_type(
        mc.evaluate_linearized(deformation, mc_history, 2000.0, mc_parameters, 0.0, 0.01),
        equations.MPMLinearizedConstitutiveResponse,
    )
    parameters = solid.ModifiedCamClayParameters(1000.0, 0.0, 1.2, 0.2, 0.05)
    assert_type(parameters, solid.ModifiedCamClayParameters)
    assert_type(
        mcc.initialize_state_from_stress(
            stress, parameters, preconsolidation_pressure=200.0, initial_void_ratio=0.8
        ),
        solid.PrestressedMaterialState,
    )
    mu = solid.MuIMPMConstitutivePlan(1000.0, 2000.0)
    history = mu.initialize_state((1,), jnp.float64)
    assert_type(history, jax.Array)
    assert_type(
        mu.evaluate(deformation, history, 2000.0, mu_parameters, 0.0, 0.01),
        equations.MPMConstitutiveResponse,
    )
    assert_type(
        mu.evaluate_linearized(deformation, history, 2000.0, mu_parameters, 0.0, 0.01),
        equations.MPMLinearizedConstitutiveResponse,
    )
    assert_type(
        mu.initialize_state_from_stress(stress, mu_parameters),
        solid.PrestressedMaterialState,
    )


def granular_rheology(
    law: rheology.MuILaw,
    parameters: rheology.MuIParameters,
    generalized: rheology.GeneralizedNewtonianLaw,
    packing: rheology.MuIPackingFractionLaw,
) -> None:
    assert_type(law.evaluate(1.0, 100.0, parameters), rheology.MuILawEvaluation)
    assert_type(generalized.viscosity(1.0), rheology.GeneralizedNewtonianEvaluation)
    assert_type(packing.evaluate(0.1), jax.Array)


def geomechanics_public_surfaces() -> None:
    # Canonical facade resolution also runs against the installed wheel.
    surfaces = (
        mpm.MPMVolumetricStabilizationKind,
        mpm.MPMVolumetricStabilizationPlan,
        mpm.MPMGeometryKind,
        mpm.MPMGeometryPlan,
        mpm.gather_apic,
        mpm.build_apic_route_payload,
        mpm.PreparedMPMBoundaryLoad,
        mpm.MPMBoundaryState,
        mpm.MPMBoundaryLoadResult,
        mpm.LysmerKuhlemeyerDashpot,
        mpm.MPMDashpotResult,
        mpm.MPMPredictorResult,
        solver.PreparedImplicitMPMResidual,
        solver.ImplicitMPMResidualEvaluation,
        solver.DoublePointMPMPlan,
        solver.advance_double_point_mpm_step,
        solver.project_double_point_velocity,
        solid.FiniteStrainConstitutiveModel,
        solid.NorSandParameters,
        solid.NorSandMPMConstitutivePlan,
        solid.MixedMPMPressureOperator,
        solid.effective_pore_pressure_first_piola,
        particle.CompliantDEMMethodPlan,
        particle.PreparedCompliantDEMDynamics,
        particle.CompliantDEMBodyProperties,
        particle.CompliantContactShapeKind,
        particle.AbstractRigidContactShapePlan,
        particle.AbstractPreparedRigidContactShape,
        particle.RigidContactGeometryBatch,
        particle.ConvexShapeSetPlan,
        particle.ContactMeasureKind,
        particle.LevelSetShapeTemplatePlan,
        particle.LevelSetRigidShapeSetPlan,
        particle.PreparedLevelSetRigidShapeSet,
        particle.LevelSetMassPropertyEvidence,
        particle.LevelSetPointQueryResult,
        particle.evaluate_level_set_point_query,
        particle.LevelSetPenaltyNormalPlan,
        particle.LevelSetTangentialContactPlan,
        particle.PosedSignedFieldQueryResult,
        particle.RandomSequentialPackingPlan,
        particle.RigidDEMPackingResult,
        spatial.SparseVoxelDifferentialQueryResult,
        geometry.level_set_interpolation_certificate,
        contact.MPMLevelSetGrainContactParticipant,
        contact.MPMLevelSetGrainContactEvaluation,
        contact.MonolithicContactPlan,
        contact.MonolithicContactState,
        contact.MonolithicContactResult,
        contact.PreparedMonolithicContactStep,
        contact.PreparedMonolithicContactEquilibrium,
        contact.initialize_monolithic_contact_state,
        contact.prepare_monolithic_contact_step,
        contact.prepare_monolithic_contact_equilibrium,
        contact.solve_monolithic_contact_step,
        contact.solve_monolithic_contact_equilibrium,
        contact.monolithic_contact_solution_jvp,
        contact.monolithic_contact_solution_vjp,
        contact.AbstractImplicitContactParticipant,
        contact.FunctionalImplicitContactParticipant,
        contact.make_implicit_contact_participant,
        contact.AffineBodyPlan,
        contact.prepare_affine_body_participant,
        contact.prepare_finite_element_contact_participant,
        contact.prepare_iga_contact_participant,
        contact.prepare_implicit_mpm_contact_participant,
        contact.prepare_reduced_rod_contact_participant,
        contact.AffineBodyHistory,
        contact.AffineBodyParticipant,
        equations.AbstractInterphaseDragLaw,
        equations.InterphaseDragLawPlan,
        equations.InterphaseDragCorrelation,
        equations.InterphaseDragEvaluation,
        equations.FLIPViscousLaw,
        FLIPViscousEvidence,
        rheology.MuIRegularizationKind,
        equations.MACSDFCutFractionPlan,
        equations.MACVolumeFractionIBCFDEMCouplingPlan,
        solver.advance_mac_volume_fraction_ib_cfd_dem,
        VOLUME_FRACTION_CFD_DEM_SUPPORT_TUPLE,
    )
    del surfaces


def implicit_mpm_residual(
    dynamics: solver.PreparedImplicitMPMDynamics,
    state: mpm.MPMRuntimeState,
    velocity: jax.Array,
    arguments: equations.MaterialPointArguments,
) -> None:
    prepared = dynamics.prepare_residual(state, 0.01, arguments)
    assert_type(prepared, solver.PreparedImplicitMPMResidual)
    assert_type(
        prepared.evaluate_detailed(velocity), solver.ImplicitMPMResidualEvaluation
    )


def incremental_flip_projection(
    plan: solver.MACFreeSurfaceProjectionPlan,
    velocity: phx.discretization.finite_volume.FaceVelocity,
    liquid: jax.Array,
    pressure: jax.Array,
) -> None:
    assert_type(
        plan.project(velocity, liquid, 0.01, pressure=pressure, incremental=True),
        solver.MACFreeSurfaceProjectionResult,
    )


def minibatch_clustering_consumer(
    evidence: phx.ml.clustering.MiniBatchClusterEvidence,
    revival: phx.ml.clustering.ClusterRevival,
    law: phx.ml.clustering.MiniBatchBatchLaw,
) -> None:
    recipe = phx.ml.clustering.MiniBatchKMeans(4, revival=revival, batch_law=law)
    assert_type(recipe, phx.ml.clustering.MiniBatchKMeans)
    evidence.updates


def multigrid_amr_and_tangent_consumer(
    compiler: amr.ForestTopologyCompiler,
    topology: amr.ForestHierarchyTopology,
    anchors: jax.Array,
    constraint: linalg.ConstraintMap,
    operator: linalg.AbstractLinearOperator,
    problem: equations.CompiledFiniteElementProblem,
    state: jax.Array,
) -> None:
    sa = linalg.SmoothedAggregationPolicy(block_size=3)
    assert_type(sa, linalg.SmoothedAggregationPolicy)
    eq = linalg.EquilibrationPolicy("symmetric-jacobi")
    assert_type(eq, linalg.EquilibrationPolicy)
    amgx = backends.AmgXPolicy(block_size=3, noise_guard="component-relative")
    assert_type(amgx, backends.AmgXPolicy)
    assert_type(amgx.noise_guard, backends.AmgXNoiseGuardMode)
    backends.AmgXPolicy(noise_guard="bad")  # ty: ignore[invalid-argument-type]

    anchor_policy = amr.ForestFeatureAnchorPolicy((0.1,), (2,))
    assert_type(anchor_policy, amr.ForestFeatureAnchorPolicy)
    assert_type(
        amr.adapt_forest_to_feature_anchors(
            compiler,
            topology,
            anchors,
            radii=anchor_policy.radii,
            target_levels=anchor_policy.target_levels,
        ),
        amr.ForestAdaptResult,
    )
    reduced = constraint.prepare_sparse_reduction(operator)
    assert_type(reduced, linalg.PreparedConstraintReduction)
    assert_type(problem.assemble_tangent(state), linalg.AbstractSparseLinearOperator)


def unfitted_mechanics_consumer(
    fe_disc: discretization.FiniteElementDiscretization,
    cell_mesh: discretization.CellMesh,
    facet_domain: discretization.IntegrationDomain,
    tri_mesh: geometry.TriangleMesh,
    tri_bvh: geometry.TriangleBVH,
    arr: jax.Array,
) -> None:
    moments = discretization.rigid_body_moment_rows(arr, arr, dimension=3)
    assert_type(moments, jax.Array)
    trace_ev = discretization.certify_trace_inverse(
        arr,
        arr,
        moments,
        arr,
        owner_id="installed-owner",
        flux_action_id="installed-flux",
        facets=arr,
        side_cells=arr,
        facet_rule_id="installed-rule",
        facet_exact_degree=2,
    )
    assert_type(trace_ev, discretization.TraceInverseEvidence)
    cut = discretization.prepare_cut_finite_element_plan(
        fe_disc, arr, sign_convention="negative_inside"
    )
    assert_type(cut, discretization.CutFiniteElementPlan)
    assert_type(cut.surface_quadrature, discretization.EmbeddedSurfaceQuadrature)
    diffuse = discretization.DiffuseDomainPlan(0.05, profile="tanh")
    assert_type(diffuse, discretization.DiffuseDomainPlan)
    trimmed = discretization.trim_inactive_cells(cell_mesh, arr)
    assert_type(trimmed, discretization.TrimmedMeshPlan)
    nitsche = equations.ExteriorNitscheAction(
        "u",
        arr,
        equations.linear_elasticity_nitsche_flux(1.0, 1.0),
        10.0,
        flux_id="hooke",
        surface_quadrature=cut.surface_quadrature,
        action_id="installed-nitsche",
    )
    assert_type(nitsche, equations.ExteriorNitscheAction)
    ghost = equations.GhostPenaltyFacetAction(
        "u", 0.05, facet_domain, action_id="installed-ghost"
    )
    assert_type(ghost, equations.GhostPenaltyFacetAction)
    traction = solid.prepare_diffuse_surface_traction(
        arr, tri_bvh, 1.0, arr, arr, arr, arr, diffuse, maximum_patch_distance=0.1
    )
    assert_type(traction, solid.DiffuseSurfaceTraction)
    selection = surface.select_surface_facets_by_plane(
        tri_mesh,
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        distance_tolerance=1e-3,
        name="support",
        cell_entity_set_id="faces",
    )
    mapping = surface.map_quadrature_to_surface_selection(
        tri_bvh, selection, arr, maximum_distance=0.05
    )
    assert_type(mapping, surface.SurfaceQuadratureMapping)
    audit = discretization.audit_unfitted_resolution(
        tri_bvh, mesh_spacing=0.1, support_selection=selection
    )
    assert_type(audit, discretization.UnfittedResolutionEvidence)
    assert_type(audit.rigid_mode_evidence, discretization.SupportRigidModeEvidence | None)


def implicit_topology_consumer(
    fe_disc: discretization.FiniteElementDiscretization,
    tri_mesh: geometry.TriangleMesh,
    tri_bvh: geometry.TriangleBVH,
    load_case: solid.LoadCase,
    material: solid.MaterialInterpolation,
    state_solver: optim.AbstractStateSolver,
    arr: jax.Array,
) -> None:
    rs_policy = geometry.RussoSmerekaPolicy(steps=10)
    reinit_phi, reinit_ev = geometry.reinitialize_sdf_pde(arr, 0.1, policy=rs_policy)
    assert_type(reinit_phi, jax.Array)
    assert_type(reinit_ev, geometry.SDFReinitializationEvidence)
    blend = geometry.ImplicitBoundaryPatchBlend(
        tri_bvh, 0.05, 0.15, profile="cubic_smoothstep"
    )
    assert_type(blend, geometry.ImplicitBoundaryPatchBlend)
    trust = geometry.SurfaceDistanceTrustPolicy(0.05)
    assert_type(
        geometry.audit_surface_distance_trust(tri_mesh, tri_mesh, policy=trust),
        geometry.SurfaceDistanceTrustEvidence,
    )
    mma = optim.MMAPolicy(globalization="gcmma")
    assert_type(mma, optim.MMAPolicy)
    optim.MMAPolicy(globalization="invalid")  # ty: ignore[invalid-argument-type]
    helmholtz = optim.HelmholtzDensityFilterPlan(fe_disc, "rho", 0.2, arr).prepare()
    assert_type(helmholtz, optim.PreparedHelmholtzDensityFilter)
    pb_policy = optim.PullbackMetricPolicy(damping_mode="rayleigh_relative")
    assert_type(pb_policy, optim.PullbackMetricPolicy)
    assert_type(
        optim.pullback_natural_gradient(lambda z: z, arr, arr, policy=pb_policy),
        optim.PullbackNaturalGradientResult,
    )
    nuc_policy = solid.HiddenPhiNucleationPolicy()
    design = solid.ImplicitShapeTopologyDesign(
        lambda state, mat, case, args: arr,
        (load_case,),
        helmholtz,
        material,
        0.4,
        state_solver,
        arr,
        reference_sdf=arr,
        bc_patch_blend=blend,
        nucleation_policy=nuc_policy,
        trust_policy=trust,
    )
    assert_type(design, solid.ImplicitShapeTopologyDesign)
    assert_type(
        solid.solve_implicit_shape_topology(design, arr, (arr,), steps=1),
        solid.ImplicitShapeTopologyResult,
    )


def hyperelastic_and_mixed_precision_consumer(
    nl_problem: nonlinear.NonlinearSystemProblem,
    nl_method: nonlinear.AbstractNonlinearMethod,
    nl_termination: nonlinear.NonlinearTermination,
    arr: jax.Array,
) -> None:
    law = mechanics.DecoupledNeoHookeanLaw(mechanics.NeoHookeanParameters(1.0, 2.0))
    assert_type(law, mechanics.DecoupledNeoHookeanLaw)
    formulation = pt.parse(
        "decoupled_isochoric", mechanics.NeoHookeanFormulation, "formulation"
    )
    assert_type(formulation, mechanics.NeoHookeanFormulation)
    assert_type(
        mechanics.diagnose_small_strain_precision(arr),
        mechanics.SmallStrainPrecisionEvidence,
    )
    moduli = equations.SpatialNeoHookeanModuli(1.0, 2.0, second_kind="bulk_modulus")
    stab = equations.FiniteElementVolumetricStabilizationPlan("f_bar")
    kernel = equations.FBarHyperelasticKernel(
        moduli, formulation=formulation, stabilization=stab
    )
    assert_type(kernel, equations.FBarHyperelasticKernel)
    mp_exec = nonlinear.MixedPrecisionRootExecution(defect_correction_steps=2)
    assert_type(mp_exec, nonlinear.MixedPrecisionRootExecution)
    assert_type(
        mp_exec.solve(nl_problem, arr, nl_method, nl_termination),
        nonlinear.NonlinearResult,
    )


def iterative_refinement_consumer(matrix: jax.Array, rhs: jax.Array) -> None:
    acceptance = linalg.RefinementAcceptancePolicy(
        criterion="residual",
        on_violation="fallback",
        residual_accumulation="compensated",
        damping=True,
        progress_threshold=0.8,
    )
    assert_type(acceptance, linalg.RefinementAcceptancePolicy)
    equilibration = linalg.EquilibrationPolicy("ruiz", max_steps=6)
    assert_type(equilibration, linalg.EquilibrationPolicy)
    builder = linalg.LinearSolvePreconditionerBuilder(
        linalg.LinearSolvePolicy(linalg.DenseLU())
    )
    assert_type(builder, linalg.LinearSolvePreconditionerBuilder)
    method = linalg.IterativeRefinement(
        linalg.LinearSolvePolicy(linalg.DenseLU()),
        child_dtype="float32",
        equilibration=equilibration,
        acceptance=acceptance,
        gmres_fallback=linalg.GMRES(restart=16),
        fallback=linalg.LinearSolvePolicy(linalg.DenseLU()),
    )
    assert_type(method, linalg.IterativeRefinement)
    space = linalg.ArraySpace((4,), dtype=jnp.float64)
    assert_type(linalg.lower_space(space, "float32"), linalg.AbstractVectorSpace)
    operator = linalg.DenseLinearOperator(matrix)
    assert_type(
        linalg.lower_operator(operator, jnp.float32), linalg.AbstractLinearOperator
    )
    embeds: bool = format_embeds("float32", "float64")
    narrower: bool = strictly_narrower("float16", "float32")
    del embeds, narrower
    assert_type(accumulation_dtype_for("float16"), ScalarPrecisionDType)
    result = linalg.solve(
        linalg.LinearSystem(operator),
        rhs,
        policy=linalg.LinearSolvePolicy(method),
    )
    assert_type(result, linalg.LinearSolveResult)
    assert_type(result.refinement, linalg.RefinementDiagnostics | None)
    linalg.RefinementAcceptancePolicy(
        criterion="invalid",  # ty: ignore[invalid-argument-type]
    )
    linalg.EquilibrationPolicy("invalid")  # ty: ignore[invalid-argument-type]
    linalg.IterativeRefinement("lu")  # ty: ignore[invalid-argument-type]
