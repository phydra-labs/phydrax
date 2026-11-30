"""Consumer-visible typing for CAD-native NURBS untrimming, IGA bridge, loads, and inverse design."""

from __future__ import annotations

import typing

import jax
import jax.numpy as jnp
from typing_extensions import assert_type

from phydrax.applications.compressible_flow import (
    AerodynamicCADSurfaceFunctional,
    AerodynamicSurfaceLoads,
    CompressibleAerodynamicReference,
    integrate_aerodynamic_surface_loads,
)
from phydrax.discretization.iga import (
    iga_complex_from_untrimmed_atlas,
    UntrimmedIGAComplex,
)
from phydrax.geometry import (
    BRepModel,
    BSplineSurfacePatch,
    CADDesignCertification,
    CADSurrogateDesignEvaluator,
    CADSurrogateEvaluation,
    certify_cad_design,
    DesignParameterization,
    FixedTopologyBRepSource,
    NURBSQuadraturePlan,
    NURBSQuadratureState,
    prepare_nurbs_patch_split,
    prepare_nurbs_quadrature,
    PreparedNURBSPatchSplit,
    surface_patch_to_nurbs,
    SurfaceCurvatureUpperBound,
    SurfaceRegularityLowerBound,
    SurfaceVolumeLowerBound,
    untrim_brep_model,
    UntrimmedAtlasParameterMap,
    UntrimmedBRepAtlas,
    UntrimPolicy,
)
from phydrax.nn.operator import (
    BranchedEncodedOperatorState,
    CANTO,
    FunctionSamples,
    nurbs_patch_samples_from_split,
    nurbs_patch_samples_from_untrimmed_atlas,
    NURBSPatchSamples,
    NURBSPatchTokenizer,
    OperatorBatch,
    OperatorBranchGraph,
    pad_nurbs_patch_samples,
    PatchMeasureMode,
    PatchTokenizerMode,
)
from phydrax.nn.operator.architectures import ABUPT
from phydrax.optim import AnchoredResponseModel, MinimizationProblem


def check_cad_nurbs_pipeline(
    model: BRepModel,
    patch: BSplineSurfacePatch,
    reference: CompressibleAerodynamicReference,
    surrogate: CANTO,
) -> None:
    converted = surface_patch_to_nurbs(
        patch,
        jnp.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=jnp.float64),
        orientation=1,
    )
    assert_type(converted, tuple[BSplineSurfacePatch, ...])

    policy = UntrimPolicy(regularization="tikhonov")
    atlas = untrim_brep_model(model, policy=policy)
    assert_type(atlas, UntrimmedBRepAtlas)
    assert_type(atlas.evidence.accepted, bool)

    iga_complex = iga_complex_from_untrimmed_atlas(atlas)
    assert_type(iga_complex, UntrimmedIGAComplex)

    split_plan = prepare_nurbs_patch_split(
        atlas, splits_u=2, splits_v=2, strategy="uniform"
    )
    assert_type(split_plan, PreparedNURBSPatchSplit)

    quad = prepare_nurbs_quadrature(atlas, rule="gauss_legendre", order=3)
    assert_type(quad, NURBSQuadraturePlan)
    quad_state = quad.evaluate(atlas, compute_curvatures=True)
    assert_type(quad_state, NURBSQuadratureState)
    assert_type(quad_state.enclosed_volume, jax.Array)
    assert_type(quad_state.surface_area, jax.Array)

    geo_samples = nurbs_patch_samples_from_untrimmed_atlas(atlas)
    assert_type(geo_samples, NURBSPatchSamples)
    split_samples = nurbs_patch_samples_from_split(split_plan, atlas)
    assert_type(split_samples, NURBSPatchSamples)

    loads = integrate_aerodynamic_surface_loads(
        quad_state.coordinates,
        quad_state.normals,
        quad_state.area_weights,
        jnp.zeros((quad_state.coordinates.shape[0],), dtype=jnp.float64),
        jnp.zeros_like(quad_state.coordinates),
        reference,
        normal_orientation="body_outward",
    )
    assert_type(loads, AerodynamicSurfaceLoads)

    param_map = UntrimmedAtlasParameterMap(atlas, active_faces=(0,))
    compiled = FixedTopologyBRepSource(
        atlas.to_brep_model(),
        parameter_map=param_map,
        quadrature_plan=quad,
    ).compile()
    parameterization = DesignParameterization(compiled.state)
    functional = AerodynamicCADSurfaceFunctional(reference, maximum_lift=0.05)

    vol_c = SurfaceVolumeLowerBound(0.5, quad)
    reg_c = SurfaceRegularityLowerBound(1.0e-3, quad)
    curv_c = SurfaceCurvatureUpperBound(10.0, quad, kind="principal")

    evaluator = CADSurrogateDesignEvaluator(
        surrogate,
        compiled,
        parameterization,
        quad,
        functional,
        surface_split=split_plan,
        geometric_constraints=(vol_c, reg_c, curv_c),
    )
    evaluation = evaluator.evaluate(parameterization.initial_coordinates)
    assert_type(evaluation, CADSurrogateEvaluation)
    assert_type(evaluator.minimization_problem(), MinimizationProblem)
    assert_type(evaluator.anchored_response_model(), AnchoredResponseModel)

    cert = certify_cad_design(model)
    assert_type(cert, CADDesignCertification)
    assert_type(cert.accepted, bool)


def check_operator_batch_abupt_and_selector_types(
    batch: OperatorBatch,
    patches: NURBSPatchSamples,
    graph: OperatorBranchGraph,
) -> None:
    padded = pad_nurbs_patch_samples(patches, num_patches=4, max_ctrl=8, max_knots=(6, 6))
    assert_type(padded, NURBSPatchSamples)
    assert_type(batch.function_input("u"), FunctionSamples)
    assert_type(batch.nurbs_input("geometry"), NURBSPatchSamples)

    abupt = ABUPT(
        graph,
        input_channels={"surface": 0, "volume": "scalar"},
        coord_dims={"surface": 3, "volume": 3},
        anchor_counts={"surface": 4, "volume": 8},
        width=16,
        depth=2,
        decoder_depth=2,
        num_heads=2,
        use_rotary=True,
        condition_dim=2,
        global_condition_key="params",
        pre_processor_depths={"surface": 1},
        query_chunk_size=16,
        query_workspace_bytes=1024 * 1024,
    )
    assert_type(abupt, ABUPT)
    state = abupt.encode_inputs(batch)
    assert_type(state, BranchedEncodedOperatorState)
    assert_type(
        abupt.project_decoder_context(state, "surface"),
        tuple[tuple[jax.Array, ...], tuple[jax.Array, ...]],
    )
    assert_type(typing.get_args(PatchTokenizerMode), tuple[typing.Any, ...])
    assert_type(typing.get_args(PatchMeasureMode), tuple[typing.Any, ...])


def check_static_selector_rejections(
    atlas: UntrimmedBRepAtlas,
    quad: NURBSQuadraturePlan,
    reference: CompressibleAerodynamicReference,
) -> None:
    UntrimPolicy(regularization="invalid")  # ty: ignore[invalid-argument-type]
    prepare_nurbs_quadrature(atlas, rule="simpson")  # ty: ignore[invalid-argument-type]
    prepare_nurbs_patch_split(atlas, strategy="random")  # ty: ignore[invalid-argument-type]
    SurfaceCurvatureUpperBound(1.0, quad, kind="torsion")  # ty: ignore[invalid-argument-type]
    integrate_aerodynamic_surface_loads(
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        jnp.ones((2,), dtype=jnp.float64),
        jnp.zeros((2,), dtype=jnp.float64),
        jnp.zeros((2, 3), dtype=jnp.float64),
        reference,
        normal_orientation="inward",  # ty: ignore[invalid-argument-type]
    )
    CANTO(
        coord_dim=3,
        surface_out_channels="scalar",
        width=12,
        num_heads=2,
        tokenizer_mode="invalid",  # ty: ignore[invalid-argument-type]
    )
    CANTO(
        coord_dim=3,
        surface_out_channels="scalar",
        width=12,
        num_heads=2,
        measure_mode="invalid",  # ty: ignore[invalid-argument-type]
    )
    NURBSPatchTokenizer(
        coord_dim=3,
        width=12,
        num_heads=2,
        mode="invalid",  # ty: ignore[invalid-argument-type]
    )
