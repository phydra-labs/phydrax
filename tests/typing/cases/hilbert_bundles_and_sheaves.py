"""Consumer-visible static typing fixtures for Hilbert bundles, sheaves, and manifold diffusion."""

from __future__ import annotations

from collections.abc import Callable
from typing import assert_type

from jax import Array

from phydrax.discretization import BasisTransformPlan
from phydrax.exterior import (
    CoefficientSystem,
    graph_to_coefficient_system,
    normalized_sheaf_laplacian,
    SheafNormalization,
)
from phydrax.graph import (
    CirculantOrthogonalTransport,
    ContinuousConnectionHead,
    ContinuousConnectionTransport,
    DelayEdgeTransport,
    DenseOrthogonalTransport,
    DiagonalEdgeTransport,
    EdgeTransportContext,
    estimate_local_tangent_frames,
    FixedMatrixEdgeTransport,
    GeneralRestrictionTransport,
    GraphIR,
    IdentityEdgeTransport,
    LocalTangentFrameResult,
    LowRankCayleyTransport,
    manifold_heat_kernel_graph,
    ManifoldGraphConnectivity,
    ManifoldHeatKernelResult,
    procrustes_edge_transports,
    ProcrustesTransportEvidence,
    project_to_circulant_orthogonal,
    sheaf_coboundary_apply,
    sheaf_dirichlet_energy,
    sheaf_from_bundle_samples,
    sheaf_harmonic_extension,
    sheaf_heat_flow,
    sheaf_holonomy_evidence,
    sheaf_laplacian_apply,
    sheaf_laplacian_apply_modal,
    SheafHolonomyEvidence,
    SheafLaplacianEvidence,
    SheafLaplacianOperator,
    TransportOrthogonalityEvidence,
)
from phydrax.kernels import AbstractPositiveDefiniteKernel
from phydrax.linalg import (
    AbstractLinearOperator,
    chebyshev_filter_action,
    heat_filter_action,
    LinearSolveResult,
    MatrixFunctionResult,
    modal_filter_action,
    monomial_filter_action,
    PartialFractionRationalFunction,
    rational_filter_action,
    RationalFunctionResult,
    SpectralFilterKind,
    SpectralFilterOperator,
    TransformDiagonalRepresentation,
)
from phydrax.metrix import (
    bundle_connection_laplacian,
    bundle_metric_compatibility_residual,
    bundle_parallel_transport_rhs,
    BundleParallelTransportMethod,
    BundleParallelTransportResult,
    bures_wasserstein_fiber_gram,
    bures_wasserstein_lyapunov,
    bures_wasserstein_squared_distance,
    bures_wasserstein_whitening_factor,
    BuresWassersteinSPDManifold,
    integrate_bundle_parallel_transport,
    isometric_vec_to_sym,
    RiemannianMetric,
    sym_to_isometric_vec,
    VectorBundleConnection,
)
from phydrax.ml import FitResult, MLBatch
from phydrax.ml.manifold import (
    ConnectionFrameMode,
    ConnectionSpectralEmbeddingModel,
    ConnectionSpectralEmbeddingRecipe,
    DiffusionMapModel,
    DiffusionMapRecipe,
)
from phydrax.nn.operator import (
    OperatorBatch,
    OperatorPrediction,
    OperatorTargetBatch,
)
from phydrax.nn.operator.architectures import (
    BasisTransformFiberCodec,
    BundleFilterKind,
    BundleFilterSpec,
    FourierFiberCodec,
    FunctionFrameFiberCodec,
    FunctionFrameReconstructor,
    HilbertBundleConvLayer,
    HilbertBundleOperator,
    IdentityFiberCodec,
    LearnedFunctionFrame,
)
from phydrax.nn.operator.training import (
    OperatorLossContext,
    SheafAlignmentLoss,
    SheafAlignmentMode,
)
from phydrax.nn.parameters import (
    OrthogonalParameterization,
    OrthogonalTransform,
)
from phydrax.typing import PRNGKey, PyTree


def check_parameters_and_metrix_bundle(
    arr: Array,
    section_fn: Callable[[Array], Array],
    connection: VectorBundleConnection,
    metric: RiemannianMetric,
) -> None:
    cayley = OrthogonalTransform(parameterization="cayley", reflect_first_axis=False)
    assert_type(cayley, OrthogonalTransform)
    assert_type(cayley.parameterization, OrthogonalParameterization)
    assert_type(cayley.reflect_first_axis, bool)
    assert_type(cayley(arr), Array)

    expm = OrthogonalTransform(parameterization="exponential", reflect_first_axis=True)
    assert_type(expm, OrthogonalTransform)
    assert_type(expm.parameterization, OrthogonalParameterization)

    manifold = BuresWassersteinSPDManifold(3, tolerance=1e-10, transport_steps=16)
    assert_type(manifold, BuresWassersteinSPDManifold)
    assert_type(manifold.dimension, int)
    assert_type(manifold.point_shape, tuple[int, int])
    assert_type(manifold.contains(arr), Array)
    assert_type(manifold.inner(arr, arr, arr), Array)
    assert_type(manifold.exp(arr, arr), Array)
    assert_type(manifold.log(arr, arr), Array)
    assert_type(manifold.squared_distance(arr, arr), Array)
    assert_type(manifold.transport(arr, arr, arr, arr), Array)
    assert_type(manifold.transport_matrix(arr, arr, whitened=True), Array)

    assert_type(bures_wasserstein_squared_distance(arr, arr), tuple[Array, Array])
    assert_type(bures_wasserstein_lyapunov(arr, arr), Array)
    assert_type(bures_wasserstein_fiber_gram(arr), Array)
    assert_type(bures_wasserstein_whitening_factor(arr), Array)
    assert_type(sym_to_isometric_vec(arr), Array)
    assert_type(isometric_vec_to_sym(arr, 3), Array)

    assert_type(bundle_connection_laplacian(section_fn, connection, metric, arr), Array)
    assert_type(bundle_metric_compatibility_residual(connection, section_fn, arr), Array)
    assert_type(bundle_parallel_transport_rhs(connection, arr, arr, arr), Array)

    pt_result = integrate_bundle_parallel_transport(
        connection,
        arr,
        arr,
        arr,
        duration=1.0,
        method="midpoint_magnus",
        return_trajectory=True,
    )
    assert_type(pt_result, BundleParallelTransportResult)
    assert_type(pt_result.transported, Array)
    assert_type(pt_result.trajectory, Array | None)
    assert_type(pt_result.orthogonality_residual, Array | None)
    assert_type(pt_result.steps, int)
    assert_type(pt_result.method, BundleParallelTransportMethod)

    direct_pt = BundleParallelTransportResult(arr, steps=4, method="rk4")
    assert_type(direct_pt, BundleParallelTransportResult)
    assert_type(direct_pt.method, BundleParallelTransportMethod)


def check_linalg_spectral_filters(
    operator: AbstractLinearOperator,
    vector: Array,
    coeffs: Array,
    scales: Array,
    rational_fn: PartialFractionRationalFunction,
    spectral_rep: TransformDiagonalRepresentation,
    modal_response: Callable[[Array], Array],
) -> None:
    assert_type(
        chebyshev_filter_action(operator, vector, coeffs, spectral_bounds=(0.0, 2.0)),
        PyTree[Array],
    )
    assert_type(monomial_filter_action(operator, vector, coeffs), PyTree[Array])
    assert_type(
        heat_filter_action(operator, vector, scales, coeffs),
        tuple[PyTree[Array], tuple[MatrixFunctionResult, ...]],
    )
    assert_type(
        rational_filter_action(operator, vector, rational_fn), RationalFunctionResult
    )
    assert_type(modal_filter_action(spectral_rep, vector, coeffs), PyTree[Array])
    assert_type(modal_filter_action(spectral_rep, vector, modal_response), PyTree[Array])

    cheb_op = SpectralFilterOperator(
        operator, "chebyshev", coefficients=coeffs, spectral_bounds=(0.0, 2.0)
    )
    assert_type(cheb_op, SpectralFilterOperator)
    assert_type(cheb_op.kind, SpectralFilterKind)
    assert_type(cheb_op.mv(vector), PyTree[Array])
    assert_type(cheb_op.transpose_mv(vector), PyTree[Array])
    assert_type(cheb_op.adjoint_mv(vector), PyTree[Array])

    monomial_op = SpectralFilterOperator(operator, "monomial", coefficients=coeffs)
    assert_type(monomial_op.kind, SpectralFilterKind)
    heat_op = SpectralFilterOperator(operator, "heat", coefficients=coeffs, scales=scales)
    assert_type(heat_op.kind, SpectralFilterKind)
    rational_op = SpectralFilterOperator(
        operator, "rational", rational_function=rational_fn
    )
    assert_type(rational_op.kind, SpectralFilterKind)
    modal_op = SpectralFilterOperator(
        operator, "modal", coefficients=coeffs, spectral=spectral_rep
    )
    assert_type(modal_op.kind, SpectralFilterKind)


def check_exterior_sheaves(graph: GraphIR, arr: Array) -> None:
    coeff_sys = graph_to_coefficient_system(
        graph,
        arr,
        edge_weights=arr,
        fiber_metrics=arr,
        key="sheaf",
    )
    assert_type(coeff_sys, CoefficientSystem)

    norm_mode: SheafNormalization = "symmetric"
    assert_type(
        normalized_sheaf_laplacian(coeff_sys, 0, normalization=norm_mode),
        AbstractLinearOperator,
    )
    assert_type(
        normalized_sheaf_laplacian(coeff_sys, 0, normalization="random_walk"),
        AbstractLinearOperator,
    )
    assert_type(
        normalized_sheaf_laplacian(coeff_sys, 0, normalization="none"),
        AbstractLinearOperator,
    )


def check_graph_manifold_and_transports(
    points: Array,
    indices: Array,
    arr: Array,
    key: PRNGKey,
) -> None:
    hk = manifold_heat_kernel_graph(
        points,
        bandwidth=0.5,
        connectivity="knn",
        k=4,
        alpha=1.0,
        belkin_niyogi_dim=2,
    )
    assert_type(hk, ManifoldHeatKernelResult)
    assert_type(hk.graph, GraphIR)
    assert_type(hk.density, Array)
    assert_type(hk.belkin_niyogi_scale, Array)
    assert_type(hk.connectivity, ManifoldGraphConnectivity)
    assert_type(hk.bandwidth, float)
    assert_type(hk.intrinsic_dim, int | None)

    tf = estimate_local_tangent_frames(points, 2, k=4)
    assert_type(tf, LocalTangentFrameResult)
    assert_type(tf.frames, Array)
    assert_type(tf.singular_values, Array)
    assert_type(tf.explained_variance_ratio, Array)
    assert_type(tf.neighborhood_counts, Array)
    assert_type(tf.valid, Array)
    assert_type(tf.intrinsic_dim, int)

    proc = procrustes_edge_transports(tf.frames, indices, indices, enforce_so=True)
    assert_type(proc, ProcrustesTransportEvidence)
    assert_type(proc.transports, Array)
    assert_type(proc.determinants, Array)
    assert_type(proc.orientation_reversing, Array)

    ctx = EdgeTransportContext(source_coordinates=points, target_coordinates=points)
    assert_type(ctx, EdgeTransportContext)
    assert_type(ctx.source_coordinates, Array | None)

    id_t = IdentityEdgeTransport(num_edges=4, fiber_dim=4)
    assert_type(id_t, IdentityEdgeTransport)
    assert_type(id_t.apply(arr), Array)
    assert_type(id_t.apply_modal(arr, fiber_dim=4), Array)

    delay_t = DelayEdgeTransport(arr, fiber_dim=4, period=1.0)
    assert_type(delay_t, DelayEdgeTransport)
    assert_type(delay_t.apply(arr), Array)
    assert_type(delay_t.apply_modal(arr), Array)

    circ_t = CirculantOrthogonalTransport(arr, fiber_dim=5)
    assert_type(circ_t, CirculantOrthogonalTransport)
    assert_type(circ_t.apply(arr), Array)
    assert_type(circ_t.apply_modal(arr), Array)
    assert_type(
        project_to_circulant_orthogonal(arr, num_bands=2),
        tuple[Array, Array | None, Array],
    )

    diag_t = DiagonalEdgeTransport(arr, unitary=True)
    assert_type(diag_t, DiagonalEdgeTransport)
    assert_type(diag_t.apply_adjoint(arr), Array)

    lrc_t = LowRankCayleyTransport(arr, arr)
    assert_type(lrc_t, LowRankCayleyTransport)
    assert_type(lrc_t.apply(arr), Array)

    dense_t = DenseOrthogonalTransport(arr, parameterization="cayley")
    assert_type(dense_t, DenseOrthogonalTransport)
    assert_type(dense_t.as_dense_blocks(), Array)
    ortho_ev = dense_t.orthogonality_evidence()
    assert_type(ortho_ev, TransportOrthogonalityEvidence)
    assert_type(ortho_ev.max_orthogonality_defect, Array)
    assert_type(ortho_ev.valid, Array)
    assert_type(ortho_ev.is_unitary_claimed, bool)
    assert_type(ortho_ev.is_complex, bool)

    fixed_t = FixedMatrixEdgeTransport(arr, is_unitary=True)
    assert_type(fixed_t, FixedMatrixEdgeTransport)
    assert_type(fixed_t.apply(arr), Array)

    gen_t = GeneralRestrictionTransport(arr, arr)
    assert_type(gen_t, GeneralRestrictionTransport)
    assert_type(gen_t.apply_source_restriction(arr), Array)
    assert_type(gen_t.apply_target_restriction(arr), Array)

    conn_t = ContinuousConnectionTransport(3, head="circulant", fiber_dim=5, key=key)
    assert_type(conn_t, ContinuousConnectionTransport)
    assert_type(conn_t.head, ContinuousConnectionHead)
    assert_type(conn_t.apply(arr, context=ctx), Array)


def check_graph_sheaf_operators(
    graph: GraphIR,
    points: Array,
    section: Array,
    boundary_mask: Array,
    transport_fn: Callable[[Array, Array], Array],
    coeff_sys: CoefficientSystem,
) -> None:
    dense_t = DenseOrthogonalTransport(section, parameterization="cayley")
    circ_t = CirculantOrthogonalTransport(section, fiber_dim=5)

    assert_type(sheaf_coboundary_apply(graph, section, dense_t), Array)
    assert_type(sheaf_dirichlet_energy(graph, section, dense_t), Array)
    assert_type(
        sheaf_laplacian_apply(graph, section, dense_t, normalization="symmetric"),
        Array,
    )
    assert_type(
        sheaf_laplacian_apply_modal(
            graph, section, circ_t, fiber_dim=5, normalization="symmetric"
        ),
        Array,
    )

    sheaf_op = SheafLaplacianOperator(
        graph, dense_t, fiber_dim=4, normalization="symmetric"
    )
    assert_type(sheaf_op, SheafLaplacianOperator)
    assert_type(sheaf_op.mv(section), Array)
    assert_type(sheaf_op.apply_section(section), Array)
    assert_type(sheaf_op.energy(section), Array)
    assert_type(sheaf_op.to_coefficient_system(key="sheaf"), CoefficientSystem)
    assert_type(
        SheafLaplacianOperator.from_coefficient_system(
            coeff_sys, normalization="symmetric"
        ),
        SheafLaplacianOperator,
    )

    sheaf_ev = sheaf_op.evidence()
    assert_type(sheaf_ev, SheafLaplacianEvidence)
    assert_type(sheaf_ev.sample_count, int)
    assert_type(sheaf_ev.normalization, SheafNormalization)
    assert_type(sheaf_ev.min_degree, Array)
    assert_type(sheaf_ev.orthogonality_defect, Array)

    sampled = sheaf_from_bundle_samples(
        points, transport_fn, bandwidth=0.5, connectivity="knn", k=4
    )
    assert_type(
        sampled,
        tuple[SheafLaplacianOperator, ManifoldHeatKernelResult, SheafLaplacianEvidence],
    )
    assert_type(sheaf_heat_flow(sheaf_op, section, 0.25), MatrixFunctionResult)
    assert_type(
        sheaf_harmonic_extension(sheaf_op, boundary_mask, section), LinearSolveResult
    )

    hol = sheaf_holonomy_evidence(graph, dense_t, ((0, 1, 2),))
    assert_type(hol, SheafHolonomyEvidence)
    assert_type(hol.holonomies, Array)
    assert_type(hol.frobenius_deviations, Array)
    assert_type(hol.normalized_traces, Array)
    assert_type(hol.max_deviation, Array)
    assert_type(hol.flat, Array)
    assert_type(hol.tolerance, float)


def check_hilbert_bundle_codecs_and_layers(
    section: Array,
    fiber_coords: Array,
    basis_plan: BasisTransformPlan,
    learned_frame: LearnedFunctionFrame,
    reconstructor: FunctionFrameReconstructor,
    sheaf_op: SheafLaplacianOperator,
    key: PRNGKey,
) -> None:
    spec = BundleFilterSpec(kind="chebyshev", order=4, spectral_bound=2.0)
    assert_type(spec, BundleFilterSpec)
    assert_type(spec.kind, BundleFilterKind)
    assert_type(spec.order, int)
    assert_type(spec.heat_scales, tuple[float, ...])
    assert_type(spec.rational_poles, tuple[complex, ...])

    id_codec = IdentityFiberCodec()
    assert_type(id_codec, IdentityFiberCodec)
    assert_type(id_codec.encode(section), tuple[Array, Array])
    assert_type(id_codec.decode(section), Array)

    fourier_codec = FourierFiberCodec(4, 16)
    assert_type(fourier_codec, FourierFiberCodec)
    assert_type(fourier_codec.encoded_fiber_dim, int)
    assert_type(fourier_codec.encode(section), tuple[Array, Array])
    assert_type(fourier_codec.decode(section), Array)

    basis_codec = BasisTransformFiberCodec(basis_plan, num_modes=4)
    assert_type(basis_codec, BasisTransformFiberCodec)
    assert_type(basis_codec.encode(section), tuple[Array, Array])
    assert_type(basis_codec.decode(section), Array)

    frame_codec = FunctionFrameFiberCodec(learned_frame, fiber_coordinates=fiber_coords)
    assert_type(frame_codec, FunctionFrameFiberCodec)
    assert_type(frame_codec.encode(section), tuple[Array, Array])
    assert_type(frame_codec.decode(section), Array)

    recon_codec = FunctionFrameFiberCodec(reconstructor, fiber_coordinates=fiber_coords)
    assert_type(recon_codec, FunctionFrameFiberCodec)

    conv = HilbertBundleConvLayer(
        4, 8, filter_spec=spec, init_mode="near_identity", key=key
    )
    assert_type(conv, HilbertBundleConvLayer)
    assert_type(conv(section, sheaf_op), Array)


def check_hilbert_bundle_operator_and_losses(
    op_batch: OperatorBatch,
    prediction: OperatorPrediction,
    targets: OperatorTargetBatch,
    loss_ctx: OperatorLossContext,
    pd_kernel: AbstractPositiveDefiniteKernel,
    step: Array,
    key: PRNGKey,
) -> None:
    spec = BundleFilterSpec(kind="chebyshev", order=3)
    conn_t = ContinuousConnectionTransport(3, head="circulant", fiber_dim=5, key=key)
    bundle_op = HilbertBundleOperator(
        conn_t,
        fiber_dim=5,
        in_channels=2,
        out_channels=2,
        width=8,
        depth=2,
        filter_spec=spec,
        fiber_codec=IdentityFiberCodec(),
        normalization="symmetric",
        key=key,
    )
    assert_type(bundle_op, HilbertBundleOperator)
    assert_type(bundle_op(op_batch, key=key), Array)
    assert_type(
        bundle_op.transport_operator(op_batch, layer_index=0),
        SheafLaplacianOperator,
    )

    loss_dir = SheafAlignmentLoss(mode="dirichlet", weight=0.1)
    assert_type(loss_dir, SheafAlignmentLoss)
    assert_type(loss_dir.mode, SheafAlignmentMode)
    assert_type(loss_dir.fingerprint, str)
    assert_type(
        loss_dir(
            bundle_op,
            prediction,
            op_batch,
            targets,
            key=key,
            step=step,
            training=True,
            context=loss_ctx,
        ),
        Array,
    )

    loss_ker = SheafAlignmentLoss(mode="kernel", kernel=pd_kernel, weight=0.2)
    assert_type(loss_ker, SheafAlignmentLoss)
    assert_type(loss_ker.mode, SheafAlignmentMode)


def check_ml_manifold_diffusion(
    ml_batch: MLBatch,
    points: Array,
    dm_model: DiffusionMapModel,
    cse_model: ConnectionSpectralEmbeddingModel,
) -> None:
    dm_recipe = DiffusionMapRecipe(
        n_components=3, bandwidth=0.5, alpha=1.0, diffusion_time=1.0
    )
    assert_type(dm_recipe, DiffusionMapRecipe)
    assert_type(dm_recipe.fit_batch(ml_batch), FitResult)
    assert_type(dm_model, DiffusionMapModel)
    assert_type(dm_model.embedding, Array)
    assert_type(dm_model.eigenvalues, Array)
    assert_type(dm_model(points), Array)

    cse_recipe = ConnectionSpectralEmbeddingRecipe(
        n_components=3,
        intrinsic_dim=2,
        bandwidth=0.5,
        frame_mode="local_pca",
        enforce_so=False,
    )
    assert_type(cse_recipe, ConnectionSpectralEmbeddingRecipe)
    assert_type(cse_recipe.frame_mode, ConnectionFrameMode)
    assert_type(cse_recipe.fit_batch(ml_batch), FitResult)
    assert_type(cse_model, ConnectionSpectralEmbeddingModel)
    assert_type(cse_model.frame_mode, ConnectionFrameMode)
    assert_type(cse_model.embedding, Array)
    assert_type(cse_model.invariant_embedding, Array)
    assert_type(cse_model.frames, Array | None)
    assert_type(cse_model.out_size, tuple[int, int])


def check_negative_static_misuse(
    connection: VectorBundleConnection,
    operator: AbstractLinearOperator,
    coeff_sys: CoefficientSystem,
    arr: Array,
    key: PRNGKey,
) -> None:
    # Closed selector literal rejections across all 5 pillars.
    OrthogonalTransform(parameterization="householder")  # ty: ignore[invalid-argument-type]
    integrate_bundle_parallel_transport(
        connection,
        arr,
        arr,
        arr,
        method="euler",  # ty: ignore[invalid-argument-type]
    )
    SpectralFilterOperator(
        operator,
        "wavelet",  # ty: ignore[invalid-argument-type]
        coefficients=arr,
    )
    normalized_sheaf_laplacian(
        coeff_sys,
        0,
        normalization="unnormalized",  # ty: ignore[invalid-argument-type]
    )
    manifold_heat_kernel_graph(
        arr,
        bandwidth=0.5,
        connectivity="mesh",  # ty: ignore[invalid-argument-type]
    )
    ContinuousConnectionTransport(
        3,
        head="dense",  # ty: ignore[invalid-argument-type]
        key=key,
    )
    BundleFilterSpec(kind="spline")  # ty: ignore[invalid-argument-type]
    SheafAlignmentLoss(mode="cosine")  # ty: ignore[invalid-argument-type]
    ConnectionSpectralEmbeddingRecipe(frame_mode="tangent")  # ty: ignore[invalid-argument-type]

    # Wrong object kinds passed to constructors.
    SheafAlignmentLoss(mode="dirichlet", weight="bad")  # ty: ignore[invalid-argument-type]
    OrthogonalTransform(reflect_first_axis="yes")  # ty: ignore[invalid-argument-type]
    BuresWassersteinSPDManifold("bad")  # ty: ignore[invalid-argument-type]
