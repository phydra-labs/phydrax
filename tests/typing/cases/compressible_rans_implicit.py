"""Static typing contracts for compressible RANS and implicit line substrates."""

from typing import assert_type

import jax.numpy as jnp
from jax import Array

from phydrax.applications.compressible_flow import (
    AdjointPreconditionerSource,
    AirfoilOGridBlending,
    AirfoilOGridPlan,
    AirfoilSectionPlan,
    CompressibleUpdateRelaxationPlan,
    EquationScalingPlan,
    FiniteVolumeLocalCFLMassFactory,
    kulfan_cst_coordinates,
    naca4_coordinates,
    SteadyCompressibleFVPlan,
    SteadyCompressibleFVResult,
    SteadyLinearizationMode,
)
from phydrax.discretization.finite_volume import (
    DistributedHaloMode,
    evaluate_mapped_finite_volume_geometry_from_vertices,
    FiniteVolumeDecompositionPlan,
    FiniteVolumeDiscretization,
    KappaReconstruction,
    MUSCLReconstruction,
    MUSCLSpacingMode,
    ReconstructionVariableSpace,
    SmoothVanAlbadaLimiter,
    VanAlbadaLimiter,
    ViscousFluxPlan,
    ViscousGradientScheme,
)
from phydrax.equations import (
    AbstractCharacteristicSystem,
    AbstractNormalCharacteristicSystem,
    AbstractNormalFrameSystem,
    SpalartAllmarasCompressibleSystem,
    SpalartAllmarasNegativePlan,
    SpalartAllmarasVariant,
    SSTTurbulencePlan,
    SSTVariant,
)
from phydrax.linalg import (
    BlockTridiagonalFactor,
    BlockTridiagonalLinePreconditioner,
    BlockTridiagonalLineSolveResult,
    factor_block_tridiagonal,
    FGMRES,
    GMRES,
    KrylovOrthogonalization,
    LineProbingStencil,
    ProbedBlockTridiagonalPreconditionerBuilder,
    solve_block_tridiagonal_lines,
    solve_factored_block_tridiagonal,
    TridiagonalLineMethod,
)
from phydrax.meshing import (
    GeometricStretchingPlan,
    TanhStretchingPlan,
    VinokurStretchingPlan,
)
from phydrax.nonlinear import (
    ObservableSettledPolicy,
    PseudoTransient,
    PseudoTransientAcceptance,
    PseudoTransientNormReference,
)


def check_public_signatures(
    lower: Array,
    diagonal: Array,
    upper: Array,
    rhs: Array,
    vertices: Array,
    reference_disc: FiniteVolumeDiscretization,
    sa_system: SpalartAllmarasCompressibleSystem,
    steady_plan: SteadyCompressibleFVPlan,
    steady_result: SteadyCompressibleFVResult,
    mass_factory: FiniteVolumeLocalCFLMassFactory,
    line_precond: BlockTridiagonalLinePreconditioner,
) -> None:
    sa_variant: SpalartAllmarasVariant = "sa-negative-noft2"
    sa_plan = SpalartAllmarasNegativePlan(variant=sa_variant)
    assert_type(sa_plan, SpalartAllmarasNegativePlan)
    SpalartAllmarasNegativePlan(variant="invalid")  # ty: ignore[invalid-argument-type]

    sst_variant: SSTVariant = "sst-2003-m"
    sst = SSTTurbulencePlan(sst_variant)
    assert_type(sst, SSTTurbulencePlan)
    SSTTurbulencePlan("sst-9999")  # ty: ignore[invalid-argument-type]

    char_sys: AbstractCharacteristicSystem = sa_system
    norm_char: AbstractNormalCharacteristicSystem = sa_system
    norm_frame: AbstractNormalFrameSystem = sa_system
    del char_sys, norm_char, norm_frame

    line_method: TridiagonalLineMethod = "cyclic-reduction"
    factor = factor_block_tridiagonal(lower, diagonal, upper, method=line_method)
    assert_type(factor, BlockTridiagonalFactor)
    solved = solve_factored_block_tridiagonal(factor, rhs, adjoint=True)
    assert_type(solved, BlockTridiagonalLineSolveResult)
    direct = solve_block_tridiagonal_lines(
        lower, diagonal, upper, rhs, method="thomas", adjoint=False
    )
    assert_type(direct, BlockTridiagonalLineSolveResult)
    assert_type(line_precond, BlockTridiagonalLinePreconditioner)
    factor_block_tridiagonal(
        lower,
        diagonal,
        upper,
        method="bogus",  # ty: ignore[invalid-argument-type]
    )

    stencil: LineProbingStencil = "diamond-2"
    builder = ProbedBlockTridiagonalPreconditionerBuilder(
        (16, 8), 5, 1, stencil=stencil, method="cyclic-reduction"
    )
    assert_type(builder, ProbedBlockTridiagonalPreconditionerBuilder)
    ProbedBlockTridiagonalPreconditionerBuilder(
        (16, 8),
        5,
        1,
        stencil="invalid",  # ty: ignore[invalid-argument-type]
    )

    ortho: KrylovOrthogonalization = "cgs2"
    gmres = GMRES(restart=20, orthogonalization=ortho)
    fgmres = FGMRES(restart=20, orthogonalization="mgs2")
    assert_type(gmres, GMRES)
    assert_type(fgmres, FGMRES)
    GMRES(orthogonalization="invalid")  # ty: ignore[invalid-argument-type]

    acc: PseudoTransientAcceptance = "linear-reduction"
    ref: PseudoTransientNormReference = "peak"
    ptc = PseudoTransient(acceptance=acc, norm_reference=ref)
    assert_type(ptc, PseudoTransient)
    PseudoTransient(acceptance="bad")  # ty: ignore[invalid-argument-type]
    PseudoTransient(norm_reference="bad")  # ty: ignore[invalid-argument-type]
    settled = ObservableSettledPolicy(
        lambda state, args: jnp.asarray((0.0,)),
        window=4,
        tolerance=1.0e-6,
        relative_residual_gate=1.0e-4,
        policy_id="test-settled",
    )
    assert_type(settled, ObservableSettledPolicy)

    spacing: MUSCLSpacingMode = "index"
    var_space: ReconstructionVariableSpace = "primitive"
    muscl = MUSCLReconstruction(
        SmoothVanAlbadaLimiter(),
        spacing_mode=spacing,
        variable_space=var_space,
    )
    assert_type(muscl, MUSCLReconstruction)
    assert_type(VanAlbadaLimiter(), VanAlbadaLimiter)
    assert_type(KappaReconstruction(1.0 / 3.0), KappaReconstruction)
    MUSCLReconstruction(spacing_mode="bad")  # ty: ignore[invalid-argument-type]
    MUSCLReconstruction(variable_space="bad")  # ty: ignore[invalid-argument-type]

    grad_scheme: ViscousGradientScheme = "diamond"
    viscous = ViscousFluxPlan(gradient_scheme=grad_scheme)
    assert_type(viscous, ViscousFluxPlan)
    ViscousFluxPlan(gradient_scheme="bad")  # ty: ignore[invalid-argument-type]

    halo_mode: DistributedHaloMode = "shard-map"
    decomp = FiniteVolumeDecompositionPlan(
        (16, 8), (2, 1), ("x", "y"), halo_width=2, halo_mode=halo_mode
    )
    assert_type(decomp, FiniteVolumeDecompositionPlan)
    FiniteVolumeDecompositionPlan(
        (16, 8),
        (2, 1),
        ("x", "y"),
        halo_width=2,
        halo_mode="bad",  # ty: ignore[invalid-argument-type]
    )

    centers, volumes, _, _, _, _ = evaluate_mapped_finite_volume_geometry_from_vertices(
        reference_disc, vertices
    )
    assert_type(centers, Array)
    assert_type(volumes, Array)

    geo = GeometricStretchingPlan(12, 1.0e-3)
    tanh = TanhStretchingPlan(12, 3.0)
    vin = VinokurStretchingPlan(12, 1.0e-2, 2.0e-2)
    assert_type(geo.nodes(), Array)
    assert_type(tanh.widths(), Array)
    assert_type(vin.unit_nodes(), Array)

    naca = naca4_coordinates("0012", 32)
    cst = kulfan_cst_coordinates(
        jnp.asarray((0.18, 0.2)), jnp.asarray((-0.18, -0.2)), count=32
    )
    assert_type(naca, Array)
    assert_type(cst, Array)
    blending: AirfoilOGridBlending = "orthogonal-blend"
    ogrid = AirfoilOGridPlan(
        AirfoilSectionPlan(naca),
        32,
        12,
        8.0,
        radial_distribution=geo,
        blending=blending,
    )
    assert_type(ogrid, AirfoilOGridPlan)
    AirfoilOGridPlan(
        AirfoilSectionPlan(naca),
        32,
        12,
        8.0,
        blending="bad",  # ty: ignore[invalid-argument-type]
    )

    scale = EquationScalingPlan.identity(5)
    relax = CompressibleUpdateRelaxationPlan()
    assert_type(scale, EquationScalingPlan)
    assert_type(relax, CompressibleUpdateRelaxationPlan)
    assert_type(mass_factory, FiniteVolumeLocalCFLMassFactory)
    assert_type(steady_plan, SteadyCompressibleFVPlan)
    assert_type(steady_result, SteadyCompressibleFVResult)
    lin_mode: SteadyLinearizationMode = "exact"
    adj_src: AdjointPreconditionerSource = "lhs-first-order"
    bad_lin: SteadyLinearizationMode = "bad"  # ty: ignore[invalid-assignment]
    bad_adj: AdjointPreconditionerSource = "bad"  # ty: ignore[invalid-assignment]
    del lin_mode, adj_src, bad_lin, bad_adj
