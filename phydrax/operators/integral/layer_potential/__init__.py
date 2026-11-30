"""Prepared boundary layer representations, discretizations, and evaluators."""

from importlib import import_module
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from ._calderon_global_relation import (
        audit_calderon_bridge,
        CalderonBoundaryPartition,
        CalderonBridgeEvidence,
        CalderonGeometryKind,
        CalderonGlobalRelationPlan,
        CalderonKernelFamily,
        prepare_calderon_global_relation,
    )

from ...._jax_config import process_numerics
from ._acceleration import (
    AbstractLayerBackend,
    DirectNearFarReferenceBackend2D,
    LayerBackendEvaluation2D,
)
from ._adaptive_boundary import __all__ as _adaptive_boundary_all
from ._confined_stokes3d import __all__ as _confined_stokes_all
from ._core import (
    AbstractLayerKernel,
    BoundaryCornerTopology2D,
    BoundaryOperatorAssemblyReport,
    BoundaryPanelization2D,
    BoundaryPanelPartition2D,
    KernelActionSide,
    LayerDiscretizationReport,
    LayerPotentialTargetReport,
)
from ._displacement_discontinuity3d import __all__ as _displacement_discontinuity_all
from ._elasticity2d import __all__ as _elasticity2d_all
from ._elasticity3d import __all__ as _elasticity_all
from ._evaluation import (
    DirectTargetExecution,
    evaluate_layer_potential,
    LayerEvaluationPlan2D,
    LayerEvaluationReport,
    LayerEvaluationResult,
)
from ._fast_provider import __all__ as _fast_provider_all
from ._fmm2d import LaplaceFMMBackend2D, LaplaceFMMEvaluation2D
from ._free_surface_green3d import __all__ as _free_surface_green_all
from ._free_surface_hydrodynamics3d import __all__ as _free_surface_hydrodynamics_all
from ._galerkin3d import (
    LaplaceSingleLayerDP0AssemblyReport3D,
    LaplaceSingleLayerDP0Galerkin3D,
    LaplaceSingleLayerDP0GalerkinPolicy3D,
    prepare_laplace_single_layer_dp0_3d,
)
from ._global_qbx_fmm2d import evaluate_global_qbx_fmm_2d, GlobalQBXFMMEvaluation2D
from ._helmholtz2d import (
    HelmholtzCombinedField2D,
    HelmholtzLayerKernel2D,
    HelmholtzLayerPotential2D,
)
from ._helmholtz3d import (
    HelmholtzCombinedField3D,
    HelmholtzLayerKernel3D,
    HelmholtzLayerPotential3D,
)
from ._hierarchical3d import __all__ as _hierarchical3d_all
from ._laplace2d import (
    double_layer_principal_value_matrix,
    LaplaceLayerKernel2D,
    LaplaceLayerPotential2D,
)
from ._laplace3d import (
    evaluate_laplace_layer_3d,
    LaplaceLayerKernel3D,
    LaplaceLayerPotential3D,
)
from ._maxwell3d import __all__ as _maxwell_all
from ._maxwell_bc3d import __all__ as _maxwell_bc_all
from ._modified_helmholtz2d import __all__ as _modified_helmholtz2d_all
from ._modified_helmholtz3d import __all__ as _modified_helmholtz_all
from ._periodic_core3d import __all__ as _periodic_core_all
from ._periodic_free_surface3d import __all__ as _periodic_free_surface_all
from ._periodic_helmholtz3d import __all__ as _periodic_helmholtz_all
from ._periodic_laplace3d import __all__ as _periodic_laplace_all
from ._periodic_maxwell_boundary3d import __all__ as _periodic_maxwell_boundary_all
from ._periodic_modified_helmholtz3d import (
    __all__ as _periodic_modified_helmholtz_all,
)
from ._periodic_scalar2d import __all__ as _periodic_scalar2d_all
from ._periodic_vector3d import __all__ as _periodic_vector_all
from ._qbx2d import evaluate_qbx_2d, QBXEvaluation2D
from ._qbx3d import evaluate_qbx_3d, QBXEvaluation3D
from ._quadrature2d import (
    AdaptiveLayerEvaluation2D,
    classify_panel_interactions_2d,
    evaluate_laplace_single_layer_self_panel_2d,
    PanelInteractionReport2D,
)
from ._quadrature3d import (
    evaluate_double_layer_self_triangle_3d,
    evaluate_single_layer_self_triangle_3d,
)
from ._qualification import __all__ as _qualification_all
from ._rcip import RCIPPreconditioner2D
from ._regularized_stokes3d import __all__ as _regularized_stokes_all
from ._scalar_calderon3d import __all__ as _scalar_calderon_all
from ._scalar_conforming3d import __all__ as _scalar_conforming_all
from ._scalar_formulations3d import __all__ as _scalar_formulations_all
from ._scalar_galerkin2d import (
    BoundaryTraceProjection2D,
    BoundaryTraceRepresentation2D,
    BoundaryTraceSpace2D,
    ClosedPolygonalCurve2D,
    CurveTraversal2D,
    ExteriorFarField2D,
    ExteriorLaplaceDirichletResult2D,
    prepare_boundary_trace_projection_2d,
    prepare_exterior_laplace_dirichlet_2d,
    prepare_scalar_laplace_galerkin_2d,
    PreparedExteriorLaplaceDirichlet2D,
    ScalarBoundarySpaces2D,
    ScalarLaplaceFieldEvaluation2D,
    ScalarLaplaceGalerkin2D,
    ScalarLaplaceGalerkinPolicy2D,
    ScalarLaplaceGalerkinReport2D,
    ScalarTraceConvention2D,
    ScalarTraceSide2D,
    solve_exterior_laplace_dirichlet_2d,
    TraceProjectionResult2D,
)
from ._scalar_interfaces3d import __all__ as _scalar_interfaces_all
from ._scalar_screens3d import __all__ as _scalar_screens_all
from ._scalar_trace import __all__ as _scalar_trace_all
from ._stokes2d import __all__ as _stokes2d_all
from ._stokes3d import __all__ as _stokes_all
from ._stokes_cdl3d import __all__ as _stokes_cdl_all
from ._surface3d import SurfacePanelization3D, SurfaceTargetReport3D
from ._treecode2d import LaplaceTreecodeBackend2D, LaplaceTreecodeEvaluation2D


_FACADE_EXPORT_MODULES = (
    "._adaptive_boundary",
    "._confined_stokes3d",
    "._elasticity2d",
    "._displacement_discontinuity3d",
    "._elasticity3d",
    "._fast_provider",
    "._free_surface_green3d",
    "._free_surface_hydrodynamics3d",
    "._hierarchical3d",
    "._maxwell3d",
    "._maxwell_bc3d",
    "._modified_helmholtz2d",
    "._modified_helmholtz3d",
    "._periodic_core3d",
    "._periodic_free_surface3d",
    "._periodic_helmholtz3d",
    "._periodic_laplace3d",
    "._periodic_maxwell_boundary3d",
    "._periodic_modified_helmholtz3d",
    "._periodic_scalar2d",
    "._periodic_vector3d",
    "._qualification",
    "._regularized_stokes3d",
    "._scalar_calderon3d",
    "._scalar_conforming3d",
    "._scalar_formulations3d",
    "._scalar_interfaces3d",
    "._scalar_screens3d",
    "._scalar_trace",
    "._stokes2d",
    "._stokes3d",
    "._stokes_cdl3d",
)


_CALDERON_GLOBAL_RELATION_EXPORTS = (
    "CalderonBoundaryPartition",
    "CalderonBridgeEvidence",
    "CalderonGeometryKind",
    "CalderonGlobalRelationPlan",
    "CalderonKernelFamily",
    "audit_calderon_bridge",
    "prepare_calderon_global_relation",
)


def __getattr__(name: str) -> Any:
    with process_numerics():
        if name in _CALDERON_GLOBAL_RELATION_EXPORTS:
            module = import_module("._calderon_global_relation", __package__)
            value = getattr(module, name)
            globals()[name] = value
            return value
        for module_name in reversed(_FACADE_EXPORT_MODULES):
            module = import_module(module_name, __package__)
            if name in module.__all__:
                value = getattr(module, name)
                globals()[name] = value
                return value
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AbstractLayerKernel",
    "BoundaryPanelization2D",
    "double_layer_principal_value_matrix",
    "KernelActionSide",
    "LaplaceLayerKernel2D",
    "LaplaceLayerPotential2D",
    "LayerDiscretizationReport",
    "DirectTargetExecution",
    "LayerEvaluationPlan2D",
    "LayerEvaluationReport",
    "LayerEvaluationResult",
    "LayerPotentialTargetReport",
    "LaplaceSingleLayerDP0AssemblyReport3D",
    "LaplaceSingleLayerDP0Galerkin3D",
    "LaplaceSingleLayerDP0GalerkinPolicy3D",
    "prepare_laplace_single_layer_dp0_3d",
    "evaluate_layer_potential",
    "AdaptiveLayerEvaluation2D",
    "PanelInteractionReport2D",
    "classify_panel_interactions_2d",
    "evaluate_laplace_single_layer_self_panel_2d",
    "BoundaryCornerTopology2D",
    "BoundaryPanelPartition2D",
    "HelmholtzCombinedField2D",
    "HelmholtzLayerKernel2D",
    "HelmholtzLayerPotential2D",
    "BoundaryOperatorAssemblyReport",
    "QBXEvaluation2D",
    "evaluate_qbx_2d",
    "LaplaceLayerKernel3D",
    "LaplaceLayerPotential3D",
    "SurfacePanelization3D",
    "SurfaceTargetReport3D",
    "evaluate_laplace_layer_3d",
    "evaluate_double_layer_self_triangle_3d",
    "evaluate_single_layer_self_triangle_3d",
    "QBXEvaluation3D",
    "evaluate_qbx_3d",
    "RCIPPreconditioner2D",
    "DirectNearFarReferenceBackend2D",
    "HelmholtzCombinedField3D",
    "HelmholtzLayerKernel3D",
    "HelmholtzLayerPotential3D",
    "AbstractLayerBackend",
    "LayerBackendEvaluation2D",
    "LaplaceTreecodeBackend2D",
    "LaplaceTreecodeEvaluation2D",
    "LaplaceFMMBackend2D",
    "LaplaceFMMEvaluation2D",
    "GlobalQBXFMMEvaluation2D",
    "evaluate_global_qbx_fmm_2d",
    "ClosedPolygonalCurve2D",
    "CurveTraversal2D",
    "ScalarTraceConvention2D",
    "ScalarTraceSide2D",
    "BoundaryTraceRepresentation2D",
    "BoundaryTraceSpace2D",
    "ScalarBoundarySpaces2D",
    "ScalarLaplaceGalerkinPolicy2D",
    "ScalarLaplaceGalerkinReport2D",
    "ScalarLaplaceGalerkin2D",
    "ScalarLaplaceFieldEvaluation2D",
    "prepare_scalar_laplace_galerkin_2d",
    "ExteriorFarField2D",
    "PreparedExteriorLaplaceDirichlet2D",
    "ExteriorLaplaceDirichletResult2D",
    "prepare_exterior_laplace_dirichlet_2d",
    "solve_exterior_laplace_dirichlet_2d",
    "BoundaryTraceProjection2D",
    "TraceProjectionResult2D",
    "prepare_boundary_trace_projection_2d",
    "CalderonBoundaryPartition",
    "CalderonBridgeEvidence",
    "CalderonGeometryKind",
    "CalderonGlobalRelationPlan",
    "CalderonKernelFamily",
    "audit_calderon_bridge",
    "prepare_calderon_global_relation",
]

__all__ += [
    name
    for name in (
        *_adaptive_boundary_all,
        *_confined_stokes_all,
        *_displacement_discontinuity_all,
        *_elasticity2d_all,
        *_elasticity_all,
        *_fast_provider_all,
        *_hierarchical3d_all,
        *_free_surface_green_all,
        *_free_surface_hydrodynamics_all,
        *_maxwell_all,
        *_maxwell_bc_all,
        *_modified_helmholtz2d_all,
        *_modified_helmholtz_all,
        *_periodic_core_all,
        *_periodic_free_surface_all,
        *_periodic_maxwell_boundary_all,
        *_periodic_helmholtz_all,
        *_periodic_laplace_all,
        *_periodic_scalar2d_all,
        *_periodic_modified_helmholtz_all,
        *_qualification_all,
        *_regularized_stokes_all,
        *_scalar_conforming_all,
        *_scalar_calderon_all,
        *_scalar_formulations_all,
        *_scalar_trace_all,
        *_stokes_all,
        *_stokes2d_all,
        *_stokes_cdl_all,
    )
    if name not in __all__
]
__all__ += [
    name
    for name in (*_periodic_vector_all, *_scalar_interfaces_all)
    if name not in __all__
]
__all__ += [name for name in _scalar_screens_all if name not in __all__]


if TYPE_CHECKING:
    from ._confined_stokes3d import (
        AbstractStokesWallKernel3D as AbstractStokesWallKernel3D,
        CircularTubeStokesWall3D as CircularTubeStokesWall3D,
        FreeSpaceStokesWall3D as FreeSpaceStokesWall3D,
        generate_unit_tube_stokes_table as generate_unit_tube_stokes_table,
        PlaneWallBlakeKernel3D as PlaneWallBlakeKernel3D,
        TubeWallTableVerificationReport as TubeWallTableVerificationReport,
    )
    from ._regularized_stokes3d import (
        assemble_mrs_point_force_matrix as assemble_mrs_point_force_matrix,
        assemble_mrs_separated_matrix as assemble_mrs_separated_matrix,
        BodyFrameMRSCache as BodyFrameMRSCache,
        BodyFrameMRSEvaluation as BodyFrameMRSEvaluation,
        force_sums as force_sums,
        MRSFormulation as MRSFormulation,
        RegularizedStokesKernel3D as RegularizedStokesKernel3D,
        rigid_velocity_modes as rigid_velocity_modes,
        rotate_block_matrix as rotate_block_matrix,
        rotate_resistance_6x6 as rotate_resistance_6x6,
        wrench_projection as wrench_projection,
    )
    from ._stokes_cdl3d import (
        prepare_stokes_cdl_dp0_3d as prepare_stokes_cdl_dp0_3d,
        StokesCDLGeometryBinding3D as StokesCDLGeometryBinding3D,
        StokesCDLOperator3D as StokesCDLOperator3D,
        StokesCDLPolicy3D as StokesCDLPolicy3D,
    )
