#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Public Gmsh provider, plans, and the process-global Gmsh session."""

from __future__ import annotations

import threading
import time
from importlib import import_module, util
from types import TracebackType
from typing import Any, final, Literal

import equinox as eqx
import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._physical import SpatialCoordinateContract
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import finite_real_scalar
from ...discretization import CellMesh, PolygonalConnectivity
from ...geometry.brep import BRepModel
from ...geometry.surface import SurfaceModel
from ...interchange import AdapterLoss, AdapterReport, AdapterStatus
from ...logging import emit
from ...typing import checked
from .._boundary_layer import BoundaryLayerMesh
from .._contracts import (
    MeshingCapability,
    MeshingExecutionMode,
    MeshingFailure,
    MeshingFailureCategory,
    MeshingOperation,
    MeshingProviderInfo,
    MeshingSourceDescriptor,
    MeshingSourceKind,
    ProviderSupportReport,
    SurfaceMeshingSpec,
    SurfaceRemeshingSpec,
    VolumeMeshingSpec,
)
from .._controls import BackgroundMetricControl, SurfaceReconstructionControl
from .._planar_bands import PlanarBandResult
from .._result import CellMeshingResult
from .._session import AbstractMeshingSession
from ._gmsh_boundary_layer import (
    _execute_layered_volume,
    _fill_boundary_layer_core,
    _layered_volume,
)
from ._gmsh_execute import _execute_brep
from ._gmsh_import import _brep_model, _BRepMeshingSource, _CadImportCache
from ._gmsh_options import GmshOptions
from ._gmsh_preflight import _brep_support_issues, _remeshing_support_issues
from ._gmsh_remesh import _execute_remesh, _surface_source


# Gmsh owns one process-global model state; one session may hold it at a time.
_GMSH_LOCK = threading.Lock()

# Process-global Gmsh numeric options reset before each operation family so
# settings such as Mesh.Renumber or Mesh.OptimizeNetgen never leak across routes.
_DEFAULT_GMSH_NUMERIC_OPTIONS: tuple[tuple[str, float], ...] = (
    ("General.Terminal", 0.0),
    ("General.NumThreads", 1.0),
    ("Mesh.Algorithm", 6.0),
    ("Mesh.Algorithm3D", 1.0),
    ("Mesh.MeshSizeMin", 0.0),
    ("Mesh.MeshSizeMax", 1.0e22),
    ("Mesh.MeshSizeFromPoints", 1.0),
    ("Mesh.MeshSizeFromCurvature", 0.0),
    ("Mesh.MeshSizeExtendFromBoundary", 1.0),
    ("Mesh.AnisoMax", 1.0e33),
    ("Mesh.MeshOnlyEmpty", 0.0),
    ("Mesh.Renumber", 1.0),
    ("Mesh.ElementOrder", 1.0),
    ("Mesh.SecondOrderIncomplete", 0.0),
    ("Mesh.HighOrderOptimize", 0.0),
    ("Mesh.OptimizeNetgen", 0.0),
    ("Mesh.RecombinationAlgorithm", 0.0),
)


def _reset_gmsh_options(gmsh: Any, /) -> None:
    """Reset process-global Gmsh options to canonical defaults before an operation."""
    for name, value in _DEFAULT_GMSH_NUMERIC_OPTIONS:
        gmsh.option.setNumber(name, value)


def _optional_background(value: Any, /) -> BackgroundMetricControl | None:
    if value is not None and not isinstance(value, BackgroundMetricControl):
        raise TypeError("background_metric must be BackgroundMetricControl or None.")
    return value


def _resolve_background(
    specification: SurfaceMeshingSpec | SurfaceRemeshingSpec | VolumeMeshingSpec,
    background_metric: BackgroundMetricControl | None,
    /,
) -> BackgroundMetricControl | None:
    """Resolve background_metric from the explicit argument and/or specification."""
    explicit = _optional_background(background_metric)
    surface_spec = (
        specification.surface
        if isinstance(specification, SurfaceRemeshingSpec)
        else specification
    )
    spec_background = (
        surface_spec.background_metric
        if isinstance(surface_spec, SurfaceMeshingSpec)
        else None
    )
    if explicit is not None and spec_background is not None:
        if explicit.control_id != spec_background.control_id:
            raise ValueError(
                "Conflicting background_metric controls were supplied in the "
                "specification and as an explicit argument."
            )
        return explicit
    return explicit if explicit is not None else spec_background


def _dropped_remesh_semantics(source: SurfaceModel, /) -> tuple[str, ...]:
    dropped: list[str] = []
    if source.selections:
        dropped.append(
            "selections ("
            + ", ".join(sorted(item.name for item in source.selections))
            + ")"
        )
    if source.interfaces:
        dropped.append(
            "interfaces ("
            + ", ".join(sorted(item.name for item in source.interfaces))
            + ")"
        )
    if source.metadata.cell_tags:
        dropped.append(f"cell_tags ({len(source.metadata.cell_tags)} cells)")
    return tuple(dropped)


def _remesh_semantic_loss_report(
    source: SurfaceModel, mesh: CellMesh, /
) -> AdapterReport | None:
    """Report dropped SurfaceModel semantics when Gmsh discrete remesh runs."""
    losses: list[AdapterLoss] = []
    if source.selections:
        names = ", ".join(sorted(item.name for item in source.selections))
        losses.append(
            AdapterLoss(
                "surface_selections",
                "import",
                "dropped",
                f"Gmsh discrete remeshing dropped SurfaceModel selections: {names}.",
                changes_interpretation=True,
            )
        )
    if source.interfaces:
        names = ", ".join(sorted(item.name for item in source.interfaces))
        losses.append(
            AdapterLoss(
                "surface_interfaces",
                "import",
                "dropped",
                f"Gmsh discrete remeshing dropped SurfaceModel interfaces ({names}); "
                "nearest-cell association is proximity evidence, not interface transfer.",
                changes_interpretation=True,
            )
        )
    if source.metadata.cell_tags:
        losses.append(
            AdapterLoss(
                "surface_cell_tags",
                "import",
                "dropped",
                f"Gmsh discrete remeshing dropped SurfaceModel cell_tags "
                f"({len(source.metadata.cell_tags)} faces).",
                changes_interpretation=True,
            )
        )
    if not losses:
        return None
    return AdapterReport(
        AdapterStatus.DECLARED_LOSS,
        "gmsh-discrete-remesh",
        "phydrax-cell-mesh",
        source_id=source.mesh.mesh_id,
        target_id=mesh.mesh_id,
        coordinate_mapping=("identity",),
        assumptions=(
            "Nearest-source-cell association is proximity evidence and does not "
            "transfer SurfaceModel selections, interfaces, or cell tags.",
        ),
        losses=tuple(losses),
    )


def _with_remesh_loss_report(
    source: SurfaceModel, result: CellMeshingResult, /
) -> CellMeshingResult:
    report = _remesh_semantic_loss_report(source, result.mesh)
    if report is None:
        return result
    return CellMeshingResult(
        result.mesh,
        result.geometry,
        result.coordinate_contract,
        result.audit,
        result.quality,
        result.compliance,
        result.trace,
        result.provider,
        result.runtime,
        result.derivative_mode,
        result.provenance,
        boundary=result.boundary,
        patches=result.patches,
        zones=result.zones,
        labels=result.labels,
        attributes=result.attributes,
        associations=result.associations,
        adapter_reports=(*result.adapter_reports, report),
    )


@final
class GmshMeshingPlan(StrictModule, NonTrainableState):
    source: BRepModel
    specification: SurfaceMeshingSpec | VolumeMeshingSpec
    options: GmshOptions
    support: ProviderSupportReport
    planar_bands: PlanarBandResult | None
    background_metric: BackgroundMetricControl | None
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        source: _BRepMeshingSource,
        specification: SurfaceMeshingSpec | VolumeMeshingSpec,
        options: GmshOptions,
        support: ProviderSupportReport | None,
        /,
        *,
        background_metric: BackgroundMetricControl | None = None,
    ) -> None:
        model = _brep_model(source)
        if not isinstance(specification, (SurfaceMeshingSpec, VolumeMeshingSpec)):
            raise TypeError("specification must be surface or volume meshing.")
        background = _resolve_background(specification, background_metric)
        actual_support = GmshProvider(options).validate(
            source, specification, background_metric=background
        )
        actual_support.require_supported()
        if support is not None and actual_support.report_id != support.report_id:
            raise ValueError(
                "support report is not bound to this source, specification, options, and controls."
            )
        resolved_support = actual_support if support is None else support
        planar_bands = source if isinstance(source, PlanarBandResult) else None
        self.source = model
        self.specification = specification
        self.options = options
        self.support = resolved_support
        self.planar_bands = planar_bands
        self.background_metric = background
        self.plan_id = canonical_fingerprint(
            {
                "kind": "gmsh-meshing-plan",
                "source_revision": model.source_revision,
                "specification": specification.specification_id,
                "options": options.options_id,
                "support": resolved_support.report_id,
                "planar_bands": (
                    None if planar_bands is None else planar_bands.result_id
                ),
                "background_metric": None
                if background is None
                else background.control_id,
            }
        )

    def execute(self, /) -> CellMeshingResult:
        return GmshProvider(self.options).execute(self)


@final
class GmshRemeshingPlan(StrictModule, NonTrainableState):
    """Classify, reparametrize, and remesh one discrete source surface."""

    source: SurfaceModel
    specification: SurfaceRemeshingSpec
    options: GmshOptions
    support: ProviderSupportReport
    reconstruction: SurfaceReconstructionControl
    background_metric: BackgroundMetricControl | None
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        source: SurfaceModel,
        specification: SurfaceRemeshingSpec,
        options: GmshOptions,
        support: ProviderSupportReport | None,
        reconstruction: SurfaceReconstructionControl | None,
        /,
        *,
        background_metric: BackgroundMetricControl | None = None,
    ) -> None:
        background = _resolve_background(specification, background_metric)
        if not isinstance(reconstruction, SurfaceReconstructionControl):
            raise TypeError("reconstruction must be SurfaceReconstructionControl.")
        actual_support = GmshProvider(options).validate(
            source,
            specification,
            background_metric=background,
            reconstruction=reconstruction,
        )
        actual_support.require_supported()
        if support is not None and actual_support.report_id != support.report_id:
            raise ValueError(
                "support report is not bound to this source, specification, options, and controls."
            )
        resolved_support = actual_support if support is None else support
        self.source = source
        self.specification = specification
        self.options = options
        self.support = resolved_support
        self.reconstruction = reconstruction
        self.background_metric = background
        self.plan_id = canonical_fingerprint(
            {
                "kind": "gmsh-remeshing-plan",
                "source_mesh": source.mesh.mesh_id,
                "source_metadata": source.metadata.metadata_id,
                "specification": specification.specification_id,
                "options": options.options_id,
                "support": resolved_support.report_id,
                "reconstruction": reconstruction.control_id,
                "background_metric": None
                if background is None
                else background.control_id,
            }
        )

    def execute(self, /) -> CellMeshingResult:
        return GmshProvider(self.options).execute(self)


class GmshSession(AbstractMeshingSession):
    """Exclusive owner of the process-global Gmsh state and its CAD import cache.

    CAD imports are cached by source owner, revision, and coordinate contract.
    Cache misses export the current model to native BRep text, re-decode it, and
    require an exact source_revision match before any Gmsh import.
    Scoped plans bind exporter declaration references through source-directed OCC
    inputs and the provider's explicit fragment correspondence; nonidentity assembly
    placements and non-bijective maps refuse.

    """

    def __init__(
        self,
        provider: GmshProvider,
        /,
        *,
        import_cache_capacity: int = 4,
    ) -> None:
        capacity = int(import_cache_capacity)
        if capacity <= 0:
            raise ValueError("import_cache_capacity must be positive.")
        if util.find_spec("gmsh") is None:
            raise MeshingFailure(
                MeshingFailureCategory.PROVIDER_UNAVAILABLE,
                "The optional gmsh Python package is unavailable.",
            )
        if not _GMSH_LOCK.acquire(blocking=False):
            raise MeshingFailure(
                MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
                "Another in-process Gmsh session owns the global provider state.",
            )
        initialized = False
        gmsh: Any = None
        try:
            gmsh = import_module("gmsh")
            if gmsh.isInitialized():
                raise MeshingFailure(
                    MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
                    "An external owner already initialized the global Gmsh session.",
                )
            gmsh.initialize()
            initialized = True
            imports = _CadImportCache(capacity)
        except BaseException:
            try:
                if initialized:
                    gmsh.finalize()
            finally:
                _GMSH_LOCK.release()
            raise
        self._provider = provider
        self._gmsh = gmsh
        self._imports = imports
        self._session_lock = threading.RLock()
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def version(self) -> str:
        return str(self._gmsh.__version__)

    @property
    def import_cache_hits(self) -> int:
        with self._session_lock:
            return self._imports.hits

    @property
    def import_cache_misses(self) -> int:
        with self._session_lock:
            return self._imports.misses

    @property
    def cached_source_revisions(self) -> tuple[str, ...]:
        with self._session_lock:
            return self._imports.revisions

    @checked
    def execute(self, plan: GmshMeshingPlan | GmshRemeshingPlan, /) -> CellMeshingResult:
        with self._session_lock:
            if self.closed:
                raise RuntimeError("Cannot execute with a closed Gmsh session.")
            info = self._provider.info
            _reset_gmsh_options(self._gmsh)
            try:
                match plan:
                    case GmshMeshingPlan() if _layered_volume(plan):
                        return _execute_layered_volume(
                            self._gmsh,
                            plan,
                            self.version,
                            info,
                            self._imports,
                            plan.background_metric,
                        )
                    case GmshMeshingPlan():
                        return _execute_brep(
                            self._gmsh,
                            plan,
                            self.version,
                            info,
                            self._imports,
                            plan.background_metric,
                        )
                    case GmshRemeshingPlan():
                        result = _execute_remesh(self._gmsh, plan, self.version, info)
                        return _with_remesh_loss_report(plan.source, result)
                    case _:
                        raise TypeError(
                            "plan must be GmshMeshingPlan or GmshRemeshingPlan."
                        )
            finally:
                _reset_gmsh_options(self._gmsh)

    @checked
    def fill_boundary_layer_core(
        self,
        layers: BoundaryLayerMesh,
        boundary: SurfaceModel,
        /,
        *,
        maximum_size: float | None = None,
    ) -> CellMeshingResult:
        """Tetrahedralize between a closed layer cap and the remaining boundary.

        The cap and ``boundary`` triangles stay fixed: the result fails unless
        every fixed node is bitwise unchanged and the core faces conform exactly.
        """
        with self._session_lock:
            if self.closed:
                raise RuntimeError("Cannot execute with a closed Gmsh session.")
            size = (
                None
                if maximum_size is None
                else finite_real_scalar(maximum_size, "maximum_size")
            )
            if size is not None and size <= 0.0:
                raise ValueError("maximum_size must be positive.")
            _reset_gmsh_options(self._gmsh)
            try:
                return _fill_boundary_layer_core(
                    self._gmsh,
                    layers,
                    boundary,
                    self._provider.options,
                    size,
                    self.version,
                    self._provider.info,
                )
            finally:
                _reset_gmsh_options(self._gmsh)

    def close(self) -> None:
        with self._session_lock:
            if self._closed:
                return
            self._closed = True
            finalize_error: BaseException | None = None
            try:
                try:
                    self._gmsh.finalize()
                except BaseException as error:
                    finalize_error = error
                    raise
                finally:
                    try:
                        self._imports.close()
                    except BaseException:
                        if finalize_error is None:
                            raise
            finally:
                _GMSH_LOCK.release()

    def __enter__(self) -> GmshSession:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        del exception_type, exception, traceback
        self.close()
        return False


class GmshProvider:
    def __init__(self, options: GmshOptions | None = None, /) -> None:
        self.options = GmshOptions() if options is None else options
        if not isinstance(self.options, GmshOptions):
            raise TypeError("options must be GmshOptions or None.")

    @property
    def info(self) -> MeshingProviderInfo:
        return MeshingProviderInfo(
            "gmsh",
            "runtime",
            "GPL-2.0-or-later",
            operations=(
                MeshingOperation.MESH_SURFACE,
                MeshingOperation.MESH_VOLUME,
                MeshingOperation.REMESH_SURFACE,
            ),
            source_kinds=(
                MeshingSourceKind.BREP,
                MeshingSourceKind.SURFACE,
                MeshingSourceKind.CELL_MESH,
            ),
            capabilities=(
                MeshingCapability.DETERMINISTIC,
                MeshingCapability.CAD_CONFORMING,
                MeshingCapability.HIGH_ORDER_GEOMETRY,
                MeshingCapability.PERIODIC,
                MeshingCapability.MIXED_CELLS,
                MeshingCapability.BOUNDARY_LAYERS,
                MeshingCapability.MULTI_MATERIAL,
                MeshingCapability.ANISOTROPIC_METRIC,
                MeshingCapability.PARALLEL,
            ),
            cell_kinds=(
                "triangle",
                "quadrilateral",
                "tetrahedron",
                "prism",
                "hexahedron",
            ),
            dimensions=(2, 3),
            execution_modes=(MeshingExecutionMode.IN_PROCESS,),
        )

    def inspect_source(
        self, source: _BRepMeshingSource | SurfaceModel | CellMesh, /
    ) -> MeshingSourceDescriptor:
        if isinstance(source, (SurfaceModel, CellMesh)):
            mesh = source.mesh if isinstance(source, SurfaceModel) else source
            connectivity = mesh.connectivity
            if not isinstance(connectivity, PolygonalConnectivity):
                raise TypeError(
                    "Discrete Gmsh surface sources require PolygonalConnectivity."
                )
            return MeshingSourceDescriptor(
                mesh.mesh_id,
                mesh.numeric_version,
                MeshingSourceKind.SURFACE
                if isinstance(source, SurfaceModel)
                else MeshingSourceKind.CELL_MESH,
                mesh.topological_dimension,
                mesh.ambient_dimension,
                closed=not bool(np.any(np.asarray(connectivity.boundary_edges))),
            )
        model = _brep_model(source)
        closed = model.topology.num_solids > 0
        return MeshingSourceDescriptor(
            model.report.source_id,
            model.source_revision,
            MeshingSourceKind.BREP,
            3 if closed else 2,
            3,
            closed=closed,
        )

    def validate(
        self,
        source: _BRepMeshingSource | SurfaceModel | CellMesh,
        specification: SurfaceMeshingSpec | SurfaceRemeshingSpec | VolumeMeshingSpec,
        /,
        *,
        background_metric: BackgroundMetricControl | None = None,
        reconstruction: SurfaceReconstructionControl | None = None,
        coordinate_contract: SpatialCoordinateContract | None = None,
    ) -> ProviderSupportReport:
        if not isinstance(
            specification, (SurfaceMeshingSpec, SurfaceRemeshingSpec, VolumeMeshingSpec)
        ):
            raise TypeError("specification must be a Gmsh meshing specification.")
        background = _resolve_background(specification, background_metric)
        if reconstruction is not None and not isinstance(
            reconstruction, SurfaceReconstructionControl
        ):
            raise TypeError(
                "reconstruction must be SurfaceReconstructionControl or None."
            )
        weakened: list[str] = []
        match specification:
            case SurfaceRemeshingSpec():
                if not isinstance(source, (SurfaceModel, CellMesh)):
                    raise TypeError(
                        "Remeshing sources must be SurfaceModel or CellMesh values."
                    )
                surface = _surface_source(source, coordinate_contract)
                descriptor = self.inspect_source(source)
                unsupported = _remeshing_support_issues(
                    self.options, surface, specification, background, reconstruction
                )
                if specification.surface.maximum_deviation is not None:
                    if specification.surface.maximum_deviation == 0.0:
                        unsupported.append(
                            "Gmsh discrete remeshing cannot certify exact zero maximum_deviation"
                        )
                    else:
                        weakened.append(
                            "requested maximum_deviation audited by sampled vertex and centroid distances only"
                        )
                if specification.surface.maximum_normal_deviation is not None:
                    weakened.append(
                        "requested maximum_normal_deviation audited against nearest source triangle normals"
                    )
                dropped = _dropped_remesh_semantics(surface)
                if dropped:
                    weakened.append(
                        "discrete remeshing drops SurfaceModel semantics: "
                        + ", ".join(dropped)
                    )
            case SurfaceMeshingSpec() | VolumeMeshingSpec():
                if reconstruction is not None or coordinate_contract is not None:
                    raise ValueError(
                        "BRep meshing sources own their coordinates and take no reconstruction control."
                    )
                if isinstance(source, (SurfaceModel, CellMesh)):
                    raise TypeError(
                        "source must be a BRepModel, BRepSource, BRepPartitionResult, or PlanarBandResult."
                    )
                model = _brep_model(source)
                descriptor = self.inspect_source(source)
                missing_tessellation = model.tessellation is None
                unsupported = _brep_support_issues(
                    self.options,
                    source,
                    model,
                    descriptor,
                    specification,
                    None if missing_tessellation else background,
                )
                if missing_tessellation:
                    unsupported.append(
                        "Gmsh B-Rep execution requires a tessellated BRepModel; "
                        "request native tessellation explicitly"
                    )
                if specification.maximum_deviation is not None:
                    unsupported.append(
                        "Gmsh B-Rep meshing does not enforce or continuously certify maximum_deviation"
                    )
                if (
                    isinstance(specification, SurfaceMeshingSpec)
                    and specification.maximum_normal_deviation is not None
                ):
                    unsupported.append(
                        "Gmsh B-Rep meshing does not enforce or continuously certify maximum_normal_deviation"
                    )
            case _:
                raise TypeError("specification must be a Gmsh meshing specification.")
        surface_specification = (
            specification.surface
            if isinstance(specification, SurfaceRemeshingSpec)
            else specification
        )
        if (
            isinstance(surface_specification, SurfaceMeshingSpec)
            and surface_specification.cross_field is not None
        ):
            unsupported.append("source-bound surface cross fields")
        return ProviderSupportReport(
            self.info,
            descriptor,
            specification,
            unsupported=tuple(dict.fromkeys(unsupported)),
            weakened_guarantees=tuple(dict.fromkeys(weakened)),
        )

    def plan(
        self,
        source: _BRepMeshingSource | SurfaceModel | CellMesh,
        specification: SurfaceMeshingSpec | SurfaceRemeshingSpec | VolumeMeshingSpec,
        /,
        *,
        background_metric: BackgroundMetricControl | None = None,
        reconstruction: SurfaceReconstructionControl | None = None,
        coordinate_contract: SpatialCoordinateContract | None = None,
    ) -> GmshMeshingPlan | GmshRemeshingPlan:
        if not isinstance(
            specification, (SurfaceMeshingSpec, SurfaceRemeshingSpec, VolumeMeshingSpec)
        ):
            raise TypeError("specification must be a Gmsh meshing specification.")
        background = _resolve_background(specification, background_metric)
        if isinstance(specification, SurfaceRemeshingSpec):
            if not isinstance(source, (SurfaceModel, CellMesh)):
                raise TypeError(
                    "Remeshing sources must be SurfaceModel or CellMesh values."
                )
            surface = _surface_source(source, coordinate_contract)
            return GmshRemeshingPlan(
                surface,
                specification,
                self.options,
                None,
                reconstruction,
                background_metric=background,
            )
        if reconstruction is not None or coordinate_contract is not None:
            raise ValueError(
                "BRep meshing sources own their coordinates and take no reconstruction control."
            )
        if isinstance(source, (SurfaceModel, CellMesh)):
            raise TypeError(
                "source must be a BRepModel, BRepSource, BRepPartitionResult, or PlanarBandResult."
            )
        return GmshMeshingPlan(
            source,
            specification,
            self.options,
            None,
            background_metric=background,
        )

    def open_session(
        self,
        /,
        *,
        import_cache_capacity: int = 4,
    ) -> GmshSession:
        return GmshSession(self, import_cache_capacity=import_cache_capacity)

    @checked
    def fill_boundary_layer_core(
        self,
        layers: BoundaryLayerMesh,
        boundary: SurfaceModel,
        /,
        *,
        maximum_size: float | None = None,
    ) -> CellMeshingResult:
        """Fill the core between native boundary layers and a fixed outer boundary."""
        with self.open_session() as session:
            return session.fill_boundary_layer_core(
                layers, boundary, maximum_size=maximum_size
            )

    @checked
    def execute(self, plan: GmshMeshingPlan | GmshRemeshingPlan, /) -> CellMeshingResult:
        started = time.perf_counter()
        emit(
            "DEBUG",
            "provider.execution.started",
            "Gmsh execution started",
            plan_id=plan.plan_id,
            provider="gmsh",
        )
        try:
            with self.open_session() as session:
                result = session.execute(plan)
        except MeshingFailure as error:
            emit(
                "ERROR",
                "provider.execution.failed",
                "Gmsh execution failed",
                elapsed_seconds=time.perf_counter() - started,
                failure_category=error.category.value,
                plan_id=plan.plan_id,
                provider="gmsh",
            )
            raise
        emit(
            "INFO",
            "provider.execution.completed",
            "Gmsh execution completed",
            elapsed_seconds=time.perf_counter() - started,
            mesh_id=result.mesh.mesh_id,
            plan_id=plan.plan_id,
            provider="gmsh",
            trace_id=result.trace.trace_id,
        )
        return result


__all__ = [
    "GmshMeshingPlan",
    "GmshProvider",
    "GmshRemeshingPlan",
    "GmshSession",
]
