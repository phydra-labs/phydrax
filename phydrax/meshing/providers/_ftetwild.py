#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from importlib import import_module, metadata

import jax.numpy as jnp
import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._identity import SemanticProvenance
from ...discretization import CellMesh, PolygonalConnectivity, TetrahedralConnectivity
from ...geometry.simplicial import TriangleMesh, TriangleMeshQueryIndex
from ...geometry.surface import SurfaceMetadata, SurfaceModel
from ...logging import emit
from ...typing import checked
from .._association import GeometryAssociation, GeometryAssociationKind
from .._audit import CellMeshAuditPolicy
from .._canonical import certify_cell_mesh
from .._contracts import (
    MeshingDerivativeMode,
    MeshingExecutionMode,
    MeshingFailure,
    MeshingFailureCategory,
    MeshingOperation,
    MeshingProviderInfo,
    MeshingSourceDescriptor,
    MeshingSourceKind,
    ProviderSupportReport,
    VolumeFillStrategy,
    VolumeMeshingSpec,
)
from .._result import CellMeshingResult, MeshingComplianceReport, MeshingRuntimeInfo
from .._scope import MeshingScope
from .._sizing import SizeControlStrength, UniformSizeControl
from .._trace import (
    MeshingStageKind,
    MeshingStageReport,
    MeshingStageStatus,
    MeshingTrace,
)
from ._conversion import _check_arrays, _fresh_ids, _identity_report


_FTETWILD_LOCK = threading.Lock()


@dataclass(frozen=True, slots=True)
class FTetWildOptions:
    """fTetWild parameters; envelope_distance uses the source coordinate units.

    The envelope is independently checked at output boundary vertices and face
    centroids. This sampled check is not a continuous Hausdorff certificate.
    stop_quality is the backend's AMIPS stopping target, not an acceptance test;
    audit_policy provides independently enforced cell-quality requirements.
    """

    envelope_distance: float = 0.001
    maximum_iterations: int = 80
    stop_quality: float = 10.0
    maximum_threads: int = 1
    skip_simplify: bool = False
    coarsen: bool = True

    def __post_init__(self) -> None:
        if not np.isfinite(self.envelope_distance) or self.envelope_distance <= 0:
            raise ValueError("envelope_distance must be positive and finite.")
        if not np.isfinite(self.stop_quality) or self.stop_quality <= 0:
            raise ValueError("stop_quality must be positive and finite.")
        if self.maximum_iterations <= 0 or self.maximum_threads <= 0:
            raise ValueError("maximum_iterations and maximum_threads must be positive.")


@dataclass(frozen=True, slots=True, init=False)
class FTetWildMeshingPlan:
    source: SurfaceModel
    specification: VolumeMeshingSpec
    options: FTetWildOptions
    audit_policy: CellMeshAuditPolicy
    support: ProviderSupportReport
    plan_id: str

    def __init__(
        self,
        source: SurfaceModel,
        specification: VolumeMeshingSpec,
        options: FTetWildOptions,
        audit_policy: CellMeshAuditPolicy,
        support: ProviderSupportReport | None = None,
    ) -> None:
        if not isinstance(options, FTetWildOptions):
            raise TypeError("options must be FTetWildOptions.")
        if not isinstance(audit_policy, CellMeshAuditPolicy):
            raise TypeError("audit_policy must be CellMeshAuditPolicy.")
        actual_support = FTetWildProvider(options).validate(source, specification)
        actual_support.require_supported()
        if support is not None and actual_support.report_id != support.report_id:
            raise ValueError(
                "support report is not bound to this source and specification."
            )
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "specification", specification)
        object.__setattr__(self, "options", options)
        object.__setattr__(self, "audit_policy", audit_policy)
        object.__setattr__(self, "support", actual_support)
        object.__setattr__(
            self,
            "plan_id",
            canonical_fingerprint(
                {
                    "kind": "ftetwild-meshing-plan",
                    "source_mesh": source.mesh.mesh_id,
                    "source_model": source.model_id,
                    "specification": specification.specification_id,
                    "envelope_distance": options.envelope_distance,
                    "maximum_iterations": options.maximum_iterations,
                    "stop_quality": options.stop_quality,
                    "maximum_threads": options.maximum_threads,
                    "skip_simplify": options.skip_simplify,
                    "coarsen": options.coarsen,
                    "audit_policy": audit_policy.policy_id,
                }
            ),
        )

    def execute(self) -> CellMeshingResult:
        return FTetWildProvider(self.options).execute(self)


def _effective_envelope(
    options: FTetWildOptions, specification: VolumeMeshingSpec, /
) -> float:
    if specification.maximum_deviation is None:
        return options.envelope_distance
    return min(options.envelope_distance, specification.maximum_deviation)


def _boundary(mesh: CellMesh, plan: FTetWildMeshingPlan) -> SurfaceModel:
    connectivity = mesh.connectivity
    if not isinstance(connectivity, TetrahedralConnectivity):
        raise TypeError("fTetWild boundary extraction requires TetrahedralConnectivity.")
    boundary_mask = np.asarray(connectivity.boundary_faces)
    faces = np.asarray(connectivity.faces)[boundary_mask].copy()
    signs = np.zeros(len(connectivity.faces))
    np.add.at(
        signs,
        np.asarray(connectivity.cell_faces).ravel(),
        np.asarray(connectivity.cell_face_signs).ravel(),
    )
    negative = signs[boundary_mask] < 0
    faces[negative, :2] = faces[negative, 1::-1]
    used, remapped = np.unique(faces, return_inverse=True)
    return SurfaceModel.from_triangles(
        np.asarray(mesh.coordinates)[used],
        remapped.reshape(faces.shape),
        SurfaceMetadata(
            source_id=f"ftetwild:{mesh.mesh_id}",
            source_revision=plan.plan_id,
            coordinate_contract=plan.source.metadata.coordinate_contract,
            provenance=("ftetwild-generated-boundary", plan.source.mesh.mesh_id),
        ),
        vertex_global_ids=np.asarray(mesh.vertex_global_ids)[used],
        cell_global_ids=np.asarray(mesh.entity_set(2).entity_ids)[boundary_mask],
        numeric_version=plan.plan_id,
    )


class FTetWildProvider:
    """Robust native tetrahedralization through wildmeshing's fTetWild binding.

    Only whole-surface, affine, unlabeled, soft uniform-size volume requests
    are supported. Source-face correspondence is nearest-surface evidence, not
    an exact constraint or lineage map. Exterior tetrahedra are always removed
    using the backend's input-surface winding-number filter.
    """

    def __init__(self, options: FTetWildOptions | None = None, /) -> None:
        self.options = FTetWildOptions() if options is None else options
        if not isinstance(self.options, FTetWildOptions):
            raise TypeError("options must be FTetWildOptions or None.")

    @property
    def info(self) -> MeshingProviderInfo:
        return MeshingProviderInfo(
            "ftetwild",
            "runtime",
            "MPL-2.0",
            operations=(MeshingOperation.MESH_VOLUME,),
            source_kinds=(MeshingSourceKind.SURFACE,),
            capabilities=(),
            cell_kinds=("tetrahedron",),
            dimensions=(3,),
            execution_modes=(MeshingExecutionMode.IN_PROCESS,),
        )

    @staticmethod
    @checked
    def inspect_source(source: SurfaceModel, /) -> MeshingSourceDescriptor:
        connectivity = source.mesh.connectivity
        if not isinstance(connectivity, PolygonalConnectivity):
            raise TypeError("SurfaceModel source requires PolygonalConnectivity.")
        return MeshingSourceDescriptor(
            source.metadata.source_id,
            source.metadata.source_revision,
            MeshingSourceKind.SURFACE,
            2,
            3,
            closed=not bool(np.any(np.asarray(connectivity.boundary_edges))),
        )

    @checked
    def validate(
        self, source: SurfaceModel, specification: VolumeMeshingSpec, /
    ) -> ProviderSupportReport:
        descriptor = self.inspect_source(source)
        unsupported = []
        scope = MeshingScope.whole(source, 2)
        if specification.boundary_scope.scope_id != scope.scope_id:
            unsupported.append("fTetWild requires the entire exact source surface scope")
        target = specification.target
        kinds = {*target.cell_families.required, *target.cell_families.preferred}
        if (
            kinds != {"tetrahedron"}
            or target.ambient_dimension != 3
            or target.geometry_order != 1
        ):
            unsupported.append(
                "fTetWild requires affine tetrahedra in ambient dimension three"
            )
        if specification.fill_strategy is not VolumeFillStrategy.SIMPLEX:
            unsupported.append("fTetWild supports only simplex volume fill")
        if specification.deterministic:
            unsupported.append(
                "the native binding does not promise deterministic execution"
            )
        if (
            specification.protected_features
            or specification.patch_controls
            or specification.region_controls
            or specification.region_seeds
            or specification.hole_seeds
            or specification.layer_controls
            or specification.periodic_constraints
        ):
            unsupported.append(
                "protected features, patch/region controls, seeds, layers, and periodic controls are unsupported"
            )
        if source.selections or source.interfaces or source.metadata.cell_tags:
            unsupported.append(
                "fTetWild cannot preserve source selections, interfaces, or cell tags"
            )
        if len(specification.size_controls) != 1:
            unsupported.append("fTetWild requires one whole-surface uniform size target")
        else:
            size = specification.size_controls[0]
            if not isinstance(size, UniformSizeControl):
                unsupported.append("fTetWild supports only uniform sizing")
            else:
                if size.scope.scope_id != scope.scope_id:
                    unsupported.append("fTetWild cannot apply local size scopes")
                if size.strength is not SizeControlStrength.SOFT:
                    unsupported.append(
                        "fTetWild uniform sizing is a soft target, not hard edge bounds"
                    )
        if specification.maximum_deviation is not None:
            if specification.maximum_deviation == 0.0:
                unsupported.append(
                    "fTetWild uses an envelope approximation and sampled audit; "
                    "exact zero maximum_deviation is unsupported"
                )
        weakened = [
            "sampled boundary envelope audit only",
            "source entity lineage unavailable",
        ]
        if (
            specification.maximum_deviation is not None
            and specification.maximum_deviation > 0.0
        ):
            weakened.append(
                "requested maximum_deviation audited by sampled boundary envelope only"
            )
        return ProviderSupportReport(
            self.info,
            descriptor,
            specification,
            unsupported=tuple(unsupported),
            weakened_guarantees=tuple(weakened),
        )

    @checked
    def plan(
        self,
        source: SurfaceModel,
        specification: VolumeMeshingSpec,
        /,
        *,
        audit_policy: CellMeshAuditPolicy | None = None,
    ) -> FTetWildMeshingPlan:
        return FTetWildMeshingPlan(
            source,
            specification,
            self.options,
            CellMeshAuditPolicy() if audit_policy is None else audit_policy,
        )

    @checked
    def execute(self, plan: FTetWildMeshingPlan, /) -> CellMeshingResult:
        plan.support.require_supported()
        started = time.perf_counter()
        emit(
            "DEBUG",
            "provider.execution.started",
            "fTetWild execution started",
            plan_id=plan.plan_id,
            provider="ftetwild",
        )
        try:
            native = import_module("wildmeshing")
            version = metadata.version("wildmeshing")
        except (ImportError, metadata.PackageNotFoundError) as error:
            emit(
                "ERROR",
                "provider.execution.failed",
                "fTetWild provider is unavailable",
                elapsed_seconds=time.perf_counter() - started,
                failure_category="provider_unavailable",
                plan_id=plan.plan_id,
                provider="ftetwild",
            )
            raise MeshingFailure(
                MeshingFailureCategory.PROVIDER_UNAVAILABLE,
                "Install wildmeshing>=0.4.1 for native fTetWild tetrahedralization.",
            ) from error
        source = plan.source.mesh
        points = np.asarray(source.coordinates, dtype=np.float64)
        faces = np.concatenate(
            [np.asarray(block.vertices, dtype=np.int32) for block in source.blocks]
        )
        _check_arrays(points, faces)
        diagonal = float(np.linalg.norm(np.ptp(points, axis=0)))
        if diagonal <= 0 or not np.isfinite(diagonal):
            raise MeshingFailure(
                MeshingFailureCategory.INVALID_SOURCE,
                "Source bounding-box diagonal is invalid.",
            )
        size = plan.specification.size_controls[0]
        if not isinstance(size, UniformSizeControl):
            raise TypeError("fTetWild requires UniformSizeControl sizing.")
        effective_envelope = _effective_envelope(plan.options, plan.specification)
        # Native parameters are relative to the input bounding-box diagonal,
        # while the native contract carries physical coordinate-unit lengths.
        with _FTETWILD_LOCK:
            try:
                tetrahedralizer = native.Tetrahedralizer(
                    stop_quality=plan.options.stop_quality,
                    max_its=plan.options.maximum_iterations,
                    max_threads=plan.options.maximum_threads,
                    epsilon=effective_envelope / diagonal,
                    edge_length_r=size.target_size / diagonal,
                    skip_simplify=plan.options.skip_simplify,
                    coarsen=plan.options.coarsen,
                )
                tetrahedralizer.set_log_level(6)
                tetrahedralizer.set_mesh(points, faces)
                tetrahedralizer.tetrahedralize()
                points_out, cells, _native_flags = tetrahedralizer.get_tet_mesh(
                    all_mesh=False,
                    use_input_for_wn=True,
                    manifold_surface=True,
                    correct_surface_orientation=True,
                )
            except (RuntimeError, ValueError, TypeError) as error:
                raise MeshingFailure(
                    MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
                    f"fTetWild {version}: {error}",
                ) from error
        points_out = np.asarray(points_out, dtype=np.float64)
        cells = np.asarray(cells)
        _check_arrays(points_out, cells)
        if points_out.shape[1] != 3 or cells.shape[1] != 4:
            raise MeshingFailure(
                MeshingFailureCategory.CONVERSION_FAILED,
                "fTetWild returned non-tetrahedral output.",
            )
        used, remapped = np.unique(cells, return_inverse=True)
        points_out = points_out[used]
        cells = remapped.reshape(cells.shape)
        determinants = np.linalg.det(points_out[cells[:, 1:]] - points_out[cells[:, :1]])
        negative = determinants < 0
        cells[negative, :2] = cells[negative, 1::-1]
        mesh = CellMesh.from_tetrahedra(
            points_out,
            cells,
            vertex_global_ids=_fresh_ids(
                np.asarray(source.vertex_global_ids), len(points_out)
            ),
            cell_global_ids=_fresh_ids(
                np.concatenate([np.asarray(block.global_ids) for block in source.blocks]),
                len(cells),
            ),
            numeric_version=plan.plan_id,
        )
        boundary = _boundary(mesh, plan)
        boundary_faces = np.asarray(boundary.mesh.blocks[0].vertices)
        boundary_points = np.asarray(boundary.mesh.coordinates)
        centroids = np.mean(boundary_points[boundary_faces], axis=1)
        query = TriangleMeshQueryIndex(
            TriangleMesh(points, faces, source_id=source.mesh_id)
        ).query(jnp.asarray(np.concatenate((boundary_points, centroids))))
        distances = np.asarray(query.distance)
        sampled_deviation = float(distances.max())
        tolerance = (
            128 * np.finfo(np.float64).eps * max(diagonal, float(np.max(np.abs(points))))
        )
        if (
            not np.all(np.isfinite(distances))
            or sampled_deviation > effective_envelope + tolerance
        ):
            raise MeshingFailure(
                MeshingFailureCategory.COMPLIANCE_FAILED,
                f"Boundary deviation {sampled_deviation} exceeds envelope {effective_envelope}.",
            )
        source_face_ids = np.concatenate(
            [np.asarray(block.global_ids) for block in source.blocks]
        )
        nearest_faces = source_face_ids[
            np.asarray(query.face_index)[len(boundary_points) :]
        ]
        # Nearest centroid candidates do not establish unique full-face
        # provenance: retain their residuals without claiming resolved labels.
        association = GeometryAssociation(
            GeometryAssociationKind.SURFACE,
            plan.source.metadata.source_id,
            plan.source.metadata.source_revision,
            mesh.entity_set(2).entity_set_id,
            boundary.mesh.blocks[0].global_ids,
            tuple(str(int(identifier)) for identifier in nearest_faces),
            distances[len(boundary_points) :],
            resolved=np.zeros(len(centroids), dtype=np.bool_),
            exact=False,
        )
        certified = certify_cell_mesh(
            mesh,
            plan.source.metadata.coordinate_contract,
            audit_policy=plan.audit_policy,
            associations=(association,),
        )
        connectivity = mesh.connectivity
        if not isinstance(connectivity, TetrahedralConnectivity):
            raise TypeError("fTetWild compliance requires TetrahedralConnectivity.")
        edges = np.asarray(connectivity.edges)
        lengths = np.linalg.norm(
            points_out[edges[:, 1]] - points_out[edges[:, 0]], axis=1
        )
        requested_entries: list[tuple[str, float]] = [
            ("soft_target_edge_length", size.target_size),
            ("boundary_envelope", effective_envelope),
        ]
        if plan.specification.maximum_deviation is not None:
            requested_entries.append(
                ("requested_maximum_deviation", plan.specification.maximum_deviation)
            )
        compliance = MeshingComplianceReport(
            plan.specification.specification_id,
            requested=tuple(requested_entries),
            achieved=(
                ("minimum_edge", float(lengths.min())),
                ("maximum_edge", float(lengths.max())),
                ("maximum_sampled_boundary_deviation", sampled_deviation),
            ),
        )
        provider = self.info
        trace = MeshingTrace(
            (
                MeshingStageReport(
                    MeshingStageKind.SOURCE_INSPECTION,
                    MeshingStageStatus.PASSED,
                    input_ids=(source.mesh_id,),
                    output_ids=(plan.support.source_descriptor_id,),
                ),
                MeshingStageReport(
                    MeshingStageKind.VOLUME_FILL,
                    MeshingStageStatus.PASSED,
                    input_ids=(plan.plan_id,),
                    output_ids=(mesh.mesh_id,),
                    created_count=len(cells),
                ),
                MeshingStageReport(
                    MeshingStageKind.GEOMETRY_ASSOCIATION,
                    MeshingStageStatus.WARNING,
                    output_ids=(association.association_id,),
                ),
                MeshingStageReport(
                    MeshingStageKind.TOPOLOGY_AUDIT,
                    MeshingStageStatus.PASSED,
                    output_ids=(certified.audit.report_id,),
                ),
                MeshingStageReport(
                    MeshingStageKind.SPECIFICATION_COMPLIANCE,
                    MeshingStageStatus.PASSED,
                    output_ids=(compliance.report_id,),
                ),
            )
        )
        result = CellMeshingResult(
            mesh,
            certified.geometry,
            plan.source.metadata.coordinate_contract,
            certified.audit,
            certified.quality,
            compliance,
            trace,
            provider,
            MeshingRuntimeInfo(
                provider.provider_id,
                f"wildmeshing {version}",
                MeshingExecutionMode.IN_PROCESS,
                deterministic=False,
            ),
            MeshingDerivativeMode.NONDIFFERENTIABLE,
            SemanticProvenance(
                {
                    "kind": "ftetwild-tetrahedralization",
                    "plan": plan.plan_id,
                    "source": source.mesh_id,
                    "mesh": mesh.mesh_id,
                    "binding_version": version,
                    "lineage": "unknown",
                    "output_ids": "generated",
                    "envelope_audit": "boundary vertices and face centroids",
                }
            ),
            boundary=boundary,
            associations=(association,),
            adapter_reports=(_identity_report(source, mesh, "ftetwild"),),
        )
        emit(
            "INFO",
            "provider.execution.completed",
            "fTetWild execution completed",
            elapsed_seconds=time.perf_counter() - started,
            mesh_id=mesh.mesh_id,
            plan_id=plan.plan_id,
            provider="ftetwild",
            trace_id=trace.trace_id,
        )
        return result


__all__ = ["FTetWildMeshingPlan", "FTetWildOptions", "FTetWildProvider"]
